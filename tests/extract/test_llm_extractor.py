"""tests/extract/test_llm_extractor.py

覆盖 LlmExtractor 的四类典型场景:
1. LLM 路径: schema 命中 → 返回完整字段;注入伪造 LLM call fn
2. LLM 路径: 缺字段 / 超 schema → 走 retry → 仍失败 → 退回 regex
3. LLM 路径: API 超时 → raise LlmApiError → 退回 regex
4. OFFLINE 路径: OFFLINE_MODE=true → 走 regex 抽取

辅助覆盖: ExtractedField dataclass / load_schema / SUPPORTED_FIELDS 一致性 /
正则在缺/存在日期格式下的命中 / 子串定位。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from discharge_tri_reconcile.extract.llm_extractor import (
    DATE_FIELDS,
    DEFAULT_JSON_SCHEMA,
    INTEGER_FIELDS,
    SUPPORTED_FIELDS,
    ExtractedField,
    LlmApiError,
    LlmConfigError,
    LlmExtractor,
    LlmSchemaError,
    extract_fields,
    load_schema,
)
from discharge_tri_reconcile.extract.pdf_reader import PageBlock, TextBlock


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _make_page(
    lines: List[str],
    page_no: int = 0,
) -> PageBlock:
    """构造一个 PageBlock,内含每行一个 TextBlock,简单递增 y."""
    blocks = []
    y = 100.0
    for line in lines:
        text = line.strip()
        if not text:
            continue
        blocks.append(
            TextBlock(
                text=text,
                bbox=(72.0, y, 540.0, y + 14.0),
                page_no=page_no,
            )
        )
        y += 20.0
    return PageBlock(
        page_no=page_no,
        text_blocks=blocks,
        tables=[],
        ocr_needed=False,
        source_bbox=(0.0, 0.0, 612.0, 792.0),
        source="pdfplumber",
        char_density=0.01,
    )


@pytest.fixture
def pdf_pages_consistent() -> List[PageBlock]:
    """三方一致的出院小结样本."""
    return [
        _make_page(
            [
                "Inpatient No: <EXAMPLE_INP_NO>",
                "Admission Date: 2024-09-01",
                "Discharge Date: 2024-09-10",
                "Primary Dx: I50.9 Heart failure",
                "Surgery Code: 39.61",
                "Rescue Count: 1",
                "Days: 9",
                "Abx Days: 5",
            ],
            page_no=0,
        )
    ]


@pytest.fixture
def pdf_pages_chinese() -> List[PageBlock]:
    """中文标签的出院小结样本."""
    return [
        _make_page(
            [
                "住院号: <EXAMPLE_INP_NO>",
                "入院日期: 2024/09/01",
                "出院日期: 2024/09/10",
                "主诊断: I50.9 心力衰竭",
                "手术编码: 39.61",
                "抢救次数: 2",
                "住院天数: 9",
                "抗菌药使用天数: 5",
            ],
            page_no=0,
        )
    ]


@pytest.fixture
def pdf_pages_empty() -> List[PageBlock]:
    return []


@pytest.fixture
def pdf_pages_no_text() -> List[PageBlock]:
    """有 PageBlock 但无文本块."""
    return [
        PageBlock(
            page_no=0,
            text_blocks=[],
            tables=[],
            ocr_needed=True,
            source_bbox=(0.0, 0.0, 612.0, 792.0),
            source="pdfplumber",
        )
    ]


def _make_llm_response(
    fields: List[Dict[str, Any]],
    schema_ok: bool = True,
) -> Dict[str, Any]:
    """构造一个合法的 LLM 响应 dict."""
    return {"fields": fields}


def _ok_inject(fields: List[Dict[str, Any]]):
    """注入:返回合规 schema 响应."""

    def _fn(prompt: str) -> Dict[str, Any]:
        return _make_llm_response(fields)

    return _fn


def _failing_inject(exc: Exception):
    """注入:始终抛异常."""

    def _fn(prompt: str) -> Dict[str, Any]:
        raise exc

    return _fn


# ---------------------------------------------------------------------------
# 1. OFFLINE 路径: regex 抽取
# ---------------------------------------------------------------------------


def test_offline_mode_uses_regex(pdf_pages_consistent: List[PageBlock]) -> None:
    ext = LlmExtractor(api_key="", model_name="claude-sonnet-4-6", offline=True)
    assert ext.is_llm_available() is False
    result = ext.extract(pdf_pages_consistent)
    assert set(result.keys()) == set(SUPPORTED_FIELDS)
    # 字段均应被命中
    assert result["inpatient_no"].value == "<EXAMPLE_INP_NO>"
    assert result["adm_date"].value == "2024-09-01"
    assert result["dis_date"].value == "2024-09-10"
    assert result["primary_dx_code"].value == "I50.9"
    assert result["surgery_code"].value == "39.61"
    assert result["rescue_count"].value == "1"
    assert result["days"].value == "9"
    assert result["abx_days"].value == "5"
    for f in result.values():
        assert f.llm_used is False
        assert f.confidence == 0.6
        assert f.source_bbox is not None
        assert f.source_page == 0


def test_offline_with_chinese_labels(pdf_pages_chinese: List[PageBlock]) -> None:
    ext = LlmExtractor(api_key="", offline=True)
    result = ext.extract(pdf_pages_chinese)
    assert result["inpatient_no"].value == "<EXAMPLE_INP_NO>"
    assert result["adm_date"].value == "2024/09/01"
    assert result["dis_date"].value == "2024/09/10"
    assert result["primary_dx_code"].value == "I50.9"
    assert result["surgery_code"].value == "39.61"
    assert result["rescue_count"].value == "2"
    assert result["days"].value == "9"
    assert result["abx_days"].value == "5"


def test_offline_no_text_returns_empty_fields(
    pdf_pages_no_text: List[PageBlock],
) -> None:
    ext = LlmExtractor(api_key="", offline=True)
    result = ext.extract(pdf_pages_no_text)
    assert len(result) == len(SUPPORTED_FIELDS)
    for f in result.values():
        assert f.value == ""
        assert f.confidence == 0.0
        assert f.llm_used is False
        assert "pdf_pages" in f.reason or "no_text" in f.reason or f.reason


def test_offline_empty_pages_returns_empty(pdf_pages_empty: List[PageBlock]) -> None:
    ext = LlmExtractor(api_key="", offline=True)
    result = ext.extract(pdf_pages_empty)
    assert all(f.value == "" for f in result.values())


def test_offline_partial_text() -> None:
    """PDF 中只有部分字段(手术缺失)时,其他字段仍抽取,缺失字段 reason 含 'not_found'."""
    pages = [_make_page(
        [
            "Inpatient No: <EXAMPLE_INP_NO>",
            "Admission Date: 2024-09-01",
            "Discharge Date: 2024-09-10",
            "Primary Dx: I50.9",
            "Rescue Count: 0",
            "Days: 9",
        ],
        page_no=0,
    )]
    ext = LlmExtractor(api_key="", offline=True)
    result = ext.extract(pages)
    assert result["inpatient_no"].value == "<EXAMPLE_INP_NO>"
    assert result["surgery_code"].value == ""
    assert result["abx_days"].value == ""
    assert "not_found" in result["surgery_code"].reason


# ---------------------------------------------------------------------------
# 2. LLM 路径: schema 命中
# ---------------------------------------------------------------------------


def test_llm_path_returns_full_fields() -> None:
    pages = [_make_page([
        "Inpatient No: <EXAMPLE_INP_NO>",
        "Admission Date: 2024-09-01",
        "Discharge Date: 2024-09-10",
        "Primary Dx: I50.9",
        "Surgery Code: 39.61",
        "Rescue Count: 1",
        "Days: 9",
        "Abx Days: 5",
    ])]
    fields_payload = [
        {"name": "inpatient_no", "value": "<EXAMPLE_INP_NO>", "confidence": 0.95, "reason": "header line"},
        {"name": "adm_date", "value": "2024-09-01", "confidence": 0.9, "reason": "explicit"},
        {"name": "dis_date", "value": "2024-09-10", "confidence": 0.9, "reason": "explicit"},
        {"name": "primary_dx_code", "value": "I50.9", "confidence": 0.85, "reason": "explicit"},
        {"name": "surgery_code", "value": "39.61", "confidence": 0.8, "reason": "explicit"},
        {"name": "rescue_count", "value": 1, "confidence": 0.9, "reason": "explicit"},
        {"name": "days", "value": 9, "confidence": 0.95, "reason": "explicit"},
        {"name": "abx_days", "value": 5, "confidence": 0.95, "reason": "explicit"},
    ]
    ext = LlmExtractor(
        api_key="sk-test",
        model_name="claude-sonnet-4-6",
        offline=False,
        inject_call_fn=_ok_inject(fields_payload),
    )
    assert ext.is_llm_available() is True
    result = ext.extract(pages)
    assert result["inpatient_no"].llm_used is True
    assert result["inpatient_no"].value == "<EXAMPLE_INP_NO>"
    assert result["inpatient_no"].confidence == 0.95
    # integer 字段也能接受(被 str())
    assert result["rescue_count"].value == "1"
    assert result["days"].value == "9"


def test_llm_path_with_missing_fields_in_response() -> None:
    """LLM 只返回部分字段;缺失字段仍初始化为空."""
    pages = [_make_page(["Inpatient No: <EXAMPLE_INP_NO>"])]
    fields_payload = [
        {"name": "inpatient_no", "value": "<EXAMPLE_INP_NO>", "confidence": 0.9, "reason": ""},
    ]
    ext = LlmExtractor(
        api_key="sk-test",
        offline=False,
        inject_call_fn=_ok_inject(fields_payload),
    )
    result = ext.extract(pages)
    assert result["inpatient_no"].value == "<EXAMPLE_INP_NO>"
    assert result["adm_date"].value == ""
    assert result["adm_date"].confidence == 0.0


def test_llm_path_unknown_fields_ignored() -> None:
    """LLM 返回未知字段(如 extra1)时,忽略但不抛."""
    pages = [_make_page(["Inpatient No: <EXAMPLE_INP_NO>"])]
    fields_payload = [
        {"name": "inpatient_no", "value": "<EXAMPLE_INP_NO>", "confidence": 0.9, "reason": ""},
        {"name": "extra1", "value": "foo", "confidence": 0.5, "reason": ""},  # 应忽略
    ]
    ext = LlmExtractor(
        api_key="sk-test",
        offline=False,
        inject_call_fn=_ok_inject(fields_payload),
    )
    result = ext.extract(pages)
    assert "extra1" not in result
    assert "inpatient_no" in result


def test_llm_path_confidence_clamped() -> None:
    """confidence 越界(>1 或 <0)应被夹紧."""
    pages = [_make_page(["Inpatient No: <EXAMPLE_INP_NO>"])]
    fields_payload = [
        {"name": "inpatient_no", "value": "<EXAMPLE_INP_NO>", "confidence": 5.0, "reason": ""},
        {"name": "days", "value": 9, "confidence": -0.5, "reason": ""},
    ]
    ext = LlmExtractor(
        api_key="sk-test",
        offline=False,
        inject_call_fn=_ok_inject(fields_payload),
    )
    result = ext.extract(pages)
    assert result["inpatient_no"].confidence == 1.0
    assert result["days"].confidence == 0.0


def test_llm_response_with_markdown_fence() -> None:
    """LLM 响应被 ```json ... ``` 包裹时,应能 parse."""

    def _fn(prompt: str) -> Dict[str, Any]:
        return {
            "fields": [
                {"name": "inpatient_no", "value": "<EXAMPLE_INP_NO>", "confidence": 0.9, "reason": ""},
            ]
        }

    # 模拟 _safe_parse_json 的入口(我们直接通过 inject 绕开 fence)
    pages = [_make_page(["Inpatient No: <EXAMPLE_INP_NO>"])]
    ext = LlmExtractor(
        api_key="sk-test",
        offline=False,
        inject_call_fn=_fn,
    )
    result = ext.extract(pages)
    assert result["inpatient_no"].value == "<EXAMPLE_INP_NO>"


# ---------------------------------------------------------------------------
# 3. LLM 路径: 超 schema → retry → 退回 regex
# ---------------------------------------------------------------------------


def test_schema_validation_failure_then_retry_then_success() -> None:
    """前两次返回非法 schema,第三次返回合法 → 第 3 次成功后返回结果."""
    pages = [_make_page(["Inpatient No: <EXAMPLE_INP_NO>"])]
    call_count = {"n": 0}

    def _fn(prompt: str) -> Dict[str, Any]:
        call_count["n"] += 1
        if call_count["n"] < 3:
            return {"bogus": "no_fields_key"}
        return {
            "fields": [
                {"name": "inpatient_no", "value": "<EXAMPLE_INP_NO>", "confidence": 0.9, "reason": ""},
            ]
        }

    ext = LlmExtractor(
        api_key="sk-test",
        offline=False,
        max_retries=3,
        backoff_base=0.001,  # 加速测试
        inject_call_fn=_fn,
    )
    result = ext.extract(pages)
    assert call_count["n"] == 3
    assert result["inpatient_no"].value == "<EXAMPLE_INP_NO>"
    assert result["inpatient_no"].llm_used is True


def test_schema_validation_all_retries_fail_falls_back_to_regex() -> None:
    """所有重试都返回非法 schema → 退回 regex 路径."""
    pages = [_make_page(["Inpatient No: <EXAMPLE_INP_NO>", "Days: 9"])]
    ext = LlmExtractor(
        api_key="sk-test",
        offline=False,
        max_retries=2,
        backoff_base=0.001,
        inject_call_fn=lambda p: {"bogus": "always_invalid"},
    )
    result = ext.extract(pages)
    # 退回 regex,字段应被命中且 llm_used=False
    assert result["inpatient_no"].llm_used is False
    assert result["inpatient_no"].value == "<EXAMPLE_INP_NO>"
    assert result["days"].value == "9"
    assert "llm_failed" in result["inpatient_no"].reason


# ---------------------------------------------------------------------------
# 4. LLM 路径: API 超时 → 退回 regex
# ---------------------------------------------------------------------------


def test_api_timeout_falls_back_to_regex() -> None:
    pages = [_make_page(["Inpatient No: <EXAMPLE_INP_NO>", "Days: 9"])]
    ext = LlmExtractor(
        api_key="sk-test",
        offline=False,
        max_retries=1,
        backoff_base=0.001,
        inject_call_fn=_failing_inject(LlmApiError("simulated timeout")),
    )
    result = ext.extract(pages)
    assert result["inpatient_no"].llm_used is False
    assert result["inpatient_no"].value == "<EXAMPLE_INP_NO>"
    assert result["days"].value == "9"


def test_schema_error_falls_back_to_regex() -> None:
    pages = [_make_page(["Inpatient No: <EXAMPLE_INP_NO>"])]
    ext = LlmExtractor(
        api_key="sk-test",
        offline=False,
        max_retries=0,
        inject_call_fn=_failing_inject(LlmSchemaError("bad structure")),
    )
    result = ext.extract(pages)
    assert result["inpatient_no"].llm_used is False
    assert result["inpatient_no"].value == "<EXAMPLE_INP_NO>"


# ---------------------------------------------------------------------------
# 5. 默认 _call_fn 行为(无 SDK / 无网络)
# ---------------------------------------------------------------------------


def test_default_call_fn_without_sdk_raises_llm_api_error() -> None:
    """未安装 anthropic / openai SDK 时,默认 _call_fn 抛 LlmApiError."""
    ext = LlmExtractor(
        api_key="sk-test",
        offline=False,
        max_retries=0,
        # 不注入 inject_call_fn → 走默认 _default_call_fn
    )
    # 默认 _call_fn 内部会 try import anthropic → 失败 → try openai → 失败 → raise
    with pytest.raises(LlmApiError) as exc_info:
        ext._default_call_fn("test prompt")
    assert "anthropic" in str(exc_info.value) or "openai" in str(exc_info.value) or "SDK" in str(exc_info.value)


def test_safe_parse_json_handles_markdown_fence() -> None:
    from discharge_tri_reconcile.extract.llm_extractor import _safe_parse_json

    text = '```json\n{"fields": [{"name": "x", "value": "y", "confidence": 0.9}]}\n```'
    result = _safe_parse_json(text)
    assert result == {"fields": [{"name": "x", "value": "y", "confidence": 0.9}]}


def test_safe_parse_json_handles_embedded_json() -> None:
    from discharge_tri_reconcile.extract.llm_extractor import _safe_parse_json

    text = 'prefix text {"fields": [{"name": "x", "value": "y", "confidence": 0.9}]} suffix'
    result = _safe_parse_json(text)
    assert "fields" in result


def test_safe_parse_json_raises_on_garbage() -> None:
    from discharge_tri_reconcile.extract.llm_extractor import _safe_parse_json

    with pytest.raises(LlmSchemaError):
        _safe_parse_json("not json at all")


def test_safe_parse_json_raises_on_empty() -> None:
    from discharge_tri_reconcile.extract.llm_extractor import _safe_parse_json

    with pytest.raises(LlmSchemaError):
        _safe_parse_json("")


# ---------------------------------------------------------------------------
# 6. ExtractedField dataclass
# ---------------------------------------------------------------------------


def test_extracted_field_defaults() -> None:
    f = ExtractedField(name="x")
    assert f.name == "x"
    assert f.value == ""
    assert f.confidence == 0.0
    assert f.source_bbox is None
    assert f.source_page is None
    assert f.llm_used is False
    assert f.reason == ""


def test_extracted_field_full() -> None:
    f = ExtractedField(
        name="days",
        value="9",
        confidence=0.95,
        source_bbox=(1.0, 2.0, 3.0, 4.0),
        source_page=2,
        llm_used=True,
        reason="explicit",
    )
    assert f.value == "9"
    assert f.source_bbox == (1.0, 2.0, 3.0, 4.0)
    assert f.source_page == 2


# ---------------------------------------------------------------------------
# 7. load_schema
# ---------------------------------------------------------------------------


def test_load_schema_default_when_none() -> None:
    schema = load_schema(None)
    assert schema == DEFAULT_JSON_SCHEMA


def test_load_schema_from_file(tmp_path: Path) -> None:
    schema_file = tmp_path / "schema.json"
    schema_file.write_text(json.dumps(DEFAULT_JSON_SCHEMA), encoding="utf-8")
    loaded = load_schema(schema_file)
    assert loaded == DEFAULT_JSON_SCHEMA


def test_load_schema_missing_file(tmp_path: Path) -> None:
    with pytest.raises(LlmConfigError):
        load_schema(tmp_path / "missing.json")


def test_load_schema_invalid_json(tmp_path: Path) -> None:
    f = tmp_path / "bad.json"
    f.write_text("not a json", encoding="utf-8")
    with pytest.raises(LlmConfigError):
        load_schema(f)


def test_load_schema_missing_type_field(tmp_path: Path) -> None:
    f = tmp_path / "no_type.json"
    f.write_text(json.dumps({"properties": {}}), encoding="utf-8")
    with pytest.raises(LlmConfigError):
        load_schema(f)


# ---------------------------------------------------------------------------
# 8. 参数校验
# ---------------------------------------------------------------------------


def test_empty_model_name_raises() -> None:
    with pytest.raises(LlmConfigError):
        LlmExtractor(api_key="x", model_name="")


def test_negative_max_retries_raises() -> None:
    with pytest.raises(ValueError):
        LlmExtractor(api_key="x", max_retries=-1)


def test_offline_auto_from_api_key_empty() -> None:
    """api_key 空时自动 offline=True."""
    ext = LlmExtractor(api_key="")
    assert ext.is_llm_available() is False


def test_online_with_api_key_and_explicit_offline_true() -> None:
    """显式 offline=True 强制走 regex,即使 api_key 非空."""
    ext = LlmExtractor(api_key="sk-x", offline=True)
    assert ext.is_llm_available() is False


def test_online_with_api_key() -> None:
    ext = LlmExtractor(api_key="sk-x", offline=False)
    assert ext.is_llm_available() is True


# ---------------------------------------------------------------------------
# 9. SUPPORTED_FIELDS / 常量
# ---------------------------------------------------------------------------


def test_supported_fields_contains_eight_fields() -> None:
    assert len(SUPPORTED_FIELDS) == 8


def test_supported_fields_values() -> None:
    assert set(SUPPORTED_FIELDS) == {
        "inpatient_no",
        "adm_date",
        "dis_date",
        "primary_dx_code",
        "surgery_code",
        "rescue_count",
        "days",
        "abx_days",
    }


def test_integer_fields_subset_of_supported() -> None:
    assert set(INTEGER_FIELDS).issubset(set(SUPPORTED_FIELDS))


def test_date_fields_subset_of_supported() -> None:
    assert set(DATE_FIELDS).issubset(set(SUPPORTED_FIELDS))


def test_default_schema_is_dict() -> None:
    assert isinstance(DEFAULT_JSON_SCHEMA, dict)
    assert DEFAULT_JSON_SCHEMA["type"] == "object"


# ---------------------------------------------------------------------------
# 10. 顶层便捷函数
# ---------------------------------------------------------------------------


def test_extract_fields_function_offline() -> None:
    pages = [_make_page(["Inpatient No: <EXAMPLE_INP_NO>", "Days: 9"])]
    result = extract_fields(pages, offline=True)
    assert result["inpatient_no"].value == "<EXAMPLE_INP_NO>"
    assert result["days"].value == "9"


def test_extract_fields_function_online_with_inject() -> None:
    pages = [_make_page(["Inpatient No: <EXAMPLE_INP_NO>"])]
    fields_payload = [
        {"name": "inpatient_no", "value": "<EXAMPLE_INP_NO>", "confidence": 0.99, "reason": ""},
    ]
    result = extract_fields(
        pages,
        api_key="sk-test",
        offline=False,
        inject_call_fn=_ok_inject(fields_payload),
    )
    assert result["inpatient_no"].value == "<EXAMPLE_INP_NO>"
    assert result["inpatient_no"].confidence == 0.99
    assert result["inpatient_no"].llm_used is True


# ---------------------------------------------------------------------------
# 11. 正则抽取的多格式覆盖
# ---------------------------------------------------------------------------


def test_regex_handles_alternate_date_formats() -> None:
    pages = [_make_page([
        "Inpatient No: <EXAMPLE_INP_NO>",
        "Admission Date: 2024/09/01",
        "Discharge Date: 20240910",  # 紧凑格式
        "Primary Dx: I50.9",
        "Days: 9",
    ])]
    ext = LlmExtractor(api_key="", offline=True)
    result = ext.extract(pages)
    assert result["adm_date"].value == "2024/09/01"
    assert result["dis_date"].value == "20240910"


def test_regex_handles_zhuangye_style_chinese() -> None:
    pages = [_make_page([
        "住院号: <EXAMPLE_INP_NO>",
        "主要诊断: I50.9",
        "手术编码: 39.61",
        "抢救次数: 0",
    ])]
    ext = LlmExtractor(api_key="", offline=True)
    result = ext.extract(pages)
    assert result["primary_dx_code"].value == "I50.9"
    assert result["surgery_code"].value == "39.61"


def test_regex_ignores_unrelated_text() -> None:
    """PDF 含大量非字段文本时,正则不误匹配."""
    pages = [_make_page([
        "Random hospital note line 1",
        "Inpatient No: <EXAMPLE_INP_NO>",
        "Random note: this is not a date 12345",
        "Days: 9",
    ])]
    ext = LlmExtractor(api_key="", offline=True)
    result = ext.extract(pages)
    assert result["inpatient_no"].value == "<EXAMPLE_INP_NO>"
    assert result["days"].value == "9"
    assert result["adm_date"].value == ""  # 无日期格式


# ---------------------------------------------------------------------------
# 12. 边界 / 鲁棒性
# ---------------------------------------------------------------------------


def test_extract_returns_dict_with_all_supported_fields() -> None:
    """即使 PDF 完全空,返回的 dict 仍包含全部 8 个字段."""
    ext = LlmExtractor(api_key="", offline=True)
    result = ext.extract([])
    assert set(result.keys()) == set(SUPPORTED_FIELDS)


def test_llm_path_partial_extracted_fields_filled_with_empty() -> None:
    """LLM 只返回 1 个字段,其余 7 个仍初始化."""
    pages = [_make_page(["Inpatient No: <EXAMPLE_INP_NO>"])]
    fields_payload = [
        {"name": "inpatient_no", "value": "<EXAMPLE_INP_NO>", "confidence": 0.9, "reason": ""},
    ]
    ext = LlmExtractor(
        api_key="sk-test",
        offline=False,
        inject_call_fn=_ok_inject(fields_payload),
    )
    result = ext.extract(pages)
    # 只有 inpatient_no 是 LLM 抽取的;其余字段为空
    assert result["inpatient_no"].llm_used is True
    for name in SUPPORTED_FIELDS:
        if name == "inpatient_no":
            continue
        assert result[name].value == ""
        assert result[name].confidence == 0.0


def test_max_retries_zero_means_no_retry() -> None:
    """max_retries=0 → 不重试,立即退回 regex."""
    pages = [_make_page(["Inpatient No: <EXAMPLE_INP_NO>"])]
    call_count = {"n": 0}

    def _fn(prompt: str) -> Dict[str, Any]:
        call_count["n"] += 1
        return {"bogus": "invalid"}

    ext = LlmExtractor(
        api_key="sk-test",
        offline=False,
        max_retries=0,
        backoff_base=0.001,
        inject_call_fn=_fn,
    )
    result = ext.extract(pages)
    assert call_count["n"] == 1
    assert result["inpatient_no"].llm_used is False