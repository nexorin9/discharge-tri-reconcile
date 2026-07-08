"""LLM 结构化抽取:出院小结 PDF 关键字段的强 schema 抽取.

设计目标
========
- 调用 Claude/OpenAI API 用 JSON Schema 强约束抽取出院小结 PDF 文本块中的
  关键字段(住院号、入出院日期、主要诊断 ICD-10、手术 ICD-9-CM-3、抢救次数、
  抗菌药使用天数等);超 schema 时 retry 最多 ``max_retries`` 次。
- ``OFFLINE_MODE=true`` 或 API key 缺失时,退回纯正则抽取(仅结构化字段),
  仍输出与 LLM 路径一致的结构,便于上层无感知切换。
- 所有 API 调用走 ``_call_api(prompt)`` 一处入口,便于测试用 ``inject_call_fn``
  注入伪造响应,避免真实 HTTP 依赖阻塞 CI。

与 ``pdf_reader.py`` 的接口契约
==============================
- ``extract(pdf_pages) -> Dict[field_name, ExtractedField]``
  ``ExtractedField`` 含 ``value`` / ``confidence`` / ``source_bbox`` /
  ``source_page`` / ``llm_used`` / ``reason``。
- 字段全集(``SUPPORTED_FIELDS``)与 ``pdf_reader.PageBlock.text_blocks``
  解耦,LLM 路径可直接消费 OCR/非 OCR 抽取的文本块。

降级链
======
- 路径 A(LLM):  ``OFFLINE_MODE=false`` 且 API key 非空 → 调 LLM,
  超 schema 重试 → 校验失败时退回路径 B。
- 路径 B(regex):OFFLINE_MODE=true / API key 空 / LLM 失败 → 走正则抽取,
  confidence 默认 ``0.6`` (regex 抽取的可信度)。

注意:本模块依赖可选 SDK (``anthropic`` / ``openai``),缺包时退化为纯
正则抽取路径, ``is_llm_available()`` 用于上层探测。
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .pdf_reader import PageBlock, TextBlock

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量:支持的字段集(与 reconcile.aligner.CANONICAL_FIELDS 对齐)
# ---------------------------------------------------------------------------

SUPPORTED_FIELDS: Tuple[str, ...] = (
    "inpatient_no",
    "adm_date",
    "dis_date",
    "primary_dx_code",
    "surgery_code",
    "rescue_count",
    "days",
    "abx_days",
)


# 整数类字段(便于 regex fallback 抽取纯数字)
INTEGER_FIELDS: Tuple[str, ...] = (
    "rescue_count",
    "days",
    "abx_days",
)


# 日期类字段
DATE_FIELDS: Tuple[str, ...] = (
    "adm_date",
    "dis_date",
)


# JSON Schema 模板:LLM 路径用 strict schema 约束返回结构
DEFAULT_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "fields": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "value": {
                        "anyOf": [
                            {"type": "string"},
                            {"type": "number"},
                            {"type": "integer"},
                            {"type": "null"},
                        ]
                    },
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "reason": {"type": "string"},
                },
                "required": ["name", "value", "confidence"],
            },
        }
    },
    "required": ["fields"],
}


# ---------------------------------------------------------------------------
# 异常与数据类
# ---------------------------------------------------------------------------


class LlmConfigError(Exception):
    """LLM 配置错误(模型名空 / schema 文件不存在等)."""


class LlmSchemaError(Exception):
    """LLM 返回结果与 JSON Schema 不匹配."""


class LlmApiError(Exception):
    """LLM API 调用失败(超时 / 5xx / 限流等)."""


@dataclass
class ExtractedField:
    """单字段抽取结果.

    Attributes:
        name: 字段名(必须 ∈ SUPPORTED_FIELDS)
        value: 字段值(统一为 str,避免 schema 漂移);可能为 ``""``(未命中)
        confidence: 置信度 0.0–1.0(LLM 抽取值,离线默认 0.6)
        source_bbox: 命中文本块的 bbox(``(x0, top, x1, bottom)``);无定位为 ``None``
        source_page: 所在页号(0-based);无定位为 ``None``
        llm_used: 是否走了 LLM 路径
        reason: 抽取理由/异常说明(便于 audit_log 重放)
    """

    name: str
    value: str = ""
    confidence: float = 0.0
    source_bbox: Optional[Tuple[float, float, float, float]] = None
    source_page: Optional[int] = None
    llm_used: bool = False
    reason: str = ""


# LLM 调用注入点签名:prompt str -> dict(已解析 JSON)或 raise LlmApiError
LlmCallFn = Callable[[str], Dict[str, Any]]


# ---------------------------------------------------------------------------
# Schema 路径解析
# ---------------------------------------------------------------------------


def load_schema(schema_path: Optional[str | Path]) -> Dict[str, Any]:
    """加载 JSON Schema 文件;``None`` 时返回 ``DEFAULT_JSON_SCHEMA`` 副本.

    Raises:
        LlmConfigError: 文件不存在 / JSON 解析失败 / 缺 ``type`` 字段。
    """
    if schema_path is None:
        return dict(DEFAULT_JSON_SCHEMA)
    p = Path(schema_path)
    if not p.exists():
        raise LlmConfigError(f"schema 文件不存在: {p}")
    try:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise LlmConfigError(f"schema JSON 解析失败: {exc}") from exc
    if not isinstance(data, dict) or "type" not in data:
        raise LlmConfigError(f"schema 顶层缺 type 字段: {p}")
    return data


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class LlmExtractor:
    """出院小结 PDF 字段抽取器(LLM + regex 双路径).

    用法::

        ext = LlmExtractor(
            api_key="sk-...",
            model_name="claude-sonnet-4-6",
            schema_path=None,           # 默认 schema
            offline=False,
            max_retries=3,
        )
        result = ext.extract(pdf_pages)
        # result["inpatient_no"].value, .confidence, .llm_used, ...

    Attributes:
        api_key: LLM API key;为空时强制走 regex 路径
        model_name: 模型名(claude-sonnet-4-6 / gpt-4o 等)
        schema: JSON Schema 字典(由 ``schema_path`` 加载或默认)
        offline: 强制离线(regex only)
        max_retries: 超 schema 时 retry 次数
        timeout: 单次 API 调用超时(秒)
        backoff_base: 指数退避基数(秒)
        inject_call_fn: 测试/外部注入的 LLM 调用函数,签名 ``(prompt) -> dict``
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "claude-sonnet-4-6",
        schema_path: Optional[str | Path] = None,
        offline: Optional[bool] = None,
        max_retries: int = 3,
        timeout: float = 30.0,
        backoff_base: float = 0.5,
        inject_call_fn: Optional[LlmCallFn] = None,
    ) -> None:
        if not model_name or not isinstance(model_name, str):
            raise LlmConfigError(f"model_name 必须是非空字符串,收到: {model_name!r}")
        if max_retries < 0:
            raise ValueError(f"max_retries 必须 ≥ 0,收到: {max_retries}")
        self.api_key = api_key or ""
        self.model_name = model_name
        self.schema = load_schema(schema_path)
        # offline 优先级: 显式参数 > 环境变量 OFFLINE_MODE > api_key 是否为空
        if offline is None:
            env_offline = os.environ.get("OFFLINE_MODE", "").lower() in {
                "1",
                "true",
                "yes",
            }
            self.offline = env_offline or not self.api_key
        else:
            self.offline = bool(offline)
        self.max_retries = max_retries
        self.timeout = timeout
        self.backoff_base = backoff_base
        self.inject_call_fn = inject_call_fn

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def is_llm_available(self) -> bool:
        """是否走 LLM 路径(``offline=False`` 且 ``api_key`` 非空)."""
        return not self.offline and bool(self.api_key)

    def extract(self, pdf_pages: Sequence[PageBlock]) -> Dict[str, ExtractedField]:
        """抽取 ``pdf_pages`` 中 8 个 canonical 字段.

        Args:
            pdf_pages: ``PdfReader.extract_all()`` / ``OcrFallback.extract()``
                的输出,或任一带 ``text_blocks`` 的 ``PageBlock`` 序列。

        Returns:
            ``Dict[field_name, ExtractedField]``,key ∈ ``SUPPORTED_FIELDS``。
            LLM 路径失败时自动退回 regex;若 PDF 无文本块,所有字段 value=""。

        Raises:
            不抛异常;失败时 ``ExtractedField.reason`` 写入原因。
        """
        # 把 PageBlock 序列压平成 (text, bbox, page_no) 三元组列表
        flat_blocks: List[Tuple[str, Tuple[float, float, float, float], int]] = []
        for page in pdf_pages:
            for tb in page.text_blocks:
                if tb.text and tb.text.strip():
                    flat_blocks.append((tb.text.strip(), tb.bbox, tb.page_no))

        # 兜底:无文本块 → regex 也抽不到 → 全部返回空
        if not flat_blocks:
            return self._empty_fields(reason="pdf_pages 为空或无文本块")

        if self.is_llm_available():
            try:
                return self._extract_via_llm(flat_blocks)
            except (LlmApiError, LlmSchemaError, LlmConfigError) as exc:
                logger.warning(
                    "LLM 路径失败,退回 regex: %s", exc
                )
                return self._extract_via_regex(flat_blocks, reason=f"llm_failed: {exc}")
        # OFFLINE 路径
        return self._extract_via_regex(flat_blocks, reason="offline_mode")

    # ------------------------------------------------------------------
    # LLM 路径
    # ------------------------------------------------------------------

    def _extract_via_llm(
        self, flat_blocks: List[Tuple[str, Tuple[float, float, float, float], int]]
    ) -> Dict[str, ExtractedField]:
        """走 LLM 抽取;含 retry + schema 校验."""
        prompt = self._build_prompt(flat_blocks, self.schema)
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                call_fn = self.inject_call_fn or self._default_call_fn
                response = call_fn(prompt)
                parsed = self._validate_schema(response)
                return self._map_llm_response(parsed, flat_blocks)
            except (LlmSchemaError, LlmApiError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                # 指数退避
                sleep_s = self.backoff_base * (2 ** attempt)
                logger.info(
                    "LLM 调用/校验失败 (attempt %d/%d), %.2fs 后重试: %s",
                    attempt + 1,
                    self.max_retries + 1,
                    sleep_s,
                    exc,
                )
                time.sleep(sleep_s)
        # 所有重试都失败
        raise LlmApiError(
            f"LLM 抽取失败 (retries={self.max_retries}): {last_error}"
        )

    def _build_prompt(
        self,
        flat_blocks: List[Tuple[str, Tuple[float, float, float, float], int]],
        schema: Dict[str, Any],
    ) -> str:
        """拼接 prompt + JSON Schema 严格约束.

        注意:prompt 强调"仅抽取、不得引入推断、不得编造",与 M3 文书草稿
        的"事实陈述、不得扣分定罪"边界一致。
        """
        # 把所有文本块拼成单字符串(避免截断关键字段)
        joined = "\n".join(
            f"[page {page_no}] {text}" for text, _, page_no in flat_blocks
        )
        schema_str = json.dumps(schema, ensure_ascii=False, indent=2)
        system_part = (
            "你是医院出院小结字段抽取助手。"
            "请从下面 PDF 文本块中抽取以下 8 个字段,严格按 JSON Schema 返回:"
            " 不得编造未出现的字段值;找不到时 value 设为 null,"
            "confidence 设为 0;reason 简要说明判断依据。"
        )
        fields_list = ", ".join(SUPPORTED_FIELDS)
        user_part = (
            f"字段列表: {fields_list}\n"
            f"返回 schema:\n{schema_str}\n\n"
            f"PDF 文本块:\n{joined}\n"
        )
        return f"{system_part}\n\n{user_part}"

    def _default_call_fn(self, prompt: str) -> Dict[str, Any]:
        """默认 LLM 调用实现(``anthropic`` SDK 优先,``openai`` 回退).

        Raises:
            LlmApiError: SDK 未装 / 调用失败。
            LlmSchemaError: 响应解析失败。
        """
        # 路径 A: anthropic SDK
        try:
            import anthropic  # type: ignore

            client = anthropic.Anthropic(api_key=self.api_key)
            try:
                msg = client.messages.create(
                    model=self.model_name,
                    max_tokens=2048,
                    timeout=self.timeout,
                    messages=[{"role": "user", "content": prompt}],
                )
            except Exception as exc:
                raise LlmApiError(f"anthropic 调用失败: {exc}") from exc
            text = _extract_anthropic_text(msg)
            return _safe_parse_json(text)
        except ImportError:
            pass
        # 路径 B: openai SDK
        try:
            import openai  # type: ignore

            client = openai.OpenAI(api_key=self.api_key, timeout=self.timeout)
            try:
                resp = client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "你是出院小结字段抽取助手"},
                        {"role": "user", "content": prompt},
                    ],
                    response_format={"type": "json_object"},
                )
            except Exception as exc:
                raise LlmApiError(f"openai 调用失败: {exc}") from exc
            text = _extract_openai_text(resp)
            return _safe_parse_json(text)
        except ImportError as exc:
            raise LlmApiError(
                "未安装 anthropic / openai SDK,无法调 LLM;请用 inject_call_fn 注入"
            ) from exc

    def _validate_schema(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """校验 LLM 响应是否符合 schema.

        仅校验最小集合: ``fields`` 是数组,每条含 ``name`` / ``value`` /
        ``confidence``。
        """
        if not isinstance(response, dict):
            raise LlmSchemaError(f"响应不是 dict: {type(response).__name__}")
        fields = response.get("fields")
        if not isinstance(fields, list):
            raise LlmSchemaError(f"响应缺 fields 数组或非数组: {fields!r}")
        for idx, item in enumerate(fields):
            if not isinstance(item, dict):
                raise LlmSchemaError(f"fields[{idx}] 不是 dict: {item!r}")
            if "name" not in item or "value" not in item or "confidence" not in item:
                raise LlmSchemaError(
                    f"fields[{idx}] 缺 name/value/confidence: {item!r}"
                )
        return response

    def _map_llm_response(
        self,
        parsed: Dict[str, Any],
        flat_blocks: List[Tuple[str, Tuple[float, float, float, float], int]],
    ) -> Dict[str, ExtractedField]:
        """把 LLM 返回的 fields[] 映射成 ``Dict[name, ExtractedField]``."""
        # 先初始化全部字段为空,再填充 LLM 返回的字段
        result = self._empty_fields(reason="")
        # 索引:text → bbox/page 映射(便于把 LLM 抽取值反查定位)
        text_index = {text: (bbox, page_no) for text, bbox, page_no in flat_blocks}
        for item in parsed["fields"]:
            name = str(item.get("name") or "").strip()
            if name not in SUPPORTED_FIELDS:
                logger.debug("LLM 返回未知字段,跳过: %r", name)
                continue
            raw_value = item.get("value")
            value = "" if raw_value is None else str(raw_value).strip()
            try:
                confidence = float(item.get("confidence") or 0.0)
            except (TypeError, ValueError):
                confidence = 0.0
            confidence = max(0.0, min(1.0, confidence))
            reason = str(item.get("reason") or "").strip()
            # 反查来源:取 value 命中块(精确匹配或子串)
            source_bbox, source_page = self._locate_value(value, flat_blocks)
            result[name] = ExtractedField(
                name=name,
                value=value,
                confidence=confidence,
                source_bbox=source_bbox,
                source_page=source_page,
                llm_used=True,
                reason=reason or "llm_extracted",
            )
        return result

    @staticmethod
    def _locate_value(
        value: str,
        flat_blocks: List[Tuple[str, Tuple[float, float, float, float], int]],
    ) -> Tuple[Optional[Tuple[float, float, float, float]], Optional[int]]:
        """在文本块中反查 value 的来源定位.

        优先精确匹配;否则尝试在文本块中查找最长公共子串(≥3 字符)。
        """
        if not value:
            return None, None
        # 1. 精确匹配
        for text, bbox, page_no in flat_blocks:
            if value in text:
                return bbox, page_no
        # 2. 子串匹配(≥3 字符)
        if len(value) >= 3:
            for text, bbox, page_no in flat_blocks:
                if value[:3] in text:
                    return bbox, page_no
        return None, None

    # ------------------------------------------------------------------
    # 正则兜底路径
    # ------------------------------------------------------------------

    def _extract_via_regex(
        self,
        flat_blocks: List[Tuple[str, Tuple[float, float, float, float], int]],
        reason: str = "",
    ) -> Dict[str, ExtractedField]:
        """正则兜底:对每个 canonical 字段从文本块中匹配."""
        joined_text = "\n".join(text for text, _, _ in flat_blocks)
        result: Dict[str, ExtractedField] = {}
        for name in SUPPORTED_FIELDS:
            value = self._regex_extract_one(name, joined_text)
            if value:
                bbox, page_no = self._locate_value(value, flat_blocks)
                conf = 0.6
                per_field_reason = "regex_matched"
            else:
                bbox, page_no = None, None
                conf = 0.0
                per_field_reason = "regex_not_found"
            # outer reason(llm_failed / offline_mode)作为前缀;per-field 信息保证可观测
            # 始终拼接 per-field 信息,便于上层 audit_log 重放/对账可定位
            if reason:
                final_reason = f"{reason};{per_field_reason}"
            else:
                final_reason = per_field_reason
            result[name] = ExtractedField(
                name=name,
                value=value,
                confidence=conf,
                source_bbox=bbox,
                source_page=page_no,
                llm_used=False,
                reason=final_reason,
            )
        return result

    @staticmethod
    def _regex_extract_one(field_name: str, joined_text: str) -> str:
        """单字段正则抽取;命中返回原字符串(去尾),否则返回 ``""``。"""
        if not joined_text:
            return ""
        # 通用模式: <Field>: <value>
        label_map = {
            "inpatient_no": r"(?:住院号|Inpatient\s*No\.?|InpatientNo|ZYH)",
            "adm_date": r"(?:入院日期|Adm\.?\s*Date|Admission\s*Date|AdmDate)",
            "dis_date": r"(?:出院日期|Dis\.?\s*Date|Discharge\s*Date|DisDate)",
            "primary_dx_code": r"(?:主要诊断|Primary\s*Dx|PrimaryDx|主诊断)",
            "surgery_code": r"(?:手术(?:编码|代码)?|Surgery\s*Code|SurgeryCode)",
            "rescue_count": r"(?:抢救(?:次数)?|Rescue\s*Count|RescueCount)",
            "days": r"(?:住院天数|Days|住院日)",
            "abx_days": r"(?:抗菌药(?:使用)?(?:天数)?|Abx\s*Days|AbxDays|抗生素天数)",
        }
        label = label_map.get(field_name)
        if not label:
            return ""
        # 字段类型决定 value 模式
        if field_name in DATE_FIELDS:
            # 日期:YYYY-MM-DD / YYYY/MM/DD / YYYYMMDD
            value_pat = r"(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{8})"
        elif field_name in INTEGER_FIELDS:
            value_pat = r"(\d{1,4})"
        elif field_name == "primary_dx_code":
            # ICD-10:字母 + 2 位数字 + 可选 .小数
            value_pat = r"([A-Z]\d{1,2}(?:\.\d{1,3})?)"
        elif field_name == "surgery_code":
            # ICD-9-CM-3:数字 .数字
            value_pat = r"(\d{1,2}\.\d{1,3})"
        elif field_name == "inpatient_no":
            # 支持 <EXAMPLE_INP_NO> 等占位符(< 与 > 都允许);中文标签下也用同一字符集
            value_pat = r"([A-Za-z0-9_<>\-]{4,40})"
        else:
            value_pat = r"(\S+)"
        pattern = rf"{label}\s*[:：]\s*{value_pat}"
        m = re.search(pattern, joined_text, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()
        # fallback:在全文搜 ICD/code 模式(诊断/手术)
        if field_name == "primary_dx_code":
            m2 = re.search(r"\b([A-Z]\d{2}\.\d)\b", joined_text)
            if m2:
                return m2.group(1)
        if field_name == "surgery_code":
            m2 = re.search(r"\b(\d{2}\.\d{2})\b", joined_text)
            if m2:
                return m2.group(1)
        return ""

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------

    def _empty_fields(self, reason: str = "") -> Dict[str, ExtractedField]:
        return {
            name: ExtractedField(name=name, value="", confidence=0.0, reason=reason)
            for name in SUPPORTED_FIELDS
        }


# ---------------------------------------------------------------------------
# 默认 SDK 响应提取(便于测试时 mock)
# ---------------------------------------------------------------------------


def _extract_anthropic_text(msg: Any) -> str:
    """从 anthropic SDK 响应中提取文本内容."""
    try:
        content = msg.content or []
    except AttributeError as exc:
        raise LlmSchemaError(f"anthropic 响应缺 content: {msg!r}") from exc
    parts: List[str] = []
    for block in content:
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
    if not parts:
        raise LlmSchemaError("anthropic 响应无文本块")
    return "\n".join(parts)


def _extract_openai_text(resp: Any) -> str:
    """从 openai SDK 响应中提取文本内容."""
    try:
        choices = resp.choices or []
    except AttributeError as exc:
        raise LlmSchemaError(f"openai 响应缺 choices: {resp!r}") from exc
    if not choices:
        raise LlmSchemaError("openai 响应无 choices")
    msg = choices[0].message
    return getattr(msg, "content", "") or ""


def _safe_parse_json(text: str) -> Dict[str, Any]:
    """从 LLM 文本中安全提取 JSON dict(容忍 ```json``` 包裹 / 前置说明)."""
    if not text or not text.strip():
        raise LlmSchemaError("LLM 返回空文本")
    text = text.strip()
    # 去掉 markdown 围栏
    if text.startswith("```"):
        # 取首个 ``` 到最后一个 ``` 之间的内容
        first_nl = text.find("\n")
        if first_nl != -1:
            text = text[first_nl + 1 :]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    # 尝试直接 parse
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    # 退化:截取首个 { 到最后一个 } 之间的内容
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise LlmSchemaError(f"LLM 响应无 JSON 对象: {text[:200]!r}")
    snippet = text[start : end + 1]
    try:
        data = json.loads(snippet)
    except json.JSONDecodeError as exc:
        raise LlmSchemaError(f"LLM 响应 JSON parse 失败: {exc}; snippet={snippet[:200]!r}") from exc
    if not isinstance(data, dict):
        raise LlmSchemaError(f"LLM 响应 parse 后非 dict: {type(data).__name__}")
    return data


# ---------------------------------------------------------------------------
# 顶层便捷函数(便于 CLI / 上层直接调用)
# ---------------------------------------------------------------------------


def extract_fields(
    pdf_pages: Sequence[PageBlock],
    api_key: Optional[str] = None,
    model_name: str = "claude-sonnet-4-6",
    schema_path: Optional[str | Path] = None,
    offline: Optional[bool] = None,
    inject_call_fn: Optional[LlmCallFn] = None,
) -> Dict[str, ExtractedField]:
    """便捷函数:构造 ``LlmExtractor`` 并跑一次抽取."""
    ext = LlmExtractor(
        api_key=api_key,
        model_name=model_name,
        schema_path=schema_path,
        offline=offline,
        inject_call_fn=inject_call_fn,
    )
    return ext.extract(pdf_pages)


__all__ = [
    "SUPPORTED_FIELDS",
    "INTEGER_FIELDS",
    "DATE_FIELDS",
    "DEFAULT_JSON_SCHEMA",
    "LlmConfigError",
    "LlmSchemaError",
    "LlmApiError",
    "ExtractedField",
    "LlmExtractor",
    "LlmCallFn",
    "load_schema",
    "extract_fields",
]