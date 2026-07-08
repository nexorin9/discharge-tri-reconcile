"""Tests for M3 · docx_builder.py（python-docx 申诉材料生成器）."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

from discharge_tri_reconcile.draft.docx_builder import (
    BuildResult,
    DocxBuilder,
    DocxBuilderConfig,
    ForbiddenWordError,
    generate,
)
from discharge_tri_reconcile.draft.keyword_audit import (
    DEFAULT_FORBIDDEN_WORDS,
    AuditResult,
    KeywordAudit,
)
from discharge_tri_reconcile.draft.llm_polisher import LlmPolisher, PolishResult


# ---------------------------------------------------------------------------
# Fake DiffRecord
# ---------------------------------------------------------------------------


@dataclass
class FakeDiff:
    inpatient_no: str = "<EXAMPLE_INP_NO>"
    field_name: str = "primary_dx_code"
    diff_type: str = "CALIBER_MISMATCH"
    rule_id: str = "R05"
    rule_name: str = "主要诊断 ICD-10 命中字典"
    reason: str = "三方取值分别为 I50.9 / I50.900 / I50.90"
    values: dict = None
    severity: str = "FAIL"
    message: str = "测试消息"
    diff_id: str = "test-diff-001"


def make_diff(**overrides) -> FakeDiff:
    base = FakeDiff(
        values={
            "pdf": "I50.9",
            "his": "I50.900",
            "xml": "I50.90",
            "source_pdf_page": "p3",
            "source_csv_row": "42",
            "source_xml_xpath": "/Settlement/InpatientNo",
        }
    )
    for k, v in overrides.items():
        setattr(base, k, v)
    return base


# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_diffs():
    return [
        make_diff(),
        make_diff(
            field_name="days",
            diff_type="RANGE_OVERFLOW",
            rule_id="R04",
            rule_name="抢救次数 ≥ 0 且 ≤ days",
            reason="抢救次数超过住院天数",
            values={
                "pdf": "5",
                "his": "5",
                "xml": "10",
                "source_pdf_page": "p1",
                "source_csv_row": "10",
                "source_xml_xpath": "/Settlement/Rescue",
            },
        ),
    ]


@pytest.fixture
def tmp_output(tmp_path):
    return tmp_path / "complaint.docx"


# ---------------------------------------------------------------------------
# DocxBuilderConfig
# ---------------------------------------------------------------------------


class TestDocxBuilderConfig:
    def test_defaults(self):
        c = DocxBuilderConfig()
        assert c.title == "医保结算差异申诉材料"
        assert c.hospital_name == "某三甲医院"
        assert c.enforce_keyword_audit is True
        assert c.font_size_pt == 11


# ---------------------------------------------------------------------------
# DocxBuilder.build happy path
# ---------------------------------------------------------------------------


class TestDocxBuilderBuild:
    def test_builds_docx(self, sample_diffs, tmp_output):
        builder = DocxBuilder()
        result = builder.build(sample_diffs, tmp_output)
        assert isinstance(result, BuildResult)
        assert tmp_output.exists()
        assert result.output_path == tmp_output
        assert result.diff_count == 2
        assert result.audit is not None
        assert result.audit.clean
        assert len(result.sections) == 2

    def test_docx_has_title(self, sample_diffs, tmp_output):
        builder = DocxBuilder()
        builder.build(sample_diffs, tmp_output)
        # 用 python-docx 解析回来检查
        from docx import Document

        doc = Document(str(tmp_output))
        full_text = "\n".join(p.text for p in doc.paragraphs)
        assert "医保结算差异申诉材料" in full_text
        assert "测试医院" in full_text or "某三甲医院" in full_text
        assert "<EXAMPLE_INP_NO>" in full_text

    def test_docx_contains_diff_sections(self, sample_diffs, tmp_output):
        builder = DocxBuilder()
        builder.build(sample_diffs, tmp_output)
        from docx import Document

        doc = Document(str(tmp_output))
        all_text = "\n".join(p.text for p in doc.paragraphs)
        # 至少含两个差异标题
        assert "差异 1" in all_text
        assert "差异 2" in all_text
        # 含规则 ID
        assert "R05" in all_text
        assert "R04" in all_text

    def test_docx_contains_no_forbidden_words(self, sample_diffs, tmp_output):
        builder = DocxBuilder()
        builder.build(sample_diffs, tmp_output)
        from docx import Document

        doc = Document(str(tmp_output))
        all_text = "\n".join(p.text for p in doc.paragraphs)
        for word in DEFAULT_FORBIDDEN_WORDS:
            assert word not in all_text, f"docx 命中敏感词 {word}"

    def test_custom_hospital_name(self, sample_diffs, tmp_output):
        builder = DocxBuilder()
        builder.build(sample_diffs, tmp_output, hospital_name="上海某三甲医院")
        from docx import Document

        doc = Document(str(tmp_output))
        all_text = "\n".join(p.text for p in doc.paragraphs)
        assert "上海某三甲医院" in all_text

    def test_custom_report_no(self, sample_diffs, tmp_output):
        builder = DocxBuilder()
        builder.build(sample_diffs, tmp_output, report_no="RPT-2026-0001")
        from docx import Document

        doc = Document(str(tmp_output))
        all_text = "\n".join(p.text for p in doc.paragraphs)
        assert "RPT-2026-0001" in all_text

    def test_auto_picks_inpatient_no_from_first_diff(self, sample_diffs, tmp_output):
        builder = DocxBuilder()
        builder.build(sample_diffs, tmp_output)
        from docx import Document

        doc = Document(str(tmp_output))
        all_text = "\n".join(p.text for p in doc.paragraphs)
        assert "<EXAMPLE_INP_NO>" in all_text


# ---------------------------------------------------------------------------
# DocxBuilder.build error paths
# ---------------------------------------------------------------------------


class TestDocxBuilderErrors:
    def test_forbidden_word_raises(self, sample_diffs, tmp_output):
        # 注入一个会污染模板的 polisher（模拟润色后引入敏感词）
        class DirtyPolisher(LlmPolisher):
            def polish(self, text, key_fields=None):
                return PolishResult(
                    original_text=text,
                    polished_text=text + "\n本材料含扣分。",
                    consistency_ok=True,
                    drift_fields=[],
                    used_llm=False,
                    elapsed_seconds=0.0,
                )

        builder = DocxBuilder()
        with pytest.raises(ForbiddenWordError) as exc_info:
            builder.build(
                sample_diffs, tmp_output, llm_polisher=DirtyPolisher(offline=True)
            )
        # 确认没写文件
        assert not tmp_output.exists()
        # 异常含 audit 信息
        assert exc_info.value.audit is not None
        assert "扣分" in exc_info.value.audit.forbidden_words

    def test_enforce_keyword_audit_false_still_writes(self, sample_diffs, tmp_output):
        class DirtyPolisher(LlmPolisher):
            def polish(self, text, key_fields=None):
                return PolishResult(
                    original_text=text,
                    polished_text=text + "扣分。",
                    consistency_ok=True,
                    drift_fields=[],
                    used_llm=False,
                    elapsed_seconds=0.0,
                )

        config = DocxBuilderConfig(enforce_keyword_audit=False)
        builder = DocxBuilder(config=config)
        result = builder.build(
            sample_diffs, tmp_output, llm_polisher=DirtyPolisher(offline=True)
        )
        # 不抛异常 + 写文件
        assert tmp_output.exists()
        # 审计依然做了，但 not clean
        assert not result.audit.clean

    def test_empty_diffs_still_writes(self, tmp_output):
        builder = DocxBuilder()
        result = builder.build([], tmp_output)
        assert tmp_output.exists()
        assert result.diff_count == 0
        # 抬头 + 落款应在
        from docx import Document

        doc = Document(str(tmp_output))
        all_text = "\n".join(p.text for p in doc.paragraphs)
        assert "医保结算差异申诉材料" in all_text
        assert "—— 完 ——" in all_text

    def test_creates_parent_dir(self, sample_diffs, tmp_path):
        nested = tmp_path / "a" / "b" / "c" / "complaint.docx"
        builder = DocxBuilder()
        builder.build(sample_diffs, nested)
        assert nested.exists()


# ---------------------------------------------------------------------------
# DocxBuilder.build_to_string
# ---------------------------------------------------------------------------


class TestDocxBuilderBuildToString:
    def test_returns_text_and_audit(self, sample_diffs):
        builder = DocxBuilder()
        text, audit = builder.build_to_string(sample_diffs)
        assert isinstance(text, str)
        assert isinstance(audit, AuditResult)
        assert audit.clean
        # 抬头 + 落款
        assert "医保结算差异申诉材料" in text or "医保办" in text

    def test_no_docx_written(self, sample_diffs, tmp_path):
        builder = DocxBuilder()
        builder.build_to_string(sample_diffs)
        # 不应创建 docx
        assert list(tmp_path.glob("*.docx")) == []


# ---------------------------------------------------------------------------
# Module-level generate()
# ---------------------------------------------------------------------------


class TestGenerate:
    def test_generate_no_output_returns_tuple(self, sample_diffs):
        text, audit = generate(
            diffs=sample_diffs,
            template_vars={"hospital_name": "测试医院", "report_no": "RPT-001"},
        )
        assert isinstance(text, str)
        assert isinstance(audit, AuditResult)
        assert audit.clean

    def test_generate_with_output(self, sample_diffs, tmp_output):
        result = generate(
            diffs=sample_diffs,
            template_vars={"hospital_name": "测试医院", "report_no": "RPT-001"},
            output_path=tmp_output,
        )
        assert isinstance(result, BuildResult)
        assert tmp_output.exists()


# ---------------------------------------------------------------------------
# LlmPolisher integration
# ---------------------------------------------------------------------------


class TestPolisherIntegration:
    def test_offline_polisher_used(self, sample_diffs, tmp_output):
        polisher = LlmPolisher(offline=True)
        builder = DocxBuilder()
        result = builder.build(sample_diffs, tmp_output, llm_polisher=polisher)
        assert result.used_llm is False

    def test_online_polisher_with_mock_call(self, sample_diffs, tmp_output):
        # mock LLM：仅做空白合并
        def mock_call(api_key, model, system, user, max_retries):
            return user.replace("  ", " ")

        os.environ["API_KEY"] = "test-key"
        try:
            polisher = LlmPolisher(
                offline=False,
                inject_call_fn=mock_call,
            )
            builder = DocxBuilder()
            result = builder.build(sample_diffs, tmp_output, llm_polisher=polisher)
            assert result.used_llm is True
        finally:
            os.environ.pop("API_KEY", None)

    def test_facts_drift_returns_original(self, tmp_output):
        # mock LLM 把 inpatient_no 改掉 → 一致性失败 → 退回原文
        def bad_call(api_key, model, system, user, max_retries):
            return user.replace("<EXAMPLE_INP_NO>", "FAKE_INP")

        os.environ["API_KEY"] = "test-key"
        try:
            polisher = LlmPolisher(offline=False, inject_call_fn=bad_call)
            builder = DocxBuilder()
            result = builder.build([make_diff()], tmp_output, llm_polisher=polisher)
            # 应当使用原文（因为一致性失败）
            assert "<EXAMPLE_INP_NO>" in result.sections[0]
            assert "FAKE_INP" not in result.sections[0]
        finally:
            os.environ.pop("API_KEY", None)


# ---------------------------------------------------------------------------
# KeywordAudit 集成
# ---------------------------------------------------------------------------


class TestKeywordAuditIntegration:
    def test_custom_audit_words(self, sample_diffs, tmp_output):
        # 自定义 audit 词为空 → 即使 docx 含"扣分"也不会阻断（因为 enforce_keyword_audit=False）
        class EmptyAudit(KeywordAudit):
            def __init__(self, *a, **kw):
                super().__init__(words=[])

        # 但 default 行为：empty audit + enforce=True 会强制补齐 ≥15 词
        # 验证：空词表会被自动补齐
        a = KeywordAudit(words=[])
        assert len(a.words) >= 15