"""Tests for M3 · template.py（事实陈述式 jinja2 模板）."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from discharge_tri_reconcile.draft.template import (
    FACTS_TEMPLATE,
    FOOTER_TEMPLATE,
    HEADER_TEMPLATE,
    SourceLocator,
    TemplateInput,
    render_facts,
    render_footer,
    render_header,
    to_template_input,
)


# ---------------------------------------------------------------------------
# Fixtures: 模拟 DiffRecord
# ---------------------------------------------------------------------------


@dataclass
class FakeDiff:
    """与 reconcile.diff_classifier.DiffRecord 同名字段。"""

    inpatient_no: str = "<EXAMPLE_INP_NO>"
    field_name: str = "primary_dx_code"
    diff_type: str = "CALIBER_MISMATCH"
    rule_id: str = "R05"
    rule_name: str = "主要诊断 ICD-10 命中字典"
    reason: str = "三方取值分别为 I50.9 / I50.900 / I50.90"
    values: dict = None
    diff_id: str = ""
    severity: str = "FAIL"
    message: str = ""
    expected: str = ""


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
# Template rendering tests
# ---------------------------------------------------------------------------


class TestFactsTemplate:
    def test_renders_three_sources(self):
        diff = make_diff()
        text = FACTS_TEMPLATE.render(diff=to_template_input(diff))
        assert "<EXAMPLE_INP_NO>" in text
        assert "primary_dx_code" in text
        assert "I50.9" in text
        assert "I50.900" in text
        assert "I50.90" in text

    def test_renders_diff_type(self):
        diff = make_diff(diff_type="RANGE_OVERFLOW")
        text = FACTS_TEMPLATE.render(diff=to_template_input(diff))
        assert "RANGE_OVERFLOW" in text

    def test_renders_rule_and_reason(self):
        diff = make_diff()
        text = FACTS_TEMPLATE.render(diff=to_template_input(diff))
        assert "R05" in text
        assert "主要诊断 ICD-10 命中字典" in text
        assert "三方取值分别为" in text

    def test_strict_missing_field_raises(self):
        # StrictUndefined：缺字段应抛
        with pytest.raises(Exception):
            FACTS_TEMPLATE.render(diff={})

    def test_no_forbidden_words_in_default_render(self):
        # 默认渲染不应包含敏感词族（即使数据未带）
        for diff in [
            make_diff(),
            make_diff(field_name="days", diff_type="RANGE_OVERFLOW"),
            make_diff(diff_type="CODE_VERSION_MISMATCH"),
        ]:
            text = render_facts(diff)
            for bad in ("扣分", "违规", "判定", "有罪", "检察官", "法官"):
                assert bad not in text, f"模板泄漏敏感词 {bad}：{text!r}"


class TestHeaderTemplate:
    def test_renders_basic_vars(self):
        out = HEADER_TEMPLATE.render(
            hospital_name="测试医院",
            report_no="RPT-2026-0001",
            report_date="2026-07-08",
            inpatient_no="<EXAMPLE_INP_NO>",
        )
        assert "测试医院" in out
        assert "RPT-2026-0001" in out
        assert "2026-07-08" in out
        assert "<EXAMPLE_INP_NO>" in out

    def test_default_values(self):
        out = HEADER_TEMPLATE.render()
        assert "某三甲医院" in out  # hospital_name default
        assert "RPT-0000-0000" in out  # report_no default


class TestFooterTemplate:
    def test_renders_basic_vars(self):
        out = FOOTER_TEMPLATE.render(
            hospital_name="测试医院",
            contact="内线 1234",
            sign_date="2026-07-08",
        )
        assert "测试医院" in out
        assert "内线 1234" in out
        assert "2026-07-08" in out
        assert "医保办" in out


class TestSourceLocator:
    def test_defaults_empty(self):
        sl = SourceLocator()
        assert sl.pdf == ""
        assert sl.csv == ""
        assert sl.xml == ""


class TestToTemplateInput:
    def test_extract_source_from_values(self):
        diff = make_diff()
        ti = to_template_input(diff)
        assert ti.source.pdf == "p3"
        assert ti.source.csv == "42"
        assert ti.source.xml == "/Settlement/InpatientNo"

    def test_extract_values_from_dict(self):
        diff = make_diff()
        ti = to_template_input(diff)
        assert ti.values == {"pdf": "I50.9", "his": "I50.900", "xml": "I50.90"}

    def test_handles_missing_values(self):
        diff = FakeDiff()
        diff.values = None
        ti = to_template_input(diff)
        assert ti.values == {"pdf": "", "his": "", "xml": ""}

    def test_handles_missing_field(self):
        diff = FakeDiff(field_name="")
        ti = to_template_input(diff)
        assert ti.field_name == ""


class TestRenderFacts:
    def test_render_facts_returns_string(self):
        out = render_facts(make_diff())
        assert isinstance(out, str)
        assert len(out) > 50

    def test_render_header_and_footer(self):
        h = render_header({"hospital_name": "A 医院"})
        f = render_footer({"hospital_name": "A 医院"})
        assert "A 医院" in h
        assert "A 医院" in f
        assert "—— 完 ——" in f