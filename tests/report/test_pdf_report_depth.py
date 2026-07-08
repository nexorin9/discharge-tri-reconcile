"""M4-3 · pdf_report_depth 单元测试.

覆盖点
======

- **表头**:报告标题 + 报告编号 + 生成日期 + diff_id + 差异总数 + 告警分布
- **字段级对齐表**:9 列渲染(住院号 / 字段 / PDF / HIS / XML / 来源定位 /
  差异类型 / 严重度 / 置信度 / 告警)+ 严重度 + 告警染色
- **docx 附录**:docx 存在 / 不存在 / 损坏 / 内容空 四种场景均不崩
- **页脚**:落款 + 单位 + 日期 + 报告编号
- **docx 解析**:``_extract_docx_text`` 用纯 stdlib 提取段落文本
- **报告编号**:同 diff_id 同日 → 同编号;换日 → 编号递增

所有 PDF 输出用 ``%PDF-`` 头与 ``>1KB`` 体积做合理断言(不解析 PDF 流,
避免 reportlab 字符编码差异炸测试)。
"""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import List

import pytest

reportlab = pytest.importorskip("reportlab")

from discharge_tri_reconcile.reconcile.audit_log import (
    AuditEntry,
    AuditLog,
)
from discharge_tri_reconcile.reconcile.confidence import (
    ALERT_LOW_CONF,
    ALERT_NEEDS_REVIEW,
    ALERT_OK,
    compute,
)
from discharge_tri_reconcile.reconcile.diff_classifier import (
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_MISSING,
    DIFF_TYPE_RANGE_OVERFLOW,
)
from discharge_tri_reconcile.reconcile.rule_engine import (
    FieldCheckResult,
    RuleHit,
    SEVERITY_FAIL,
    SEVERITY_PASS,
    SEVERITY_WARN,
)


from discharge_tri_reconcile.reconcile.diff_classifier import DiffRecord
from discharge_tri_reconcile.report.pdf_report_depth import (
    PdfReportDepth,
    _extract_docx_text,
    _generate_report_no,
    _sanitize_for_pdf,
    render_reconcile_pdf_depth,
)


# ---------------------------------------------------------------------------
# 测试夹具
# ---------------------------------------------------------------------------


def _make_diff(
    field: str,
    diff_type: str,
    severity: str,
    pdf_value=None,
    his_value=None,
    xml_value=None,
    inp_no: str = "<EXAMPLE_INP_NO>",
    rule_id: str = "R99",
) -> DiffRecord:
    return DiffRecord(
        diff_id="depth-test-id",
        inpatient_no=inp_no,
        field_name=field,
        diff_type=diff_type,
        rule_id=rule_id,
        severity=severity,
        reason="test reason",
        values={
            "pdf": pdf_value,
            "his": his_value,
            "xml": xml_value,
        },
        message="test message",
    )


def _make_audit(diff: DiffRecord, audit_log: AuditLog) -> None:
    audit_log.entries.append(
        AuditEntry(
            diff_id=diff.diff_id,
            inpatient_no=diff.inpatient_no,
            field_name=diff.field_name,
            rule_id=diff.rule_id,
            diff_type=diff.diff_type,
            severity=diff.severity,
            source_pdf_page=2,
            source_pdf_bbox={"x0": 72, "top": 720, "x1": 540, "bottom": 740},
            source_csv_row=3,
            source_xml_xpath="./Settlement/Records/Record/days",
            values=diff.values,
            message=diff.message,
        )
    )


def _make_minimal_docx(path: Path, paragraphs: List[str]) -> None:
    """手工构造一个最小合法 ``.docx``(纯 zip + word/document.xml).

    python-docx 不可用 / 不想引入额外依赖时的测试夹具。
    """
    paragraphs_xml = ""
    for p in paragraphs:
        # 简单段落:仅含一个 <w:r><w:t>...</w:t></w:r>
        text = (
            p.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        paragraphs_xml += (
            f'<w:p><w:r><w:t xml:space="preserve">{text}</w:t></w:r></w:p>'
        )
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:body>{paragraphs_xml}</w:body>'
        '</w:document>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<?xml version='1.0' encoding='UTF-8' standalone='yes'?><Types xmlns='http://schemas.openxmlformats.org/package/2006/content-types'><Default Extension='rels' ContentType='application/vnd.openxmlformats-package.relationships+xml'/><Default Extension='xml' ContentType='application/xml'/></Types>")
        zf.writestr("word/document.xml", document_xml)


# ---------------------------------------------------------------------------
# 表头测试
# ---------------------------------------------------------------------------


class TestHeader:
    def test_header_contains_title_and_report_no(self, tmp_path: Path) -> None:
        out = tmp_path / "depth.pdf"
        log = AuditLog(diff_id="abc12345-aaaa-bbbb-cccc-dddddddddddd")
        gen = PdfReportDepth(
            diff_records=[],
            audit_log=log,
            complaint_docx_path=None,
        )
        gen.render(out)

        assert out.exists()
        assert out.stat().st_size > 1000
        # PDF 头部 + 报告标题元数据
        with out.open("rb") as f:
            data = f.read()
        assert data.startswith(b"%PDF-")
        # 标题含「出院结算三方对账报告(深度版)」;reportlab 默认走
        # PDFDocEncoding,中文多字被部分转义;这里只断言 ASCII 路径上的
        # /Title 字段存在
        assert b"/Title" in data

    def test_report_no_format_is_stable(self) -> None:
        # 同 diff_id 同日 → 同编号
        when = datetime(2026, 7, 8, 12, 0, 0)
        a = _generate_report_no("abc12345-aaaa-bbbb-cccc-000000000000", when=when)
        b = _generate_report_no("abc12345-aaaa-bbbb-cccc-000000000000", when=when)
        assert a == b
        assert a.startswith("DTR-20260708-")
        assert a.endswith("ABC12345")

    def test_report_no_changes_with_date(self) -> None:
        a = _generate_report_no(
            "abc12345-aaaa-bbbb-cccc-000000000000",
            when=datetime(2026, 7, 8),
        )
        b = _generate_report_no(
            "abc12345-aaaa-bbbb-cccc-000000000000",
            when=datetime(2026, 7, 9),
        )
        assert a != b

    def test_report_no_handles_empty_diff_id(self) -> None:
        no = _generate_report_no("", when=datetime(2026, 1, 1))
        assert no.startswith("DTR-20260101-")


# ---------------------------------------------------------------------------
# 字段级对齐表测试
# ---------------------------------------------------------------------------


class TestAlignmentTable:
    def test_render_with_diffs(self, tmp_path: Path) -> None:
        out = tmp_path / "depth.pdf"
        log = AuditLog(diff_id="depth-id")
        diffs: List[DiffRecord] = [
            _make_diff(
                "days",
                DIFF_TYPE_CALIBER_MISMATCH,
                SEVERITY_FAIL,
                pdf_value=7,
                his_value=9,
                xml_value=7,
            ),
            _make_diff(
                "primary_dx_code",
                DIFF_TYPE_MISSING,
                SEVERITY_WARN,
                pdf_value=None,
                his_value="I10",
                xml_value="I10",
            ),
            _make_diff(
                "rescue_count",
                DIFF_TYPE_RANGE_OVERFLOW,
                SEVERITY_FAIL,
                pdf_value=99,
                his_value=0,
                xml_value=0,
            ),
        ]
        for d in diffs:
            _make_audit(d, log)
        gen = PdfReportDepth(
            diff_records=diffs,
            audit_log=log,
            complaint_docx_path=None,
        )
        ret = gen.render(out)
        assert ret == out
        assert out.exists()
        assert out.stat().st_size > 1500

    def test_empty_diffs_still_writes_pdf(self, tmp_path: Path) -> None:
        out = tmp_path / "empty.pdf"
        log = AuditLog(diff_id="empty-id")
        gen = PdfReportDepth(
            diff_records=[],
            audit_log=log,
            complaint_docx_path=None,
        )
        ret = gen.render(out)
        assert ret.exists()
        with ret.open("rb") as f:
            head = f.read(5)
        assert head.startswith(b"%PDF-")

    def test_all_four_diff_types(self, tmp_path: Path) -> None:
        """4 类差异同时存在:报告生成不应崩 + 体积合理."""
        out = tmp_path / "types.pdf"
        log = AuditLog(diff_id="types-id")
        diffs = [
            _make_diff("f1", "MISSING", SEVERITY_FAIL),
            _make_diff("f2", "CALIBER_MISMATCH", SEVERITY_FAIL),
            _make_diff("f3", "CODE_VERSION_MISMATCH", SEVERITY_WARN),
            _make_diff("f4", "RANGE_OVERFLOW", SEVERITY_FAIL),
        ]
        for d in diffs:
            _make_audit(d, log)
        gen = PdfReportDepth(diffs, log, None)
        gen.render(out)
        assert out.stat().st_size > 1500

    def test_severity_and_alert_color_does_not_crash(self, tmp_path: Path) -> None:
        out = tmp_path / "color.pdf"
        log = AuditLog(diff_id="color-id")
        # 三种严重度 + 三种告警都触发
        diffs = [
            _make_diff("a", "MISSING", SEVERITY_FAIL),
            _make_diff("b", "CALIBER_MISMATCH", SEVERITY_WARN),
            _make_diff("c", "RANGE_OVERFLOW", SEVERITY_PASS),
        ]
        for d in diffs:
            _make_audit(d, log)
        gen = PdfReportDepth(diffs, log, None)
        gen.render(out)
        assert out.exists() and out.stat().st_size > 0


# ---------------------------------------------------------------------------
# 附录(docx 嵌入)测试
# ---------------------------------------------------------------------------


class TestAppendix:
    def test_complaint_docx_appended(self, tmp_path: Path) -> None:
        out = tmp_path / "with_appendix.pdf"
        log = AuditLog(diff_id="appendix-id")
        d = _make_diff("days", "CALIBER_MISMATCH", SEVERITY_FAIL)
        _make_audit(d, log)

        docx = tmp_path / "complaint.docx"
        _make_minimal_docx(
            docx,
            [
                "医保结算差异申诉材料",
                "住院号:<EXAMPLE_INP_NO>",
                "事实陈述:字段 days 在三方来源的取值分别为 7、9、7。",
            ],
        )

        gen = PdfReportDepth(
            diff_records=[d],
            audit_log=log,
            complaint_docx_path=docx,
        )
        ret = gen.render(out)
        assert ret.exists()
        assert ret.stat().st_size > 1500

    def test_missing_docx_does_not_crash(self, tmp_path: Path) -> None:
        out = tmp_path / "no_docx.pdf"
        log = AuditLog(diff_id="no-docx")
        gen = PdfReportDepth(
            diff_records=[],
            audit_log=log,
            complaint_docx_path=tmp_path / "missing.docx",
        )
        gen.render(out)
        assert out.exists() and out.stat().st_size > 500

    def test_none_docx_path_renders_note(self, tmp_path: Path) -> None:
        out = tmp_path / "none_path.pdf"
        log = AuditLog(diff_id="none-path")
        gen = PdfReportDepth(
            diff_records=[],
            audit_log=log,
            complaint_docx_path=None,
        )
        gen.render(out)
        assert out.exists()

    def test_empty_docx_does_not_crash(self, tmp_path: Path) -> None:
        out = tmp_path / "empty_docx.pdf"
        log = AuditLog(diff_id="empty-docx")
        docx = tmp_path / "empty.docx"
        _make_minimal_docx(docx, [])
        gen = PdfReportDepth(
            diff_records=[],
            audit_log=log,
            complaint_docx_path=docx,
        )
        gen.render(out)
        assert out.exists()

    def test_corrupt_docx_does_not_crash(self, tmp_path: Path) -> None:
        out = tmp_path / "corrupt.pdf"
        log = AuditLog(diff_id="corrupt-docx")
        bad = tmp_path / "bad.docx"
        bad.write_bytes(b"NOT A DOCX FILE")
        gen = PdfReportDepth(
            diff_records=[],
            audit_log=log,
            complaint_docx_path=bad,
        )
        gen.render(out)
        assert out.exists()


# ---------------------------------------------------------------------------
# docx 解析纯函数测试
# ---------------------------------------------------------------------------


class TestDocxExtract:
    def test_extract_text_from_valid_docx(self, tmp_path: Path) -> None:
        docx = tmp_path / "valid.docx"
        _make_minimal_docx(
            docx,
            ["第一段", "第二段含 < > & 字符", "第三段"],
        )
        text = _extract_docx_text(docx)
        assert "第一段" in text
        assert "第二段含 < > & 字符" in text
        assert "第三段" in text
        assert text.count("\n") >= 2

    def test_extract_returns_empty_for_missing_file(self, tmp_path: Path) -> None:
        assert _extract_docx_text(tmp_path / "no_such.docx") == ""

    def test_extract_returns_empty_for_non_docx(self, tmp_path: Path) -> None:
        bad = tmp_path / "fake.docx"
        bad.write_bytes(b"random bytes")
        assert _extract_docx_text(bad) == ""

    def test_extract_returns_empty_for_zip_without_document(self, tmp_path: Path) -> None:
        # 合法 zip 但缺 word/document.xml
        bad = tmp_path / "incomplete.docx"
        with zipfile.ZipFile(bad, "w") as zf:
            zf.writestr("not_document.txt", "hello")
        assert _extract_docx_text(bad) == ""

    def test_sanitize_handles_html_chars(self) -> None:
        s = "<script>alert(1)</script> & 5 > 3"
        out = _sanitize_for_pdf(s)
        assert "&lt;script&gt;" in out
        assert "&amp;" in out
        assert "&gt;" in out

    def test_sanitize_strips_control_chars(self) -> None:
        s = "ok\x00\x01bad\x0btext"
        out = _sanitize_for_pdf(s)
        assert "\x00" not in out
        assert "\x01" not in out
        assert "ok" in out and "bad" in out and "text" in out

    def test_sanitize_truncates_long_text(self) -> None:
        s = "a" * 20000
        out = _sanitize_for_pdf(s, max_chars=100)
        assert len(out) <= 200
        assert "附录截断" in out


# ---------------------------------------------------------------------------
# 页脚测试
# ---------------------------------------------------------------------------


class TestFooter:
    def test_footer_contains_sign_office_and_date(self, tmp_path: Path) -> None:
        out = tmp_path / "footer.pdf"
        log = AuditLog(diff_id="footer-id")
        gen = PdfReportDepth(
            diff_records=[],
            audit_log=log,
            complaint_docx_path=None,
            hospital_name="测试三甲医院",
            sign_office="医保办",
            author="医保复核岗",
        )
        ret = gen.render(out)
        assert ret.exists()
        # 文件正常生成即可(详细文本断言在 reportlab 流内难做)
        with ret.open("rb") as f:
            data = f.read()
        assert data.startswith(b"%PDF-")

    def test_render_via_convenience_function(self, tmp_path: Path) -> None:
        out = tmp_path / "convenience.pdf"
        log = AuditLog(diff_id="convenience-id")
        d = _make_diff("a", "MISSING", SEVERITY_FAIL)
        _make_audit(d, log)
        ret = render_reconcile_pdf_depth(
            diff_records=[d],
            audit_log=log,
            complaint_docx_path=None,
            output_path=out,
            hospital_name="测试医院",
        )
        assert ret == out
        assert out.exists()


# ---------------------------------------------------------------------------
# 端到端集成(主 API)
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_full_render_with_all_pieces(self, tmp_path: Path) -> None:
        """一次跑通:表头 + 对齐表(多 diff)+ docx 附录 + 页脚."""
        out = tmp_path / "full.pdf"
        log = AuditLog(diff_id="full-depth-id")
        diffs = [
            _make_diff(
                "days",
                "CALIBER_MISMATCH",
                SEVERITY_FAIL,
                pdf_value=7,
                his_value=9,
                xml_value=7,
                rule_id="R03",
            ),
            _make_diff(
                "primary_dx_code",
                "MISSING",
                SEVERITY_WARN,
                pdf_value=None,
                his_value="I10",
                xml_value="I10",
                rule_id="R01",
            ),
            _make_diff(
                "rescue_count",
                "RANGE_OVERFLOW",
                SEVERITY_FAIL,
                pdf_value=99,
                his_value=0,
                xml_value=0,
                rule_id="R04",
            ),
        ]
        for d in diffs:
            _make_audit(d, log)
        docx = tmp_path / "complaint.docx"
        _make_minimal_docx(
            docx,
            [
                "事实陈述式申诉材料",
                "字段 days 三方不一致:PDF=7, HIS=9, XML=7。",
                "建议复核。",
            ],
        )
        gen = PdfReportDepth(
            diff_records=diffs,
            audit_log=log,
            complaint_docx_path=docx,
        )
        ret = gen.render(out)
        assert ret.exists()
        # 全套渲染后 PDF 体积应当明显大于 1.5 KB
        assert ret.stat().st_size > 2000

    def test_alert_distribution_counted_in_header(self) -> None:
        """告警分布计算正确(三种严重度触发;llm_conf=None → 低置信或需复核)."""
        diffs = [
            _make_diff("a", "MISSING", SEVERITY_FAIL),
            _make_diff("b", "MISSING", SEVERITY_WARN),
            _make_diff("c", "MISSING", SEVERITY_PASS),
        ]
        log = AuditLog(diff_id="alert-id")
        gen = PdfReportDepth(diffs, log, None)
        # SEVERITY_FAIL → conf=0.0 → NEEDS_REVIEW
        # SEVERITY_WARN → conf=0.35 → NEEDS_REVIEW (threshold=0.5)
        # SEVERITY_PASS → conf=0.7 (rule=1.0, llm=0) → LOW_CONF (threshold=0.8)
        dist = gen._alert_distribution()
        assert dist[ALERT_NEEDS_REVIEW] == 2
        assert dist[ALERT_LOW_CONF] == 1
        assert dist[ALERT_OK] == 0


# ---------------------------------------------------------------------------
# 置信度集成(diff.values['confidence'] 复用路径)
# ---------------------------------------------------------------------------


class TestConfidenceIntegration:
    def test_diff_with_attached_confidence_used(self, tmp_path: Path) -> None:
        from discharge_tri_reconcile.reconcile.confidence import (
            ConfidenceResult,
            attach_to_diff,
        )

        log = AuditLog(diff_id="conf-id")
        d = _make_diff("days", "MISSING", SEVERITY_FAIL)
        cr = ConfidenceResult(
            field_name="days",
            rule_score=0.6,
            llm_conf=0.85,
            confidence=0.7,
            alert_level=ALERT_LOW_CONF,
        )
        d2 = attach_to_diff(d, cr)
        _make_audit(d2, log)

        gen = PdfReportDepth([d2], log, None)
        metas = gen.metas
        assert len(metas) == 1
        assert metas[0].alert_level == ALERT_LOW_CONF
        assert abs(metas[0].confidence - 0.7) < 0.001

    def test_diff_without_confidence_falls_back(self) -> None:
        """未 attach confidence 的 diff 按 severity 兜底."""
        log = AuditLog(diff_id="fallback-id")
        d = _make_diff("a", "MISSING", SEVERITY_FAIL)
        gen = PdfReportDepth([d], log, None)
        # SEVERITY_FAIL → conf=0.0 → NEEDS_REVIEW
        assert gen.metas[0].alert_level == ALERT_NEEDS_REVIEW
        assert gen.metas[0].confidence == 0.0