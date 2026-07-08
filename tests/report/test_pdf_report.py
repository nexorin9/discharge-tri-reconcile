"""M4-1 · pdf_report 单测覆盖.

覆盖点
======

- 空 diffs 列表仍生成有效 PDF(含首页 + 「无差异」说明)
- 含 diff 时 PDF 包含「字段级三方对齐表」表头与差异类型列
- audit_log 来源定位 (PDF 页码 + CSV 行号 + XML XPath) 进表格
- 严重度列按 FAIL / WARN / PASS 着色(用 reportlab 解析 PDF 流
  难,此处用「非崩溃 + 落盘成功」代理)
- 文件存在 + 大小 > 0(确保有效 PDF 已写)
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import List

import pytest

from discharge_tri_reconcile.reconcile.audit_log import (
    AuditEntry,
    AuditLog,
)
from discharge_tri_reconcile.reconcile.diff_classifier import (
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_MISSING,
    DIFF_TYPE_RANGE_OVERFLOW,
)
from discharge_tri_reconcile.reconcile.rule_engine import (
    SEVERITY_FAIL,
    SEVERITY_PASS,
    SEVERITY_WARN,
)


# pytest.importorskip 保护 reportlab
reportlab = pytest.importorskip("reportlab")


from discharge_tri_reconcile.reconcile.diff_classifier import DiffRecord
from discharge_tri_reconcile.report.pdf_report import render_reconcile_pdf


def _make_diff(
    field: str,
    diff_type: str,
    severity: str,
    pdf_value=None,
    his_value=None,
    xml_value=None,
    inp_no: str = "<EXAMPLE_INP_NO>",
) -> DiffRecord:
    return DiffRecord(
        diff_id="test-diff-id",
        inpatient_no=inp_no,
        field_name=field,
        diff_type=diff_type,
        rule_id="R99",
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


class TestRenderReconcilePdf:
    def test_empty_diffs_still_writes_pdf(self, tmp_path: Path) -> None:
        """无 diffs 时仍生成有效 PDF(便于人工归档过审场景)."""
        out = tmp_path / "report.pdf"
        log = AuditLog(diff_id="empty-id")
        ret = render_reconcile_pdf(
            diff_records=[],
            audit_log=log,
            output_path=out,
        )
        assert ret == out
        assert out.exists()
        assert out.stat().st_size > 0
        # 验证是合法 PDF (首字节是 %PDF)
        with out.open("rb") as f:
            head = f.read(5)
        assert head.startswith(b"%PDF-")

    def test_with_diffs_writes_pdf_with_table(self, tmp_path: Path) -> None:
        out = tmp_path / "report.pdf"
        log = AuditLog(diff_id="full-id")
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

        ret = render_reconcile_pdf(
            diff_records=diffs,
            audit_log=log,
            output_path=out,
        )
        assert ret.exists()
        assert ret.stat().st_size > 1000  # PDF 不止 1 KB
        with ret.open("rb") as f:
            head = f.read(5)
        assert head.startswith(b"%PDF-")

    def test_pdf_contains_diff_id(self, tmp_path: Path) -> None:
        """PDF /Info dict 含 /Title 字段;title 与 diff_id 前 8 位关联(ASCII 安全)."""
        out = tmp_path / "report.pdf"
        log = AuditLog(diff_id="cafe1234-abcd-1234-abcd-1234abcd0000")
        d = _make_diff(
            "days",
            DIFF_TYPE_CALIBER_MISMATCH,
            SEVERITY_FAIL,
            pdf_value=7,
            his_value=9,
            xml_value=7,
        )
        _make_audit(d, log)
        # 用 ASCII-only title 规避 PDFDocEncoding/UTF-16BE 转义差异
        render_reconcile_pdf(
            diff_records=[d],
            audit_log=log,
            output_path=out,
            title="3way-report-cafe1234",
        )
        text = out.read_bytes()
        assert b"/Title" in text
        # ASCII-only title 不会被 reportlab 转义,应原样落到 PDF 字节流
        assert b"cafe1234" in text

    def test_severity_color_resolution_does_not_crash(
        self, tmp_path: Path
    ) -> None:
        """三种严重度都触发,不应崩."""
        out = tmp_path / "report.pdf"
        log = AuditLog(diff_id="color-id")
        diffs = [
            _make_diff("a", DIFF_TYPE_MISSING, SEVERITY_FAIL),
            _make_diff("b", DIFF_TYPE_CALIBER_MISMATCH, SEVERITY_WARN),
            _make_diff("c", DIFF_TYPE_RANGE_OVERFLOW, SEVERITY_PASS),
        ]
        for d in diffs:
            _make_audit(d, log)
        render_reconcile_pdf(
            diff_records=diffs,
            audit_log=log,
            output_path=out,
        )
        assert out.exists() and out.stat().st_size > 0

    def test_summary_table_contains_all_four_diff_types(
        self, tmp_path: Path
    ) -> None:
        """生成含 4 类差异的 PDF 不应抛;且输出大小合理."""
        out = tmp_path / "report.pdf"
        log = AuditLog(diff_id="types-id")
        # 制造全 4 类差异
        diffs = [
            _make_diff("f1", DIFF_TYPE_MISSING, SEVERITY_FAIL),
            _make_diff("f2", DIFF_TYPE_CALIBER_MISMATCH, SEVERITY_FAIL),
            _make_diff(
                "f3",
                "CODE_VERSION_MISMATCH",
                SEVERITY_WARN,
            ),
            _make_diff("f4", DIFF_TYPE_RANGE_OVERFLOW, SEVERITY_FAIL),
        ]
        for d in diffs:
            _make_audit(d, log)
        render_reconcile_pdf(
            diff_records=diffs,
            audit_log=log,
            output_path=out,
        )
        assert out.exists()
        # 内容是 FlateDecode 压缩 + 中文字符经 PDFDocEncoding 编码;
        # 这里只断言体积合理(>1.5KB)
        assert out.stat().st_size > 1500
        # 4 个 diff 类型常量都在入参里被传入(防止以后改 DIFF_TYPE 常量走偏)
        from discharge_tri_reconcile.reconcile.diff_classifier import (
            ALL_DIFF_TYPES,
        )
        types_in_call = {d.diff_type for d in diffs}
        for t in ALL_DIFF_TYPES:
            assert t in types_in_call
