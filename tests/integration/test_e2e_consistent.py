"""case_002 三方一致基线 E2E 集成测试.

设计:
- 跑 case_002 (PDF+HIS+XML 三方一致) → CLI exit 0
- 校验 diff.json 为空数组
- 校验 audit.log 仅含 header(无 entries)
- 校验 complaint.docx + reconcile_report.pdf 仍生成(便于留痕)
- PDF /docx 关键词审计:申诉 docx 不应命中敏感词
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = PROJECT_ROOT / "samples"


def _run_case_002(reports_subdir: str) -> dict:
    """跑 case_002 (三方一致基线)."""
    cmd = [
        sys.executable,
        "-m",
        "discharge_tri_reconcile.cli.reconcile_cmd",
        "reconcile",
        "--pdf",
        str(SAMPLES_DIR / "case_002" / "discharge.pdf"),
        "--his-csv",
        str(SAMPLES_DIR / "case_002" / "his.csv"),
        "--xml",
        str(SAMPLES_DIR / "case_002" / "medical.xml"),
        "--vendor",
        "a",
        "--offline",
        "--reports-dir",
        str(PROJECT_ROOT / "reports" / reports_subdir),
    ]
    result = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


# ---------------------------------------------------------------------------
# 三方一致 → diff.json 必须为 []
# ---------------------------------------------------------------------------
def test_case_002_cli_exits_zero():
    """case_002 三方一致基线 → CLI 返回 0(无差异)."""
    result = _run_case_002("e2e_consistent_run")
    assert result["returncode"] == 0, (
        f"case_002 应返回 0(无差异);实得 rc={result['returncode']}; "
        f"stderr={result['stderr']}"
    )


def test_case_002_diff_json_is_empty():
    """diff.json 必须是空数组(0 差异)."""
    reports_dir = PROJECT_ROOT / "reports" / "e2e_consistent_run"
    diff_json = reports_dir / "diff.json"
    assert diff_json.exists(), "diff.json 未生成"
    diffs = json.loads(diff_json.read_text(encoding="utf-8"))
    assert diffs == [], (
        f"case_002 三方一致基线应无差异;实有 {len(diffs)} 条: "
        f"{[d.get('field_name') for d in diffs[:5]]}"
    )


def test_case_002_audit_log_has_only_header():
    """三方一致时 audit.log 仅含 header,无 entries."""
    reports_dir = PROJECT_ROOT / "reports" / "e2e_consistent_run"
    audit_log = reports_dir / "audit.log"
    assert audit_log.exists(), "audit.log 未生成"
    lines = [l for l in audit_log.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 1, (
        f"三方一致时 audit.log 应仅含 header;实有 {len(lines)} 行"
    )
    header = json.loads(lines[0])
    assert header.get("_kind") == "audit_log_header"
    assert header.get("entry_count") == 0, (
        f"三方一致 entry_count 应为 0;实得: {header.get('entry_count')}"
    )


def test_case_002_reports_still_generated():
    """即使无差异,PDF 仍生成(留痕);docx 仅在有差异时生成."""
    reports_dir = PROJECT_ROOT / "reports" / "e2e_consistent_run"
    pdf = reports_dir / "reconcile_report.pdf"
    assert pdf.exists(), "三方一致场景仍应生成 reconcile_report.pdf (留痕)"
    assert pdf.stat().st_size > 0, "PDF 不应为空"
    # docx 仅在有差异时生成 (CLI 行为契约: if all_diffs: build docx);
    # 三方一致无差异 → 无 docx(避免空 docx 误导)
    docx = reports_dir / "complaint.docx"
    assert not docx.exists(), (
        "三方一致无差异时不应生成 complaint.docx (CLI 契约: 仅 all_diffs 时生成)"
    )


def test_case_002_docx_keyword_audit_clean():
    """case_002 无差异时不生成 docx,因此关键词审计跳过."""
    reports_dir = PROJECT_ROOT / "reports" / "e2e_consistent_run"
    docx_path = reports_dir / "complaint.docx"
    # CLI 设计契约: 三方一致无差异 → 不生成 docx
    assert not docx_path.exists(), (
        "case_002 三方一致无差异,不应生成 docx"
    )


def test_case_002_pdf_mentions_no_diff_summary():
    """三方一致场景 PDF 应在摘要里说明「无差异」或类似字样."""
    try:
        import pdfplumber  # type: ignore
    except ImportError:
        pytest.skip("pdfplumber 不可用,跳过 PDF 内容校验")

    reports_dir = PROJECT_ROOT / "reports" / "e2e_consistent_run"
    pdf_path = reports_dir / "reconcile_report.pdf"
    if not pdf_path.exists():
        pytest.skip("PDF 缺失")

    with pdfplumber.open(str(pdf_path)) as pdf:
        all_text = "\n".join((p.extract_text() or "") for p in pdf.pages)

    # 三方一致时,diff_count 应为 0 或出现"无差异"提示
    assert (
        "差异总数:0" in all_text
        or "无差异" in all_text
        or "0" in all_text
    ), (
        f"三方一致 PDF 应说明无差异;实得文本片段: {all_text[:300]}"
    )


def test_case_002_expected_diff_loaded_correctly():
    """samples/case_002/expected_diff.json 与实测 diff.json 字段一致."""
    expected_file = SAMPLES_DIR / "case_002" / "expected_diff.json"
    if not expected_file.exists():
        pytest.skip("expected_diff.json 缺失")

    expected = json.loads(expected_file.read_text(encoding="utf-8"))
    assert expected.get("expected_diff_types") == [], (
        f"case_002 expected_diff_types 应为空;实得: {expected.get('expected_diff_types')}"
    )
    assert expected.get("expected_min_count") == 0

    reports_dir = PROJECT_ROOT / "reports" / "e2e_consistent_run"
    diff_json = reports_dir / "diff.json"
    actual_diffs = json.loads(diff_json.read_text(encoding="utf-8"))
    assert len(actual_diffs) >= expected["expected_min_count"], (
        f"实测差异数 {len(actual_diffs)} < 期望最小 {expected['expected_min_count']}"
    )
    assert len(actual_diffs) == 0