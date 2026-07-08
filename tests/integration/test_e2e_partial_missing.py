"""case_003 部分缺失 + 部分不一致 E2E 集成测试.

设计:
- 跑 case_003 (PDF 缺 surgery_code → MISSING;PDF abx_days=8 与
  HIS/XML=4 不一致 → CALIBER_MISMATCH)
- 校验 diff.json 含 MISSING + CALIBER_MISMATCH 两类差异
- 校验至少 2 条差异(>= expected_min_count)
- 校验 audit.log 含 ≥1 条 entry 且 source location 字段存在
- 校验申诉 docx 关键词审计 0 命中
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = PROJECT_ROOT / "samples"


def _run_case_003(reports_subdir: str) -> dict:
    """跑 case_003 (部分缺失 + 部分不一致)."""
    cmd = [
        sys.executable,
        "-m",
        "discharge_tri_reconcile.cli.reconcile_cmd",
        "reconcile",
        "--pdf",
        str(SAMPLES_DIR / "case_003" / "discharge.pdf"),
        "--his-csv",
        str(SAMPLES_DIR / "case_003" / "his.csv"),
        "--xml",
        str(SAMPLES_DIR / "case_003" / "medical.xml"),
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
# 入口校验
# ---------------------------------------------------------------------------
def test_case_003_cli_returns_has_diff():
    """case_003 含差异 → CLI 返回 EXIT_HAS_DIFF (1)."""
    result = _run_case_003("e2e_partial_missing_run")
    assert result["returncode"] in (0, 1), (
        f"CLI 返回码异常: rc={result['returncode']}; stderr={result['stderr']}"
    )
    assert result["returncode"] == 1, (
        f"case_003 含差异应返回 1 (EXIT_HAS_DIFF);实得: {result['returncode']}"
    )


# ---------------------------------------------------------------------------
# diff.json 必须含 MISSING + CALIBER_MISMATCH
# ---------------------------------------------------------------------------
def test_case_003_diff_json_has_missing():
    """case_003 必须含 MISSING 类差异(PDF surgery_code 缺失)."""
    reports_dir = PROJECT_ROOT / "reports" / "e2e_partial_missing_run"
    diff_json = reports_dir / "diff.json"
    assert diff_json.exists(), "diff.json 未生成"
    diffs = json.loads(diff_json.read_text(encoding="utf-8"))
    types_present = {d["diff_type"] for d in diffs}
    assert "MISSING" in types_present, (
        f"case_003 应含 MISSING 类差异;实有 diff_type: {types_present}; "
        f"fields: {[d['field_name'] for d in diffs]}"
    )


def test_case_003_diff_json_has_caliber_mismatch():
    """case_003 必须含 CALIBER_MISMATCH 类差异(abx_days 不一致)."""
    reports_dir = PROJECT_ROOT / "reports" / "e2e_partial_missing_run"
    diff_json = reports_dir / "diff.json"
    diffs = json.loads(diff_json.read_text(encoding="utf-8"))
    types_present = {d["diff_type"] for d in diffs}
    # M2-7 子类兼容: CALIBER_DX/RESCUE/ABX 全部归到父类 CALIBER_MISMATCH
    parent_types = {
        t.replace("CALIBER_DX", "CALIBER_MISMATCH")
         .replace("CALIBER_RESCUE", "CALIBER_MISMATCH")
         .replace("CALIBER_ABX", "CALIBER_MISMATCH")
        for t in types_present
    }
    assert "CALIBER_MISMATCH" in parent_types, (
        f"case_003 应含 CALIBER_MISMATCH 类差异(子类兼容);实有: {types_present}"
    )


def test_case_003_diff_json_min_count():
    """case_003 应至少 2 条差异(MISSING + CALIBER)."""
    reports_dir = PROJECT_ROOT / "reports" / "e2e_partial_missing_run"
    diff_json = reports_dir / "diff.json"
    diffs = json.loads(diff_json.read_text(encoding="utf-8"))
    assert len(diffs) >= 2, (
        f"case_003 应至少 2 条差异;实有: {len(diffs)} 条 - "
        f"{[d['field_name'] for d in diffs]}"
    )


# ---------------------------------------------------------------------------
# 与 expected_diff.json 一致
# ---------------------------------------------------------------------------
def test_case_003_expected_diff_types_match():
    """实测 diff_type ⊇ expected_diff_types."""
    expected_file = SAMPLES_DIR / "case_003" / "expected_diff.json"
    expected = json.loads(expected_file.read_text(encoding="utf-8"))
    expected_types = set(expected.get("expected_diff_types", []))
    expected_min = expected.get("expected_min_count", 0)

    reports_dir = PROJECT_ROOT / "reports" / "e2e_partial_missing_run"
    diff_json = reports_dir / "diff.json"
    diffs = json.loads(diff_json.read_text(encoding="utf-8"))

    actual_types = {d["diff_type"] for d in diffs}
    missing = expected_types - actual_types
    assert not missing, (
        f"case_003 实测缺期望差异类型: {missing}; 期望: {expected_types}; "
        f"实有: {actual_types}"
    )
    assert len(diffs) >= expected_min, (
        f"case_003 实测差异数 {len(diffs)} < 期望最小 {expected_min}"
    )


# ---------------------------------------------------------------------------
# audit.log 校验
# ---------------------------------------------------------------------------
def test_case_003_audit_log_has_entries_with_source_locations():
    """audit.log 应含 ≥1 条 entry,且 entry 含来源定位 4 字段."""
    reports_dir = PROJECT_ROOT / "reports" / "e2e_partial_missing_run"
    audit_log = reports_dir / "audit.log"
    assert audit_log.exists(), "audit.log 未生成"
    lines = [l for l in audit_log.read_text(encoding="utf-8").splitlines() if l.strip()]

    # 至少 header + 1 条 entry
    assert len(lines) >= 2, (
        f"audit.log 应至少 header + 1 条 entry;实有 {len(lines)} 行"
    )

    header = json.loads(lines[0])
    assert header.get("_kind") == "audit_log_header"
    assert header.get("entry_count", 0) >= 1

    # 校验 entry 含来源定位 4 字段(允许值为 null,但字段必须存在)
    SOURCE_KEYS = {
        "source_pdf_page",
        "source_pdf_bbox",
        "source_csv_row",
        "source_xml_xpath",
    }
    for line in lines[1:]:
        entry = json.loads(line)
        missing_keys = SOURCE_KEYS - set(entry.keys())
        assert not missing_keys, (
            f"audit entry 缺来源定位字段: {missing_keys}; entry: {entry}"
        )
        # 必须含 diff_id / field_name / inpatient_no
        for required in ("diff_id", "field_name", "inpatient_no"):
            assert required in entry, (
                f"audit entry 缺关键字段: {required}"
            )


# ---------------------------------------------------------------------------
# 申诉 docx 关键词审计
# ---------------------------------------------------------------------------
def test_case_003_docx_keyword_audit_clean():
    """case_003 申诉 docx 关键词审计 0 命中(事实陈述式)."""
    from docx import Document  # type: ignore
    from discharge_tri_reconcile.draft.keyword_audit import (
        DEFAULT_FORBIDDEN_WORDS,
        KeywordAudit,
    )

    reports_dir = PROJECT_ROOT / "reports" / "e2e_partial_missing_run"
    docx_path = reports_dir / "complaint.docx"
    assert docx_path.exists(), "complaint.docx 未生成"
    doc = Document(str(docx_path))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    audit = KeywordAudit(DEFAULT_FORBIDDEN_WORDS)
    result = audit.audit(full_text)
    assert result.hits == [], (
        f"case_003 申诉 docx 含敏感词: {[h.word for h in result.hits]}"
    )


# ---------------------------------------------------------------------------
# MISSING 类差异应至少 1 条带"缺失"语义
# ---------------------------------------------------------------------------
def test_case_003_missing_diff_targets_surgery_or_similar_field():
    """MISSING 类差异应来自 surgery_code 等可被故意忽略的字段."""
    reports_dir = PROJECT_ROOT / "reports" / "e2e_partial_missing_run"
    diff_json = reports_dir / "diff.json"
    diffs = json.loads(diff_json.read_text(encoding="utf-8"))

    missing_diffs = [d for d in diffs if d["diff_type"] == "MISSING"]
    assert missing_diffs, "case_003 缺 MISSING 类差异"
    # 至少一条 MISSING 差异是某个已知 canonical 字段
    canonical_fields = {
        "inpatient_no", "adm_date", "dis_date", "primary_dx_code",
        "surgery_code", "rescue_count", "days", "abx_days",
    }
    matching = [d for d in missing_diffs if d.get("field_name") in canonical_fields]
    assert matching, (
        f"MISSING 类差异应至少 1 条命中 canonical 字段;实有: "
        f"{[d['field_name'] for d in missing_diffs]}"
    )