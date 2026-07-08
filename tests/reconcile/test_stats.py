"""stats 单元测试.

覆盖:
- ``aggregate`` 按 4 类差异计数 + 比例
- ``aggregate`` 按严重度 + 按字段分组
- ``top_k_fields`` 排序
- ``render_summary_line`` 一行 stdout 总结
- ``to_jsonable`` JSON 序列化
- 边界:空 diffs / 全 PASS / 单字段多差异
"""

from __future__ import annotations

import json

from discharge_tri_reconcile.reconcile.diff_classifier import (
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_CODE_VERSION_MISMATCH,
    DIFF_TYPE_MISSING,
    DIFF_TYPE_RANGE_OVERFLOW,
    DiffRecord,
)
from discharge_tri_reconcile.reconcile.rule_engine import (
    SEVERITY_FAIL,
    SEVERITY_PASS,
    SEVERITY_WARN,
)
from discharge_tri_reconcile.reconcile.stats import (
    DiffStats,
    aggregate,
    render_summary_line,
    to_jsonable,
    top_k_fields,
)


def _diff(
    field: str,
    dtype: str,
    severity: str = SEVERITY_FAIL,
    inpatient_no: str = "INP001",
    rule_id: str = "R01",
) -> DiffRecord:
    return DiffRecord(
        field_name=field,
        diff_type=dtype,
        inpatient_no=inpatient_no,
        rule_id=rule_id,
        severity=severity,
        reason="test",
    )


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------


def test_aggregate_empty_returns_zero():
    stats = aggregate([])
    assert stats.total == 0
    for dtype in (
        DIFF_TYPE_MISSING,
        DIFF_TYPE_CALIBER_MISMATCH,
        DIFF_TYPE_CODE_VERSION_MISMATCH,
        DIFF_TYPE_RANGE_OVERFLOW,
    ):
        assert stats.by_type[dtype].count == 0
        assert stats.by_type[dtype].ratio == 0.0
        assert stats.by_type[dtype].examples == []
    assert stats.by_severity == {SEVERITY_FAIL: 0, SEVERITY_WARN: 0, SEVERITY_PASS: 0}
    assert stats.by_field == {}


def test_aggregate_basic_4_types():
    diffs = [
        _diff("inpatient_no", DIFF_TYPE_MISSING, SEVERITY_FAIL),
        _diff("inpatient_no", DIFF_TYPE_MISSING, SEVERITY_FAIL),
        _diff("days", DIFF_TYPE_CALIBER_MISMATCH, SEVERITY_FAIL),
        _diff("primary_dx_code", DIFF_TYPE_CODE_VERSION_MISMATCH, SEVERITY_WARN),
        _diff("abx_days", DIFF_TYPE_RANGE_OVERFLOW, SEVERITY_FAIL),
        _diff("rescue_count", DIFF_TYPE_RANGE_OVERFLOW, SEVERITY_WARN),
    ]
    stats = aggregate(diffs)
    assert stats.total == 6
    assert stats.by_type[DIFF_TYPE_MISSING].count == 2
    assert stats.by_type[DIFF_TYPE_CALIBER_MISMATCH].count == 1
    assert stats.by_type[DIFF_TYPE_CODE_VERSION_MISMATCH].count == 1
    assert stats.by_type[DIFF_TYPE_RANGE_OVERFLOW].count == 2

    # 比例
    assert stats.by_type[DIFF_TYPE_MISSING].ratio == 2 / 6
    assert stats.by_type[DIFF_TYPE_RANGE_OVERFLOW].ratio == 2 / 6


def test_aggregate_severity_split():
    diffs = [
        _diff("a", DIFF_TYPE_MISSING, SEVERITY_FAIL),
        _diff("b", DIFF_TYPE_MISSING, SEVERITY_WARN),
        _diff("c", DIFF_TYPE_RANGE_OVERFLOW, SEVERITY_FAIL),
    ]
    stats = aggregate(diffs)
    assert stats.by_severity[SEVERITY_FAIL] == 2
    assert stats.by_severity[SEVERITY_WARN] == 1
    assert stats.by_severity[SEVERITY_PASS] == 0


def test_aggregate_by_field_counts():
    diffs = [
        _diff("days", DIFF_TYPE_CALIBER_MISMATCH),
        _diff("days", DIFF_TYPE_CALIBER_MISMATCH),
        _diff("abx_days", DIFF_TYPE_RANGE_OVERFLOW),
    ]
    stats = aggregate(diffs)
    assert stats.by_field == {"days": 2, "abx_days": 1}


def test_aggregate_examples_capped():
    diffs = [
        _diff("a", DIFF_TYPE_MISSING, rule_id=f"R{i:02d}") for i in range(10)
    ]
    stats = aggregate(diffs, example_per_type=3)
    assert stats.by_type[DIFF_TYPE_MISSING].count == 10
    assert len(stats.by_type[DIFF_TYPE_MISSING].examples) == 3
    # examples 顺序与 diffs 一致(前 3 条)
    assert [e.rule_id for e in stats.by_type[DIFF_TYPE_MISSING].examples] == [
        "R00",
        "R01",
        "R02",
    ]


# ---------------------------------------------------------------------------
# top_k_fields
# ---------------------------------------------------------------------------


def test_top_k_fields_sorted_desc():
    diffs = [
        _diff("days", DIFF_TYPE_CALIBER_MISMATCH),
        _diff("days", DIFF_TYPE_CALIBER_MISMATCH),
        _diff("days", DIFF_TYPE_CALIBER_MISMATCH),
        _diff("abx_days", DIFF_TYPE_RANGE_OVERFLOW),
        _diff("abx_days", DIFF_TYPE_RANGE_OVERFLOW),
        _diff("adm_date", DIFF_TYPE_RANGE_OVERFLOW),
    ]
    stats = aggregate(diffs)
    top = top_k_fields(stats, k=2)
    assert top == [("days", 3), ("abx_days", 2)]


def test_top_k_fields_k_larger_than_unique_fields():
    diffs = [_diff("days", DIFF_TYPE_CALIBER_MISMATCH)]
    stats = aggregate(diffs)
    top = top_k_fields(stats, k=10)
    assert top == [("days", 1)]


# ---------------------------------------------------------------------------
# render_summary_line
# ---------------------------------------------------------------------------


def test_render_summary_line_basic():
    diffs = [
        _diff("a", DIFF_TYPE_MISSING),
        _diff("b", DIFF_TYPE_RANGE_OVERFLOW),
    ]
    stats = aggregate(diffs)
    line = render_summary_line(stats)
    assert line.startswith("diff_stats:")
    assert "diffs=2" in line
    assert "MISS=1" in line
    assert "CAL=0" in line
    assert "VER=0" in line
    assert "RNG=1" in line


def test_render_summary_line_empty():
    stats = aggregate([])
    line = render_summary_line(stats)
    assert "diffs=0" in line
    assert "MISS=0" in line
    assert "CAL=0" in line
    assert "VER=0" in line
    assert "RNG=0" in line


# ---------------------------------------------------------------------------
# to_jsonable
# ---------------------------------------------------------------------------


def test_to_jsonable_serializable():
    diffs = [
        _diff("days", DIFF_TYPE_CALIBER_MISMATCH),
        _diff("abx_days", DIFF_TYPE_RANGE_OVERFLOW),
    ]
    stats = aggregate(diffs)
    payload = to_jsonable(stats)
    # 必须可 json 序列化
    s = json.dumps(payload, ensure_ascii=False)
    assert "days" in s
    assert "CALIBER_MISMATCH" in s


def test_to_jsonable_includes_all_4_types():
    """即使某些类型 count=0,也须出现在 by_type 里."""
    diffs = [_diff("a", DIFF_TYPE_MISSING)]
    stats = aggregate(diffs)
    payload = to_jsonable(stats)
    assert set(payload["by_type"].keys()) == {
        DIFF_TYPE_MISSING,
        DIFF_TYPE_CALIBER_MISMATCH,
        DIFF_TYPE_CODE_VERSION_MISMATCH,
        DIFF_TYPE_RANGE_OVERFLOW,
    }