"""diff_classifier 单元测试.

覆盖:
- 单字段 ``FieldCheckResult`` → ``DiffRecord`` 映射
- 4 类差异分类(MISSING / CALIBER_MISMATCH / CODE_VERSION_MISMATCH / RANGE_OVERFLOW)
- 多规则同时命中 + 多标签
- R01 缺失 vs 值不一致分支
- R05/R06 字典版本不一致叠加 CODE_VERSION_MISMATCH
- 空 hits / 全 PASS 不产出差异
- 边界用例:LLM 抽取缺失但规则通过;字典版本不一致但编码格式合规
"""

from __future__ import annotations

from typing import List

import pytest

from discharge_tri_reconcile.reconcile.aligner import AlignedField
from discharge_tri_reconcile.reconcile.diff_classifier import (
    ALL_DIFF_TYPES,
    DIFF_TYPE_CALIBER_DX,
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_CODE_VERSION_MISMATCH,
    DIFF_TYPE_MISSING,
    DIFF_TYPE_RANGE_OVERFLOW,
    DiffRecord,
    classify_hits,
    filter_by_severity,
    filter_by_type,
    get_parent_type,
    is_subtype_of,
)
from discharge_tri_reconcile.reconcile.rule_engine import (
    FieldCheckResult,
    RuleHit,
    SEVERITY_FAIL,
    SEVERITY_PASS,
    SEVERITY_WARN,
)


def _fc(field_name: str, hits: List[RuleHit], inpatient_no: str = "INP001") -> FieldCheckResult:
    return FieldCheckResult(field_name=field_name, inpatient_no=inpatient_no, hits=hits)


def _hit(rule_id: str, sev: str, msg: str = "msg", value=None, expected=None) -> RuleHit:
    return RuleHit(
        rule_id=rule_id,
        rule_name=f"rule-{rule_id}",
        severity=sev,
        field_name="*",
        message=msg,
        value=value,
        expected=expected,
    )


# ---------------------------------------------------------------------------
# 4 类差异分类
# ---------------------------------------------------------------------------


def test_classify_r01_missing_is_missing_type():
    fc = _fc("inpatient_no", [_hit("R01", SEVERITY_FAIL, "住院号在 ['pdf'] 缺失")])
    diffs = classify_hits(fc)
    assert len(diffs) == 1
    assert diffs[0].diff_type == DIFF_TYPE_MISSING
    assert diffs[0].severity == SEVERITY_FAIL


def test_classify_r01_value_mismatch_is_caliber_type():
    fc = _fc(
        "inpatient_no",
        [_hit("R01", SEVERITY_FAIL, "住院号三方不一致: ['X', 'Y', 'X']")],
    )
    diffs = classify_hits(fc)
    assert len(diffs) == 1
    assert diffs[0].diff_type == DIFF_TYPE_CALIBER_MISMATCH


def test_classify_r01_all_missing_is_missing_type():
    fc = _fc(
        "inpatient_no",
        [_hit("R01", SEVERITY_FAIL, "住院号三方全部缺失,无法对账")],
    )
    diffs = classify_hits(fc)
    assert len(diffs) == 1
    assert diffs[0].diff_type == DIFF_TYPE_MISSING


def test_classify_r02_range_overflow():
    fc = _fc(
        "adm_date",
        [_hit("R02", SEVERITY_FAIL, "入院日期 2025-06-10 不早于出院日期 2025-06-01")],
    )
    diffs = classify_hits(fc)
    assert len(diffs) == 1
    assert diffs[0].diff_type == DIFF_TYPE_RANGE_OVERFLOW


def test_classify_r03_caliber_mismatch():
    fc = _fc(
        "days",
        [_hit("R03", SEVERITY_FAIL, "days=10 与 (dis-adm)=8 不一致")],
    )
    diffs = classify_hits(fc)
    assert diffs[0].diff_type == DIFF_TYPE_CALIBER_MISMATCH


def test_classify_r04_range_overflow_negative_rescue():
    fc = _fc(
        "rescue_count",
        [_hit("R04", SEVERITY_FAIL, "抢救次数为负数: -1")],
    )
    diffs = classify_hits(fc)
    assert diffs[0].diff_type == DIFF_TYPE_RANGE_OVERFLOW


def test_classify_r04_range_overflow_above_days():
    fc = _fc(
        "rescue_count",
        [_hit("R04", SEVERITY_FAIL, "抢救次数 10 > days 5")],
    )
    diffs = classify_hits(fc)
    assert diffs[0].diff_type == DIFF_TYPE_RANGE_OVERFLOW


def test_classify_r05_not_in_dict_is_caliber():
    fc = _fc(
        "primary_dx_code",
        [_hit("R05", SEVERITY_FAIL, "ICD-10 X99 未在字典中收录(NOT_FOUND)")],
    )
    diffs = classify_hits(fc)
    # M2-7:primary_dx_code + R05 升级为 CALIBER_DX 子类,父类仍是 CALIBER_MISMATCH
    assert len(diffs) == 1
    assert diffs[0].diff_type == DIFF_TYPE_CALIBER_DX
    assert get_parent_type(diffs[0].diff_type) == DIFF_TYPE_CALIBER_MISMATCH


def test_classify_r05_version_mismatch_adds_code_version():
    fc = _fc(
        "primary_dx_code",
        [_hit("R05", SEVERITY_WARN, "ICD-10 E11.9 字典版本不一致 (expected=2024, actual=2023)")],
    )
    diffs = classify_hits(fc)
    types = {d.diff_type for d in diffs}
    # M2-7:R05 在主诊断字段上升级为 CALIBER_DX,仍叠加 CODE_VERSION_MISMATCH
    assert DIFF_TYPE_CALIBER_DX in types
    assert DIFF_TYPE_CODE_VERSION_MISMATCH in types
    # 所有子类记入父类仍是 CALIBER_MISMATCH(便于按父类汇总)
    assert any(is_subtype_of(t, DIFF_TYPE_CALIBER_MISMATCH) for t in types)


def test_classify_r08_code_version_mismatch():
    fc = _fc(
        "primary_dx_code",
        [_hit("R08", SEVERITY_WARN, "字典版本不一致: mismatch=[('his','2023')] expected=2024")],
    )
    diffs = classify_hits(fc)
    # R08 主类型已是 CODE_VERSION_MISMATCH,不再叠加
    assert len(diffs) == 1
    assert diffs[0].diff_type == DIFF_TYPE_CODE_VERSION_MISMATCH


def test_classify_r07_range_overflow():
    fc = _fc(
        "abx_days",
        [_hit("R07", SEVERITY_FAIL, "abx_days=12 > days=8")],
    )
    diffs = classify_hits(fc)
    assert diffs[0].diff_type == DIFF_TYPE_RANGE_OVERFLOW


# ---------------------------------------------------------------------------
# 边界用例
# ---------------------------------------------------------------------------


def test_classify_empty_hits_returns_empty():
    fc = _fc("primary_dx_code", [])
    assert classify_hits(fc) == []


def test_classify_all_pass_returns_empty():
    fc = _fc(
        "primary_dx_code",
        [_hit("R05", SEVERITY_PASS, "ICD-10 E11.9 命中")],
    )
    assert classify_hits(fc) == []


def test_classify_multi_rules_same_field():
    fc = _fc(
        "primary_dx_code",
        [
            _hit("R05", SEVERITY_WARN, "ICD-10 E11.9 字典版本不一致"),
            _hit("R08", SEVERITY_WARN, "字典版本不一致"),
        ],
    )
    diffs = classify_hits(fc)
    # R05 产 2 条(M2-7: 子类 CALIBER_DX + CODE_VERSION_MISMATCH),
    # R08 产 1 条(主类 CODE_VERSION_MISMATCH)
    assert len(diffs) == 3
    types = [d.diff_type for d in diffs]
    assert types.count(DIFF_TYPE_CALIBER_DX) == 1
    assert types.count(DIFF_TYPE_CODE_VERSION_MISMATCH) == 2


def test_classify_llm_missing_but_rule_pass_no_diff():
    """边界:LLM 抽取缺失但规则通过 → 无 DiffRecord(不强行造差异)."""
    fc = _fc(
        "adm_date",
        [_hit("R02", SEVERITY_PASS, "入院 2025-06-01 早于出院 2025-06-08")],
    )
    assert classify_hits(fc) == []


def test_classify_dict_version_mismatch_but_format_valid():
    """边界:字典版本不一致但编码格式合规 → CODE_VERSION_MISMATCH."""
    fc = _fc(
        "primary_dx_code",
        [_hit("R08", SEVERITY_WARN, "字典版本不一致 mismatch=[('his','2023')] expected=2024")],
    )
    diffs = classify_hits(fc)
    assert diffs[0].diff_type == DIFF_TYPE_CODE_VERSION_MISMATCH
    assert diffs[0].severity == SEVERITY_WARN


# ---------------------------------------------------------------------------
# 过滤函数
# ---------------------------------------------------------------------------


def test_filter_by_type():
    diffs = [
        DiffRecord(field_name="a", diff_type=DIFF_TYPE_MISSING),
        DiffRecord(field_name="b", diff_type=DIFF_TYPE_RANGE_OVERFLOW),
        DiffRecord(field_name="c", diff_type=DIFF_TYPE_MISSING),
    ]
    out = filter_by_type(diffs, DIFF_TYPE_MISSING)
    assert len(out) == 2
    assert all(d.diff_type == DIFF_TYPE_MISSING for d in out)


def test_filter_by_severity():
    diffs = [
        DiffRecord(field_name="a", diff_type=DIFF_TYPE_MISSING, severity=SEVERITY_FAIL),
        DiffRecord(field_name="b", diff_type=DIFF_TYPE_RANGE_OVERFLOW, severity=SEVERITY_WARN),
    ]
    fail_diffs = filter_by_severity(diffs, SEVERITY_FAIL)
    assert len(fail_diffs) == 1
    assert fail_diffs[0].field_name == "a"


def test_diff_record_to_dict_keys():
    fc = _fc(
        "abx_days",
        [_hit("R07", SEVERITY_FAIL, "abx_days=12 > days=8", value=12, expected=8)],
    )
    diffs = classify_hits(fc)
    d = diffs[0].to_dict()
    for k in (
        "diff_id",
        "inpatient_no",
        "field_name",
        "diff_type",
        "rule_id",
        "rule_name",
        "severity",
        "reason",
        "values",
        "expected",
        "message",
    ):
        assert k in d
    assert d["diff_type"] == DIFF_TYPE_RANGE_OVERFLOW
    assert d["rule_id"] == "R07"


def test_all_diff_types_constant_complete():
    """4 类差异定义完整,无遗漏."""
    assert len(ALL_DIFF_TYPES) == 4
    assert set(ALL_DIFF_TYPES) == {
        DIFF_TYPE_MISSING,
        DIFF_TYPE_CALIBER_MISMATCH,
        DIFF_TYPE_CODE_VERSION_MISMATCH,
        DIFF_TYPE_RANGE_OVERFLOW,
    }