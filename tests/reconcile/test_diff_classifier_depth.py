"""M2-7 差异分类深度化(CALIBER 子类 + 多级分类树)单元测试.

覆盖:
- CALIBER 子类常量 / 字段名 → 子类映射 / 规则 ID → 子类候选
- ``infer_caliber_subtype`` 字段名判定
- ``classify_hits`` 在子类适用时升级 ``diff_type`` 到子类
- ``infer_subtypes=False`` 关闭子类时回退父类 CALIBER_MISMATCH
- 多标签:同一字段多规则命中 → 多条 DiffRecord
- ``get_parent_type`` / ``is_subtype_of`` / ``is_caliber_subtype``
- ``aggregate_to_parent`` 把子类汇总到父类
- ``filter_by_parent_type`` 同时命中父类与子类
"""

from __future__ import annotations

from typing import List

import pytest

from discharge_tri_reconcile.reconcile.diff_classifier import (
    ALL_CALIBER_SUBTYPES,
    ALL_DIFF_TYPES,
    ALL_DIFF_TYPES_INCLUDING_SUBTYPES,
    CALIBER_SUBTYPE_FIELDS,
    CALIBER_SUBTYPE_TO_PARENT,
    DIFF_TYPE_CALIBER_ABX,
    DIFF_TYPE_CALIBER_DX,
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_CALIBER_RESCUE,
    DIFF_TYPE_CODE_VERSION_MISMATCH,
    DIFF_TYPE_MISSING,
    DIFF_TYPE_RANGE_OVERFLOW,
    RULE_TO_CALIBER_SUBTYPE,
    RULE_TO_DIFF_TYPE,
    DiffRecord,
    aggregate_to_parent,
    classify_hits,
    filter_by_parent_type,
    get_parent_type,
    infer_caliber_subtype,
    is_caliber_subtype,
    is_subtype_of,
)
from discharge_tri_reconcile.reconcile.rule_engine import (
    FieldCheckResult,
    RuleHit,
    SEVERITY_FAIL,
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
# 常量与映射表完整性
# ---------------------------------------------------------------------------


def test_caliber_subtype_constants_complete():
    assert ALL_CALIBER_SUBTYPES == (
        DIFF_TYPE_CALIBER_DX,
        DIFF_TYPE_CALIBER_RESCUE,
        DIFF_TYPE_CALIBER_ABX,
    )
    assert DIFF_TYPE_CALIBER_DX == "CALIBER_DX"
    assert DIFF_TYPE_CALIBER_RESCUE == "CALIBER_RESCUE"
    assert DIFF_TYPE_CALIBER_ABX == "CALIBER_ABX"


def test_caliber_subtype_to_parent_mapping():
    assert CALIBER_SUBTYPE_TO_PARENT == {
        DIFF_TYPE_CALIBER_DX: DIFF_TYPE_CALIBER_MISMATCH,
        DIFF_TYPE_CALIBER_RESCUE: DIFF_TYPE_CALIBER_MISMATCH,
        DIFF_TYPE_CALIBER_ABX: DIFF_TYPE_CALIBER_MISMATCH,
    }


def test_all_diff_types_including_subtypes_contains_everything():
    assert set(ALL_DIFF_TYPES_INCLUDING_SUBTYPES) == set(ALL_DIFF_TYPES) | set(ALL_CALIBER_SUBTYPES)
    # 4 顶层 + 3 子类 = 7
    assert len(ALL_DIFF_TYPES_INCLUDING_SUBTYPES) == 7


def test_caliber_subtype_fields_contains_expected_keys():
    # 主诊断字段
    for f in ("primary_dx_code", "primary_diagnosis_code", "icd10_code", "主要诊断", "主诊断"):
        assert CALIBER_SUBTYPE_FIELDS[f] == DIFF_TYPE_CALIBER_DX
    # 抢救次数
    for f in ("rescue_count", "rescue_times", "抢救次数", "抢救"):
        assert CALIBER_SUBTYPE_FIELDS[f] == DIFF_TYPE_CALIBER_RESCUE
    # 抗菌药
    for f in ("abx_days", "antibiotic_days", "抗菌药使用天数", "抗生素天数"):
        assert CALIBER_SUBTYPE_FIELDS[f] == DIFF_TYPE_CALIBER_ABX


def test_rule_to_caliber_subtype_candidates():
    """R03/R05/R06/R09 → 子类候选;其他规则不在映射表内."""
    for rid in ("R03", "R05", "R06", "R09"):
        assert rid in RULE_TO_CALIBER_SUBTYPE
        assert len(RULE_TO_CALIBER_SUBTYPE[rid]) >= 1
    for rid in ("R01", "R02", "R04", "R07", "R08", "R10"):
        assert rid not in RULE_TO_CALIBER_SUBTYPE


def test_top_level_rule_to_diff_type_unchanged():
    """M2-7 不破坏顶层 4 类 RULE_TO_DIFF_TYPE 映射."""
    assert RULE_TO_DIFF_TYPE["R01"] == DIFF_TYPE_MISSING
    assert RULE_TO_DIFF_TYPE["R02"] == DIFF_TYPE_RANGE_OVERFLOW
    assert RULE_TO_DIFF_TYPE["R03"] == DIFF_TYPE_CALIBER_MISMATCH
    assert RULE_TO_DIFF_TYPE["R04"] == DIFF_TYPE_RANGE_OVERFLOW
    assert RULE_TO_DIFF_TYPE["R05"] == DIFF_TYPE_CALIBER_MISMATCH
    assert RULE_TO_DIFF_TYPE["R07"] == DIFF_TYPE_RANGE_OVERFLOW
    assert RULE_TO_DIFF_TYPE["R08"] == DIFF_TYPE_CODE_VERSION_MISMATCH
    assert RULE_TO_DIFF_TYPE["R10"] == DIFF_TYPE_MISSING


# ---------------------------------------------------------------------------
# infer_caliber_subtype
# ---------------------------------------------------------------------------


def test_infer_subtype_dx_field():
    assert infer_caliber_subtype("primary_dx_code", "R05") == DIFF_TYPE_CALIBER_DX
    assert infer_caliber_subtype("primary_dx_code", "R06") == DIFF_TYPE_CALIBER_DX
    assert infer_caliber_subtype("icd10_code", "R03") == DIFF_TYPE_CALIBER_DX


def test_infer_subtype_rescue_field():
    assert infer_caliber_subtype("rescue_count", "R03") == DIFF_TYPE_CALIBER_RESCUE
    assert infer_caliber_subtype("rescue_count", "R09") == DIFF_TYPE_CALIBER_RESCUE
    # 抢救次数不会升级为 DX
    assert infer_caliber_subtype("rescue_count", "R05") is None


def test_infer_subtype_abx_field():
    assert infer_caliber_subtype("abx_days", "R03") == DIFF_TYPE_CALIBER_ABX
    assert infer_caliber_subtype("abx_days", "R09") == DIFF_TYPE_CALIBER_ABX
    # 抗菌药不会升级为 DX
    assert infer_caliber_subtype("abx_days", "R05") is None


def test_infer_subtype_unknown_field_returns_none():
    assert infer_caliber_subtype("inpatient_no", "R01") is None
    assert infer_caliber_subtype("days", "R03") is None
    assert infer_caliber_subtype("adm_date", "R02") is None
    assert infer_caliber_subtype("", "R03") is None
    assert infer_caliber_subtype("unknown_field", "R03") is None


def test_infer_subtype_without_rule_id():
    """rule_id 为空时,只按字段名启发式,允许匹配."""
    assert infer_caliber_subtype("primary_dx_code", "") == DIFF_TYPE_CALIBER_DX
    assert infer_caliber_subtype("rescue_count", "") == DIFF_TYPE_CALIBER_RESCUE
    assert infer_caliber_subtype("abx_days", "") == DIFF_TYPE_CALIBER_ABX


def test_infer_subtype_rule_id_not_in_candidate_list():
    """规则 ID 不在 RULE_TO_CALIBER_SUBTYPE 候选里 → 不升级."""
    # R02 不在候选里;即便字段是 primary_dx_code 也不升级
    assert infer_caliber_subtype("primary_dx_code", "R02") is None
    # R07 不在候选
    assert infer_caliber_subtype("abx_days", "R07") is None


# ---------------------------------------------------------------------------
# get_parent_type / is_subtype_of / is_caliber_subtype
# ---------------------------------------------------------------------------


def test_get_parent_type_returns_parent_for_subtype():
    assert get_parent_type(DIFF_TYPE_CALIBER_DX) == DIFF_TYPE_CALIBER_MISMATCH
    assert get_parent_type(DIFF_TYPE_CALIBER_RESCUE) == DIFF_TYPE_CALIBER_MISMATCH
    assert get_parent_type(DIFF_TYPE_CALIBER_ABX) == DIFF_TYPE_CALIBER_MISMATCH


def test_get_parent_type_returns_self_for_top_level():
    for t in (
        DIFF_TYPE_MISSING,
        DIFF_TYPE_CALIBER_MISMATCH,
        DIFF_TYPE_CODE_VERSION_MISMATCH,
        DIFF_TYPE_RANGE_OVERFLOW,
    ):
        assert get_parent_type(t) == t


def test_get_parent_type_empty_returns_empty():
    assert get_parent_type("") == ""


def test_is_subtype_of_includes_self():
    """subtype 检查包含自身 + 真正的子类."""
    assert is_subtype_of(DIFF_TYPE_CALIBER_DX, DIFF_TYPE_CALIBER_MISMATCH)
    assert is_subtype_of(DIFF_TYPE_CALIBER_RESCUE, DIFF_TYPE_CALIBER_MISMATCH)
    assert is_subtype_of(DIFF_TYPE_CALIBER_ABX, DIFF_TYPE_CALIBER_MISMATCH)
    # 自身算"自身"
    assert is_subtype_of(DIFF_TYPE_CALIBER_MISMATCH, DIFF_TYPE_CALIBER_MISMATCH)
    # 其他顶层不算 CALIBER_MISMATCH 子类
    assert not is_subtype_of(DIFF_TYPE_MISSING, DIFF_TYPE_CALIBER_MISMATCH)
    assert not is_subtype_of(DIFF_TYPE_RANGE_OVERFLOW, DIFF_TYPE_CALIBER_MISMATCH)
    # 空字符串处理
    assert not is_subtype_of("", DIFF_TYPE_CALIBER_MISMATCH)
    assert not is_subtype_of(DIFF_TYPE_CALIBER_DX, "")


def test_is_caliber_subtype_only_for_three_subtypes():
    assert is_caliber_subtype(DIFF_TYPE_CALIBER_DX)
    assert is_caliber_subtype(DIFF_TYPE_CALIBER_RESCUE)
    assert is_caliber_subtype(DIFF_TYPE_CALIBER_ABX)
    assert not is_caliber_subtype(DIFF_TYPE_CALIBER_MISMATCH)
    assert not is_caliber_subtype(DIFF_TYPE_MISSING)
    assert not is_caliber_subtype(DIFF_TYPE_CODE_VERSION_MISMATCH)
    assert not is_caliber_subtype(DIFF_TYPE_RANGE_OVERFLOW)
    assert not is_caliber_subtype("")


# ---------------------------------------------------------------------------
# classify_hits 子类升级行为
# ---------------------------------------------------------------------------


def test_classify_hits_upgrades_primary_dx_to_caliber_dx():
    """M2-7 默认行为:primary_dx_code + R05 → CALIBER_DX."""
    fc = _fc(
        "primary_dx_code",
        [_hit("R05", SEVERITY_FAIL, "ICD-10 X99 未在字典中收录")],
    )
    diffs = classify_hits(fc)
    assert len(diffs) == 1
    assert diffs[0].diff_type == DIFF_TYPE_CALIBER_DX
    # 父类仍是 CALIBER_MISMATCH
    assert get_parent_type(diffs[0].diff_type) == DIFF_TYPE_CALIBER_MISMATCH


def test_classify_hits_upgrades_rescue_count_to_caliber_rescue():
    fc = _fc(
        "rescue_count",
        [_hit("R09", SEVERITY_FAIL, "三方抢救次数不一致: [3, 5, 3]")],
    )
    diffs = classify_hits(fc)
    assert len(diffs) == 1
    assert diffs[0].diff_type == DIFF_TYPE_CALIBER_RESCUE


def test_classify_hits_upgrades_abx_days_to_caliber_abx():
    fc = _fc(
        "abx_days",
        [_hit("R09", SEVERITY_FAIL, "三方抗菌药天数不一致: [3, 5, 3]")],
    )
    diffs = classify_hits(fc)
    assert len(diffs) == 1
    assert diffs[0].diff_type == DIFF_TYPE_CALIBER_ABX


def test_classify_hits_infer_subtypes_false_keeps_parent():
    """关闭子类推断时,即便字段名命中也保持父类 CALIBER_MISMATCH."""
    fc = _fc(
        "primary_dx_code",
        [_hit("R05", SEVERITY_FAIL, "ICD-10 X99 未在字典中收录")],
    )
    diffs = classify_hits(fc, infer_subtypes=False)
    assert len(diffs) == 1
    assert diffs[0].diff_type == DIFF_TYPE_CALIBER_MISMATCH


def test_classify_hits_non_caliber_types_unaffected_by_infer():
    """MISSING / RANGE_OVERFLOW / CODE_VERSION_MISMATCH 不被子类化."""
    # R02 → RANGE_OVERFLOW(无子类)
    fc = _fc("adm_date", [_hit("R02", SEVERITY_FAIL, "adm >= dis")])
    diffs = classify_hits(fc)
    assert diffs[0].diff_type == DIFF_TYPE_RANGE_OVERFLOW
    # R08 → CODE_VERSION_MISMATCH
    fc = _fc("primary_dx_code", [_hit("R08", SEVERITY_WARN, "字典版本不一致")])
    diffs = classify_hits(fc)
    assert diffs[0].diff_type == DIFF_TYPE_CODE_VERSION_MISMATCH
    # R10 → MISSING
    fc = _fc("inpatient_no", [_hit("R10", SEVERITY_FAIL, "三方中两方缺失")])
    diffs = classify_hits(fc)
    assert diffs[0].diff_type == DIFF_TYPE_MISSING


def test_classify_hits_rule_id_blocked_subtype_upgrade():
    """当 rule_id 不在 RULE_TO_CALIBER_SUBTYPE 候选时,即使字段命中也不升级."""
    # R04 不在候选,rescue_count 不升级
    fc = _fc("rescue_count", [_hit("R04", SEVERITY_FAIL, "抢救次数越界")])
    diffs = classify_hits(fc)
    # R04 主类型是 RANGE_OVERFLOW,不是 CALIBER_* → 不会进入升级分支
    assert diffs[0].diff_type == DIFF_TYPE_RANGE_OVERFLOW


def test_classify_hits_field_not_mapped_keeps_parent():
    """未映射字段的 CALIBER 触发保持父类."""
    fc = _fc("days", [_hit("R03", SEVERITY_FAIL, "days 不一致")])
    diffs = classify_hits(fc)
    assert diffs[0].diff_type == DIFF_TYPE_CALIBER_MISMATCH
    # 'inpatient_no' 也是
    fc = _fc("inpatient_no", [_hit("R01", SEVERITY_FAIL, "三方不一致")])
    diffs = classify_hits(fc)
    assert diffs[0].diff_type == DIFF_TYPE_CALIBER_MISMATCH


# ---------------------------------------------------------------------------
# 多标签(Multi-label):同一字段同时命中 2+ 差异类型
# ---------------------------------------------------------------------------


def test_multi_label_dx_with_version_mismatch():
    """primary_dx_code + R05 同时版本不一致 → CALIBER_DX + CODE_VERSION_MISMATCH."""
    fc = _fc(
        "primary_dx_code",
        [_hit("R05", SEVERITY_WARN, "ICD-10 E11.9 字典版本不一致 (expected=2024, actual=2023)")],
    )
    diffs = classify_hits(fc)
    types = {d.diff_type for d in diffs}
    assert types == {DIFF_TYPE_CALIBER_DX, DIFF_TYPE_CODE_VERSION_MISMATCH}
    assert len(diffs) == 2


def test_multi_label_multiple_rules_same_field():
    """R05 + R08 同时命中,产生 CALIBER_DX + CODE_VERSION_MISMATCH × 2."""
    fc = _fc(
        "primary_dx_code",
        [
            _hit("R05", SEVERITY_WARN, "ICD-10 E11.9 字典版本不一致"),
            _hit("R08", SEVERITY_WARN, "字典版本不一致 mismatch=[('his','2023')]"),
        ],
    )
    diffs = classify_hits(fc)
    types = [d.diff_type for d in diffs]
    # R05 → CALIBER_DX + CODE_VERSION_MISMATCH (2)
    # R08 → CODE_VERSION_MISMATCH (1)
    assert len(diffs) == 3
    assert types.count(DIFF_TYPE_CALIBER_DX) == 1
    assert types.count(DIFF_TYPE_CODE_VERSION_MISMATCH) == 2


def test_multi_label_rescue_count_caliber_and_version():
    """rescue_count 字段:在版本不一致场景下子类升级 + 多标签."""
    fc = _fc(
        "rescue_count",
        [_hit("R09", SEVERITY_WARN, "三方抢救次数不一致,字典版本不一致")],
    )
    # R09 + 字段命中 → CALIBER_RESCUE
    diffs = classify_hits(fc)
    types = {d.diff_type for d in diffs}
    assert DIFF_TYPE_CALIBER_RESCUE in types


# ---------------------------------------------------------------------------
# aggregate_to_parent:子类汇总到父类
# ---------------------------------------------------------------------------


def test_aggregate_to_parent_basic():
    diffs = [
        DiffRecord(field_name="f1", diff_type=DIFF_TYPE_CALIBER_DX),
        DiffRecord(field_name="f2", diff_type=DIFF_TYPE_CALIBER_RESCUE),
        DiffRecord(field_name="f3", diff_type=DIFF_TYPE_CALIBER_ABX),
        DiffRecord(field_name="f4", diff_type=DIFF_TYPE_CALIBER_DX),
        DiffRecord(field_name="f5", diff_type=DIFF_TYPE_MISSING),
    ]
    agg = aggregate_to_parent(diffs)
    assert agg[DIFF_TYPE_CALIBER_MISMATCH] == 4  # 3 子类 + 1 直接
    assert agg[DIFF_TYPE_MISSING] == 1


def test_aggregate_to_parent_empty():
    assert aggregate_to_parent([]) == {}


def test_aggregate_to_parent_top_level_unchanged():
    diffs = [
        DiffRecord(field_name="f", diff_type=DIFF_TYPE_MISSING),
        DiffRecord(field_name="f", diff_type=DIFF_TYPE_RANGE_OVERFLOW),
        DiffRecord(field_name="f", diff_type=DIFF_TYPE_CODE_VERSION_MISMATCH),
    ]
    agg = aggregate_to_parent(diffs)
    assert agg == {
        DIFF_TYPE_MISSING: 1,
        DIFF_TYPE_RANGE_OVERFLOW: 1,
        DIFF_TYPE_CODE_VERSION_MISMATCH: 1,
    }


def test_aggregate_to_parent_with_custom_mapping():
    """自定义 parent_of 映射:把 MISSING 归到 'PARENT_MISSING'."""
    diffs = [
        DiffRecord(field_name="f1", diff_type=DIFF_TYPE_MISSING),
        DiffRecord(field_name="f2", diff_type=DIFF_TYPE_RANGE_OVERFLOW),
    ]
    agg = aggregate_to_parent(diffs, parent_of={"MISSING": "PARENT_MISSING"})
    assert agg == {"PARENT_MISSING": 1, DIFF_TYPE_RANGE_OVERFLOW: 1}


def test_aggregate_to_parent_combines_subtype_and_parent():
    """混合:既有直接 CALIBER_MISMATCH 也有 CALIBER_DX,汇总时合并."""
    diffs = [
        DiffRecord(field_name="f1", diff_type=DIFF_TYPE_CALIBER_MISMATCH),
        DiffRecord(field_name="f2", diff_type=DIFF_TYPE_CALIBER_DX),
        DiffRecord(field_name="f3", diff_type=DIFF_TYPE_CALIBER_DX),
    ]
    agg = aggregate_to_parent(diffs)
    # 父类 CALIBER_MISMATCH = 3 (1 direct + 2 subtype)
    assert agg[DIFF_TYPE_CALIBER_MISMATCH] == 3
    assert len(agg) == 1


# ---------------------------------------------------------------------------
# filter_by_parent_type:同时匹配父类与子类
# ---------------------------------------------------------------------------


def test_filter_by_parent_type_includes_subtypes():
    diffs = [
        DiffRecord(field_name="f1", diff_type=DIFF_TYPE_CALIBER_MISMATCH),
        DiffRecord(field_name="f2", diff_type=DIFF_TYPE_CALIBER_DX),
        DiffRecord(field_name="f3", diff_type=DIFF_TYPE_CALIBER_RESCUE),
        DiffRecord(field_name="f4", diff_type=DIFF_TYPE_CALIBER_ABX),
        DiffRecord(field_name="f5", diff_type=DIFF_TYPE_MISSING),
        DiffRecord(field_name="f6", diff_type=DIFF_TYPE_RANGE_OVERFLOW),
    ]
    out = filter_by_parent_type(diffs, DIFF_TYPE_CALIBER_MISMATCH)
    assert len(out) == 4
    assert {d.field_name for d in out} == {"f1", "f2", "f3", "f4"}


def test_filter_by_parent_type_top_level_only_matches_itself():
    diffs = [
        DiffRecord(field_name="f1", diff_type=DIFF_TYPE_MISSING),
        DiffRecord(field_name="f2", diff_type=DIFF_TYPE_CALIBER_MISMATCH),
    ]
    out = filter_by_parent_type(diffs, DIFF_TYPE_MISSING)
    # MISSING 无子类,只匹配自身
    assert len(out) == 1
    assert out[0].field_name == "f1"


def test_filter_by_parent_type_empty_input():
    assert filter_by_parent_type([], DIFF_TYPE_CALIBER_MISMATCH) == []


# ---------------------------------------------------------------------------
# 综合场景:从 classify 到 aggregate 完整链路
# ---------------------------------------------------------------------------


def test_full_pipeline_classify_and_aggregate():
    """完整链路:classify_hits → 多 DiffRecord → aggregate_to_parent."""
    fcs = [
        _fc(
            "primary_dx_code",
            [_hit("R05", SEVERITY_FAIL, "ICD-10 X99 未在字典中收录")],
        ),
        _fc(
            "rescue_count",
            [_hit("R09", SEVERITY_FAIL, "三方不一致")],
        ),
        _fc(
            "abx_days",
            [_hit("R07", SEVERITY_FAIL, "abx_days 越界")],
        ),
        _fc(
            "inpatient_no",
            [_hit("R10", SEVERITY_FAIL, "缺失")],
        ),
    ]
    all_diffs: List[DiffRecord] = []
    for fc in fcs:
        all_diffs.extend(classify_hits(fc))
    # 4 条差异:
    #   primary_dx_code/R05 → CALIBER_DX
    #   rescue_count/R09 → CALIBER_RESCUE
    #   abx_days/R07 → RANGE_OVERFLOW (R07 不在子类候选)
    #   inpatient_no/R10 → MISSING
    assert len(all_diffs) == 4
    agg = aggregate_to_parent(all_diffs)
    assert agg[DIFF_TYPE_CALIBER_MISMATCH] == 2  # CALIBER_DX + CALIBER_RESCUE
    assert agg[DIFF_TYPE_RANGE_OVERFLOW] == 1
    assert agg[DIFF_TYPE_MISSING] == 1


def test_full_pipeline_with_infer_disabled():
    """关闭 infer_subtypes 后,所有 CALIBER 都回到父类,统计与分类一致."""
    fcs = [
        _fc(
            "primary_dx_code",
            [_hit("R05", SEVERITY_FAIL, "ICD-10 X99 未在字典中收录")],
        ),
        _fc(
            "rescue_count",
            [_hit("R09", SEVERITY_FAIL, "三方不一致")],
        ),
    ]
    all_diffs: List[DiffRecord] = []
    for fc in fcs:
        all_diffs.extend(classify_hits(fc, infer_subtypes=False))
    assert all(d.diff_type == DIFF_TYPE_CALIBER_MISMATCH for d in all_diffs)
    agg = aggregate_to_parent(all_diffs)
    assert agg == {DIFF_TYPE_CALIBER_MISMATCH: 2}


# ---------------------------------------------------------------------------
# 边界与异常
# ---------------------------------------------------------------------------


def test_subtype_inference_only_for_caliber_mismatch_branch():
    """子类的"升级"分支仅在 primary_type 已是 CALIBER_MISMATCH 时触发.
    即 R09(rescue_count) → CALIBER_RESCUE;
    R02(rescue_count) → RANGE_OVERFLOW(不进升级)."""
    # R09 命中
    fc = _fc("rescue_count", [_hit("R09", SEVERITY_WARN, "三方不一致")])
    assert classify_hits(fc)[0].diff_type == DIFF_TYPE_CALIBER_RESCUE
    # R02 命中
    fc = _fc("rescue_count", [_hit("R02", SEVERITY_FAIL, "rescue 日期逻辑错误")])
    assert classify_hits(fc)[0].diff_type == DIFF_TYPE_RANGE_OVERFLOW


def test_chinese_field_names_supported():
    """字段名支持中文别名."""
    fc = _fc("主要诊断", [_hit("R05", SEVERITY_FAIL, "ICD-10 X99 未在字典中收录")])
    diffs = classify_hits(fc)
    assert diffs[0].diff_type == DIFF_TYPE_CALIBER_DX

    fc = _fc("抢救次数", [_hit("R09", SEVERITY_FAIL, "三方不一致")])
    diffs = classify_hits(fc)
    assert diffs[0].diff_type == DIFF_TYPE_CALIBER_RESCUE

    fc = _fc("抗菌药使用天数", [_hit("R09", SEVERITY_FAIL, "三方不一致")])
    diffs = classify_hits(fc)
    assert diffs[0].diff_type == DIFF_TYPE_CALIBER_ABX