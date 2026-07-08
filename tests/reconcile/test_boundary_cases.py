"""M2-5 边界与异常用例库 单测.

覆盖:
- 16 个内置 ``BOUNDARY_CASES`` 全跑,断言 100% 命中规则
- worst_severity 与期望一致
- diff_types 集合与期望一致
- rule_severity 逐条与期望一致
- 单个用例工厂可独立构造 + 跑通
- ``run_all`` 覆盖率统计指标在合理区间
- 字典版本冲突场景独立验证
"""

from __future__ import annotations

import pytest

from discharge_tri_reconcile.reconcile.aligner import FieldAligner
from discharge_tri_reconcile.reconcile.boundary_cases import (
    BOUNDARY_CASES,
    BoundaryCase,
    CaseInputs,
    CaseRunResult,
    CoverageReport,
    ExpectedRuleSeverity,
    _case_abx_overflow,
    _case_adm_after_dis,
    _case_cross_year_month,
    _case_days_non_integer,
    _case_days_zero,
    _case_dict_version_conflict,
    _case_field_all_missing,
    _case_field_single_missing,
    _case_happy_path,
    _case_icd_not_in_dict,
    _case_inpatient_no_mismatch,
    _case_multi_rule_hit,
    _case_rescue_equals_days,
    _case_rescue_negative,
    _case_rescue_over_days,
    _case_surgery_empty_dx_unknown,
    run_all,
    run_boundary_case,
)
from discharge_tri_reconcile.reconcile.diff_classifier import (
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_CODE_VERSION_MISMATCH,
    DIFF_TYPE_MISSING,
    DIFF_TYPE_RANGE_OVERFLOW,
    get_parent_type,
)
from discharge_tri_reconcile.reconcile.rule_engine import (
    RuleEngine,
    SEVERITY_FAIL,
    SEVERITY_PASS,
    SEVERITY_WARN,
)


# ---------------------------------------------------------------------------
# fixture:共享 RuleEngine + FieldAligner(用真实字典)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def engine() -> RuleEngine:
    from discharge_tri_reconcile.extract.normalizer import DictionaryLoader

    loader = DictionaryLoader()
    return RuleEngine(loader=loader)


@pytest.fixture(scope="module")
def aligner() -> FieldAligner:
    return FieldAligner()


# ---------------------------------------------------------------------------
# 1. 内置用例总数 + 命名规范
# ---------------------------------------------------------------------------


def test_boundary_cases_count_at_least_10() -> None:
    """内置用例 ≥10 个(任务硬条件)。"""
    assert len(BOUNDARY_CASES) >= 10


def test_boundary_cases_unique_names() -> None:
    """所有用例 name 唯一。"""
    names = [c.name for c in BOUNDARY_CASES]
    assert len(names) == len(set(names))


def test_boundary_cases_naming_prefix_bc() -> None:
    """所有用例以 BC 开头(Boundary Case 命名规范)。"""
    for c in BOUNDARY_CASES:
        assert c.name.startswith("BC"), f"用例 {c.name} 应以 BC 开头"


# ---------------------------------------------------------------------------
# 2. 跑单个用例 happy path
# ---------------------------------------------------------------------------


def test_happy_path_runs_with_engine(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_happy_path()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    assert res.actual_worst_severity == SEVERITY_PASS
    assert res.worst_match is True
    assert res.actual_diff_types == []
    assert res.diff_match is True
    assert res.rule_severity_match is True


def test_days_zero_runs(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_days_zero()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    assert res.actual_worst_severity == SEVERITY_FAIL
    assert SEVERITY_PASS in {h.severity for h in res.rule_hits if h.field_name == "days"}
    # R03 在 days 字段上 PASS
    r03_days = next(h for h in res.rule_hits if h.field_name == "days" and h.rule_id == "R03")
    assert r03_days.severity == SEVERITY_PASS


def test_rescue_equals_days_runs(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_rescue_equals_days()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    assert res.actual_worst_severity == SEVERITY_PASS
    r04 = next(h for h in res.rule_hits if h.field_name == "rescue_count" and h.rule_id == "R04")
    assert r04.severity == SEVERITY_PASS


def test_abx_overflow_fails_r07(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_abx_overflow()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    assert res.actual_worst_severity == SEVERITY_FAIL
    r07 = next(h for h in res.rule_hits if h.field_name == "abx_days" and h.rule_id == "R07")
    assert r07.severity == SEVERITY_FAIL
    assert DIFF_TYPE_RANGE_OVERFLOW in res.actual_diff_types


def test_dict_version_conflict_warns_r08(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_dict_version_conflict()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    assert res.actual_worst_severity == SEVERITY_WARN
    r08 = next(h for h in res.rule_hits if h.field_name == "primary_dx_code" and h.rule_id == "R08")
    assert r08.severity == SEVERITY_WARN
    assert DIFF_TYPE_CODE_VERSION_MISMATCH in res.actual_diff_types


def test_inpatient_no_mismatch_fails(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_inpatient_no_mismatch()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    assert res.actual_worst_severity == SEVERITY_FAIL
    # FieldAligner 按 inpatient_no 值分组 → 三方 key 不同 → 多条记录 + R10 FAIL
    r01_hits = [h for h in res.rule_hits if h.rule_id == "R01"]
    assert len(r01_hits) >= 1
    assert all(h.severity == SEVERITY_FAIL for h in r01_hits)
    assert DIFF_TYPE_MISSING in res.actual_diff_types


def test_adm_after_dis_fails(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_adm_after_dis()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    assert res.actual_worst_severity == SEVERITY_FAIL
    r02 = next(h for h in res.rule_hits if h.field_name == "adm_date" and h.rule_id == "R02")
    assert r02.severity == SEVERITY_FAIL
    assert DIFF_TYPE_RANGE_OVERFLOW in res.actual_diff_types


def test_rescue_negative_fails(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_rescue_negative()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    r04 = next(h for h in res.rule_hits if h.field_name == "rescue_count" and h.rule_id == "R04")
    assert r04.severity == SEVERITY_FAIL


def test_icd_not_in_dict_fails_r05(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_icd_not_in_dict()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    r05 = next(h for h in res.rule_hits if h.field_name == "primary_dx_code" and h.rule_id == "R05")
    assert r05.severity == SEVERITY_FAIL
    assert DIFF_TYPE_CALIBER_MISMATCH in res.actual_diff_types


def test_cross_year_month_passes_r03(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_cross_year_month()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    # days=21 = 真实日期差(2023-12-15 → 2024-01-05 = 21 天)
    r03 = next(h for h in res.rule_hits if h.field_name == "days" and h.rule_id == "R03")
    assert r03.severity == SEVERITY_PASS
    assert res.actual_worst_severity == SEVERITY_PASS


def test_multi_rule_hit(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_multi_rule_hit()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    # 同时触发 R01(inpatient_no 缺失)+ R05(R05 不在字典)+ R09(三方不一致)
    rule_ids_hit = {h.rule_id for h in res.rule_hits if h.severity in (SEVERITY_FAIL, SEVERITY_WARN)}
    assert "R01" in rule_ids_hit
    assert "R05" in rule_ids_hit
    assert "R09" in rule_ids_hit
    assert DIFF_TYPE_MISSING in res.actual_diff_types
    # M2-7:父类兼容 — primary_dx_code 字段会升级为 CALIBER_DX,
    # 只要实际类型是 CALIBER_MISMATCH 的子类即可
    assert any(
        d == DIFF_TYPE_CALIBER_MISMATCH or get_parent_type(d) == DIFF_TYPE_CALIBER_MISMATCH
        for d in res.actual_diff_types
    )


def test_field_all_missing_r10_fail(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_field_all_missing()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    r10_surg = [h for h in res.rule_hits if h.field_name == "surgery_code" and h.rule_id == "R10"]
    assert len(r10_surg) >= 1
    assert any(h.severity == SEVERITY_FAIL for h in r10_surg)


def test_field_single_missing_r10_warn(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_field_single_missing()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    r10 = [h for h in res.rule_hits if h.field_name == "rescue_count" and h.rule_id == "R10"]
    assert len(r10) == 1
    assert r10[0].severity == SEVERITY_WARN
    assert res.actual_worst_severity == SEVERITY_WARN


def test_surgery_empty_dx_unknown(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_surgery_empty_dx_unknown()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    r05 = next(h for h in res.rule_hits if h.field_name == "primary_dx_code" and h.rule_id == "R05")
    assert r05.severity == SEVERITY_FAIL
    r10_surg = [h for h in res.rule_hits if h.field_name == "surgery_code" and h.rule_id == "R10"]
    assert any(h.severity == SEVERITY_FAIL for h in r10_surg)


def test_days_non_integer_r03_fail(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_days_non_integer()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    r03 = next(h for h in res.rule_hits if h.field_name == "days" and h.rule_id == "R03")
    assert r03.severity == SEVERITY_FAIL
    # R04/R07 因 days 非整数触发 WARN
    r04 = next(h for h in res.rule_hits if h.field_name == "rescue_count" and h.rule_id == "R04")
    assert r04.severity == SEVERITY_WARN


def test_rescue_over_days_fails(engine: RuleEngine, aligner: FieldAligner) -> None:
    case = _case_rescue_over_days()
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    r04 = next(h for h in res.rule_hits if h.field_name == "rescue_count" and h.rule_id == "R04")
    assert r04.severity == SEVERITY_FAIL
    assert DIFF_TYPE_RANGE_OVERFLOW in res.actual_diff_types


# ---------------------------------------------------------------------------
# 3. run_all 覆盖率报告
# ---------------------------------------------------------------------------


def test_run_all_coverage_100_percent() -> None:
    """全部用例被命中规则(覆盖率 100%)。"""
    report = run_all()
    assert report.total_cases >= 10
    assert report.coverage_ratio == 1.0
    assert report.cases_hit_any_rule == report.total_cases


def test_run_all_worst_severity_match_100_percent() -> None:
    """worst_severity 期望命中率 100%(本套用例专门校准)。"""
    report = run_all()
    assert report.worst_severity_match_ratio == 1.0


def test_run_all_diff_types_match_100_percent() -> None:
    """diff_types 期望命中率 100%(本套用例专门校准)。"""
    report = run_all()
    assert report.diff_types_match_ratio == 1.0


def test_run_all_fail_warn_hit_100_percent() -> None:
    """FAIL/WARN 期望被触发命中率 100%。"""
    report = run_all()
    assert report.fail_warn_expected_hit_ratio == 1.0


def test_run_all_at_least_one_fail_case() -> None:
    """至少 1 个用例的 worst_severity = FAIL。"""
    report = run_all()
    fail_count = sum(1 for r in report.per_case if r.actual_worst_severity == SEVERITY_FAIL)
    assert fail_count >= 3


def test_run_all_at_least_one_warn_case() -> None:
    """至少 1 个用例的 worst_severity = WARN(字典版本冲突)。"""
    report = run_all()
    warn_count = sum(1 for r in report.per_case if r.actual_worst_severity == SEVERITY_WARN)
    assert warn_count >= 1


def test_run_all_at_least_one_pass_case() -> None:
    """至少 1 个用例的 worst_severity = PASS(happy path)。"""
    report = run_all()
    pass_count = sum(1 for r in report.per_case if r.actual_worst_severity == SEVERITY_PASS)
    assert pass_count >= 2


# ---------------------------------------------------------------------------
# 4. 自定义用例(用户扩展)
# ---------------------------------------------------------------------------


def test_custom_simple_case_passes(engine: RuleEngine, aligner: FieldAligner) -> None:
    """自定义用例:三方一致 + ICD 命中字典 → PASS。"""
    fields = {
        "adm_date": "2024-04-01",
        "dis_date": "2024-04-08",
        "primary_dx_code": "I10",  # 原发性高血压(在字典)
        "surgery_code": "39.61",
        "rescue_count": 0,
        "days": 7,
        "abx_days": 3,
    }
    case = BoundaryCase(
        name="custom_happy",
        description="用户自定义 happy path",
        inputs=CaseInputs(
            pdf={
                "inpatient_no": "<EXAMPLE_INP_NO>",
                "source_pdf_page": 1,
                **fields,
            },
            his={
                "inpatient_no": "<EXAMPLE_INP_NO>",
                "source_row_no": 1,
                **fields,
            },
            xml={
                "inpatient_no": "<EXAMPLE_INP_NO>",
                "source_xpath": "/Rec",
                **fields,
            },
        ),
        expected_rule_severities=[],
        expected_diff_types=[],
        expected_worst_severity=SEVERITY_PASS,
    )
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    assert res.actual_worst_severity == SEVERITY_PASS


def test_custom_case_with_expected_severities(engine: RuleEngine, aligner: FieldAligner) -> None:
    """自定义用例:期望 rule severity 逐条命中。"""
    fields = {
        "adm_date": "2024-04-01",
        "dis_date": "2024-04-08",
        "primary_dx_code": "ZZZ.999",
        "surgery_code": "39.61",  # 给一个有效的手术码,避免 R10 MISSING 干扰
        "rescue_count": 0,
        "days": 7,
        "abx_days": 5,
    }
    case = BoundaryCase(
        name="custom_dx_unknown",
        description="用户自定义 主诊断不在字典",
        inputs=CaseInputs(
            pdf={"inpatient_no": "<EXAMPLE_INP_NO>", **fields},
            his={"inpatient_no": "<EXAMPLE_INP_NO>", **fields},
            xml={"inpatient_no": "<EXAMPLE_INP_NO>", **fields},
        ),
        expected_rule_severities=[
            ExpectedRuleSeverity("primary_dx_code", "R05", SEVERITY_FAIL),
        ],
        expected_diff_types=[DIFF_TYPE_CALIBER_MISMATCH],
        expected_worst_severity=SEVERITY_FAIL,
    )
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    assert res.rule_severity_match is True
    assert res.diff_match is True
    assert res.worst_match is True


# ---------------------------------------------------------------------------
# 5. 数据结构契约
# ---------------------------------------------------------------------------


def test_case_inputs_default_inpatient_no_placeholder() -> None:
    """``CaseInputs`` 默认住院号是占位符(避免真号泄漏)。"""
    inp = CaseInputs(pdf={}, his={}, xml={})
    assert inp.inpatient_no == "<EXAMPLE_INP_NO>"


def test_expected_rule_severity_creation() -> None:
    exp = ExpectedRuleSeverity(
        field="inpatient_no",
        rule_id="R01",
        severity=SEVERITY_FAIL,
    )
    assert exp.field == "inpatient_no"
    assert exp.rule_id == "R01"
    assert exp.severity == SEVERITY_FAIL


def test_case_run_result_creation() -> None:
    res = CaseRunResult(
        name="test",
        description="test case",
        expected_worst_severity=SEVERITY_PASS,
        actual_worst_severity=SEVERITY_PASS,
        worst_match=True,
        expected_diff_types=[],
        actual_diff_types=[],
        diff_match=True,
        rule_hits=[],
        expected_rule_severities=[],
        rule_severity_match=True,
    )
    assert res.worst_match is True
    assert res.diff_match is True


def test_coverage_report_fields() -> None:
    """``CoverageReport`` 字段完整性。"""
    report = run_all()
    assert isinstance(report, CoverageReport)
    assert report.total_cases >= 10
    assert 0.0 <= report.coverage_ratio <= 1.0
    assert 0.0 <= report.worst_severity_match_ratio <= 1.0
    assert 0.0 <= report.diff_types_match_ratio <= 1.0
    assert 0.0 <= report.fail_warn_expected_hit_ratio <= 1.0
    assert len(report.per_case) == report.total_cases


# ---------------------------------------------------------------------------
# 6. 字典版本冲突独立验证
# ---------------------------------------------------------------------------


def test_dict_version_mismatch_only_on_conflict_fields(
    engine: RuleEngine, aligner: FieldAligner
) -> None:
    """字典版本冲突只标记 mismatch 字段;其他字段 PASS。"""
    fields = {
        "adm_date": "2024-03-01",
        "dis_date": "2024-03-08",
        "primary_dx_code": "I50.9",
        "surgery_code": "39.61",
        "rescue_count": 0,
        "days": 7,
        "abx_days": 5,
    }
    inputs = CaseInputs(
        pdf={**fields, "inpatient_no": "<EXAMPLE_INP_NO>"},
        his={**fields, "inpatient_no": "<EXAMPLE_INP_NO>"},
        xml={**fields, "inpatient_no": "<EXAMPLE_INP_NO>"},
        source_versions={
            "primary_dx_code": {"pdf": "2023", "his": "2023", "xml": "2023"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    case = BoundaryCase(
        name="custom_dict_conflict_dx_only",
        description="仅主诊断字典版本冲突",
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("primary_dx_code", "R08", SEVERITY_WARN),
            ExpectedRuleSeverity("surgery_code", "R08", SEVERITY_PASS),
        ],
        expected_diff_types=[DIFF_TYPE_CODE_VERSION_MISMATCH],
        expected_worst_severity=SEVERITY_WARN,
    )
    res = run_boundary_case(case, rule_engine=engine, aligner=aligner, loader=engine.loader)
    r08_dx = next(h for h in res.rule_hits if h.field_name == "primary_dx_code" and h.rule_id == "R08")
    assert r08_dx.severity == SEVERITY_WARN
    r08_surg = next(h for h in res.rule_hits if h.field_name == "surgery_code" and h.rule_id == "R08")
    assert r08_surg.severity == SEVERITY_PASS
    assert res.worst_match is True


# ---------------------------------------------------------------------------
# 7. 字典缺失 → 优雅降级
# ---------------------------------------------------------------------------


def test_run_all_with_no_loader_still_completes() -> None:
    """无字典加载器时,``run_all`` 仍能完成(降级为 WARN)。"""
    aligner = FieldAligner()
    empty_engine = RuleEngine(loader=None)
    report = run_all(rule_engine=empty_engine, aligner=aligner, loader=None)
    assert report.total_cases >= 10
    # 无字典时 happy path 会因 R08 退化为 WARN
    happy_result = next(r for r in report.per_case if r.name == "BC00_happy_path")
    assert happy_result.actual_worst_severity == SEVERITY_WARN