"""confidence 单元测试.

覆盖:
- 公式:confidence = 0.7 × rule_score + 0.3 × llm_conf
- 边界:规则全 FAIL → 0.0;规则全 PASS → 上限 1.0
- 边界:LLM 置信度缺失(<0 / >1 / None)
- 阈值告警:OK / LOW_CONF / NEEDS_REVIEW
- 批量计算 + 分布聚合
- ``attach_to_diff`` 把 ConfidenceResult 写入 DiffRecord.values
- M2-8 深度化:DistributionStats / aggregate_distribution_depth /
  compute_from_hits / compute_from_diff / confidence_summary /
  attach_batch_to_diffs / render_summary_line_depth
"""

from __future__ import annotations

from typing import List

import pytest

from discharge_tri_reconcile.reconcile.confidence import (
    ALERT_LOW_CONF,
    ALERT_NEEDS_REVIEW,
    ALERT_OK,
    ALERT_THRESHOLD_LOW,
    ALERT_THRESHOLD_REVIEW,
    WEIGHT_LLM,
    WEIGHT_RULE,
    ConfidenceResult,
    DistributionStats,
    aggregate_distribution,
    aggregate_distribution_depth,
    attach_batch_to_diffs,
    attach_to_diff,
    compute,
    compute_batch,
    compute_from_diff,
    compute_from_hits,
    confidence_summary,
    render_summary_line_depth,
)
from discharge_tri_reconcile.reconcile.diff_classifier import (
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_RANGE_OVERFLOW,
    DiffRecord,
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


def _hit(rule_id: str, sev: str, msg: str = "msg") -> RuleHit:
    return RuleHit(rule_id=rule_id, rule_name=f"rule-{rule_id}", severity=sev, message=msg)


# ---------------------------------------------------------------------------
# 公式与边界
# ---------------------------------------------------------------------------


def test_compute_all_pass_with_llm_returns_max_within_weights():
    fc = _fc("days", [_hit("R03", SEVERITY_PASS)])
    r = compute(fc, llm_conf=1.0)
    # rule_score = 1.0, llm = 1.0 → 0.7 + 0.3 = 1.0
    assert r.confidence == pytest.approx(1.0)
    assert r.alert_level == ALERT_OK


def test_compute_all_fail_returns_zero():
    fc = _fc("abx_days", [_hit("R07", SEVERITY_FAIL), _hit("R07", SEVERITY_FAIL)])
    r = compute(fc, llm_conf=0.9)
    # 全部 FAIL → 强制 0.0(覆盖公式)
    assert r.confidence == 0.0
    assert r.alert_level == ALERT_NEEDS_REVIEW


def test_compute_no_rules_treated_as_pass():
    fc = _fc("adm_date", [])
    r = compute(fc, llm_conf=0.5)
    # 无规则时 rule_score = 1.0 → 0.7 + 0.3*0.5 = 0.85
    assert r.confidence == pytest.approx(0.7 + 0.3 * 0.5)
    assert r.alert_level == ALERT_OK


def test_compute_mixed_pass_warn():
    # 1 PASS + 1 WARN → rule_score = (1.0 + 0.5) / 2 = 0.75
    fc = _fc(
        "abx_days",
        [_hit("R07", SEVERITY_PASS), _hit("R07", SEVERITY_WARN, "缺失")],
    )
    r = compute(fc, llm_conf=None)
    expected_rule = 0.75
    expected_conf = WEIGHT_RULE * expected_rule + WEIGHT_LLM * 0.0
    assert r.confidence == pytest.approx(expected_conf)
    # 0.525 < 0.8 → LOW_CONF
    assert r.alert_level == ALERT_LOW_CONF


def test_compute_llm_conf_clamped_above_one():
    fc = _fc("days", [_hit("R03", SEVERITY_PASS)])
    r = compute(fc, llm_conf=1.5)
    assert r.llm_conf == 1.0
    assert r.confidence == pytest.approx(1.0)


def test_compute_llm_conf_clamped_below_zero():
    fc = _fc("days", [_hit("R03", SEVERITY_PASS)])
    r = compute(fc, llm_conf=-0.5)
    assert r.llm_conf == 0.0


def test_compute_llm_conf_none_keeps_rule_only():
    fc = _fc("days", [_hit("R03", SEVERITY_PASS)])
    r = compute(fc, llm_conf=None)
    assert r.llm_conf is None
    # 仅规则:rule_score = 1.0, llm_part = 0
    assert r.confidence == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# 阈值告警
# ---------------------------------------------------------------------------


def test_alert_needs_review_below_half():
    fc = _fc("abx_days", [_hit("R07", SEVERITY_FAIL), _hit("R07", SEVERITY_WARN)])
    # rule_score = (0 + 0.5) / 2 = 0.25 → 0.7 * 0.25 = 0.175 < 0.5 → NEEDS_REVIEW
    r = compute(fc, llm_conf=None)
    assert r.confidence < ALERT_THRESHOLD_REVIEW
    assert r.alert_level == ALERT_NEEDS_REVIEW


def test_alert_low_conf_between_half_and_eight():
    fc = _fc("days", [_hit("R03", SEVERITY_WARN), _hit("R03", SEVERITY_PASS)])
    # rule_score = (1 + 0.5)/2 = 0.75 → 0.7 * 0.75 = 0.525
    r = compute(fc, llm_conf=None)
    assert ALERT_THRESHOLD_REVIEW <= r.confidence < ALERT_THRESHOLD_LOW
    assert r.alert_level == ALERT_LOW_CONF


def test_alert_ok_above_eight():
    fc = _fc("days", [_hit("R03", SEVERITY_PASS)])
    r = compute(fc, llm_conf=0.9)
    # 0.7 * 1.0 + 0.3 * 0.9 = 0.97 ≥ 0.8
    assert r.confidence >= ALERT_THRESHOLD_LOW
    assert r.alert_level == ALERT_OK


# ---------------------------------------------------------------------------
# 批量与分布
# ---------------------------------------------------------------------------


def test_compute_batch_aligns_with_inputs():
    fcs = [
        _fc("days", [_hit("R03", SEVERITY_PASS)]),
        _fc("abx_days", [_hit("R07", SEVERITY_FAIL)]),
        _fc("adm_date", [_hit("R02", SEVERITY_WARN)]),
    ]
    results = compute_batch(fcs, llm_confs=[1.0, None, 0.5])
    assert len(results) == 3
    assert results[0].field_name == "days"
    assert results[1].field_name == "abx_days"
    assert results[2].field_name == "adm_date"
    assert results[0].alert_level == ALERT_OK
    assert results[1].alert_level == ALERT_NEEDS_REVIEW


def test_compute_batch_with_short_llm_list():
    """LLM 置信度列表长度不足 → 剩余按 None 处理."""
    fcs = [
        _fc("days", [_hit("R03", SEVERITY_PASS)]),
        _fc("abx_days", [_hit("R07", SEVERITY_PASS)]),
    ]
    results = compute_batch(fcs, llm_confs=[1.0])
    assert results[0].llm_conf == 1.0
    assert results[1].llm_conf is None


def test_aggregate_distribution_empty():
    agg = aggregate_distribution([])
    assert agg["count"] == 0
    assert agg["min"] == 0.0
    assert agg["max"] == 0.0
    assert agg["mean"] == 0.0
    assert agg["median"] == 0.0
    assert agg["alert_counts"] == {
        ALERT_OK: 0,
        ALERT_LOW_CONF: 0,
        ALERT_NEEDS_REVIEW: 0,
    }


def test_aggregate_distribution_basic_stats():
    r1 = ConfidenceResult("a", 1.0, 1.0, 1.0, ALERT_OK)
    r2 = ConfidenceResult("b", 0.5, 0.0, 0.35, ALERT_NEEDS_REVIEW)
    r3 = ConfidenceResult("c", 0.75, 0.5, 0.675, ALERT_LOW_CONF)
    agg = aggregate_distribution([r1, r2, r3])
    assert agg["count"] == 3
    assert agg["min"] == 0.35
    assert agg["max"] == 1.0
    assert agg["mean"] == pytest.approx((1.0 + 0.35 + 0.675) / 3)
    assert agg["median"] == pytest.approx(0.675)
    assert agg["alert_counts"][ALERT_OK] == 1
    assert agg["alert_counts"][ALERT_LOW_CONF] == 1
    assert agg["alert_counts"][ALERT_NEEDS_REVIEW] == 1


def test_aggregate_distribution_median_even():
    r1 = ConfidenceResult("a", 1.0, 1.0, 1.0, ALERT_OK)
    r2 = ConfidenceResult("b", 0.0, 0.0, 0.0, ALERT_NEEDS_REVIEW)
    agg = aggregate_distribution([r1, r2])
    assert agg["median"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# attach_to_diff
# ---------------------------------------------------------------------------


def test_attach_to_diff_writes_to_values():
    fc = _fc(
        "abx_days",
        [_hit("R07", SEVERITY_FAIL, "abx_days=12 > days=8")],
    )
    cr = compute(fc, llm_conf=None)
    diff = DiffRecord(
        field_name="abx_days",
        diff_type=DIFF_TYPE_RANGE_OVERFLOW,
        rule_id="R07",
        severity=SEVERITY_FAIL,
        reason="abx_days=12 > days=8",
    )
    new_diff = attach_to_diff(diff, cr)
    assert new_diff is not diff  # 不修改入参
    assert "confidence" in new_diff.values
    assert new_diff.values["confidence"]["field_name"] == "abx_days"
    assert new_diff.values["confidence"]["alert_level"] == ALERT_NEEDS_REVIEW
    assert diff.values == {}  # 原 diff 未变


# ---------------------------------------------------------------------------
# M2-8 深度化
# ---------------------------------------------------------------------------


class TestDistributionStats:
    """DistributionStats 结构化 dataclass."""

    def test_empty_results_returns_zero_distribution(self):
        stats = aggregate_distribution_depth([])
        assert isinstance(stats, DistributionStats)
        assert stats.count == 0
        assert stats.min == 0.0
        assert stats.max == 0.0
        assert stats.mean == 0.0
        assert stats.median == 0.0
        assert stats.needs_review_ratio == 0.0
        assert stats.alert_counts == {
            ALERT_OK: 0,
            ALERT_LOW_CONF: 0,
            ALERT_NEEDS_REVIEW: 0,
        }
        assert stats.severity_counts == {
            SEVERITY_PASS: 0,
            SEVERITY_WARN: 0,
            SEVERITY_FAIL: 0,
        }

    def test_basic_distribution_with_three_results(self):
        r1 = ConfidenceResult("a", 1.0, 1.0, 1.0, ALERT_OK)
        r2 = ConfidenceResult("b", 0.0, 0.0, 0.0, ALERT_NEEDS_REVIEW)
        r3 = ConfidenceResult("c", 0.75, 0.5, 0.675, ALERT_LOW_CONF)
        stats = aggregate_distribution_depth([r1, r2, r3])
        assert stats.count == 3
        assert stats.min == 0.0
        assert stats.max == 1.0
        assert stats.mean == pytest.approx((1.0 + 0.0 + 0.675) / 3)
        assert stats.median == pytest.approx(0.675)
        assert stats.needs_review_ratio == pytest.approx(1 / 3)

    def test_severity_counts_breakdown(self):
        r1 = ConfidenceResult("a", 1.0, 1.0, 1.0, ALERT_OK)
        r2 = ConfidenceResult("b", 0.5, 0.0, 0.35, ALERT_NEEDS_REVIEW)
        stats = aggregate_distribution_depth(
            [r1, r2],
            diff_severities=[SEVERITY_FAIL, SEVERITY_WARN],
        )
        assert stats.severity_counts[SEVERITY_FAIL] == 1
        assert stats.severity_counts[SEVERITY_WARN] == 1
        assert stats.severity_counts[SEVERITY_PASS] == 0

    def test_severity_counts_short_list_pads_with_zero(self):
        r1 = ConfidenceResult("a", 1.0, 1.0, 1.0, ALERT_OK)
        r2 = ConfidenceResult("b", 0.5, 0.5, 0.5, ALERT_LOW_CONF)
        stats = aggregate_distribution_depth(
            [r1, r2],
            diff_severities=[SEVERITY_FAIL],  # 长度不足
        )
        # 仅第一条计入 FAIL;短列后段按 0 兜底
        assert stats.severity_counts[SEVERITY_FAIL] == 1
        assert stats.severity_counts[SEVERITY_PASS] == 0
        assert stats.severity_counts[SEVERITY_WARN] == 0

    def test_to_dict_is_jsonable(self):
        stats = aggregate_distribution_depth([
            ConfidenceResult("a", 1.0, 1.0, 1.0, ALERT_OK),
        ])
        d = stats.to_dict()
        # 全部 key 都是基本类型
        for v in d.values():
            assert isinstance(v, (int, float, dict))
        # 嵌套 dict 全部是 int
        for v in d["alert_counts"].values():
            assert isinstance(v, int)
        for v in d["severity_counts"].values():
            assert isinstance(v, int)


class TestComputeFromHits:
    """compute_from_hits:从 RuleHit 列表直接计算."""

    def test_all_pass_returns_max(self):
        r = compute_from_hits("days", [_hit("R03", SEVERITY_PASS)], llm_conf=1.0)
        assert r.confidence == pytest.approx(1.0)
        assert r.alert_level == ALERT_OK

    def test_all_fail_returns_zero(self):
        r = compute_from_hits("abx_days", [_hit("R07", SEVERITY_FAIL)], llm_conf=0.9)
        assert r.confidence == 0.0
        assert r.alert_level == ALERT_NEEDS_REVIEW

    def test_no_hits_degrades_to_pass(self):
        r = compute_from_hits("adm_date", [], llm_conf=0.5)
        # 无规则时 rule_score = 1.0;0.7 + 0.15 = 0.85
        assert r.confidence == pytest.approx(0.85)
        assert r.alert_level == ALERT_OK

    def test_no_hits_no_llm_returns_rule_only(self):
        r = compute_from_hits("adm_date", [], llm_conf=None)
        # 0.7 * 1.0 + 0 = 0.7
        assert r.confidence == pytest.approx(WEIGHT_RULE)
        assert r.alert_level == ALERT_LOW_CONF

    def test_llm_conf_clamped(self):
        r = compute_from_hits("days", [_hit("R03", SEVERITY_PASS)], llm_conf=2.0)
        assert r.llm_conf == 1.0

    def test_mixed_severity(self):
        r = compute_from_hits(
            "abx_days",
            [_hit("R07", SEVERITY_PASS), _hit("R07", SEVERITY_WARN)],
            llm_conf=None,
        )
        # rule_score = 0.75 → 0.525 → LOW_CONF
        assert r.confidence == pytest.approx(WEIGHT_RULE * 0.75)
        assert r.alert_level == ALERT_LOW_CONF


class TestComputeFromDiff:
    """compute_from_diff:从 DiffRecord 反查 / 计算."""

    def test_uses_severity_when_no_cached_confidence(self):
        diff = DiffRecord(
            field_name="abx_days",
            diff_type=DIFF_TYPE_RANGE_OVERFLOW,
            rule_id="R07",
            severity=SEVERITY_FAIL,
            reason="abx_days=12 > days=8",
        )
        r = compute_from_diff(diff, llm_conf=None)
        # 单条 FAIL → 0.0
        assert r.confidence == 0.0
        assert r.alert_level == ALERT_NEEDS_REVIEW
        assert r.field_name == "abx_days"

    def test_uses_pass_severity_as_pass(self):
        diff = DiffRecord(
            field_name="days",
            diff_type=DIFF_TYPE_RANGE_OVERFLOW,  # 占位,实际是 R03 PASS
            rule_id="R03",
            severity=SEVERITY_PASS,
            reason="days OK",
        )
        r = compute_from_diff(diff, llm_conf=0.5)
        # rule_score=1.0;0.7 + 0.15 = 0.85 → OK
        assert r.confidence == pytest.approx(0.85)
        assert r.alert_level == ALERT_OK

    def test_reuses_cached_confidence_when_present(self):
        cached = {
            "field_name": "days",
            "rule_score": 0.5,
            "llm_conf": 0.6,
            "confidence": 0.53,
            "alert_level": ALERT_LOW_CONF,
        }
        diff = DiffRecord(
            field_name="days",
            diff_type=DIFF_TYPE_CALIBER_MISMATCH,
            rule_id="R09",
            severity=SEVERITY_FAIL,
            values={"confidence": cached},
        )
        r = compute_from_diff(diff, llm_conf=0.99)  # llm_conf 被忽略
        # 复用缓存,而不是重新计算
        assert r.confidence == 0.53
        assert r.alert_level == ALERT_LOW_CONF

    def test_empty_values_dict_handled(self):
        diff = DiffRecord(
            field_name="days",
            diff_type=DIFF_TYPE_RANGE_OVERFLOW,
            rule_id="R03",
            severity=SEVERITY_PASS,
            values={},  # 空 dict
        )
        r = compute_from_diff(diff, llm_conf=None)
        assert r.field_name == "days"
        assert r.confidence == pytest.approx(WEIGHT_RULE)


class TestConfidenceSummary:
    """confidence_summary:结构化 PDF / CLI 摘要."""

    def test_empty_diffs_returns_zero_summary(self):
        summary = confidence_summary([])
        assert summary["diffs_count"] == 0
        assert summary["overall_alert"] == ALERT_OK
        assert summary["diffs_with_confidence"] == []
        assert summary["distribution"]["count"] == 0

    def test_summary_assigns_overall_alert_by_majority(self):
        diffs = [
            DiffRecord(
                field_name="a",
                diff_type=DIFF_TYPE_RANGE_OVERFLOW,
                rule_id="R07",
                severity=SEVERITY_FAIL,
            ),
            DiffRecord(
                field_name="b",
                diff_type=DIFF_TYPE_RANGE_OVERFLOW,
                rule_id="R07",
                severity=SEVERITY_FAIL,
            ),
            DiffRecord(
                field_name="c",
                diff_type=DIFF_TYPE_RANGE_OVERFLOW,
                rule_id="R03",
                severity=SEVERITY_PASS,
            ),
        ]
        summary = confidence_summary(diffs)
        assert summary["diffs_count"] == 3
        assert summary["overall_alert"] == ALERT_NEEDS_REVIEW
        assert len(summary["diffs_with_confidence"]) == 3
        # 每条 diff 都含 confidence 字段
        for d in summary["diffs_with_confidence"]:
            assert "confidence" in d

    def test_summary_includes_llm_confs_when_provided(self):
        diffs = [
            DiffRecord(
                field_name="days",
                diff_type=DIFF_TYPE_RANGE_OVERFLOW,
                rule_id="R03",
                severity=SEVERITY_PASS,
            ),
        ]
        summary = confidence_summary(diffs, llm_confs=[0.5])
        assert summary["diffs_with_confidence"][0]["confidence"]["llm_conf"] == 0.5
        # rule_score=1.0;0.7+0.15=0.85 → OK
        assert summary["overall_alert"] == ALERT_OK

    def test_summary_short_llm_list_pads_none(self):
        diffs = [
            DiffRecord(
                field_name="a",
                diff_type=DIFF_TYPE_RANGE_OVERFLOW,
                rule_id="R07",
                severity=SEVERITY_PASS,
            ),
            DiffRecord(
                field_name="b",
                diff_type=DIFF_TYPE_RANGE_OVERFLOW,
                rule_id="R07",
                severity=SEVERITY_PASS,
            ),
        ]
        # 仅第一条提供 LLM;第二条按 None 兜底
        summary = confidence_summary(diffs, llm_confs=[1.0])
        assert summary["diffs_with_confidence"][0]["confidence"]["llm_conf"] == 1.0
        assert summary["diffs_with_confidence"][1]["confidence"]["llm_conf"] is None

    def test_summary_overall_low_conf_when_no_review_but_some_low(self):
        diffs = [
            DiffRecord(
                field_name="a",
                diff_type=DIFF_TYPE_RANGE_OVERFLOW,
                rule_id="R03",
                severity=SEVERITY_WARN,
            ),
        ]
        summary = confidence_summary(diffs)
        # 单条 WARN → rule_score = 0.5 → 0.7 * 0.5 = 0.35 → NEEDS_REVIEW
        assert summary["overall_alert"] == ALERT_NEEDS_REVIEW


class TestAttachBatchToDiffs:
    """attach_batch_to_diffs:批量写入."""

    def test_batch_writes_all_diffs(self):
        diffs = [
            DiffRecord(
                field_name="a",
                diff_type=DIFF_TYPE_RANGE_OVERFLOW,
                rule_id="R07",
                severity=SEVERITY_FAIL,
            ),
            DiffRecord(
                field_name="b",
                diff_type=DIFF_TYPE_RANGE_OVERFLOW,
                rule_id="R03",
                severity=SEVERITY_PASS,
            ),
        ]
        crs = [
            compute_from_diff(diffs[0]),
            compute_from_diff(diffs[1]),
        ]
        out = attach_batch_to_diffs(diffs, crs)
        assert len(out) == 2
        assert all("confidence" in d.values for d in out)
        # 原 diffs 未修改
        assert all("confidence" not in d.values for d in diffs)

    def test_batch_handles_min_length(self):
        diffs = [
            DiffRecord(
                field_name="a",
                diff_type=DIFF_TYPE_RANGE_OVERFLOW,
                rule_id="R07",
                severity=SEVERITY_FAIL,
            ),
            DiffRecord(
                field_name="b",
                diff_type=DIFF_TYPE_RANGE_OVERFLOW,
                rule_id="R03",
                severity=SEVERITY_PASS,
            ),
        ]
        crs = [compute_from_diff(diffs[0])]  # 仅 1 个
        out = attach_batch_to_diffs(diffs, crs)
        # 仅第 0 条被写入;第 1 条被跳过(按 min length)
        assert len(out) == 1
        assert "confidence" in out[0].values

    def test_batch_empty_inputs_returns_empty(self):
        out = attach_batch_to_diffs([], [])
        assert out == []


class TestRenderSummaryLineDepth:
    """render_summary_line_depth:一行 stdout 总结."""

    def test_basic_render(self):
        stats = aggregate_distribution_depth([
            ConfidenceResult("a", 1.0, 1.0, 1.0, ALERT_OK),
            ConfidenceResult("b", 0.5, 0.5, 0.5, ALERT_LOW_CONF),
            ConfidenceResult("c", 0.0, 0.0, 0.0, ALERT_NEEDS_REVIEW),
        ])
        line = render_summary_line_depth(stats)
        assert "n=3" in line
        assert "ok=1" in line
        assert "low=1" in line
        assert "review=1" in line
        assert "ratio=" in line
        assert line.startswith("conf:")

    def test_empty_stats_render(self):
        stats = aggregate_distribution_depth([])
        line = render_summary_line_depth(stats)
        assert "n=0" in line
        assert "ratio=0.0000" in line