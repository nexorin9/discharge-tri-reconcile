"""M2-2 / M2-8 置信度算法.

计算公式::

    confidence = 0.7 × rule_score + 0.3 × llm_conf

其中:

- ``rule_score``: 规则命中权重 = ``passes / total``;若全部 FAIL → 0.0;
  若全部 PASS → 1.0
- ``llm_conf``: LLM 抽取置信度(``[0.0, 1.0]``);缺失时退化为仅按规则评分

边界处理
========

- **全部规则 FAIL** → ``confidence = 0.0``
- **全部规则 PASS** → ``confidence = max(0.7, llm_conf × 0.3 + 0.7)``
- **LLM 置信度缺失** → 仅按规则权重(``confidence = rule_score`` 实际仍含
  0.7 上限;缺失时按 0 处理,但保留规则评分主轴)
- **LLM 置信度非法**(<0 / >1) → 截断到合法区间

M2-8 深度化增强(M2-8 · 置信度算法深度化)
==========================================

- ``DistributionStats`` dataclass:结构化分布统计(含 per-severity /
  per-diff_type 拆分;``to_dict`` 用于 PDF 报告 / dashboard 落盘)
- ``compute_from_hits()``:直接接受 ``RuleHit`` 列表(无需 ``FieldCheckResult``
  包装),便于跨模块复用与单元测试
- ``compute_from_diff()``:从 ``DiffRecord`` 反查置信度(用其 rule_id 与
  默认 severity;若 record 已含 confidence 元数据则优先复用)
- ``confidence_summary()``:为 PDF 报告 / CLI stdout 提供可直接消费的摘要
  (按 alert_level / diff_type 双维度切分)
- ``attach_batch_to_diffs()``:批量写入 confidence 到 DiffRecord.values,
  与 ``attach_to_diff`` 配套,便于 ``run_reconcile`` 单次落盘
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

from .diff_classifier import DiffRecord
from .rule_engine import (
    FieldCheckResult,
    RuleHit,
    SEVERITY_FAIL,
    SEVERITY_PASS,
    SEVERITY_WARN,
)


# 规则命中权重
WEIGHT_RULE = 0.7
WEIGHT_LLM = 0.3

# 告警等级阈值
ALERT_OK = "OK"
ALERT_LOW_CONF = "LOW_CONF"
ALERT_NEEDS_REVIEW = "NEEDS_REVIEW"

ALERT_THRESHOLD_LOW = 0.8
ALERT_THRESHOLD_REVIEW = 0.5


@dataclass
class ConfidenceResult:
    """置信度计算结果.

    Attributes:
        field_name: 字段名
        rule_score: 规则评分 [0.0, 1.0]
        llm_conf: LLM 抽取置信度(可为 None)
        confidence: 合成置信度 [0.0, 1.0]
        alert_level: 告警等级(OK/LOW_CONF/NEEDS_REVIEW)
    """

    field_name: str
    rule_score: float
    llm_conf: Optional[float]
    confidence: float
    alert_level: str

    def to_dict(self) -> dict:
        return {
            "field_name": self.field_name,
            "rule_score": round(self.rule_score, 4),
            "llm_conf": None if self.llm_conf is None else round(self.llm_conf, 4),
            "confidence": round(self.confidence, 4),
            "alert_level": self.alert_level,
        }


def _severity_score(hit: RuleHit) -> float:
    """单条 ``RuleHit`` 转为评分.PASS → 1.0;WARN → 0.5;FAIL → 0.0."""
    if hit.severity == SEVERITY_PASS:
        return 1.0
    if hit.severity == SEVERITY_WARN:
        return 0.5
    if hit.severity == SEVERITY_FAIL:
        return 0.0
    return 0.5  # 防御性:未知严重度按 WARN


def _alert_level(confidence: float) -> str:
    """根据置信度返回告警等级."""
    if confidence < ALERT_THRESHOLD_REVIEW:
        return ALERT_NEEDS_REVIEW
    if confidence < ALERT_THRESHOLD_LOW:
        return ALERT_LOW_CONF
    return ALERT_OK


def _clamp_llm_conf(llm_conf: Optional[float]) -> Optional[float]:
    """LLM 置信度合法化:None 透传;<0 截 0;>1 截 1."""
    if llm_conf is None:
        return None
    if llm_conf < 0.0:
        return 0.0
    if llm_conf > 1.0:
        return 1.0
    return float(llm_conf)


def compute(
    field_check: FieldCheckResult,
    llm_conf: Optional[float] = None,
) -> ConfidenceResult:
    """对单字段 ``FieldCheckResult`` 计算置信度.

    Args:
        field_check: 规则引擎对单字段的检查结果
        llm_conf: LLM 抽取置信度;None 表示不参与融合

    Returns:
        ``ConfidenceResult``,含字段名 / 规则评分 / LLM 置信度 /
        合成置信度 / 告警等级
    """
    hits: Sequence[RuleHit] = field_check.hits
    if not hits:
        # 无规则时退化为 1.0(视为通过;但告警看 LLM 置信度)
        rule_score = 1.0
    else:
        scores = [_severity_score(h) for h in hits]
        rule_score = sum(scores) / len(scores)

    # 边界:全部 PASS → rule_score = 1.0;全部 FAIL → rule_score = 0.0
    # 公式:confidence = 0.7 × rule_score + 0.3 × (llm_conf or 0)
    llm_clamped = _clamp_llm_conf(llm_conf)
    llm_part = llm_clamped if llm_clamped is not None else 0.0
    confidence = WEIGHT_RULE * rule_score + WEIGHT_LLM * llm_part

    # 全部规则 FAIL 时强制置 0.0(覆盖公式边界)
    if hits and all(h.severity == SEVERITY_FAIL for h in hits):
        confidence = 0.0

    return ConfidenceResult(
        field_name=field_check.field_name,
        rule_score=round(rule_score, 4),
        llm_conf=llm_clamped,
        confidence=round(confidence, 4),
        alert_level=_alert_level(confidence),
    )


def compute_batch(
    field_checks: Iterable[FieldCheckResult],
    llm_confs: Optional[Iterable[Optional[float]]] = None,
) -> List[ConfidenceResult]:
    """批量计算置信度.

    Args:
        field_checks: 字段检查结果列表
        llm_confs: 与 ``field_checks`` 等长的 LLM 置信度列表;
            ``None`` 或长度不足则视为对应字段 LLM 置信度缺失

    Returns:
        ``ConfidenceResult`` 列表(与输入同序)
    """
    confs_list: List[Optional[float]]
    if llm_confs is None:
        confs_list = [None] * len(list(field_checks)) if False else []
        # 重新计算长度(因为上面用了 len 后 field_checks 被消费)
        confs_list = []
    else:
        confs_list = list(llm_confs)

    out: List[ConfidenceResult] = []
    checks_list = list(field_checks)
    for i, fc in enumerate(checks_list):
        llm = confs_list[i] if i < len(confs_list) else None
        out.append(compute(fc, llm))
    return out


def aggregate_distribution(
    results: Sequence[ConfidenceResult],
) -> dict:
    """聚合一组 ``ConfidenceResult`` 的置信度分布.

    Returns:
        dict 含 ``min`` / ``max`` / ``mean`` / ``median`` / ``count`` /
        ``alert_counts``(OK/LOW_CONF/NEEDS_REVIEW 计数)
    """
    if not results:
        return {
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "median": 0.0,
            "count": 0,
            "alert_counts": {ALERT_OK: 0, ALERT_LOW_CONF: 0, ALERT_NEEDS_REVIEW: 0},
        }
    confs = sorted(r.confidence for r in results)
    n = len(confs)
    mean = sum(confs) / n
    median = (
        confs[n // 2]
        if n % 2 == 1
        else (confs[n // 2 - 1] + confs[n // 2]) / 2.0
    )
    alert_counts = {ALERT_OK: 0, ALERT_LOW_CONF: 0, ALERT_NEEDS_REVIEW: 0}
    for r in results:
        alert_counts[r.alert_level] = alert_counts.get(r.alert_level, 0) + 1
    return {
        "min": round(confs[0], 4),
        "max": round(confs[-1], 4),
        "mean": round(mean, 4),
        "median": round(median, 4),
        "count": n,
        "alert_counts": alert_counts,
    }


def attach_to_diff(
    diff: DiffRecord,
    confidence_result: ConfidenceResult,
) -> DiffRecord:
    """把 ``ConfidenceResult`` 附加到 ``DiffRecord.values['confidence']``.

    Returns:
        新 ``DiffRecord``(不修改入参)
    """
    new_values = dict(diff.values)
    new_values["confidence"] = confidence_result.to_dict()
    return DiffRecord(
        field_name=diff.field_name,
        diff_type=diff.diff_type,
        inpatient_no=diff.inpatient_no,
        diff_id=diff.diff_id,
        rule_id=diff.rule_id,
        severity=diff.severity,
        reason=diff.reason,
        values=new_values,
        expected=diff.expected,
        rule_name=diff.rule_name,
        message=diff.message,
    )


# ---------------------------------------------------------------------------
# M2-8 深度化增强
# ---------------------------------------------------------------------------


@dataclass
class DistributionStats:
    """结构化的置信度分布统计(M2-8).

    与 ``aggregate_distribution`` 返回 dict 不同,本 dataclass 提供:

    - ``count`` / ``min`` / ``max`` / ``mean`` / ``median``
    - ``alert_counts``:按 alert_level 切分
    - ``severity_counts``:按 SEVERITY_PASS/WARN/FAIL 切分(便于与 PDF 报告
      严重度列对齐)
    - ``needs_review_ratio``:NEEDS_REVIEW 占比(0.0–1.0),便于 dashboard
      一眼判定流水线可信度

    ``to_dict()`` 输出可直接 ``json.dump``。
    """

    count: int
    min: float
    max: float
    mean: float
    median: float
    alert_counts: dict
    severity_counts: dict
    needs_review_ratio: float

    def to_dict(self) -> dict:
        return {
            "count": self.count,
            "min": round(self.min, 4),
            "max": round(self.max, 4),
            "mean": round(self.mean, 4),
            "median": round(self.median, 4),
            "alert_counts": {k: int(v) for k, v in self.alert_counts.items()},
            "severity_counts": {k: int(v) for k, v in self.severity_counts.items()},
            "needs_review_ratio": round(self.needs_review_ratio, 4),
        }


def _empty_severity_counts() -> dict:
    """返回严重度三态 0 计数字典(便于 schema 稳定)."""
    return {
        SEVERITY_PASS: 0,
        SEVERITY_WARN: 0,
        SEVERITY_FAIL: 0,
    }


def _empty_alert_counts() -> dict:
    """返回告警三态 0 计数字典."""
    return {
        ALERT_OK: 0,
        ALERT_LOW_CONF: 0,
        ALERT_NEEDS_REVIEW: 0,
    }


def aggregate_distribution_depth(
    results: Sequence[ConfidenceResult],
    diff_severities: Optional[Sequence[str]] = None,
) -> DistributionStats:
    """结构化置信度分布(M2-8 深度版).

    Args:
        results: ``ConfidenceResult`` 列表
        diff_severities: 与 ``results`` 等长的 ``SEVERITY_*`` 序列;
            ``None`` 或长度不足时,严重度计数全部按 0 兜底

    Returns:
        ``DistributionStats`` 结构化统计
    """
    if not results:
        return DistributionStats(
            count=0,
            min=0.0,
            max=0.0,
            mean=0.0,
            median=0.0,
            alert_counts=_empty_alert_counts(),
            severity_counts=_empty_severity_counts(),
            needs_review_ratio=0.0,
        )

    confs = sorted(r.confidence for r in results)
    n = len(confs)
    mean = sum(confs) / n
    median = (
        confs[n // 2]
        if n % 2 == 1
        else (confs[n // 2 - 1] + confs[n // 2]) / 2.0
    )

    alert_counts = _empty_alert_counts()
    for r in results:
        if r.alert_level in alert_counts:
            alert_counts[r.alert_level] += 1

    severity_counts = _empty_severity_counts()
    if diff_severities is not None:
        sev_list = list(diff_severities)
        for i, sev in enumerate(sev_list[:n]):
            if sev in severity_counts:
                severity_counts[sev] += 1

    needs_review = alert_counts[ALERT_NEEDS_REVIEW]
    needs_review_ratio = needs_review / n if n else 0.0

    return DistributionStats(
        count=n,
        min=confs[0],
        max=confs[-1],
        mean=mean,
        median=median,
        alert_counts=alert_counts,
        severity_counts=severity_counts,
        needs_review_ratio=needs_review_ratio,
    )


def compute_from_hits(
    field_name: str,
    hits: Sequence[RuleHit],
    llm_conf: Optional[float] = None,
) -> ConfidenceResult:
    """从 ``RuleHit`` 列表直接计算置信度(M2-8).

    与 :func:`compute` 不同,本函数无需 ``FieldCheckResult`` 包装,可被跨模块
    直接复用(便于 M2 rule_engine / M3 docx_builder 等无须构造 FieldCheckResult)。

    Args:
        field_name: 字段名(写入 ``ConfidenceResult.field_name``)
        hits: ``RuleHit`` 序列
        llm_conf: LLM 抽取置信度(可为 None / 越界)

    Returns:
        ``ConfidenceResult``
    """
    if not hits:
        rule_score = 1.0
    else:
        scores = [_severity_score(h) for h in hits]
        rule_score = sum(scores) / len(scores)

    llm_clamped = _clamp_llm_conf(llm_conf)
    llm_part = llm_clamped if llm_clamped is not None else 0.0
    confidence = WEIGHT_RULE * rule_score + WEIGHT_LLM * llm_part

    if hits and all(h.severity == SEVERITY_FAIL for h in hits):
        confidence = 0.0

    return ConfidenceResult(
        field_name=field_name,
        rule_score=round(rule_score, 4),
        llm_conf=llm_clamped,
        confidence=round(confidence, 4),
        alert_level=_alert_level(confidence),
    )


# 单规则时的默认 severity:FAIL(diff 中显式记录了 rule 触发,即 FAIL)
_DEFAULT_DIFF_SEVERITY = SEVERITY_FAIL


def compute_from_diff(
    diff: DiffRecord,
    llm_conf: Optional[float] = None,
) -> ConfidenceResult:
    """从 ``DiffRecord`` 反查 / 计算置信度(M2-8).

    优先复用 ``diff.values['confidence']``(若此前已由 ``attach_to_diff`` 写入)。
    否则按 ``diff.severity`` 构造单条 ``RuleHit`` 后再算,避免空 list 误判为 PASS。

    Args:
        diff: 差异记录
        llm_conf: LLM 抽取置信度(可选;仅在未复用 values['confidence']
            时参与计算)

    Returns:
        ``ConfidenceResult``
    """
    cached = diff.values.get("confidence") if isinstance(diff.values, dict) else None
    if isinstance(cached, dict) and "confidence" in cached and "alert_level" in cached:
        # 命中缓存:复用此前 attach 的结果,不再调用 llm_conf
        return ConfidenceResult(
            field_name=cached.get("field_name", diff.field_name),
            rule_score=float(cached.get("rule_score", 0.0)),
            llm_conf=cached.get("llm_conf"),
            confidence=float(cached["confidence"]),
            alert_level=str(cached["alert_level"]),
        )

    synthetic_hit = RuleHit(
        rule_id=diff.rule_id or "",
        rule_name=diff.rule_name or "",
        severity=diff.severity or _DEFAULT_DIFF_SEVERITY,
        message=diff.message or "",
    )
    return compute_from_hits(diff.field_name, [synthetic_hit], llm_conf=llm_conf)


def confidence_summary(
    diffs: Sequence[DiffRecord],
    llm_confs: Optional[Sequence[Optional[float]]] = None,
) -> dict:
    """为 PDF 报告 / CLI stdout 提供结构化摘要(M2-8).

    对每个 DiffRecord:
    - 若 ``values['confidence']`` 已存在 → 复用
    - 否则按 ``diff.severity`` 合成单条 RuleHit 后 compute_from_hits

    Args:
        diffs: 差异记录列表
        llm_confs: 与 ``diffs`` 等长 LLM 置信度序列;长度不足按 None 兜底

    Returns:
        dict 含:
        - ``distribution``:DistributionStats.to_dict()
        - ``diffs_with_confidence``:List[dict],每条 diff 含 confidence 字段
        - ``diffs_count``:diff 总数
        - ``overall_alert``:按 alert_counts 多数派(NEEDS_REVIEW > LOW_CONF > OK)
    """
    if not diffs:
        return {
            "distribution": DistributionStats(
                count=0,
                min=0.0,
                max=0.0,
                mean=0.0,
                median=0.0,
                alert_counts=_empty_alert_counts(),
                severity_counts=_empty_severity_counts(),
                needs_review_ratio=0.0,
            ).to_dict(),
            "diffs_with_confidence": [],
            "diffs_count": 0,
            "overall_alert": ALERT_OK,
        }

    llm_list: List[Optional[float]] = list(llm_confs) if llm_confs is not None else []
    results: List[ConfidenceResult] = []
    diffs_with_conf: List[dict] = []
    severities: List[str] = []
    for i, d in enumerate(diffs):
        llm = llm_list[i] if i < len(llm_list) else None
        cr = compute_from_diff(d, llm_conf=llm)
        results.append(cr)
        severities.append(d.severity or _DEFAULT_DIFF_SEVERITY)
        # 若 diff 未含 confidence,则补 attach(便于落盘)
        if "confidence" not in (d.values or {}):
            d = attach_to_diff(d, cr)
        diff_dict = d.to_dict() if hasattr(d, "to_dict") else dict(d.values or {})
        # 强制 confidence 字段以 cr 为准
        diff_dict["confidence"] = cr.to_dict()
        diffs_with_conf.append(diff_dict)

    dist = aggregate_distribution_depth(results, diff_severities=severities)

    # 多数派告警:NEEDS_REVIEW > LOW_CONF > OK
    if dist.alert_counts[ALERT_NEEDS_REVIEW] > 0:
        overall = ALERT_NEEDS_REVIEW
    elif dist.alert_counts[ALERT_LOW_CONF] > 0:
        overall = ALERT_LOW_CONF
    else:
        overall = ALERT_OK

    return {
        "distribution": dist.to_dict(),
        "diffs_with_confidence": diffs_with_conf,
        "diffs_count": len(diffs),
        "overall_alert": overall,
    }


def attach_batch_to_diffs(
    diffs: Sequence[DiffRecord],
    confidence_results: Sequence[ConfidenceResult],
) -> List[DiffRecord]:
    """批量写入 confidence 到 DiffRecord.values(M2-8).

    Args:
        diffs: DiffRecord 列表
        confidence_results: 与 diffs 等长 ConfidenceResult 列表

    Returns:
        新 DiffRecord 列表(不修改入参);长度按 ``min(len(diffs), len(results))``
    """
    n = min(len(diffs), len(confidence_results))
    out: List[DiffRecord] = []
    for i in range(n):
        out.append(attach_to_diff(diffs[i], confidence_results[i]))
    return out


def render_summary_line_depth(stats: DistributionStats) -> str:
    """``DistributionStats`` 一行 stdout 总结(M2-8).

    示例::

        conf: n=120 mean=0.85 median=0.91 ok=98 low=18 review=4 ratio=0.033
    """
    return (
        f"conf: n={stats.count} "
        f"mean={stats.mean:.4f} median={stats.median:.4f} "
        f"ok={stats.alert_counts[ALERT_OK]} "
        f"low={stats.alert_counts[ALERT_LOW_CONF]} "
        f"review={stats.alert_counts[ALERT_NEEDS_REVIEW]} "
        f"ratio={stats.needs_review_ratio:.4f}"
    )


__all__ = [
    # M2-2 / M2-8 基础
    "WEIGHT_RULE",
    "WEIGHT_LLM",
    "ALERT_OK",
    "ALERT_LOW_CONF",
    "ALERT_NEEDS_REVIEW",
    "ALERT_THRESHOLD_LOW",
    "ALERT_THRESHOLD_REVIEW",
    "ConfidenceResult",
    "compute",
    "compute_batch",
    "aggregate_distribution",
    "attach_to_diff",
    # M2-8 深度化
    "DistributionStats",
    "aggregate_distribution_depth",
    "compute_from_hits",
    "compute_from_diff",
    "confidence_summary",
    "attach_batch_to_diffs",
    "render_summary_line_depth",
]