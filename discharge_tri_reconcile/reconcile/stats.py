"""M2-2 差异分布统计 (DiffStats).

聚合 ``DiffRecord`` 列表,产出:

- 各差异类型(``MISSING`` / ``CALIBER_MISMATCH`` / ``CODE_VERSION_MISMATCH`` /
  ``RANGE_OVERFLOW``)的 ``count`` 与 ``ratio``
- 严重度(``FAIL`` / ``WARN`` / ``PASS``)分布
- 按字段分组的差异数 Top N
- 每个差异类型的示例(便于人工复核)

输出可直接 ``json.dump`` 给 PDF 报告 / CLI / audit_log 使用。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

from .diff_classifier import (
    ALL_DIFF_TYPES,
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_CODE_VERSION_MISMATCH,
    DIFF_TYPE_MISSING,
    DIFF_TYPE_RANGE_OVERFLOW,
    DiffRecord,
)
from .rule_engine import SEVERITY_FAIL, SEVERITY_PASS, SEVERITY_WARN


@dataclass
class DiffTypeStats:
    """单差异类型的分布统计.

    Attributes:
        diff_type: 4 类差异之一
        count: 该类型差异总数
        ratio: 占总差异数的比例 [0.0, 1.0]
        examples: 示例 ``DiffRecord`` 列表(默认前 3 条)
    """

    diff_type: str
    count: int = 0
    ratio: float = 0.0
    examples: List[DiffRecord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "diff_type": self.diff_type,
            "count": self.count,
            "ratio": round(self.ratio, 4),
            "examples": [e.to_dict() for e in self.examples],
        }


@dataclass
class DiffStats:
    """整体差异统计.

    Attributes:
        total: 差异记录总数
        by_type: 各差异类型统计(``Dict[DiffType, DiffTypeStats]``)
        by_severity: 各严重度计数 ``Dict[severity, int]``
        by_field: 按字段名分组计数 ``Dict[field, int]``
    """

    total: int = 0
    by_type: Dict[str, DiffTypeStats] = field(default_factory=dict)
    by_severity: Dict[str, int] = field(default_factory=dict)
    by_field: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "total": self.total,
            "by_type": {k: v.to_dict() for k, v in self.by_type.items()},
            "by_severity": dict(self.by_severity),
            "by_field": dict(self.by_field),
        }


def _safe_ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def aggregate(
    diffs: Sequence[DiffRecord],
    example_per_type: int = 3,
) -> DiffStats:
    """聚合 ``DiffRecord`` 列表为 ``DiffStats``.

    Args:
        diffs: 差异记录列表
        example_per_type: 每类型保留的示例条数(默认 3)

    Returns:
        ``DiffStats``,含 total / by_type / by_severity / by_field
    """
    stats = DiffStats()
    stats.total = len(diffs)

    # 按类型计数 + 示例
    type_counts: Counter = Counter(d.diff_type for d in diffs)
    type_examples: Dict[str, List[DiffRecord]] = defaultdict(list)
    for d in diffs:
        bucket = type_examples[d.diff_type]
        if len(bucket) < example_per_type:
            bucket.append(d)

    for dtype in ALL_DIFF_TYPES:
        cnt = type_counts.get(dtype, 0)
        stats.by_type[dtype] = DiffTypeStats(
            diff_type=dtype,
            count=cnt,
            ratio=_safe_ratio(cnt, stats.total),
            examples=type_examples.get(dtype, []),
        )

    # 严重度
    sev_counter: Counter = Counter(d.severity for d in diffs)
    for sev in (SEVERITY_FAIL, SEVERITY_WARN, SEVERITY_PASS):
        stats.by_severity[sev] = sev_counter.get(sev, 0)

    # 按字段
    field_counter: Counter = Counter(d.field_name for d in diffs)
    stats.by_field = dict(field_counter)

    return stats


def top_k_fields(stats: DiffStats, k: int = 10) -> List[tuple]:
    """``stats.by_field`` 按 count 降序取 Top-K.

    Returns:
        ``[(field_name, count), ...]``
    """
    items = sorted(stats.by_field.items(), key=lambda kv: kv[1], reverse=True)
    return items[:k]


def render_summary_line(stats: DiffStats) -> str:
    """一行 stdout 总结(供 CLI demo / benchmark 输出).

    示例::

        diffs=42 MISSING=8 CALIBER=20 CODEVER=4 RANGE=10
    """
    parts = [f"diffs={stats.total}"]
    for dtype in ALL_DIFF_TYPES:
        dt = stats.by_type.get(dtype)
        cnt = dt.count if dt else 0
        abbrev = {
            DIFF_TYPE_MISSING: "MISS",
            DIFF_TYPE_CALIBER_MISMATCH: "CAL",
            DIFF_TYPE_CODE_VERSION_MISMATCH: "VER",
            DIFF_TYPE_RANGE_OVERFLOW: "RNG",
        }[dtype]
        parts.append(f"{abbrev}={cnt}")
    return "diff_stats: " + " ".join(parts)


def to_jsonable(stats: DiffStats) -> Dict[str, object]:
    """导出为 JSON 可序列化 dict(直接 ``json.dump`` 即可)."""
    return stats.to_dict()


__all__ = [
    "DiffTypeStats",
    "DiffStats",
    "aggregate",
    "top_k_fields",
    "render_summary_line",
    "to_jsonable",
    "DIFF_TYPE_MISSING",
    "DIFF_TYPE_CALIBER_MISMATCH",
    "DIFF_TYPE_CODE_VERSION_MISMATCH",
    "DIFF_TYPE_RANGE_OVERFLOW",
    "ALL_DIFF_TYPES",
]