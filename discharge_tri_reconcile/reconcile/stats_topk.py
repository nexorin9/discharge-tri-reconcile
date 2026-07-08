"""M2-9 差异类型分布 Top-K 报告 (DiffStatsTopK).

扩展 :mod:`stats` 产出**多维度** Top-K 报告,便于医保办对账员 / 科长一眼定位
"哪个字段最容易出错 / 哪种差异类型最常出现 / 哪个数据源最常缺值":

- **按字段**: ``by_field_top(k=10)`` → 最常出错的字段 Top-K
- **按差异类型**: ``by_diff_type_top(k=5)`` → 差异类型 Top-K(含 ``CALIBER_*`` 子类)
- **按来源缺失**: ``by_source_missing(source)`` → PDF / HIS / XML 谁最常缺值

附加 **ASCII 柱状图渲染** + JSON 导出 + 一行 stdout 总结,便于 CLI / 报告直接消费。

设计要点
========

- **复用** :func:`stats.aggregate` 与 :func:`diff_classifier.aggregate_to_parent`,
  保证与 M2-2 顶层 4 类统计 / M2-7 CALIBER 子类行为一致
- **缺失判定**: 既支持 ``values`` dict 含 ``pdf_value`` / ``his_value`` / ``xml_value``
  键(真实三源抽取),也容忍单值包裹 ``{"value": v}``(无差异记录)
- **ASCII 柱状图**: 用 ``█`` / ``░`` 双字符绘制,中英文环境通用
- **零依赖**: 不依赖 numpy / matplotlib / reportlab;便于嵌入式 CLI / 沙盒环境
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .diff_classifier import (
    ALL_CALIBER_SUBTYPES,
    ALL_DIFF_TYPES,
    ALL_DIFF_TYPES_INCLUDING_SUBTYPES,
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_CODE_VERSION_MISMATCH,
    DIFF_TYPE_MISSING,
    DIFF_TYPE_RANGE_OVERFLOW,
    DiffRecord,
    aggregate_to_parent,
)
from .stats import DiffStats, DiffTypeStats, aggregate


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 三源标识(与 cli/reconcile_cmd / extract/* 的 source_kind 命名一致)
SOURCE_PDF = "pdf"
SOURCE_HIS = "his"
SOURCE_XML = "xml"

ALL_SOURCES: Tuple[str, ...] = (SOURCE_PDF, SOURCE_HIS, SOURCE_XML)

# values dict 里识别三源值的键集合(支持多种命名风格)
_VALUE_KEY_BY_SOURCE: Dict[str, Tuple[str, ...]] = {
    SOURCE_PDF: ("pdf_value", "pdf", "PDF", "pdfValue"),
    SOURCE_HIS: ("his_value", "his", "HIS", "hisValue"),
    SOURCE_XML: ("xml_value", "xml", "XML", "xmlValue"),
}

# ASCII 柱状图字符(全宽方块 + 浅色,中英文环境通用)
ASCII_BAR_FILLED = "█"
ASCII_BAR_EMPTY = "░"


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass
class TopKEntry:
    """Top-K 单条条目(字段 / 差异类型)."""

    key: str
    count: int
    ratio: float
    examples: List[DiffRecord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "key": self.key,
            "count": self.count,
            "ratio": round(self.ratio, 4),
            "examples": [e.to_dict() for e in self.examples],
        }


@dataclass
class SourceMissingStats:
    """单数据源缺失统计.

    Attributes:
        source: 数据源标识(``pdf`` / ``his`` / ``xml``)
        missing_count: 该源字段值缺失的 DiffRecord 条数
        total_diffs: 参与统计的总 DiffRecord 数
        missing_ratio: missing_count / total_diffs(无差异记录时 0.0)
        missing_by_field: 按字段拆分的缺失计数 ``Dict[field, int]``
    """

    source: str
    missing_count: int = 0
    total_diffs: int = 0
    missing_ratio: float = 0.0
    missing_by_field: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "source": self.source,
            "missing_count": self.missing_count,
            "total_diffs": self.total_diffs,
            "missing_ratio": round(self.missing_ratio, 4),
            "missing_by_field": dict(self.missing_by_field),
        }


@dataclass
class DiffStatsTopK:
    """多维度 Top-K 差异统计.

    初始化时立即聚合,可直接消费 ``by_field_top`` / ``by_diff_type_top`` /
    ``by_source_missing``。
    """

    diff_records: List[DiffRecord] = field(default_factory=list)
    base_stats: DiffStats = field(default_factory=DiffStats)

    def __post_init__(self) -> None:
        # 立即聚合 M2-2 DiffStats(便于复用 examples / by_severity)
        self.base_stats = aggregate(self.diff_records, example_per_type=3)

    # ------------------------------------------------------------------
    # 按字段 Top-K
    # ------------------------------------------------------------------

    def by_field_top(self, k: int = 10) -> List[TopKEntry]:
        """最常出错的字段 Top-K.

        Args:
            k: 取前 K 条(默认 10);K > 唯一字段数时返回全部

        Returns:
            按 ``count`` 降序的 ``[TopKEntry(field, count, ratio, examples), ...]``
        """
        total = max(1, len(self.diff_records))
        field_counts: Counter = Counter(d.field_name for d in self.diff_records)
        field_examples: Dict[str, List[DiffRecord]] = defaultdict(list)
        for d in self.diff_records:
            bucket = field_examples[d.field_name]
            if len(bucket) < 3:  # 示例上限 3 条 / 字段
                bucket.append(d)

        items = sorted(field_counts.items(), key=lambda kv: kv[1], reverse=True)
        out: List[TopKEntry] = []
        for name, cnt in items[:k]:
            out.append(
                TopKEntry(
                    key=name,
                    count=cnt,
                    ratio=cnt / total,
                    examples=field_examples.get(name, []),
                )
            )
        return out

    # ------------------------------------------------------------------
    # 按差异类型 Top-K(含 CALIBER 子类)
    # ------------------------------------------------------------------

    def by_diff_type_top(self, k: int = 5) -> List[TopKEntry]:
        """差异类型 Top-K(含 :data:`ALL_DIFF_TYPES_INCLUDING_SUBTYPES` 7 项全集).

        - 顶层 4 类(``MISSING`` / ``CALIBER_MISMATCH`` / ``CODE_VERSION_MISMATCH`` /
          ``RANGE_OVERFLOW``)与 CALIBER 3 子类(``CALIBER_DX`` / ``CALIBER_RESCUE`` /
          ``CALIBER_ABX``)并行统计
        - 即使子类 count=0,只要在 ALL_DIFF_TYPES_INCLUDING_SUBTYPES 中就可能进入
          Top-K(便于异常诊断"某子类从未出现,可能数据偏倚")

        Args:
            k: 取前 K 条(默认 5)

        Returns:
            按 ``count`` 降序的 ``[TopKEntry(diff_type, count, ratio, examples), ...]``
        """
        total = max(1, len(self.diff_records))
        type_counts: Counter = Counter(d.diff_type for d in self.diff_records)
        type_examples: Dict[str, List[DiffRecord]] = defaultdict(list)
        for d in self.diff_records:
            bucket = type_examples[d.diff_type]
            if len(bucket) < 3:
                bucket.append(d)

        items = sorted(type_counts.items(), key=lambda kv: kv[1], reverse=True)
        out: List[TopKEntry] = []
        for name, cnt in items[:k]:
            out.append(
                TopKEntry(
                    key=name,
                    count=cnt,
                    ratio=cnt / total,
                    examples=type_examples.get(name, []),
                )
            )
        return out

    # ------------------------------------------------------------------
    # 按来源缺失统计
    # ------------------------------------------------------------------

    def by_source_missing(self, source: str) -> SourceMissingStats:
        """统计指定来源的字段值缺失情况.

        判定逻辑:
            1. 在 ``DiffRecord.values`` dict 中查找该 source 对应的 value key
               (如 ``pdf_value`` / ``pdf`` / ``PDF`` / ``pdfValue`` 都被识别为 PDF)
            2. 若未找到对应 key → 视为"该 source 不参与此次 diff"(不计入 missing,
               也不计入 total_diffs);适用于 ``values={"value": x}`` 单值包裹场景
            3. 若 value 为 ``None`` / ``""`` / 全空白 → 计入 missing_count
            4. 否则视为该 source 有值,不计入

        Args:
            source: 必须是 ``SOURCE_PDF`` / ``SOURCE_HIS`` / ``SOURCE_XML`` 之一

        Returns:
            :class:`SourceMissingStats`,含 missing_count / total_diffs / missing_ratio
            及 missing_by_field 字段级拆分
        """
        if source not in ALL_SOURCES:
            raise ValueError(
                f"source 必须是 {ALL_SOURCES} 之一,实际={source!r}"
            )

        candidate_keys = _VALUE_KEY_BY_SOURCE[source]

        stats = SourceMissingStats(source=source)
        # 仅当 values dict 含目标 source key 时,该条 diff 才算入 total_diffs
        for d in self.diff_records:
            present_key = _find_value_key(d.values, candidate_keys)
            if present_key is None:
                continue  # 该 diff 未涉及此 source(单值包裹 / 非三源比对)
            stats.total_diffs += 1
            v = d.values.get(present_key)
            if _is_missing_value(v):
                stats.missing_count += 1
                stats.missing_by_field[d.field_name] = (
                    stats.missing_by_field.get(d.field_name, 0) + 1
                )

        stats.missing_ratio = (
            stats.missing_count / stats.total_diffs if stats.total_diffs > 0 else 0.0
        )
        return stats

    def by_source_missing_all(self) -> Dict[str, SourceMissingStats]:
        """一次性返回三源缺失统计 ``{pdf: ..., his: ..., xml: ...}``."""
        return {src: self.by_source_missing(src) for src in ALL_SOURCES}

    # ------------------------------------------------------------------
    # 整体序列化
    # ------------------------------------------------------------------

    def to_dict(
        self,
        k_field: int = 10,
        k_type: int = 5,
    ) -> Dict[str, object]:
        """结构化输出(可直接 ``json.dump``)."""
        return {
            "total_diffs": self.base_stats.total,
            "by_severity": dict(self.base_stats.by_severity),
            "by_field_top": [e.to_dict() for e in self.by_field_top(k_field)],
            "by_diff_type_top": [e.to_dict() for e in self.by_diff_type_top(k_type)],
            "by_source_missing": {
                src: self.by_source_missing(src).to_dict()
                for src in ALL_SOURCES
            },
            "by_field_total": dict(self.base_stats.by_field),
        }


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _find_value_key(values: Dict[str, object], candidates: Tuple[str, ...]) -> Optional[str]:
    """在 values dict 中查找候选 keys,返回首个存在的 key 或 None."""
    if not isinstance(values, dict):
        return None
    for k in candidates:
        if k in values:
            return k
    return None


def _is_missing_value(v: object) -> bool:
    """判定 value 是否缺失(None / 空字符串 / 全空白)."""
    if v is None:
        return True
    if isinstance(v, str) and v.strip() == "":
        return True
    return False


def render_ascii_bar(
    data: Sequence[Tuple[str, int]],
    width: int = 40,
    filled: str = ASCII_BAR_FILLED,
    empty: str = ASCII_BAR_EMPTY,
) -> str:
    """ASCII 柱状图渲染.

    Args:
        data: ``[(label, count), ...]``;按 count 降序
        width: 总宽度(字符数),默认 40
        filled: 填充字符(默认 ``█``)
        empty: 空白字符(默认 ``░``)

    Returns:
        多行 ASCII 字符串,每行格式 ``label│████████░░░░ count``
    """
    if not data:
        return "(no data)"
    if width <= 0:
        width = 1

    max_count = max((c for _, c in data), default=0)
    if max_count <= 0:
        return "(no data)"

    # label 列宽 = 最长 label 长度 + 1 分隔符
    label_width = max(len(label) for label, _ in data)
    # 留 8 字符给尾部 count(右对齐);bar 至少 2 字符(filled + empty)
    bar_width = max(2, width - label_width - 1 - 8)

    lines: List[str] = []
    for label, count in data:
        ratio = count / max_count if max_count > 0 else 0.0
        # 始终保留至少 1 个 empty 字符,便于肉眼看出 "非无限长"
        filled_len = max(0, min(bar_width - 1, round(ratio * bar_width)))
        empty_len = bar_width - filled_len
        bar = filled * filled_len + empty * empty_len
        lines.append(
            f"{label:<{label_width}}│{bar} {count:>6d}"
        )
    return "\n".join(lines)


def render_summary_line_topk(
    topk: DiffStatsTopK,
    k_field: int = 10,
    k_type: int = 5,
) -> str:
    """一行 stdout 总结(供 CLI demo / benchmark 输出).

    格式::

        topk: diffs=N field_top=<a:b,c:d,...> type_top=<T1:c1,T2:c2,...> missing=<pdf:p,his:h,xml:x>
    """
    parts: List[str] = [f"diffs={topk.base_stats.total}"]

    field_top = topk.by_field_top(k=k_field)
    if field_top:
        field_str = ",".join(f"{e.key}:{e.count}" for e in field_top[:5])
        parts.append(f"field_top=<{field_str}>")
    else:
        parts.append("field_top=<none>")

    type_top = topk.by_diff_type_top(k=k_type)
    if type_top:
        type_str = ",".join(f"{e.key}:{e.count}" for e in type_top[:5])
        parts.append(f"type_top=<{type_str}>")
    else:
        parts.append("type_top=<none>")

    missing_parts: List[str] = []
    for src in ALL_SOURCES:
        sm = topk.by_source_missing(src)
        missing_parts.append(f"{src}:{sm.missing_count}/{sm.total_diffs}")
    parts.append(f"missing=<{','.join(missing_parts)}>")

    return "topk: " + " ".join(parts)


def export_diff_stats(
    topk: DiffStatsTopK,
    output_path: str | Path,
    k_field: int = 10,
    k_type: int = 5,
) -> Path:
    """导出 reports/diff_stats.json.

    Args:
        topk: Top-K 统计对象
        output_path: 输出文件路径(``.json``)
        k_field: 字段 Top-K 数
        k_type: 差异类型 Top-K 数

    Returns:
        写入文件的 ``Path`` 对象
    """
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = topk.to_dict(k_field=k_field, k_type=k_type)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


__all__ = [
    # 常量
    "SOURCE_PDF",
    "SOURCE_HIS",
    "SOURCE_XML",
    "ALL_SOURCES",
    "ASCII_BAR_FILLED",
    "ASCII_BAR_EMPTY",
    # 数据类
    "TopKEntry",
    "SourceMissingStats",
    "DiffStatsTopK",
    # 渲染 / 导出
    "render_ascii_bar",
    "render_summary_line_topk",
    "export_diff_stats",
    # 兼容导出(便于 from stats_topk import ...)
    "ALL_DIFF_TYPES",
    "ALL_CALIBER_SUBTYPES",
    "ALL_DIFF_TYPES_INCLUDING_SUBTYPES",
    "DIFF_TYPE_MISSING",
    "DIFF_TYPE_CALIBER_MISMATCH",
    "DIFF_TYPE_CODE_VERSION_MISMATCH",
    "DIFF_TYPE_RANGE_OVERFLOW",
    "DiffRecord",
    "aggregate_to_parent",
    "aggregate",
    "DiffStats",
    "DiffTypeStats",
]