"""M2-10 朴素 row-level 对齐器(独立深度化实现).

为 M2-11 ``benchmark.py`` 提供可对比的 baseline 实现 —— 把"读三方
记录 → 一行比对"的最短路径基线拆成独立类,与字段级对账引擎独立演进,
便于：

1. **关注点分离**:``NaiveRowAligner`` 仅做整行匹配与 F1 评估,不感知
   规则引擎 / 分类器 / 字典版本等任何字段级语义。
2. **策略可插拔**:`align()` 返回 ``NaiveAlignedRow`` 列表(``all_equal``
   + ``mismatched_fields``);``compute_f1()`` 支持 ``ground_truth_diff``
   为空(纯一致性场景)与非空(已知差异清单)两种用法。
3. **退化粒度显式**:当一行整行 fail 时,所有 canonical 字段都被预测为
   不一致 —— 这是朴素 baseline 与字段级引擎的差距核心,benchmark 文档
   已固定(F1 退化粒度)。
4. **类型归一化**:数值/字符串/None 混合时按 ``_value_eq_rough`` 的
   容错策略判定一致(数值按数值比,字符串 trim+upper,空串等价 None)。

边界约束
========

- **三方记录均可为空**:允许 ``records_pdf`` 为空、``records_his`` 为空、
  ``records_xml`` 为空;以 union of inpatient_no 为 universe。
- **无主键记录自动跳过**:`inpatient_no`` 为空字符串 / None 的记录不参与对齐。
- **空 ground_truth_diff**:``compute_f1`` 在 ``ground_truth_diff=None``
  时按"纯一致性"计算(GT = 空集,precision/recall 在空集下均为 1.0,
  F1 = 1.0,无 FP/FN)。

与 ``baseline_compare.BaselineRowAligner`` 的关系
================================================

本模块的 ``NaiveRowAligner`` 与 ``baseline_compare.BaselineRowAligner``
实现完全一致的"整行匹配 + 退化粒度"语义,字段集合默认取自
``aligner.CANONICAL_FIELDS``;差异：

- ``NaiveRowAligner`` 在 ``__init__`` 即绑定三源记录,便于后续 ``align()``
  / ``compute_f1()`` 复用而无需重复传参。
- ``NaiveAlignedRow`` 显式含 ``all_equal`` 布尔 + ``mismatched_fields``
  列表;``compute_f1`` 直接消费,benchmark 调用更直白。
- 错误码 / 日志统一走模块 logger,便于 benchmark 跑分时按模块筛日志。

调用样例
========

::

    pdf = [{"inpatient_no": "INP0001", "days": 7, ...}, ...]
    his = [Record(inpatient_no="INP0001", days=7, ...), ...]
    xml = [MedicalRecord(inpatient_no="INP0001", days=7, ...), ...]

    aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
    rows = aligner.align()
    # rows: [NaiveAlignedRow(inpatient_no="INP0001", all_equal=True,
    #                        mismatched_fields=[]), ...]

    # 已知差异清单(每行缺失或不致的字段名):
    gt = {"INP0001": ["days"]}
    metrics = aligner.compute_f1(rows, ground_truth_diff=gt)
    # metrics: {"precision": ..., "recall": ..., "f1": ..., "fpr": ..., "fnr": ...}
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..extract.csv_reader import Record
from ..extract.xml_reader import MedicalRecord
from .aligner import CANONICAL_FIELDS


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据类:对齐结果 + F1 指标
# ---------------------------------------------------------------------------


@dataclass
class NaiveAlignedRow:
    """朴素 row-level 对齐的单行结果.

    Attributes:
        inpatient_no: 主键(住院号)
        all_equal: 三方所有 canonical 字段全部一致(含全 None)时为 True;
            任一字段不一致或缺失则 False
        mismatched_fields: 不一致或缺失的字段名列表(按 canonical 字段顺序);
            与 benchmark 的"退化粒度"一致 —— 行内全部字段视为预测不一致
        present_sources: 实际有值的来源标识集合(``{"pdf","his","xml"}`` 的子集)
        pdf_value / his_value / xml_value: 主键 ``inpatient_no`` 的三方值
            (冗余存储,便于复盘三方是否一致)
        source_kind_mismatch: 三方值类型(字符串 vs 数字) 不一致时为 True
    """

    inpatient_no: str = ""
    all_equal: bool = True
    mismatched_fields: List[str] = field(default_factory=list)
    present_sources: Set[str] = field(default_factory=set)
    pdf_value: Any = None
    his_value: Any = None
    xml_value: Any = None
    source_kind_mismatch: bool = False

    def row_fail(self) -> bool:
        """与 ``BaselineRowAligner.RowAlignment.row_fail`` 语义一致."""
        return not self.all_equal


@dataclass
class NaiveF1Metrics:
    """朴素 baseline F1 / FPR / FNR 评估结果.

    Attributes:
        n_rows: 参与评估的行数
        n_field_slots: 总字段槽数(= n_rows × n_canonical_fields)
        tp / fp / fn / tn: 单元级(行 × 字段)二分类计数
        precision / recall / f1: 标准二分类指标
        fpr / fnr: 误报率 / 漏报率
        n_gt_diff: ground truth 含差异的 (inpatient_no, field_name) 槽数
        n_pred_diff: baseline 预测为不一致的槽数
    """

    n_rows: int = 0
    n_field_slots: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    fpr: float = 0.0
    fnr: float = 0.0
    n_gt_diff: int = 0
    n_pred_diff: int = 0

    def to_dict(self) -> Dict[str, float]:
        return {
            "n_rows": self.n_rows,
            "n_field_slots": self.n_field_slots,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "fpr": round(self.fpr, 4),
            "fnr": round(self.fnr, 4),
            "n_gt_diff": self.n_gt_diff,
            "n_pred_diff": self.n_pred_diff,
        }


# ---------------------------------------------------------------------------
# NaiveRowAligner:朴素 row-level 对齐器
# ---------------------------------------------------------------------------


class NaiveRowAligner:
    """朴素 row-level 对齐器(独立深度化实现).

    与 ``BaselineRowAligner``(位于 ``baseline_compare``)语义一致,但
    ``__init__`` 即绑定三源记录,API 形态更贴近 ``benchmark.py`` 的
    调用习惯。

    Attributes:
        canonical_fields: 参与比对的 canonical 字段(默认全部 8 条)
        records_pdf / records_his / records_xml: 三方原始记录
            (支持 ``Record`` / ``MedicalRecord`` / ``dict`` 混合)
    """

    def __init__(
        self,
        records_pdf: Optional[Iterable[Mapping[str, Any]]] = None,
        records_his: Optional[Iterable[Record]] = None,
        records_xml: Optional[Iterable[MedicalRecord]] = None,
        canonical_fields: Optional[Sequence[str]] = None,
    ) -> None:
        self.canonical_fields: Tuple[str, ...] = tuple(
            canonical_fields if canonical_fields is not None else CANONICAL_FIELDS
        )
        self.records_pdf: List[Mapping[str, Any]] = list(records_pdf or [])
        self.records_his: List[Record] = list(records_his or [])
        self.records_xml: List[MedicalRecord] = list(records_xml or [])

        # 绑定时即建索引,避免 align() 重复遍历
        self._pdf_by_no = self._index_pdf(self.records_pdf)
        self._his_by_no = self._index_his(self.records_his)
        self._xml_by_no = self._index_xml(self.records_xml)
        logger.debug(
            "NaiveRowAligner 初始化: pdf=%d his=%d xml=%d fields=%s",
            len(self._pdf_by_no),
            len(self._his_by_no),
            len(self._xml_by_no),
            self.canonical_fields,
        )

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def align(self) -> List[NaiveAlignedRow]:
        """三方整行对齐,产出按 ``inpatient_no`` 升序的 ``NaiveAlignedRow`` 列表.

        Returns:
            按 ``inpatient_no`` 字典序升序的 ``NaiveAlignedRow`` 列表;
            任一住院号任一 canonical 字段三方不一致(或缺失)即视为该行
            ``all_equal=False`` 且把该字段名记入 ``mismatched_fields``。
        """
        all_keys: Set[str] = set(self._pdf_by_no) | set(self._his_by_no) | set(self._xml_by_no)
        all_keys = {k for k in all_keys if k}

        result: List[NaiveAlignedRow] = []
        for inpatient_no in sorted(all_keys):
            row = self._align_single(inpatient_no)
            result.append(row)
        return result

    def compute_f1(
        self,
        aligned: Optional[Sequence[NaiveAlignedRow]] = None,
        ground_truth_diff: Optional[Mapping[str, Sequence[str]]] = None,
    ) -> NaiveF1Metrics:
        """基于 ``align()`` 输出与 ground truth 计算朴素 baseline F1.

        Args:
            aligned: 已对齐的 ``NaiveAlignedRow`` 列表;为 ``None`` 时
                自动调 ``self.align()`` 生成。
            ground_truth_diff: 已知差异清单,形如
                ``{"INP0001": ["days"], "INP0002": ["primary_dx_code", "surgery_code"]}``;
                未列出的住院号视为该记录无任何字段差异。
                为 ``None`` / 空 dict 时按"纯一致性"场景计算
                (GT 视为空集,baseline 无 FP/FN)。

        Returns:
            ``NaiveF1Metrics``,含 precision / recall / f1 / fpr / fnr。
        """
        if aligned is None:
            aligned = self.align()

        rows_list = list(aligned)
        n_rows = len(rows_list)
        if n_rows == 0:
            return NaiveF1Metrics(n_rows=0, n_field_slots=0)

        # universe:全部 (inpatient_no, field_name) 槽
        universe: Set[Tuple[str, str]] = {
            (r.inpatient_no, f) for r in rows_list for f in self.canonical_fields
        }
        n_field_slots = len(universe)

        # ground truth 槽集合
        gt_keys: Set[Tuple[str, str]] = set()
        if ground_truth_diff:
            for inp, fields in ground_truth_diff.items():
                for f in fields or []:
                    if f in self.canonical_fields:
                        gt_keys.add((inp, f))

        # baseline 预测:整行 fail → 行内全部字段预测为不一致
        pred_keys: Set[Tuple[str, str]] = set()
        for r in rows_list:
            if not r.all_equal:
                for f in self.canonical_fields:
                    pred_keys.add((r.inpatient_no, f))

        # 二分类计数
        tp_set = gt_keys & pred_keys
        fp_set = pred_keys - gt_keys
        fn_set = gt_keys - pred_keys
        tn_set = universe - gt_keys - pred_keys

        tp = len(tp_set)
        fp = len(fp_set)
        fn = len(fn_set)
        tn = len(tn_set)

        # 纯一致性场景(GT 空集) → precision/recall/F1 均视为 1.0
        if not gt_keys:
            precision = 1.0
            recall = 1.0
            f1 = 1.0
        else:
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )

        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        return NaiveF1Metrics(
            n_rows=n_rows,
            n_field_slots=n_field_slots,
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
            precision=precision,
            recall=recall,
            f1=f1,
            fpr=fpr,
            fnr=fnr,
            n_gt_diff=len(gt_keys),
            n_pred_diff=len(pred_keys),
        )

    # ------------------------------------------------------------------
    # 内部:对齐单行 + 索引
    # ------------------------------------------------------------------

    def _align_single(self, inpatient_no: str) -> NaiveAlignedRow:
        """单住院号对齐;按 ``canonical_fields`` 顺序比对."""
        pdf_rec = self._pdf_by_no.get(inpatient_no)
        his_rec = self._his_by_no.get(inpatient_no)
        xml_rec = self._xml_by_no.get(inpatient_no)

        row = NaiveAlignedRow(inpatient_no=inpatient_no)
        # 主键本身的三方值
        row.pdf_value = (pdf_rec or {}).get("inpatient_no")
        row.his_value = (his_rec or {}).get("inpatient_no") if his_rec else None
        row.xml_value = (xml_rec or {}).get("inpatient_no") if xml_rec else None

        present: Set[str] = set()
        if pdf_rec is not None:
            present.add("pdf")
        if his_rec is not None:
            present.add("his")
        if xml_rec is not None:
            present.add("xml")
        row.present_sources = present

        # 类型不一致检测(字符串 vs 数字)
        kinds = {
            type(v).__name__
            for v in (row.pdf_value, row.his_value, row.xml_value)
            if v is not None
        }
        if len(kinds) > 1 and "str" in kinds and ("int" in kinds or "float" in kinds):
            row.source_kind_mismatch = True

        for f_name in self.canonical_fields:
            vals = [
                (pdf_rec or {}).get(f_name),
                (his_rec or {}).get(f_name) if his_rec else None,
                (xml_rec or {}).get(f_name) if xml_rec else None,
            ]
            present_vals = [v for v in vals if v not in (None, "")]
            # 任一缺失 → 视为不一致
            if len(present_vals) < 3:
                row.mismatched_fields.append(f_name)
                continue
            # 三方均存在 → 比一致性
            if not _value_eq_rough_all(vals):
                row.mismatched_fields.append(f_name)

        row.all_equal = not row.mismatched_fields
        return row

    # ------------------------------------------------------------------
    # 索引:按住院号
    # ------------------------------------------------------------------

    @staticmethod
    def _index_pdf(records: Iterable[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """PDF 抽取记录(通常为 ``dict``)按住院号索引.

        仅索引有 ``inpatient_no`` 的行;空 / None 主键跳过。
        """
        out: Dict[str, Dict[str, Any]] = {}
        for rec in records:
            key = rec.get("inpatient_no") if isinstance(rec, Mapping) else None
            if not key:
                continue
            out[str(key)] = dict(rec)
        return out

    @staticmethod
    def _index_his(records: Iterable[Record]) -> Dict[str, Dict[str, Any]]:
        """HIS ``Record`` 按住院号索引,归一为 dict."""
        out: Dict[str, Dict[str, Any]] = {}
        for rec in records:
            key = rec.inpatient_no if isinstance(rec, Record) else None
            if not key:
                continue
            out[str(key)] = {
                "inpatient_no": rec.inpatient_no,
                "adm_date": rec.adm_date,
                "dis_date": rec.dis_date,
                "primary_dx_code": rec.primary_dx_code,
                "surgery_code": rec.surgery_code,
                "rescue_count": rec.rescue_count,
                "days": rec.days,
                "abx_days": rec.abx_days,
            }
        return out

    @staticmethod
    def _index_xml(records: Iterable[MedicalRecord]) -> Dict[str, Dict[str, Any]]:
        """医保 ``MedicalRecord`` 按住院号索引,归一为 dict."""
        out: Dict[str, Dict[str, Any]] = {}
        for rec in records:
            key = rec.inpatient_no if isinstance(rec, MedicalRecord) else None
            if not key:
                continue
            out[str(key)] = {
                "inpatient_no": rec.inpatient_no,
                "adm_date": rec.adm_date,
                "dis_date": rec.dis_date,
                "primary_dx_code": rec.primary_dx_code,
                "surgery_code": rec.surgery_code,
                "rescue_count": rec.rescue_count,
                "days": rec.days,
                "abx_days": rec.abx_days,
            }
        return out


# ---------------------------------------------------------------------------
# 模块级 helpers
# ---------------------------------------------------------------------------


def _value_eq_rough_all(values: Sequence[Any]) -> bool:
    """三方值一致性判定;两两比较全部一致时 True."""
    if not values:
        return True
    first = values[0]
    for v in values[1:]:
        if not _value_eq_rough(first, v):
            return False
    return True


def _value_eq_rough(a: Any, b: Any) -> bool:
    """baseline 用的快速等值:None/空串等价;数值按数值比;其余按 strip+upper.

    与 ``baseline_compare._value_eq_rough`` 完全一致 —— 保持两处
    baseline 实现的语义统一,避免 benchmark 数值漂移。
    """
    if a is None and b is None:
        return True
    if a is None or b is None:
        if isinstance(a, str) and not a.strip():
            return b is None
        if isinstance(b, str) and not b.strip():
            return a is None
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        try:
            return float(a) == float(b)
        except (TypeError, ValueError):
            return False
    if isinstance(a, (int, float)) and isinstance(b, str):
        try:
            return float(a) == float(b.strip())
        except (TypeError, ValueError):
            return False
    if isinstance(a, str) and isinstance(b, (int, float)):
        try:
            return float(a.strip()) == float(b)
        except (TypeError, ValueError):
            return False
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().upper() == b.strip().upper()
    return repr(a) == repr(b)


# ---------------------------------------------------------------------------
# 对外 API
# ---------------------------------------------------------------------------


__all__ = [
    "NaiveAlignedRow",
    "NaiveF1Metrics",
    "NaiveRowAligner",
]