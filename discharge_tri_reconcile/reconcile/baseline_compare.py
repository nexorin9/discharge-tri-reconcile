"""M2-3 baseline 对照 + benchmark.

提供两类对账实现的并行对比:

1. **朴素 row-level baseline** (``BaselineRowAligner``):
   按 ``inpatient_no`` 整行匹配,三方任一 canonical 字段不一致即整行 FAIL;
   字段级粒度直接退化为"行内所有字段都被预测为不一致"(因为无法定位具体
   出错字段,只能整行告警)。这是"读三方记录 → 一行比对"的最短路径基线。

2. **字段级对账引擎** (rule_engine + diff_classifier):
   按 canonical 字段逐字段跑 ≥8 条硬规则,产出 ``DiffRecord`` 列表;
   每个字段独立判定 MISSING / CALIBER_MISMATCH / CODE_VERSION_MISMATCH /
   RANGE_OVERFLOW。

``compare()`` 在同一组三源记录上跑两类实现,按 (inpatient_no × field_name)
单元计算 F1 / FPR / FNR,并产出 ``BenchmarkResult``;**字段级引擎 F1 须
≥ 朴素 F1 + 0.2**(硬验收),体现"按字段分别判定"对"整行一刀切"的工程价值。

合成样例生成
============

``samples/benchmark_synth.csv`` 与 ``samples/benchmark_synth_gt.json``:

- CSV 列: ``inpatient_no,scenario,field_diff``
  - ``scenario ∈ {normal, missing, caliber_mismatch, code_version_mismatch, range_overflow}``
  - ``field_diff`` 为该行预期差异字段名;normal 行为空
- GT JSON: 显式列出每条 (inpatient_no, field_name) 的预期 diff_type,
  供 ``compare()`` 与字段级引擎输出对照

BenchmarkRunner 负责:读取 CSV → 重建三源 ``Record`` / ``MedicalRecord`` /
PDF dict → 跑两类实现 → 算指标 → 写 ``reports/benchmark.json`` + 一行 stdout
总结。
"""

from __future__ import annotations

import csv
import json
import logging
import random
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..extract.csv_reader import Record
from ..extract.normalizer import DictionaryLoader
from ..extract.xml_reader import MedicalRecord
from .aligner import CANONICAL_FIELDS, FieldAligner
from .diff_classifier import (
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_CODE_VERSION_MISMATCH,
    DIFF_TYPE_MISSING,
    DIFF_TYPE_RANGE_OVERFLOW,
    DiffRecord,
    classify_records,
)
from .rule_engine import RuleEngine


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


# 4 类差异场景标签(对应 ground truth 与样例生成)
SCENARIO_NORMAL = "normal"
SCENARIO_MISSING = "missing"
SCENARIO_CALIBER_MISMATCH = "caliber_mismatch"
SCENARIO_CODE_VERSION_MISMATCH = "code_version_mismatch"
SCENARIO_RANGE_OVERFLOW = "range_overflow"

ALL_SCENARIOS: Tuple[str, ...] = (
    SCENARIO_NORMAL,
    SCENARIO_MISSING,
    SCENARIO_CALIBER_MISMATCH,
    SCENARIO_CODE_VERSION_MISMATCH,
    SCENARIO_RANGE_OVERFLOW,
)

# scenario → diff_type 映射(与 diff_classifier 一致)
SCENARIO_TO_DIFF_TYPE: Dict[str, str] = {
    SCENARIO_MISSING: DIFF_TYPE_MISSING,
    SCENARIO_CALIBER_MISMATCH: DIFF_TYPE_CALIBER_MISMATCH,
    SCENARIO_CODE_VERSION_MISMATCH: DIFF_TYPE_CODE_VERSION_MISMATCH,
    SCENARIO_RANGE_OVERFLOW: DIFF_TYPE_RANGE_OVERFLOW,
}

# 字段级 F1 须 ≥ 朴素 F1 + 此值(硬验收)
DELTA_F1_THRESHOLD = 0.2


# 字典目录(相对项目子目录);R05/R06/R08 须显式加载避免无谓 WARN
DEFAULT_DICT_DIR = Path(__file__).resolve().parents[2] / "config" / "dictionaries"


def build_default_engine(dict_dir: Optional[Path] = None) -> RuleEngine:
    """构造加载了 ICD-10 / ICD-9-CM-3 / 医保目录字典的默认规则引擎.

    R05 / R06 / R08 在缺少 ``DictionaryLoader`` 时会一律 WARN,
    污染 diff 统计;benchmark 路径必须显式加载字典。
    """
    d_dir = dict_dir or DEFAULT_DICT_DIR
    loader = DictionaryLoader(dict_dir=str(d_dir))
    return RuleEngine(loader=loader)


# 样例生成时的 ICD 字典(与 config/dictionaries/icd10.yaml + icd9cm3.yaml 对齐)
# 仅占位/脱敏用,不做真实医学判断
ICD10_SAMPLE_CODES: Tuple[str, ...] = ("I50.9", "J18.9", "E11.9", "K35.8", "I10")
ICD9CM3_SAMPLE_CODES: Tuple[str, ...] = ("36.06", "45.23", "51.23", "00.66")


# ---------------------------------------------------------------------------
# 数据类:benchmark 结果
# ---------------------------------------------------------------------------


@dataclass
class RowAlignment:
    """朴素 row-level 对齐结果."""

    inpatient_no: str = ""
    fields_agree: bool = True
    mismatched_fields: List[str] = field(default_factory=list)
    row_fail: bool = False  # 任一字段不一致即 True


@dataclass
class MetricsResult:
    """F1 / FPR / FNR 单实现结果."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    fpr: float = 0.0
    fnr: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "fpr": round(self.fpr, 4),
            "fnr": round(self.fnr, 4),
        }


@dataclass
class BenchmarkResult:
    """benchmark 对比结果."""

    n_records: int = 0
    n_field_slots: int = 0  # = n_records × len(CANONICAL_FIELDS)
    naive: MetricsResult = field(default_factory=MetricsResult)
    field_level: MetricsResult = field(default_factory=MetricsResult)
    delta_f1: float = 0.0
    delta_f1_threshold: float = DELTA_F1_THRESHOLD
    hard_pass: bool = False  # 字段级 F1 ≥ 朴素 F1 + threshold

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_records": self.n_records,
            "n_field_slots": self.n_field_slots,
            "naive": self.naive.to_dict(),
            "field_level": self.field_level.to_dict(),
            "delta_f1": round(self.delta_f1, 4),
            "delta_f1_threshold": round(self.delta_f1_threshold, 4),
            "hard_pass": self.hard_pass,
        }


# ---------------------------------------------------------------------------
# 朴素 row-level baseline
# ---------------------------------------------------------------------------


class BaselineRowAligner:
    """朴素 row-level 对齐:按 ``inpatient_no`` 整行匹配.

    三方任一 canonical 字段不一致 → 整行 ``row_fail=True``;
    不试图定位具体出错字段(粒度退化为行内所有字段都被预测为不一致)。

    Attributes:
        canonical_fields: 参与比对的 canonical 字段(默认全部 8 条)
    """

    def __init__(self, canonical_fields: Optional[Sequence[str]] = None) -> None:
        self.canonical_fields: Tuple[str, ...] = tuple(
            canonical_fields if canonical_fields is not None else CANONICAL_FIELDS
        )

    def align(
        self,
        records_pdf: Iterable[Dict[str, Any]],
        records_his: Iterable[Record],
        records_xml: Iterable[MedicalRecord],
    ) -> List[RowAlignment]:
        """三方整行对齐,产出每行的对齐结果.

        Returns:
            按 ``inpatient_no`` 升序的 ``RowAlignment`` 列表
        """
        # 索引:按住院号
        pdf_by_no = self._index(records_pdf)
        his_by_no = self._index(records_his)
        xml_by_no = self._index(records_xml)

        all_keys = set(pdf_by_no) | set(his_by_no) | set(xml_by_no)
        all_keys = {k for k in all_keys if k}

        result: List[RowAlignment] = []
        for inpatient_no in sorted(all_keys):
            pdf_rec = pdf_by_no.get(inpatient_no)
            his_rec = his_by_no.get(inpatient_no)
            xml_rec = xml_by_no.get(inpatient_no)

            row = RowAlignment(inpatient_no=inpatient_no)
            for f_name in self.canonical_fields:
                vals = [
                    (pdf_rec or {}).get(f_name),
                    (his_rec or {}).get(f_name),
                    (xml_rec or {}).get(f_name),
                ]
                present = [v for v in vals if v not in (None, "")]
                # 任一缺失 → 视为不一致
                if len(present) < 3:
                    row.mismatched_fields.append(f_name)
                    continue
                # 三方均存在 → 比一致性
                if not self._all_equal(vals):
                    row.mismatched_fields.append(f_name)

            row.row_fail = bool(row.mismatched_fields)
            row.fields_agree = not row.row_fail
            result.append(row)
        return result

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    @staticmethod
    def _index(records: Iterable[Any]) -> Dict[str, Dict[str, Any]]:
        """按住院号索引;Record/MedicalRecord 统一归一为 dict."""
        out: Dict[str, Dict[str, Any]] = {}
        for rec in records:
            if isinstance(rec, Record):
                key = rec.inpatient_no
                if not key:
                    continue
                out[key] = {
                    "inpatient_no": rec.inpatient_no,
                    "adm_date": rec.adm_date,
                    "dis_date": rec.dis_date,
                    "primary_dx_code": rec.primary_dx_code,
                    "surgery_code": rec.surgery_code,
                    "rescue_count": rec.rescue_count,
                    "days": rec.days,
                    "abx_days": rec.abx_days,
                }
            elif isinstance(rec, dict):
                key = rec.get("inpatient_no")
                if not key:
                    continue
                out[key] = rec
            else:  # pragma: no cover
                raise TypeError(f"BaselineRowAligner 不支持来源类型: {type(rec).__name__}")
        return out

    @staticmethod
    def _all_equal(values: Sequence[Any]) -> bool:
        """三方值一致性判定;数值 / 字符串混合容错."""
        if not values:
            return True
        first = values[0]
        for v in values[1:]:
            if not _value_eq_rough(first, v):
                return False
        return True


def _value_eq_rough(a: Any, b: Any) -> bool:
    """baseline 用的快速等值:None/空串等价;数值按数值比;其余按 strip+upper."""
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
# 字段级对账引擎调用 + DiffRecord 收集
# ---------------------------------------------------------------------------


def run_field_level_diff(
    aligned_records: List[Any],
    engine: Optional[RuleEngine] = None,
) -> List[DiffRecord]:
    """对已对齐的 ``AlignedRecord`` 列表跑规则引擎 + 分类.

    Args:
        aligned_records: ``FieldAligner.align()`` 的输出
        engine: 规则引擎;默认 None → ``build_default_engine()``
            (加载 ICD-10 / ICD-9-CM-3 / 医保目录字典)

    Returns:
        ``DiffRecord`` 扁平列表
    """
    eng = engine or build_default_engine()
    return classify_records(aligned_records, eng)


# ---------------------------------------------------------------------------
# 指标计算(F1 / FPR / FNR)
# ---------------------------------------------------------------------------


def _ground_truth_keys(
    gt: Dict[str, List[str]],
    all_inpatient_nos: Iterable[str],
    fields: Sequence[str] = CANONICAL_FIELDS,
) -> Set[Tuple[str, str]]:
    """将 ground truth dict 展开为 (inpatient_no, field_name) 集合.

    ``gt`` 形如 ``{"INP0002": ["primary_dx_code"], "INP0003": ["surgery_code"]}``;
    未在 ``gt`` 中的住院号视为"该记录无任何字段差异"。

    若需把整行设为全字段差异,可传 ``gt_full_rows`` 单独处理。
    """
    keys: Set[Tuple[str, str]] = set()
    for inp in all_inpatient_nos:
        fields_with_diff = gt.get(inp) or []
        for f in fields_with_diff:
            keys.add((inp, f))
    return keys


def _naive_predicted_keys(
    row_alignments: List[RowAlignment],
    fields: Sequence[str] = CANONICAL_FIELDS,
) -> Set[Tuple[str, str]]:
    """朴素 baseline 预测集合:整行 fail → 行内全部字段预测为不一致.

    这一退化粒度是 baseline 与字段级引擎差距的核心来源。
    """
    keys: Set[Tuple[str, str]] = set()
    for row in row_alignments:
        if row.row_fail:
            for f in fields:
                keys.add((row.inpatient_no, f))
    return keys


def _field_level_predicted_keys(
    diffs: Sequence[DiffRecord],
    fields: Sequence[str] = CANONICAL_FIELDS,
) -> Set[Tuple[str, str]]:
    """字段级引擎预测集合:从 DiffRecord 提取 (inpatient_no, field_name).

    同一 (inp, field) 多次命中(多规则同时命中)只算一次。
    """
    keys: Set[Tuple[str, str]] = set()
    for d in diffs:
        if d.field_name not in fields:
            continue
        keys.add((d.inpatient_no, d.field_name))
    return keys


def compute_metrics(
    gt_keys: Set[Tuple[str, str]],
    pred_keys: Set[Tuple[str, str]],
    universe: Set[Tuple[str, str]],
) -> MetricsResult:
    """按 universe 计算 TP/FP/FN/TN + precision/recall/F1/FPR/FNR.

    Args:
        gt_keys: ground truth (inp, field) 集合
        pred_keys: 引擎预测 (inp, field) 集合
        universe: 全 (inp, field) 槽位(总字段数 = n_records × n_fields)
    """
    tp_set = gt_keys & pred_keys
    fp_set = pred_keys - gt_keys
    fn_set = gt_keys - pred_keys
    tn_set = universe - gt_keys - pred_keys

    tp = len(tp_set)
    fp = len(fp_set)
    fn = len(fn_set)
    tn = len(tn_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return MetricsResult(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=f1,
        fpr=fpr,
        fnr=fnr,
    )


# ---------------------------------------------------------------------------
# 顶层:compare / run_benchmark
# ---------------------------------------------------------------------------


def compare(
    records_pdf: Iterable[Dict[str, Any]],
    records_his: Iterable[Record],
    records_xml: Iterable[MedicalRecord],
    ground_truth: Dict[str, List[str]],
    engine: Optional[RuleEngine] = None,
    aligner: Optional[FieldAligner] = None,
    baseline_aligner: Optional[BaselineRowAligner] = None,
) -> BenchmarkResult:
    """在同一组三源记录上跑 baseline + 字段级引擎,产出 BenchmarkResult.

    Args:
        records_pdf: PDF 抽取记录(可为 dict 或带 ``_source_kind`` 的对象)
        records_his: ``HisCsvReader.read()`` 输出
        records_xml: ``MedicalXmlReader.read()`` 输出
        ground_truth: ``{inpatient_no: [field_name, ...], ...}``;
            未列出的住院号视为无任何字段差异
        engine: 字段级规则引擎;默认 None → ``build_default_engine()``

    Returns:
        ``BenchmarkResult`` 含两组 MetricsResult + delta_f1 + hard_pass
    """
    # 朴素 row-level baseline
    ba = baseline_aligner or BaselineRowAligner()
    rows = ba.align(records_pdf, records_his, records_xml)

    # 字段级引擎
    aligner_obj = aligner or FieldAligner()
    aligned = aligner_obj.align(records_pdf, records_his, records_xml)

    eng = engine or build_default_engine()
    diffs = run_field_level_diff(aligned, engine=eng)

    # universe 与 ground truth
    all_inp_nos = sorted({r.inpatient_no for r in rows} | {r.inpatient_no for r in aligned})
    universe = {(inp, f) for inp in all_inp_nos for f in CANONICAL_FIELDS}
    gt_keys = _ground_truth_keys(ground_truth, all_inp_nos)
    naive_pred = _naive_predicted_keys(rows)
    field_pred = _field_level_predicted_keys(diffs)

    naive_metrics = compute_metrics(gt_keys, naive_pred, universe)
    field_metrics = compute_metrics(gt_keys, field_pred, universe)
    delta_f1 = field_metrics.f1 - naive_metrics.f1

    return BenchmarkResult(
        n_records=len(all_inp_nos),
        n_field_slots=len(universe),
        naive=naive_metrics,
        field_level=field_metrics,
        delta_f1=delta_f1,
        delta_f1_threshold=DELTA_F1_THRESHOLD,
        hard_pass=delta_f1 >= DELTA_F1_THRESHOLD,
    )


# ---------------------------------------------------------------------------
# 合成样例生成(写入 samples/benchmark_synth.csv)
# ---------------------------------------------------------------------------


def _base_record(inpatient_no: str, base_date: date) -> Dict[str, Any]:
    """生成"normal"基线记录的三源值(8 个 canonical 字段一致)."""
    days = 7
    dis = base_date + timedelta(days=days)
    return {
        "inpatient_no": inpatient_no,
        "adm_date": base_date.isoformat(),
        "dis_date": dis.isoformat(),
        "primary_dx_code": "I50.9",
        "surgery_code": "36.06",
        "rescue_count": 0,
        "days": days,
        "abx_days": 5,
    }


def _inject_scenario(
    base: Dict[str, Any],
    scenario: str,
    field_diff: str,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """根据 scenario 与 field_diff,生成 pdf/his/xml 三源值的差异.

    Returns:
        (pdf_dict, his_record, xml_record)
    """
    pdf = dict(base)
    his = dict(base)
    xml = dict(base)

    if scenario == SCENARIO_MISSING:
        # 三方某字段一方缺失(随机挑 PDF/HIS/XML)
        # 这里固定 PDF 缺失,便于 ground truth 复现
        pdf[field_diff] = None
    elif scenario == SCENARIO_CALIBER_MISMATCH:
        # 三方值不一致:模拟口径不同
        his[field_diff] = _caliber_variant(base.get(field_diff), field_diff)
    elif scenario == SCENARIO_CODE_VERSION_MISMATCH:
        # ICD 编码字典版本不一致;字段为 primary_dx_code 或 surgery_code
        # XML 给一个不在字典里的编码(脱敏占位)
        xml[field_diff] = "ZZZZ.Z"  # 不在 ICD-10 字典
    elif scenario == SCENARIO_RANGE_OVERFLOW:
        # 数值/日期越界;确保 base value 不为 0(避免 0*5=0 假阴性)
        if field_diff in ("rescue_count", "days", "abx_days"):
            base_val = base.get(field_diff)
            if base_val is None or base_val == 0:
                base_val = 7
            # 越界值 = base_val + 100(确保 > days / > abx_days)
            his[field_diff] = base_val + 100
        elif field_diff in ("adm_date", "dis_date"):
            # 把 XML 的 adm_date 设为出院日期之后 → 触发 R02 入晚出早
            xml[field_diff] = "1900-01-01"
    # normal 不修改

    return (
        pdf,
        Record(
            inpatient_no=his.get("inpatient_no"),
            adm_date=his.get("adm_date"),
            dis_date=his.get("dis_date"),
            primary_dx_code=his.get("primary_dx_code"),
            surgery_code=his.get("surgery_code"),
            rescue_count=his.get("rescue_count"),
            days=his.get("days"),
            abx_days=his.get("abx_days"),
            source_row_no=1,
            source_vendor="synth_a",
        ),
        MedicalRecord(
            inpatient_no=xml.get("inpatient_no"),
            adm_date=xml.get("adm_date"),
            dis_date=xml.get("dis_date"),
            primary_dx_code=xml.get("primary_dx_code"),
            surgery_code=xml.get("surgery_code"),
            rescue_count=xml.get("rescue_count"),
            days=xml.get("days"),
            abx_days=xml.get("abx_days"),
            source_row_no="Records/Record[1]",
            source_vendor="synth_xml",
        ),
    )


def _caliber_variant(value: Any, field_name: str) -> Any:
    """CALIBER_MISMATCH 场景下生成与基线不同的口径值.

    - 数值字段:加减 1(模拟口径差异)
    - 日期字段:加减 1 天(住院日 vs 出院日口径差)
    - 字符串字段:加尾缀
    """
    if isinstance(value, (int, float)):
        return int(value) + 1
    if isinstance(value, str) and len(value) == 10 and value[4] == "-":
        # 日期
        try:
            d = date.fromisoformat(value)
            return (d + timedelta(days=1)).isoformat()
        except ValueError:
            pass
    return f"{value}_v2"


def generate_synthetic_records(
    n_rows: int = 200,
    seed: int = 42,
    base_year: int = 2024,
) -> Tuple[
    List[Dict[str, Any]],
    List[Record],
    List[MedicalRecord],
    Dict[str, List[str]],
    List[str],
]:
    """合成 ``n_rows`` 行脱敏三源样例 + ground truth + scenario 列表.

    分布:
    - 40% ``normal``(无差异)
    - 15% ``missing``
    - 15% ``caliber_mismatch``
    - 15% ``code_version_mismatch``
    - 15% ``range_overflow``

    字段差异在 ``primary_dx_code`` / ``surgery_code`` / ``rescue_count`` /
    ``days`` / ``abx_days`` / ``adm_date`` / ``dis_date`` 之间轮换,保证
    字段覆盖。

    Args:
        n_rows: 总行数(默认 200)
        seed: 随机种子(默认 42,保证可复现)
        base_year: 基线日期起始年(默认 2024)

    Returns:
        五元组 ``(records_pdf, records_his, records_xml, ground_truth, scenarios)``
        - ``ground_truth`` 形如 ``{"INP0002": ["primary_dx_code"], ...}``;
          未列出的住院号视为该记录无任何字段差异
        - ``scenarios`` 为每条记录对应的 scenario 标签(便于 CSV 写出时
          避免反查歧义,直接按 record 顺序写入)
    """
    if n_rows < 10:
        raise ValueError(f"n_rows 必须 ≥ 10,实际 {n_rows}")

    rng = random.Random(seed)
    diff_fields: Tuple[str, ...] = (
        "primary_dx_code",
        "surgery_code",
        "rescue_count",
        "days",
        "abx_days",
        "adm_date",
        "dis_date",
    )

    pdf_out: List[Dict[str, Any]] = []
    his_out: List[Record] = []
    xml_out: List[MedicalRecord] = []
    gt: Dict[str, List[str]] = {}
    scenarios_out: List[str] = []

    # 按比例分配场景
    n_normal = int(n_rows * 0.40)
    n_per_diff = (n_rows - n_normal) // 4
    # 余数补到 normal
    n_normal = n_rows - n_per_diff * 4

    scenarios: List[str] = []
    scenarios.extend([SCENARIO_NORMAL] * n_normal)
    scenarios.extend([SCENARIO_MISSING] * n_per_diff)
    scenarios.extend([SCENARIO_CALIBER_MISMATCH] * n_per_diff)
    scenarios.extend([SCENARIO_CODE_VERSION_MISMATCH] * n_per_diff)
    scenarios.extend([SCENARIO_RANGE_OVERFLOW] * n_per_diff)

    rng.shuffle(scenarios)

    for idx, scenario in enumerate(scenarios, start=1):
        inpatient_no = f"INP{idx:04d}"
        # 基线日期:分散到 1 年 365 天
        offset_days = rng.randint(0, 360)
        base_date = date(base_year, 1, 1) + timedelta(days=offset_days)
        base = _base_record(inpatient_no, base_date)

        # 选字段差异
        if scenario == SCENARIO_NORMAL:
            field_diff = ""
        else:
            if scenario == SCENARIO_CODE_VERSION_MISMATCH:
                # 限定为 ICD 字段
                field_diff = rng.choice(("primary_dx_code", "surgery_code"))
            elif scenario == SCENARIO_RANGE_OVERFLOW:
                # 限定为数值/日期字段
                field_diff = rng.choice(
                    (
                        "rescue_count",
                        "days",
                        "abx_days",
                        "adm_date",
                        "dis_date",
                    )
                )
            else:
                field_diff = rng.choice(diff_fields)

        pdf, his, xml = _inject_scenario(base, scenario, field_diff)
        pdf_out.append(pdf)
        his_out.append(his)
        xml_out.append(xml)
        scenarios_out.append(scenario)

        if scenario != SCENARIO_NORMAL and field_diff:
            gt[inpatient_no] = [field_diff]

    return pdf_out, his_out, xml_out, gt, scenarios_out


# ---------------------------------------------------------------------------
# benchmark runner:CSV ↔ 三源记录 + ground truth
# ---------------------------------------------------------------------------


# scenario 列表顺序(用于均匀覆盖);与 generate_synthetic_records 一致
_FIELD_DIFF_POOL: Dict[str, Tuple[str, ...]] = {
    SCENARIO_MISSING: ("primary_dx_code", "surgery_code", "rescue_count",
                       "days", "abx_days", "adm_date", "dis_date"),
    SCENARIO_CALIBER_MISMATCH: ("primary_dx_code", "surgery_code", "rescue_count",
                                 "days", "abx_days", "adm_date", "dis_date"),
    SCENARIO_CODE_VERSION_MISMATCH: ("primary_dx_code", "surgery_code"),
    SCENARIO_RANGE_OVERFLOW: ("rescue_count", "days", "abx_days", "adm_date",
                              "dis_date"),
}


def write_synthetic_csv(
    output_path: Path,
    n_rows: int = 200,
    seed: int = 42,
    base_year: int = 2024,
) -> Tuple[int, Dict[str, List[str]]]:
    """合成样例并写 CSV;返回 (写入行数, ground_truth dict).

    CSV 列: ``inpatient_no,scenario,field_diff``
    - normal 行的 field_diff 为空
    - 其它行的 field_diff 为预期的差异字段名

    scenario 标签来自 ``generate_synthetic_records`` 直接返回的列表,
    避免用 field 名反查时的歧义(同一字段可能被多个 scenario 命中)。
    """
    pdf, his, xml, gt, scenarios = generate_synthetic_records(
        n_rows=n_rows, seed=seed, base_year=base_year
    )

    # 从 gt 推导每行的 field_diff
    inp_to_field_diff: Dict[str, str] = {
        inp: (fields[0] if fields else "") for inp, fields in gt.items()
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["inpatient_no", "scenario", "field_diff"])
        for idx, sc in enumerate(scenarios, start=1):
            inp = f"INP{idx:04d}"
            fd = inp_to_field_diff.get(inp, "")
            writer.writerow([inp, sc, fd])

    return len(pdf), gt


def load_synthetic_csv(csv_path: Path) -> List[Dict[str, str]]:
    """读取 synthetic CSV → 行 dict 列表."""
    if not csv_path.exists():
        raise FileNotFoundError(f"benchmark CSV 不存在: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [dict(r) for r in reader]


def run_benchmark(
    csv_path: Path,
    output_path: Path,
    gt_dict: Optional[Dict[str, List[str]]] = None,
    seed: int = 42,
    engine: Optional[RuleEngine] = None,
) -> BenchmarkResult:
    """跑完整 benchmark:CSV → 三源记录重建 → compare → 写 JSON.

    Args:
        csv_path: ``samples/benchmark_synth.csv``
        output_path: ``reports/benchmark.json``
        gt_dict: 显式 ground truth;若为 None 则从 CSV 行推断
            (本函数默认从 ``gt_dict`` 读取;调用方若需要重新生成,
            可先调 ``write_synthetic_csv`` 取 gt_dict)
        seed: 重新生成三源记录时的随机种子(默认 42)
        engine: 字段级规则引擎;默认 None

    Returns:
        ``BenchmarkResult``
    """
    rows = load_synthetic_csv(csv_path)
    if not rows:
        raise ValueError(f"benchmark CSV 为空: {csv_path}")

    # 重建三源记录(必须与 generate_synthetic_records 完全一致)
    n_rows = len(rows)
    pdf_out: List[Dict[str, Any]] = []
    his_out: List[Record] = []
    xml_out: List[MedicalRecord] = []
    inferred_gt: Dict[str, List[str]] = {}

    rng = random.Random(seed)
    for idx, row in enumerate(rows, start=1):
        inp = row.get("inpatient_no", "").strip()
        scenario = row.get("scenario", "").strip() or SCENARIO_NORMAL
        field_diff = row.get("field_diff", "").strip()

        # 与 generate_synthetic_records 相同的 offset_days 计算:
        # idx → 序号;offset = rng.randint(0, 360) 顺序由 rng 决定,
        # 我们重放 rng.randint(0, 360) 序列来还原 base_date
        offset_days = rng.randint(0, 360)
        base_date = date(2024, 1, 1) + timedelta(days=offset_days)
        # 还要重放 rng.shuffle —— 但顺序无所谓,只要每行的 scenario 决定正确即可。
        # 直接按 CSV 中的 scenario 重建,不再依赖 rng.shuffle 序列。
        base = _base_record(inp, base_date)

        # field_diff 也要从 CSV 读出(覆盖 _inject_scenario 内部的 rng.choice)
        if scenario != SCENARIO_NORMAL and field_diff:
            pdf, his, xml = _inject_scenario(base, scenario, field_diff)
            inferred_gt[inp] = [field_diff]
        else:
            pdf, his, xml = _inject_scenario(base, SCENARIO_NORMAL, "")
        pdf_out.append(pdf)
        his_out.append(his)
        xml_out.append(xml)

    use_gt = gt_dict if gt_dict is not None else inferred_gt
    eng = engine or build_default_engine()

    result = compare(
        records_pdf=pdf_out,
        records_his=his_out,
        records_xml=xml_out,
        ground_truth=use_gt,
        engine=eng,
    )

    # 写 JSON
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "csv_path": str(csv_path),
        "n_rows": n_rows,
        "benchmark": result.to_dict(),
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # 一行 stdout 总结
    summary = (
        f"benchmark: naive_f1={result.naive.f1:.3f} "
        f"field_f1={result.field_level.f1:.3f} "
        f"delta_f1={result.delta_f1:+.3f} "
        f"hard_pass={result.hard_pass}"
    )
    print(summary)
    return result


# ---------------------------------------------------------------------------
# 异常:benchmark 硬验收失败
# ---------------------------------------------------------------------------


class BenchmarkAssertionError(AssertionError):
    """字段级 F1 < 朴素 F1 + 0.2 时抛出."""


def assert_hard_pass(result: BenchmarkResult) -> None:
    """硬验收断言:字段级 F1 ≥ 朴素 F1 + 0.2."""
    if not result.hard_pass:
        raise BenchmarkAssertionError(
            f"字段级引擎 F1 ({result.field_level.f1:.4f}) < "
            f"朴素 F1 ({result.naive.f1:.4f}) + {result.delta_f1_threshold} "
            f"(实际 delta_f1={result.delta_f1:.4f})"
        )


__all__ = [
    "SCENARIO_NORMAL",
    "SCENARIO_MISSING",
    "SCENARIO_CALIBER_MISMATCH",
    "SCENARIO_CODE_VERSION_MISMATCH",
    "SCENARIO_RANGE_OVERFLOW",
    "ALL_SCENARIOS",
    "SCENARIO_TO_DIFF_TYPE",
    "DELTA_F1_THRESHOLD",
    "DEFAULT_DICT_DIR",
    "RowAlignment",
    "MetricsResult",
    "BenchmarkResult",
    "BaselineRowAligner",
    "build_default_engine",
    "compute_metrics",
    "compare",
    "run_field_level_diff",
    "generate_synthetic_records",
    "write_synthetic_csv",
    "load_synthetic_csv",
    "run_benchmark",
    "BenchmarkAssertionError",
    "assert_hard_pass",
    "ICD10_SAMPLE_CODES",
    "ICD9CM3_SAMPLE_CODES",
]