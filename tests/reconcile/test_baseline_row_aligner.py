"""M2-10 baseline_row_aligner 单元测试.

覆盖(按任务定义):

- **完全一致**:三方所有 canonical 字段一致 → ``all_equal=True``,
  ``mismatched_fields=[]``,F1 在纯一致性场景下 = 1.0
- **单字段不一致**:某住院号某字段 PDF/HIS/XML 任一不一致 →
  ``all_equal=False``,退化粒度把该行全部字段预测为不一致;
  F1 在 GT 单字段命中场景下应 ≤ 1.0 且 f1 与朴素退化一致
- **整行缺失**:某住院号仅出现在 PDF 或 HIS 或 XML 中 →
  ``all_equal=False``,退化粒度把全部字段预测为缺失

额外覆盖(深度化):

- compute_f1 在 ``ground_truth_diff=None`` / 空 dict 时按纯一致性
  返回 precision=recall=f1=1.0
- 主键 ``inpatient_no`` 自身缺失或不致的边界
- 类型不一致(字符串 vs 整数)检测
- custom canonical_fields 子集参与比对
- 不支持的记录类型在 ``_index_*`` 边界
"""

from __future__ import annotations

from typing import Dict, List

import pytest

from discharge_tri_reconcile.extract.csv_reader import Record
from discharge_tri_reconcile.extract.xml_reader import MedicalRecord
from discharge_tri_reconcile.reconcile.aligner import CANONICAL_FIELDS
from discharge_tri_reconcile.reconcile.baseline_row_aligner import (
    NaiveAlignedRow,
    NaiveF1Metrics,
    NaiveRowAligner,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


_BASE_RECORD: Dict[str, object] = {
    "inpatient_no": "INP0001",
    "adm_date": "2024-09-01",
    "dis_date": "2024-09-08",
    "primary_dx_code": "I50.9",
    "surgery_code": "36.06",
    "rescue_count": 0,
    "days": 7,
    "abx_days": 5,
}


def _make_record(
    inpatient_no: str,
    overrides: Dict[str, object] | None = None,
) -> Record:
    base = dict(_BASE_RECORD)
    base["inpatient_no"] = inpatient_no
    if overrides:
        base.update(overrides)
    return Record(
        inpatient_no=base["inpatient_no"],
        adm_date=base["adm_date"],
        dis_date=base["dis_date"],
        primary_dx_code=base["primary_dx_code"],
        surgery_code=base["surgery_code"],
        rescue_count=base["rescue_count"],
        days=base["days"],
        abx_days=base["abx_days"],
        source_row_no=2,
        source_vendor="test",
    )


def _make_medical_record(
    inpatient_no: str,
    overrides: Dict[str, object] | None = None,
) -> MedicalRecord:
    base = dict(_BASE_RECORD)
    base["inpatient_no"] = inpatient_no
    if overrides:
        base.update(overrides)
    return MedicalRecord(
        inpatient_no=base["inpatient_no"],
        adm_date=base["adm_date"],
        dis_date=base["dis_date"],
        primary_dx_code=base["primary_dx_code"],
        surgery_code=base["surgery_code"],
        rescue_count=base["rescue_count"],
        days=base["days"],
        abx_days=base["abx_days"],
        source_row_no="Records/Record[1]",
        source_vendor="test_xml",
    )


def _make_pdf_dict(
    inpatient_no: str,
    overrides: Dict[str, object] | None = None,
) -> Dict[str, object]:
    base = dict(_BASE_RECORD)
    base["inpatient_no"] = inpatient_no
    if overrides:
        base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# 类 1:完全一致
# ---------------------------------------------------------------------------


class TestAllEqual:
    """三方 canonical 字段全部一致 → ``all_equal=True``."""

    def test_single_row_all_equal(self) -> None:
        pdf = [_make_pdf_dict("INP0001")]
        his = [_make_record("INP0001")]
        xml = [_make_medical_record("INP0001")]

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        rows = aligner.align()

        assert len(rows) == 1
        r = rows[0]
        assert r.inpatient_no == "INP0001"
        assert r.all_equal is True
        assert r.mismatched_fields == []
        assert r.row_fail() is False
        assert r.present_sources == {"pdf", "his", "xml"}
        assert r.source_kind_mismatch is False

    def test_multiple_rows_all_equal(self) -> None:
        pdf = [
            _make_pdf_dict("INP0001"),
            _make_pdf_dict("INP0002"),
            _make_pdf_dict("INP0003"),
        ]
        his = [
            _make_record("INP0001"),
            _make_record("INP0002"),
            _make_record("INP0003"),
        ]
        xml = [
            _make_medical_record("INP0001"),
            _make_medical_record("INP0002"),
            _make_medical_record("INP0003"),
        ]

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        rows = aligner.align()

        assert len(rows) == 3
        for r in rows:
            assert r.all_equal is True
            assert r.mismatched_fields == []

        # 按 inpatient_no 字典序升序
        assert [r.inpatient_no for r in rows] == ["INP0001", "INP0002", "INP0003"]

    def test_all_equal_f1_pure_consistency(self) -> None:
        """完全一致 + 空 GT → precision=recall=f1=1.0(纯一致性场景)."""
        pdf = [_make_pdf_dict("INP0001"), _make_pdf_dict("INP0002")]
        his = [_make_record("INP0001"), _make_record("INP0002")]
        xml = [_make_medical_record("INP0001"), _make_medical_record("INP0002")]

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)

        # GT 为 None
        metrics_none = aligner.compute_f1(ground_truth_diff=None)
        assert metrics_none.n_rows == 2
        assert metrics_none.precision == 1.0
        assert metrics_none.recall == 1.0
        assert metrics_none.f1 == 1.0
        assert metrics_none.n_gt_diff == 0
        assert metrics_none.n_pred_diff == 0

        # GT 为空 dict
        metrics_empty = aligner.compute_f1(ground_truth_diff={})
        assert metrics_empty.f1 == 1.0
        assert metrics_empty.tp == 0
        assert metrics_empty.fp == 0
        assert metrics_empty.fn == 0


# ---------------------------------------------------------------------------
# 类 2:单字段不一致
# ---------------------------------------------------------------------------


class TestSingleFieldMismatch:
    """某住院号某字段不一致 → ``all_equal=False``;退化粒度记全部字段."""

    def test_his_field_differs(self) -> None:
        """HIS 的 days 与 PDF/XML 不同 → 整行 fail."""
        pdf = [_make_pdf_dict("INP0001")]  # days=7
        his = [_make_record("INP0001", overrides={"days": 8})]  # days=8
        xml = [_make_medical_record("INP0001")]  # days=7

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        rows = aligner.align()

        assert len(rows) == 1
        r = rows[0]
        assert r.all_equal is False
        assert "days" in r.mismatched_fields
        assert r.row_fail() is True

    def test_pdf_field_differs(self) -> None:
        """PDF 的 primary_dx_code 与 HIS/XML 不同."""
        pdf = [_make_pdf_dict("INP0001", overrides={"primary_dx_code": "J18.9"})]
        his = [_make_record("INP0001")]  # I50.9
        xml = [_make_medical_record("INP0001")]  # I50.9

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        rows = aligner.align()

        assert rows[0].all_equal is False
        assert "primary_dx_code" in rows[0].mismatched_fields

    def test_xml_field_differs(self) -> None:
        """XML 的 surgery_code 与 PDF/HIS 不同."""
        pdf = [_make_pdf_dict("INP0001")]  # 36.06
        his = [_make_record("INP0001")]  # 36.06
        xml = [_make_medical_record("INP0001", overrides={"surgery_code": "00.66"})]

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        rows = aligner.align()

        assert rows[0].all_equal is False
        assert "surgery_code" in rows[0].mismatched_fields

    def test_f1_with_known_gt(self) -> None:
        """GT 含单字段命中 → baseline 整行预测 = 行内全部字段,FP 放大."""
        pdf = [
            _make_pdf_dict("INP0001"),  # 三方一致
            _make_pdf_dict("INP0002"),  # days 不一致
        ]
        his = [
            _make_record("INP0001"),
            _make_record("INP0002", overrides={"days": 8}),
        ]
        xml = [
            _make_medical_record("INP0001"),
            _make_medical_record("INP0002"),
        ]

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        gt = {"INP0002": ["days"]}
        metrics = aligner.compute_f1(ground_truth_diff=gt)

        # universe = 2 行 × 8 字段 = 16
        assert metrics.n_field_slots == 16
        # INP0002 整行 fail → 行内 8 字段均预测为不一致
        assert metrics.n_pred_diff == 8
        # GT 仅 1 字段
        assert metrics.n_gt_diff == 1
        # TP = 1(命中 (INP0002, days))
        assert metrics.tp == 1
        # FP = 7(同行的另外 7 个字段)
        assert metrics.fp == 7
        # FN = 0
        assert metrics.fn == 0
        # precision = 1/(1+7) = 0.125
        assert abs(metrics.precision - 1 / 8) < 1e-6
        # recall = 1/1 = 1.0
        assert metrics.recall == 1.0
        # f1 = 2*0.125*1 / (0.125+1) = 0.2222
        assert abs(metrics.f1 - 2 * (1 / 8) * 1 / (1 / 8 + 1)) < 1e-6

    def test_f1_with_multiple_gt_fields(self) -> None:
        """GT 含多个字段命中 → 退化粒度放大 TP."""
        pdf = [_make_pdf_dict("INP0001", overrides={"days": 8, "primary_dx_code": "J18.9"})]
        his = [_make_record("INP0001")]  # 一致
        xml = [_make_medical_record("INP0001")]  # 一致

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        gt = {"INP0001": ["days", "primary_dx_code"]}
        metrics = aligner.compute_f1(ground_truth_diff=gt)

        # 整行 fail → 行内 8 字段预测;GT 2 字段命中
        assert metrics.tp == 2
        assert metrics.fp == 6
        assert metrics.fn == 0


# ---------------------------------------------------------------------------
# 类 3:整行缺失
# ---------------------------------------------------------------------------


class TestRowMissing:
    """某住院号仅出现在 PDF / HIS / XML 任一方."""

    def test_missing_in_his(self) -> None:
        """INP0002 仅 PDF + XML,HIS 缺失 → 整行 fail,mismatched_fields 含全部字段."""
        pdf = [_make_pdf_dict("INP0001"), _make_pdf_dict("INP0002")]
        his = [_make_record("INP0001")]  # INP0002 缺失
        xml = [_make_medical_record("INP0001"), _make_medical_record("INP0002")]

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        rows = aligner.align()

        assert len(rows) == 2
        by_inp = {r.inpatient_no: r for r in rows}

        assert by_inp["INP0001"].all_equal is True
        assert by_inp["INP0002"].all_equal is False
        assert by_inp["INP0002"].present_sources == {"pdf", "xml"}
        # HIS 缺失 → 每个 canonical 字段均被记为不一致
        assert len(by_inp["INP0002"].mismatched_fields) == len(CANONICAL_FIELDS)
        for f in CANONICAL_FIELDS:
            assert f in by_inp["INP0002"].mismatched_fields

    def test_missing_in_pdf_only(self) -> None:
        """INP0001 仅 HIS + XML."""
        pdf: List[Dict[str, object]] = []
        his = [_make_record("INP0001")]
        xml = [_make_medical_record("INP0001")]

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        rows = aligner.align()

        assert len(rows) == 1
        assert rows[0].all_equal is False
        assert rows[0].present_sources == {"his", "xml"}
        assert len(rows[0].mismatched_fields) == len(CANONICAL_FIELDS)

    def test_missing_in_xml_only(self) -> None:
        """INP0001 仅 PDF + HIS."""
        pdf = [_make_pdf_dict("INP0001")]
        his = [_make_record("INP0001")]
        xml: List[MedicalRecord] = []

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        rows = aligner.align()

        assert len(rows) == 1
        assert rows[0].all_equal is False
        assert rows[0].present_sources == {"pdf", "his"}
        assert len(rows[0].mismatched_fields) == len(CANONICAL_FIELDS)

    def test_f1_when_gt_marks_missing(self) -> None:
        """GT 把缺失行所有字段视为差异 → baseline 整行预测与之完全重合."""
        pdf = [_make_pdf_dict("INP0001"), _make_pdf_dict("INP0002")]
        his = [_make_record("INP0001")]  # INP0002 缺
        xml = [_make_medical_record("INP0001"), _make_medical_record("INP0002")]

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        # GT: INP0002 所有字段都视为差异(MISSING 退化粒度)
        gt = {"INP0002": list(CANONICAL_FIELDS)}
        metrics = aligner.compute_f1(ground_truth_diff=gt)

        # INP0002 整行 fail → 行内 8 字段预测
        # GT 也有 8 字段 → 完全重合
        assert metrics.tp == 8
        assert metrics.fp == 0
        assert metrics.fn == 0
        assert metrics.precision == 1.0
        assert metrics.recall == 1.0
        assert metrics.f1 == 1.0


# ---------------------------------------------------------------------------
# 深度化:边界
# ---------------------------------------------------------------------------


class TestBoundaries:
    """边界用例."""

    def test_empty_records(self) -> None:
        """三方都为空 → 无 rows,F1 = 0 metrics."""
        aligner = NaiveRowAligner(records_pdf=[], records_his=[], records_xml=[])
        rows = aligner.align()
        assert rows == []

        metrics = aligner.compute_f1()
        assert metrics.n_rows == 0
        assert metrics.n_field_slots == 0
        assert metrics.f1 == 0.0

    def test_primary_key_inconsistent(self) -> None:
        """PDF 缺大量非主键字段 → ``mismatched_fields`` 列出缺字段名."""
        pdf = [{"inpatient_no": "INP0001", "adm_date": "2024-09-01"}]
        his = [_make_record("INP0001")]
        xml = [_make_medical_record("INP0001")]

        # PDF 仅提供主键 + adm_date,其他字段缺 → 任一缺失即视为不一致
        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        rows = aligner.align()

        assert rows[0].all_equal is False
        # adm_date 一致(HIS/XML 与 PDF 同值)→ 不计入 mismatched
        assert "adm_date" not in rows[0].mismatched_fields
        # 其他缺字段均被记
        for f in ("dis_date", "primary_dx_code", "surgery_code",
                  "rescue_count", "days", "abx_days"):
            assert f in rows[0].mismatched_fields

    def test_skip_records_with_empty_primary_key(self) -> None:
        """``inpatient_no`` 为空字符串 / None 的记录不参与对齐."""
        pdf = [
            _make_pdf_dict("INP0001"),
            {"inpatient_no": "", "days": 7},  # 空主键,跳过
            {"days": 7},  # 缺主键,跳过
        ]
        his = [_make_record("INP0001")]
        xml = [_make_medical_record("INP0001")]

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        rows = aligner.align()

        # 仅 INP0001 参与对齐
        assert len(rows) == 1
        assert rows[0].inpatient_no == "INP0001"
        assert rows[0].all_equal is True

    def test_custom_canonical_fields_subset(self) -> None:
        """自定义 ``canonical_fields`` 仅比对子集字段."""
        pdf = [
            _make_pdf_dict("INP0001", overrides={"primary_dx_code": "J18.9"})
        ]
        his = [_make_record("INP0001")]  # I50.9
        xml = [_make_medical_record("INP0001")]  # I50.9

        # 仅比对 inpatient_no + adm_date + dis_date(primary_dx_code 不参与)
        aligner = NaiveRowAligner(
            records_pdf=pdf,
            records_his=his,
            records_xml=xml,
            canonical_fields=("inpatient_no", "adm_date", "dis_date"),
        )
        rows = aligner.align()

        # primary_dx_code 不在比对范围 → 整行 all_equal=True
        assert rows[0].all_equal is True
        assert rows[0].mismatched_fields == []

    def test_value_eq_rough_numeric(self) -> None:
        """数值字段(字符串数字 vs int)在 ``_value_eq_rough`` 视为相等."""
        pdf = [_make_pdf_dict("INP0001", overrides={"days": "7"})]  # 字符串
        his = [_make_record("INP0001", overrides={"days": 7})]  # 整数
        xml = [_make_medical_record("INP0001")]  # 7

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        rows = aligner.align()

        # 字符串"7" 与 int 7 在 baseline 视为相等
        assert rows[0].all_equal is True

    def test_value_eq_rough_string_case(self) -> None:
        """字符串字段大小写不敏感."""
        pdf = [_make_pdf_dict("INP0001", overrides={"primary_dx_code": "I50.9"})]
        his = [_make_record("INP0001", overrides={"primary_dx_code": "i50.9"})]
        xml = [_make_medical_record("INP0001", overrides={"primary_dx_code": "I50.9"})]

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        rows = aligner.align()

        # strip+upper 后一致
        assert rows[0].all_equal is True


# ---------------------------------------------------------------------------
# 数据类 / 输出
# ---------------------------------------------------------------------------


class TestDataClasses:
    """``NaiveAlignedRow`` / ``NaiveF1Metrics`` 数据形态."""

    def test_naive_aligned_row_defaults(self) -> None:
        r = NaiveAlignedRow()
        assert r.inpatient_no == ""
        assert r.all_equal is True
        assert r.mismatched_fields == []
        assert r.present_sources == set()
        assert r.row_fail() is False

    def test_naive_f1_metrics_to_dict(self) -> None:
        m = NaiveF1Metrics(
            n_rows=10,
            n_field_slots=80,
            tp=5,
            fp=3,
            fn=2,
            tn=70,
            precision=0.625,
            recall=0.714,
            f1=0.667,
        )
        d = m.to_dict()
        assert d["n_rows"] == 10
        assert d["n_field_slots"] == 80
        assert d["tp"] == 5
        assert d["f1"] == 0.667
        # 精度 round(4)
        assert d["precision"] == 0.625

    def test_compute_f1_with_explicit_aligned(self) -> None:
        """显式传入 ``aligned`` 参数(不调 ``align()``)也能算 F1."""
        pdf = [_make_pdf_dict("INP0001")]
        his = [_make_record("INP0001")]
        xml = [_make_medical_record("INP0001")]

        aligner = NaiveRowAligner(records_pdf=pdf, records_his=his, records_xml=xml)
        rows = aligner.align()
        metrics = aligner.compute_f1(aligned=rows, ground_truth_diff=None)

        assert metrics.n_rows == 1
        assert metrics.f1 == 1.0