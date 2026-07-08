"""FieldAligner 单元测试."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List

import pytest

from discharge_tri_reconcile.extract.csv_reader import (
    MISSING_STRATEGY_WARN,
    HisCsvReader,
    Record,
)
from discharge_tri_reconcile.extract.xml_reader import MedicalRecord
from discharge_tri_reconcile.reconcile.aligner import (
    CANONICAL_FIELDS,
    AlignedField,
    AlignedRecord,
    FieldAligner,
    FieldSource,
)


# ---------------------------------------------------------------------------
# fixtures: 三方 record 构造
# ---------------------------------------------------------------------------


def _make_his(
    inpatient_no: str,
    adm_date: str = "2024-09-01",
    dis_date: str = "2024-09-10",
    primary_dx_code: str = "I50.9",
    surgery_code: str = "36.06",
    rescue_count: int = 0,
    days: int = 9,
    abx_days: int = 5,
    source_row_no: int = 2,
) -> Record:
    return Record(
        inpatient_no=inpatient_no,
        adm_date=adm_date,
        dis_date=dis_date,
        primary_dx_code=primary_dx_code,
        surgery_code=surgery_code,
        rescue_count=rescue_count,
        days=days,
        abx_days=abx_days,
        source_row_no=source_row_no,
        source_vendor="A",
        missing_fields=[],
    )


def _make_xml(
    inpatient_no: str,
    adm_date: str = "2024-09-01",
    dis_date: str = "2024-09-10",
    primary_dx_code: str = "I50.9",
    surgery_code: str = "36.06",
    rescue_count: int = 0,
    days: int = 9,
    abx_days: int = 5,
    source_xpath: str = "Records/Record[1]",
) -> MedicalRecord:
    return MedicalRecord(
        inpatient_no=inpatient_no,
        adm_date=adm_date,
        dis_date=dis_date,
        primary_dx_code=primary_dx_code,
        surgery_code=surgery_code,
        rescue_count=rescue_count,
        days=days,
        abx_days=abx_days,
        source_row_no=source_xpath,
        source_vendor="XML",
        missing_fields=[],
    )


def _make_pdf(
    inpatient_no: str,
    **overrides: Any,
) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "inpatient_no": inpatient_no,
        "adm_date": "2024-09-01",
        "dis_date": "2024-09-10",
        "primary_dx_code": "I50.9",
        "surgery_code": "36.06",
        "rescue_count": 0,
        "days": 9,
        "abx_days": 5,
        "source_pdf_page": 1,
        "source_pdf_bbox": [100, 200, 300, 220],
        "source_kind": "pdf",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# TestFieldAlignerIndex
# ---------------------------------------------------------------------------


class TestFieldAlignerIndex:
    """字段对齐基本行为."""

    def test_align_three_way_consistent(self):
        """三方完全一致 → values_agree=True / agree_count=3."""
        aligner = FieldAligner()
        rec_pdf = [_make_pdf("INP001")]
        rec_his = [_make_his("INP001")]
        rec_xml = [_make_xml("INP001")]
        aligned = aligner.align(rec_pdf, rec_his, rec_xml)
        assert len(aligned) == 1
        rec = aligned[0]
        assert rec.inpatient_no == "INP001"
        assert rec.missing_in_sources == set()
        # 每字段三方一致
        for f in rec.fields:
            assert f.values_agree, f"{f.field_name} should agree"
            assert f.agree_count == 3

    def test_align_two_way_missing_one_source(self):
        """HIS 缺一条 → 该住院号 missing_in_sources={'his'}."""
        aligner = FieldAligner()
        rec_pdf = [_make_pdf("INP001")]
        rec_xml = [_make_xml("INP001")]
        aligned = aligner.align(rec_pdf, [], rec_xml)
        assert len(aligned) == 1
        rec = aligned[0]
        assert rec.missing_in_sources == {"his"}
        # his_value 全部为 None
        for f in rec.fields:
            assert f.his_value is None
            assert f.pdf_value is not None
            assert f.xml_value is not None

    def test_align_pdf_only(self):
        """仅 PDF 一方 → 其他两方全 missing."""
        aligner = FieldAligner()
        rec_pdf = [_make_pdf("INP001")]
        aligned = aligner.align(rec_pdf, [], [])
        assert len(aligned) == 1
        rec = aligned[0]
        assert rec.missing_in_sources == {"his", "xml"}
        assert rec.fields[0].sources.keys() == {"pdf"}

    def test_align_multiple_records(self):
        """多个住院号 → 按字典序排序."""
        aligner = FieldAligner()
        rec_pdf = [_make_pdf("INP002"), _make_pdf("INP001")]
        rec_his = [_make_his("INP002"), _make_his("INP001")]
        aligned = aligner.align(rec_pdf, rec_his, [])
        nos = [r.inpatient_no for r in aligned]
        assert nos == ["INP001", "INP002"]

    def test_align_filter_empty_inpatient_no(self):
        """空 inpatient_no 的记录不入对账."""
        aligner = FieldAligner()
        rec_pdf = [_make_pdf(""), _make_pdf("INP001")]
        rec_his = [_make_his("INP001")]
        aligned = aligner.align(rec_pdf, rec_his, [])
        nos = [r.inpatient_no for r in aligned]
        assert "INP001" in nos
        assert "" not in nos

    def test_align_field_name_canonical(self):
        """CANONICAL_FIELDS 顺序与字段名一致."""
        aligner = FieldAligner()
        aligned = aligner.align([_make_pdf("INP001")], [_make_his("INP001")], [])
        rec = aligned[0]
        field_names = [f.field_name for f in rec.fields]
        assert field_names == list(CANONICAL_FIELDS)

    def test_align_field_value_mismatch(self):
        """三方字段值不一致 → values_agree=False / agree_count < present 数."""
        aligner = FieldAligner()
        rec_pdf = [_make_pdf("INP001", primary_dx_code="I50.9")]
        rec_his = [_make_his("INP001", primary_dx_code="I50.0")]  # 不一致
        rec_xml = [_make_xml("INP001", primary_dx_code="I50.9")]
        aligned = aligner.align(rec_pdf, rec_his, rec_xml)
        rec = aligned[0]
        dx_field = next(f for f in rec.fields if f.field_name == "primary_dx_code")
        assert dx_field.values_agree is False
        assert dx_field.agree_count == 2  # pdf 与 xml 一致

    def test_align_value_eq_numeric_string_vs_int(self):
        """数值字段 '9' vs 9 应视为一致."""
        aligner = FieldAligner()
        rec_pdf = [_make_pdf("INP001", days="9")]
        rec_his = [_make_his("INP001", days=9)]
        aligned = aligner.align(rec_pdf, rec_his, [])
        rec = aligned[0]
        days_field = next(f for f in rec.fields if f.field_name == "days")
        assert days_field.values_agree is True


# ---------------------------------------------------------------------------
# TestFieldSource
# ---------------------------------------------------------------------------


class TestFieldSource:
    def test_is_missing_true(self):
        assert FieldSource(value=None).is_missing() is True
        assert FieldSource(value="").is_missing() is True
        assert FieldSource(value="  ").is_missing() is True

    def test_is_missing_false(self):
        assert FieldSource(value="X").is_missing() is False
        assert FieldSource(value=0).is_missing() is False
        assert FieldSource(value=False).is_missing() is False


# ---------------------------------------------------------------------------
# TestAlignedRecord
# ---------------------------------------------------------------------------


class TestAlignedRecord:
    def test_present_sources(self):
        rec = AlignedRecord(
            inpatient_no="X",
            fields=[
                AlignedField(
                    field_name="x",
                    pdf_value="1",
                    his_value=None,
                    xml_value="1",
                    sources={
                        "pdf": FieldSource(value="1"),
                        "xml": FieldSource(value="1"),
                    },
                )
            ],
        )
        f = rec.fields[0]
        assert f.present_sources() == ["pdf", "xml"]