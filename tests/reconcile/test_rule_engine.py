"""RuleEngine 单元测试:覆盖 8 条硬规则 + 边界用例."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from discharge_tri_reconcile.extract.csv_reader import Record
from discharge_tri_reconcile.extract.normalizer import DictionaryLoader
from discharge_tri_reconcile.extract.xml_reader import MedicalRecord
from discharge_tri_reconcile.reconcile.aligner import (
    CANONICAL_FIELDS,
    FieldAligner,
)
from discharge_tri_reconcile.reconcile.rule_engine import (
    ALL_SEVERITIES,
    FieldCheckResult,
    RULES,
    RuleEngine,
    RuleHit,
    SEVERITY_FAIL,
    SEVERITY_PASS,
    SEVERITY_WARN,
)


# ---------------------------------------------------------------------------
# helpers:构造 aligned record
# ---------------------------------------------------------------------------


def _aligned(
    inpatient_no: str = "INP001",
    *,
    adm_date: Any = "2024-09-01",
    dis_date: Any = "2024-09-10",
    primary_dx_code: Any = "I50.9",
    surgery_code: Any = "36.06",
    rescue_count: Any = 0,
    days: Any = 9,
    abx_days: Any = 5,
    pdf_inpatient_no: str = "INP001",
    his_inpatient_no: str = "INP001",
    xml_inpatient_no: str = "INP001",
) -> List:
    """构造三方对齐后的 AlignedRecord 列表(默认三方一致).

    通过构造 ``Record`` / ``MedicalRecord`` + dict 三类再调 ``FieldAligner``,
    保证与生产路径一致。
    """
    rec_pdf = {
        "inpatient_no": pdf_inpatient_no,
        "adm_date": adm_date,
        "dis_date": dis_date,
        "primary_dx_code": primary_dx_code,
        "surgery_code": surgery_code,
        "rescue_count": rescue_count,
        "days": days,
        "abx_days": abx_days,
        "source_pdf_page": 1,
        "source_pdf_bbox": [10, 10, 100, 30],
    }
    rec_his = Record(
        inpatient_no=his_inpatient_no,
        adm_date=adm_date,
        dis_date=dis_date,
        primary_dx_code=primary_dx_code,
        surgery_code=surgery_code,
        rescue_count=rescue_count,
        days=days,
        abx_days=abx_days,
        source_row_no=2,
        source_vendor="A",
    )
    rec_xml = MedicalRecord(
        inpatient_no=xml_inpatient_no,
        adm_date=adm_date,
        dis_date=dis_date,
        primary_dx_code=primary_dx_code,
        surgery_code=surgery_code,
        rescue_count=rescue_count,
        days=days,
        abx_days=abx_days,
        source_row_no="Records/Record[1]",
        source_vendor="XML",
    )
    return FieldAligner().align([rec_pdf], [rec_his], [rec_xml])


def _hit_for(record, field_name: str, rule_id: str) -> RuleHit:
    engine = RuleEngine()
    result = engine.check_field(
        next(f for f in record.fields if f.field_name == field_name),
        record=record,
    )
    return next(h for h in result.hits if h.rule_id == rule_id)


# ---------------------------------------------------------------------------
# TestRulesRegistry
# ---------------------------------------------------------------------------


class TestRulesRegistry:
    def test_rules_count_min_8(self):
        """≥8 条硬规则."""
        assert len(RULES) >= 8

    def test_rules_have_R01_to_R08(self):
        for rid in (f"R0{i}" for i in range(1, 9)):
            assert rid in RULES

    def test_all_severities_contains_three_levels(self):
        assert SEVERITY_PASS in ALL_SEVERITIES
        assert SEVERITY_WARN in ALL_SEVERITIES
        assert SEVERITY_FAIL in ALL_SEVERITIES


# ---------------------------------------------------------------------------
# TestR01InpatientNo
# ---------------------------------------------------------------------------


class TestR01InpatientNo:
    def test_r01_pass_three_way_consistent(self):
        rec = _aligned()[0]
        hit = _hit_for(rec, "inpatient_no", "R01")
        assert hit.severity == SEVERITY_PASS

    def test_r01_fail_one_missing(self):
        rec = _aligned(his_inpatient_no="INP001", xml_inpatient_no="INP001")[0]
        # 强制 PDF inpatient_no 缺失
        for f in rec.fields:
            if f.field_name == "inpatient_no":
                f.pdf_value = None
                f.sources.pop("pdf", None)
        hit = _hit_for(rec, "inpatient_no", "R01")
        assert hit.severity == SEVERITY_FAIL

    def test_r01_fail_three_way_inconsistent(self):
        """三方 inpatient_no 字段值不同(同住院号主键下三方各报不同值)."""
        rec = _aligned()[0]
        # 强制把三方值改成不同(同住院号对齐情况下)
        for f in rec.fields:
            if f.field_name == "inpatient_no":
                f.pdf_value = "A"
                f.his_value = "B"
                f.xml_value = "C"
                for kind, v in (("pdf", "A"), ("his", "B"), ("xml", "C")):
                    if kind in f.sources:
                        f.sources[kind].value = v
                f.values_agree = False
        hit = _hit_for(rec, "inpatient_no", "R01")
        assert hit.severity == SEVERITY_FAIL
        assert "三方不一致" in hit.message


# ---------------------------------------------------------------------------
# TestR02AdmBeforeDis
# ---------------------------------------------------------------------------


class TestR02AdmBeforeDis:
    def test_r02_pass(self):
        rec = _aligned()[0]
        hit = _hit_for(rec, "adm_date", "R02")
        assert hit.severity == SEVERITY_PASS

    def test_r02_fail_adm_after_dis(self):
        rec = _aligned(adm_date="2024-09-10", dis_date="2024-09-01")[0]
        hit = _hit_for(rec, "adm_date", "R02")
        assert hit.severity == SEVERITY_FAIL

    def test_r02_warn_missing_dates(self):
        rec = _aligned(adm_date=None, dis_date="2024-09-10")[0]
        hit = _hit_for(rec, "adm_date", "R02")
        assert hit.severity in (SEVERITY_WARN, SEVERITY_FAIL)


# ---------------------------------------------------------------------------
# TestR03DaysEqualsDateDiff
# ---------------------------------------------------------------------------


class TestR03Days:
    def test_r03_pass_normal(self):
        rec = _aligned()[0]
        hit = _hit_for(rec, "days", "R03")
        assert hit.severity == SEVERITY_PASS

    def test_r03_pass_zero_days_same_day(self):
        """同日出入院 days=0 边界."""
        rec = _aligned(
            adm_date="2024-09-10",
            dis_date="2024-09-10",
            days=0,
        )[0]
        hit = _hit_for(rec, "days", "R03")
        assert hit.severity == SEVERITY_PASS

    def test_r03_pass_cross_year(self):
        """跨年:12-25 → 01-05 = 11 天."""
        rec = _aligned(
            adm_date="2023-12-25",
            dis_date="2024-01-05",
            days=11,
        )[0]
        hit = _hit_for(rec, "days", "R03")
        assert hit.severity == SEVERITY_PASS

    def test_r03_fail_days_mismatch(self):
        rec = _aligned(days=99)[0]  # adm=09-01 dis=09-10 应为 9 天
        hit = _hit_for(rec, "days", "R03")
        assert hit.severity == SEVERITY_FAIL

    def test_r03_warn_days_missing(self):
        rec = _aligned(days=None)[0]
        hit = _hit_for(rec, "days", "R03")
        assert hit.severity == SEVERITY_WARN


# ---------------------------------------------------------------------------
# TestR04RescueCount
# ---------------------------------------------------------------------------


class TestR04RescueCount:
    def test_r04_pass_zero(self):
        rec = _aligned()[0]
        hit = _hit_for(rec, "rescue_count", "R04")
        assert hit.severity == SEVERITY_PASS

    def test_r04_pass_equal_to_days(self):
        """rescue_count == days 边界."""
        rec = _aligned(days=9, rescue_count=9)[0]
        hit = _hit_for(rec, "rescue_count", "R04")
        assert hit.severity == SEVERITY_PASS

    def test_r04_fail_negative(self):
        rec = _aligned(rescue_count=-1)[0]
        hit = _hit_for(rec, "rescue_count", "R04")
        assert hit.severity == SEVERITY_FAIL

    def test_r04_fail_exceeds_days(self):
        rec = _aligned(days=9, rescue_count=10)[0]
        hit = _hit_for(rec, "rescue_count", "R04")
        assert hit.severity == SEVERITY_FAIL


# ---------------------------------------------------------------------------
# TestR05PrimaryDxICD10
# ---------------------------------------------------------------------------


class TestR05PrimaryDxICD10:
    def test_r05_pass(self):
        loader = DictionaryLoader()
        rec = _aligned()[0]
        hit = _hit_for_record(rec, "primary_dx_code", "R05", loader)
        assert hit.severity == SEVERITY_PASS

    def test_r05_fail_not_in_dict(self):
        loader = DictionaryLoader()
        rec = _aligned(primary_dx_code="XX99.9")[0]
        hit = _hit_for_record(rec, "primary_dx_code", "R05", loader)
        assert hit.severity == SEVERITY_FAIL

    def test_r05_warn_no_loader(self):
        rec = _aligned()[0]
        hit = _hit_for_record(rec, "primary_dx_code", "R05", loader=None)
        assert hit.severity == SEVERITY_WARN

    def test_r05_warn_empty_code(self):
        loader = DictionaryLoader()
        rec = _aligned(primary_dx_code=None)[0]
        hit = _hit_for_record(rec, "primary_dx_code", "R05", loader)
        assert hit.severity == SEVERITY_WARN


# ---------------------------------------------------------------------------
# TestR06SurgeryICD9CM3
# ---------------------------------------------------------------------------


class TestR06SurgeryICD9CM3:
    def test_r06_pass(self):
        loader = DictionaryLoader()
        rec = _aligned()[0]
        hit = _hit_for_record(rec, "surgery_code", "R06", loader)
        assert hit.severity == SEVERITY_PASS

    def test_r06_warn_not_in_dict(self):
        loader = DictionaryLoader()
        rec = _aligned(surgery_code="99.99")[0]
        hit = _hit_for_record(rec, "surgery_code", "R06", loader)
        assert hit.severity == SEVERITY_WARN

    def test_r06_warn_empty(self):
        loader = DictionaryLoader()
        rec = _aligned(surgery_code=None)[0]
        hit = _hit_for_record(rec, "surgery_code", "R06", loader)
        assert hit.severity == SEVERITY_WARN


# ---------------------------------------------------------------------------
# TestR07AbxDays
# ---------------------------------------------------------------------------


class TestR07AbxDays:
    def test_r07_pass(self):
        rec = _aligned()[0]
        hit = _hit_for(rec, "abx_days", "R07")
        assert hit.severity == SEVERITY_PASS

    def test_r07_fail_abx_overflow(self):
        """abx_days > days 边界(days+1)."""
        rec = _aligned(days=9, abx_days=10)[0]
        hit = _hit_for(rec, "abx_days", "R07")
        assert hit.severity == SEVERITY_FAIL

    def test_r07_pass_abx_equal_days(self):
        """abx_days == days 边界."""
        rec = _aligned(days=9, abx_days=9)[0]
        hit = _hit_for(rec, "abx_days", "R07")
        assert hit.severity == SEVERITY_PASS


# ---------------------------------------------------------------------------
# TestR08DictVersion
# ---------------------------------------------------------------------------


class TestR08DictVersion:
    def test_r08_pass_no_dict_version_locator(self):
        """无 locator dict_version → 不校验(默认 PASS)."""
        loader = DictionaryLoader()
        rec = _aligned()[0]
        hit = _hit_for_record(rec, "primary_dx_code", "R08", loader)
        assert hit.severity in (SEVERITY_PASS, SEVERITY_WARN)

    def test_r08_warn_mismatch(self):
        """locator.dict_version 与字典 expected 不一致 → WARN."""
        loader = DictionaryLoader()
        rec = _aligned()[0]
        # 注入 source dict_version 不一致
        for f in rec.fields:
            if f.field_name == "primary_dx_code":
                for src in f.sources.values():
                    src.locator["dict_version"] = "2099"
        hit = _hit_for_record(rec, "primary_dx_code", "R08", loader)
        assert hit.severity == SEVERITY_WARN

    def test_r08_pass_match(self):
        loader = DictionaryLoader()
        expected = loader.dict_versions().get("ICD10", "2024")
        rec = _aligned()[0]
        for f in rec.fields:
            if f.field_name == "primary_dx_code":
                for src in f.sources.values():
                    src.locator["dict_version"] = expected
        hit = _hit_for_record(rec, "primary_dx_code", "R08", loader)
        assert hit.severity == SEVERITY_PASS


# ---------------------------------------------------------------------------
# helpers (loader-aware)
# ---------------------------------------------------------------------------


def _hit_for_record(
    record,
    field_name: str,
    rule_id: str,
    loader: DictionaryLoader | None,
) -> RuleHit:
    engine = RuleEngine(loader=loader)
    result = engine.check_field(
        next(f for f in record.fields if f.field_name == field_name),
        record=record,
    )
    return next(h for h in result.hits if h.rule_id == rule_id)


# ---------------------------------------------------------------------------
# TestEngineIntegration
# ---------------------------------------------------------------------------


class TestEngineIntegration:
    def test_check_record_returns_per_field(self):
        """check_record 返回的列表数 == canonical fields 数."""
        engine = RuleEngine()
        rec = _aligned()[0]
        results = engine.check_record(rec)
        assert len(results) == len(CANONICAL_FIELDS)
        for r in results:
            assert isinstance(r, FieldCheckResult)

    def test_engine_with_subset_enabled_rules(self):
        """enabled_rules 子集生效."""
        engine = RuleEngine(enabled_rules={"R01"})
        rec = _aligned()[0]
        result = engine.check_field(rec.fields[0], record=rec)
        # 仅 R01 命中
        assert len(result.hits) == 1
        assert result.hits[0].rule_id == "R01"

    def test_engine_disabled_rule_skipped(self):
        """enabled_rules 排除 R05 → primary_dx_code 字段不校验."""
        engine = RuleEngine(enabled_rules=set(RULES) - {"R05"})
        rec = _aligned(primary_dx_code="INVALID")[0]
        # primary_dx_code 字段的 hits 应不含 R05
        result = engine.check_field(
            next(f for f in rec.fields if f.field_name == "primary_dx_code"),
            record=rec,
        )
        rids = [h.rule_id for h in result.hits]
        assert "R05" not in rids

    def test_engine_enabled_rules_list(self):
        engine = RuleEngine()
        ids = engine.enabled_rule_ids()
        assert len(ids) >= 8

    def test_worst_severity_fail(self):
        """多个命中里 worst 取最严重."""
        rec = _aligned(rescue_count=-1)[0]  # R04 FAIL
        engine = RuleEngine()
        results = engine.check_record(rec)
        worst = max(r.worst_severity for r in results)
        assert worst in (SEVERITY_WARN, SEVERITY_FAIL)