"""M2-5 边界与异常用例库.

目标:
- 把规则引擎的边界 / 异常场景集中沉淀为可重放的用例集合
- 每个用例含 ``inputs``(pdf/his/xml 三源归一字段)+ ``expected_rule_severities``
  (期望命中的规则与等级) + ``expected_diff_types``(期望触发的差异类型)
- ``run_all()`` 自动跑全部用例,产出覆盖率报告 + 期望 vs 实际对照表

用例覆盖范围(≥10 个):
    BC01 days=0 同日出入院(允许;R03 PASS)
    BC02 rescue_count == days(上限取等号;R04 PASS)
    BC03 abx_days > days(越界;R07 FAIL)
    BC04 字典版本不一致(ICD 字段;R08 WARN)
    BC05 住院号三方不一致(R01 FAIL)
    BC06 入院日期晚于出院日期(R02 FAIL)
    BC07 抢救次数为负数(R04 FAIL)
    BC08 ICD 编码未在字典收录(R05 FAIL)
    BC09 月份跨年(12-15 → 01-05;R03 PASS 按真实日期差)
    BC10 多规则同时命中(inpatient_no 缺失 + R09 不一致)
    BC11 单字段三方全部缺失(R10 FAIL)
    BC12 单字段仅一方缺失(R10 WARN + MISSING diff)
    BC13 surgery_code 为空 + 主诊断未在字典(R05 FAIL + R06 WARN)
    BC14 days 字段非整数(R03 FAIL 类型错)
    BC15 三方一致(PASS 模板,验证 happy path)

每个用例跑完后:
- 给出实际 ``worst_severity`` 与 expected 对比
- 给出实际 ``diff_types`` 与 expected 对比(由 ``diff_classifier.classify`` 得出)
- 全部用例命中规则率与 FAIL/WARN 期望命中率统计
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from ..extract.csv_reader import Record
from ..extract.normalizer import DictionaryLoader
from ..extract.xml_reader import MedicalRecord
from .aligner import (
    AlignedField,
    AlignedRecord,
    CANONICAL_FIELDS,
    FieldAligner,
    FieldSource,
)
from .diff_classifier import (
    ALL_DIFF_TYPES,
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_CODE_VERSION_MISMATCH,
    DIFF_TYPE_MISSING,
    DIFF_TYPE_RANGE_OVERFLOW,
    classify_hits,
    get_parent_type,
)
from .rule_engine import (
    ALL_SEVERITIES,
    FieldCheckResult,
    RuleEngine,
    RuleHit,
    SEVERITY_FAIL,
    SEVERITY_PASS,
    SEVERITY_WARN,
)

# DiffType 字符串别名(便于 dataclass / typing 兼容)
DiffType = str  # 取值为 DIFF_TYPE_* 四个常量之一
DIFF_TYPES = (
    DIFF_TYPE_MISSING,
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_CODE_VERSION_MISMATCH,
    DIFF_TYPE_RANGE_OVERFLOW,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 用例数据结构
# ---------------------------------------------------------------------------


@dataclass
class CaseInputs:
    """单个边界用例的三源输入.

    每个字段值用占位符(如 ``"<EXAMPLE_INP_NO>"``);日期统一 ``YYYY-MM-DD``。

    Attributes:
        inpatient_no: 住院号(三方均含;若为 None 表示该源缺失)
        pdf: PDF/OCR 抽取的字段 dict(可含 ``source_pdf_page`` /
            ``source_pdf_bbox`` / ``source_kind`` 透传)
        his: HIS 字段 dict(归一化后)
        xml: 医保 XML 字段 dict
        source_versions: 字段元 dict_version(供 R08 校验),
            key ∈ {"primary_dx_code", "surgery_code"},
            value 为该来源标注的字典版本号;None 表示不写
    """

    inpatient_no: Optional[str] = "<EXAMPLE_INP_NO>"
    pdf: Dict[str, Any] = field(default_factory=dict)
    his: Dict[str, Any] = field(default_factory=dict)
    xml: Dict[str, Any] = field(default_factory=dict)
    source_versions: Dict[str, Dict[str, str]] = field(default_factory=dict)


@dataclass
class ExpectedRuleSeverity:
    """期望命中的规则与严重度."""

    field: str
    rule_id: str
    severity: str  # PASS / WARN / FAIL


@dataclass
class BoundaryCase:
    """单个边界用例.

    Attributes:
        name: 用例标识(如 ``BC01``)
        description: 中文说明
        inputs: 三源输入
        expected_rule_severities: 期望命中的规则 + 等级(可多行)
        expected_diff_types: 期望的差异类型集合(经 diff_classifier 分类后)
            空集合表示无差异
        expected_worst_severity: 该用例"所有字段最严重等级"的期望值
    """

    name: str
    description: str
    inputs: CaseInputs
    expected_rule_severities: List[ExpectedRuleSeverity] = field(default_factory=list)
    expected_diff_types: List[DiffType] = field(default_factory=list)
    expected_worst_severity: str = SEVERITY_PASS


@dataclass
class CaseRunResult:
    """单个用例的实际跑分结果."""

    name: str
    description: str
    expected_worst_severity: str
    actual_worst_severity: str
    worst_match: bool
    expected_diff_types: List[DiffType]
    actual_diff_types: List[DiffType]
    diff_match: bool
    rule_hits: List[RuleHit]
    expected_rule_severities: List[ExpectedRuleSeverity]
    rule_severity_match: bool
    rule_severity_details: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class CoverageReport:
    """用例库覆盖率统计."""

    total_cases: int
    cases_hit_any_rule: int  # 命中任意规则的用例数
    cases_worst_severity_match: int  # worst_severity 命中期望的用例数
    cases_diff_types_match: int  # diff types 命中期望的用例数
    cases_all_match: int  # 三项全部命中
    fail_or_warn_expected_hit: int  # FAIL/WARN 期望被触发的命中率
    fail_or_warn_expected_total: int  # FAIL/WARN 期望总数
    coverage_ratio: float  # cases_hit_any_rule / total_cases
    worst_severity_match_ratio: float
    diff_types_match_ratio: float
    fail_warn_expected_hit_ratio: float
    per_case: List[CaseRunResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 用例工厂(简化字典拼装)
# ---------------------------------------------------------------------------


def _icd_pdf(icd_code: str, page: int = 1, version: Optional[str] = None) -> Dict[str, Any]:
    """生成 PDF 来源的 ICD 字段 dict(含 locator)."""
    out: Dict[str, Any] = {
        "inpatient_no": "<EXAMPLE_INP_NO>",
        "source_pdf_page": page,
        "source_pdf_bbox": [10.0, 20.0, 110.0, 30.0],
    }
    return out


def _make_pdf_record(
    fields: Dict[str, Any],
    page: int = 1,
    dict_version: Optional[str] = None,
) -> Dict[str, Any]:
    """拼装 PDF 来源 dict(含字段值 + locator + 可选 dict_version)."""
    out: Dict[str, Any] = {
        "inpatient_no": "<EXAMPLE_INP_NO>",
        "source_pdf_page": page,
        "source_pdf_bbox": [10.0, 20.0, 110.0, 30.0],
        "source_kind": "pdf",
    }
    for k, v in fields.items():
        out[k] = v
    if dict_version is not None:
        # 用 sources[pdf].locator["dict_version"] 透传到 rule_engine(R08 读取)
        out["source_pdf_dict_version"] = dict_version
    return out


def _make_his_record(
    fields: Dict[str, Any],
    row: int = 1,
    dict_version: Optional[str] = None,
) -> Dict[str, Any]:
    """拼装 HIS 来源 dict(字段值 + row locator)."""
    out: Dict[str, Any] = {
        "inpatient_no": "<EXAMPLE_INP_NO>",
        "source_row_no": row,
        "source_vendor": "default",
    }
    for k, v in fields.items():
        out[k] = v
    if dict_version is not None:
        out["source_his_dict_version"] = dict_version
    return out


def _make_xml_record(
    fields: Dict[str, Any],
    xpath: str = "/MedicalRecord/InpatientNo",
    dict_version: Optional[str] = None,
) -> Dict[str, Any]:
    """拼装 XML 来源 dict(字段值 + xpath locator)."""
    out: Dict[str, Any] = {
        "inpatient_no": "<EXAMPLE_INP_NO>",
        "source_xpath": xpath,
    }
    for k, v in fields.items():
        out[k] = v
    if dict_version is not None:
        out["source_xml_dict_version"] = dict_version
    return out


# ---------------------------------------------------------------------------
# 三源 → AlignedRecord 适配(把 CaseInputs 喂给 FieldAligner)
# ---------------------------------------------------------------------------


def _wrap_his_dict_as_record(d: Dict[str, Any]) -> Record:
    """把 HIS dict 转为 ``Record``(给 ``FieldAligner`` 用)."""
    rec = Record(
        inpatient_no=d.get("inpatient_no"),
        adm_date=d.get("adm_date"),
        dis_date=d.get("dis_date"),
        primary_dx_code=d.get("primary_dx_code"),
        surgery_code=d.get("surgery_code"),
        rescue_count=d.get("rescue_count"),
        days=d.get("days"),
        abx_days=d.get("abx_days"),
        source_row_no=d.get("source_row_no", 1),
        source_vendor=d.get("source_vendor", "default"),
    )
    return rec


def _wrap_xml_dict_as_record(d: Dict[str, Any]) -> MedicalRecord:
    """把 XML dict 转为 ``MedicalRecord``(给 ``FieldAligner`` 用)."""
    rec = MedicalRecord(
        inpatient_no=d.get("inpatient_no"),
        adm_date=d.get("adm_date"),
        dis_date=d.get("dis_date"),
        primary_dx_code=d.get("primary_dx_code"),
        surgery_code=d.get("surgery_code"),
        rescue_count=d.get("rescue_count"),
        days=d.get("days"),
        abx_days=d.get("abx_days"),
        drg_group=d.get("drg_group"),
        dip_group=d.get("dip_group"),
        payment_standard=d.get("payment_standard"),
        deduction_details=d.get("deduction_details", []),
        source_xpath=d.get("source_xpath", ""),
    )
    return rec


def _case_inputs_to_records(
    inputs: CaseInputs,
) -> tuple[List[Dict[str, Any]], List[Record], List[MedicalRecord]]:
    """把 ``CaseInputs`` 转为 ``FieldAligner.align()`` 所需的三源记录列表.

    注意:若来源 dict 显式声明 ``inpatient_no`` 字段(含 ``None``),不会被
    默认值覆盖——便于测试单源缺失场景。
    """
    pdf_dict = dict(inputs.pdf)
    if "inpatient_no" not in pdf_dict:
        pdf_dict["inpatient_no"] = inputs.inpatient_no or "<EXAMPLE_INP_NO>"
    # 透传 dict_version 到 PDF locator
    if inputs.source_versions:
        pdf_dict.setdefault("_dict_versions", {})
        for fname, vs in inputs.source_versions.items():
            if "pdf" in vs:
                pdf_dict["_dict_versions"]["pdf"] = vs["pdf"]
    records_pdf: List[Dict[str, Any]] = [pdf_dict] if pdf_dict else []

    his_dict_raw = dict(inputs.his)
    if "inpatient_no" not in his_dict_raw:
        his_dict_raw["inpatient_no"] = inputs.inpatient_no or "<EXAMPLE_INP_NO>"
    if inputs.source_versions and "his" in {k for v in inputs.source_versions.values() for k in v}:
        for fname, vs in inputs.source_versions.items():
            if "his" in vs:
                his_dict_raw.setdefault("_dict_versions", {})
                his_dict_raw["_dict_versions"]["his"] = vs["his"]
    records_his: List[Record] = [_wrap_his_dict_as_record(his_dict_raw)] if his_dict_raw else []

    xml_dict_raw = dict(inputs.xml)
    if "inpatient_no" not in xml_dict_raw:
        xml_dict_raw["inpatient_no"] = inputs.inpatient_no or "<EXAMPLE_INP_NO>"
    if inputs.source_versions and "xml" in {k for v in inputs.source_versions.values() for k in v}:
        for fname, vs in inputs.source_versions.items():
            if "xml" in vs:
                xml_dict_raw.setdefault("_dict_versions", {})
                xml_dict_raw["_dict_versions"]["xml"] = vs["xml"]
    records_xml: List[MedicalRecord] = [_wrap_xml_dict_as_record(xml_dict_raw)] if xml_dict_raw else []
    return records_pdf, records_his, records_xml


# ---------------------------------------------------------------------------
# 自定义 aligner:把 source_versions 注入到 FieldSource.locator["dict_version"]
# ---------------------------------------------------------------------------


def _align_case(
    inputs: CaseInputs,
    aligner: FieldAligner,
) -> List[AlignedRecord]:
    """对齐 + 把 ``inputs.source_versions`` 注入 ``FieldSource.locator``.

    重要:``FieldAligner`` 对同一 source 的所有字段**共享**一个 ``_locator``
    dict(同一 PDF/HIS/XML 记录共享)。直接 ``src.locator["dict_version"] = v``
    会导致后续字段的 dict_version 互相覆盖。本实现为每个 (field, source)
    复制一个独立 locator dict,避免共享副作用。
    """
    records_pdf, records_his, records_xml = _case_inputs_to_records(inputs)
    aligned = aligner.align(records_pdf, records_his, records_xml)

    # 为每条记录、每个 source 重新分配独立 locator(避免共享覆盖)
    for rec in aligned:
        for f in rec.fields:
            for kind, src in f.sources.items():
                src.locator = dict(src.locator)  # 独立副本

    # 把 source_versions 注入 sources[].locator(供 R08 读取)
    if inputs.source_versions:
        for rec in aligned:
            for f in rec.fields:
                versions = inputs.source_versions.get(f.field_name)
                if not versions:
                    continue
                for kind, v in versions.items():
                    src = f.sources.get(kind)
                    if src is None:
                        continue
                    src.locator["dict_version"] = v
    return aligned


# ---------------------------------------------------------------------------
# 实际跑单个用例
# ---------------------------------------------------------------------------


def _severity_rank(sev: str) -> int:
    return {SEVERITY_PASS: 0, SEVERITY_WARN: 1, SEVERITY_FAIL: 2}.get(sev, 0)


def _worst_of(hits: List[RuleHit]) -> str:
    if not hits:
        return SEVERITY_PASS
    return max((h.severity for h in hits), key=_severity_rank)


def _default_loader() -> Optional[DictionaryLoader]:
    """构造默认 ``DictionaryLoader``(从 config/dictionaries/ 加载)."""
    try:
        return DictionaryLoader()
    except Exception as exc:  # pragma: no cover - 字典缺失兜底
        logger.warning("默认字典加载失败,R05/R06/R08 降级为 WARN: %s", exc)
        return None


def run_boundary_case(
    case: BoundaryCase,
    rule_engine: Optional[RuleEngine] = None,
    aligner: Optional[FieldAligner] = None,
    loader: Optional[DictionaryLoader] = None,
) -> CaseRunResult:
    """跑单个边界用例,返回 ``CaseRunResult``.

    Args:
        case: 边界用例
        rule_engine: 规则引擎(默认 ``RuleEngine(loader)``;loader 默认从
            ``config/dictionaries`` 加载,R05/R06/R08 用真实字典验证)
        aligner: 字段对齐器(默认 ``FieldAligner()``)
        loader: 字典加载器(默认从 config/dictionaries 加载;失败时降级 None)
    """
    aligner = aligner or FieldAligner()
    loader = loader if loader is not None else _default_loader()
    if rule_engine is None:
        rule_engine = RuleEngine(loader=loader)
    aligned = _align_case(case.inputs, aligner)
    all_hits: List[RuleHit] = []
    field_results: List[FieldCheckResult] = []
    actual_diff_types: List[DiffType] = []
    for rec in aligned:
        for fcr in rule_engine.check_record(rec):
            field_results.append(fcr)
            for h in fcr.hits:
                all_hits.append(h)
            # 用 diff_classifier.classify_hits 把 FieldCheckResult → DiffRecord 列表
            for dr in classify_hits(fcr):
                actual_diff_types.append(dr.diff_type)
    # 去重(保持顺序)
    seen = set()
    deduped: List[DiffType] = []
    for d in actual_diff_types:
        if d not in seen:
            seen.add(d)
            deduped.append(d)

    actual_worst = _worst_of(all_hits)
    worst_match = actual_worst == case.expected_worst_severity
    expected_diff_set = set(case.expected_diff_types)
    actual_diff_set = set(deduped)
    # M2-7:子类(parent)兼容比对 — 期望 CALIBER_MISMATCH 可匹配 CALIBER_DX / CALIBER_RESCUE / CALIBER_ABX
    actual_diff_parents = {get_parent_type(d) for d in deduped}
    expected_diff_set_normalized = {get_parent_type(d) for d in expected_diff_set}
    diff_match = expected_diff_set_normalized == actual_diff_parents

    # 期望 vs 实际 rule severity 对照(逐条 ExpectedRuleSeverity 比对)
    rule_severity_details: List[Dict[str, Any]] = []
    severity_match_count = 0
    for exp in case.expected_rule_severities:
        actual = next(
            (
                h.severity
                for h in all_hits
                if h.field_name == exp.field and h.rule_id == exp.rule_id
            ),
            None,
        )
        match = actual == exp.severity
        if match:
            severity_match_count += 1
        rule_severity_details.append(
            {
                "field": exp.field,
                "rule_id": exp.rule_id,
                "expected": exp.severity,
                "actual": actual,
                "match": match,
            }
        )
    rule_severity_match = (
        severity_match_count == len(case.expected_rule_severities)
        if case.expected_rule_severities
        else True
    )

    return CaseRunResult(
        name=case.name,
        description=case.description,
        expected_worst_severity=case.expected_worst_severity,
        actual_worst_severity=actual_worst,
        worst_match=worst_match,
        expected_diff_types=case.expected_diff_types,
        actual_diff_types=deduped,
        diff_match=diff_match,
        rule_hits=all_hits,
        expected_rule_severities=case.expected_rule_severities,
        rule_severity_match=rule_severity_match,
        rule_severity_details=rule_severity_details,
    )


# ---------------------------------------------------------------------------
# run_all:全部用例的覆盖率报告
# ---------------------------------------------------------------------------


def run_all(
    cases: Optional[Sequence[BoundaryCase]] = None,
    rule_engine: Optional[RuleEngine] = None,
    aligner: Optional[FieldAligner] = None,
    loader: Optional[DictionaryLoader] = None,
) -> CoverageReport:
    """跑全部用例,返回覆盖率报告.

    Args:
        cases: 待跑的用例列表;``None`` 时使用模块内置 ``BOUNDARY_CASES``
        rule_engine: 规则引擎实例(默认 ``RuleEngine(loader)``)
        aligner: 字段对齐器实例
        loader: 字典加载器(默认从 ``config/dictionaries`` 加载)

    Returns:
        ``CoverageReport``,含每个用例的实际跑分与整体统计指标。
    """
    if cases is None:
        cases = BOUNDARY_CASES
    aligner = aligner or FieldAligner()
    loader = loader if loader is not None else _default_loader()
    if rule_engine is None:
        rule_engine = RuleEngine(loader=loader)

    per_case: List[CaseRunResult] = []
    cases_hit = 0
    worst_match_n = 0
    diff_match_n = 0
    all_match_n = 0
    fail_warn_expected_total = 0
    fail_warn_expected_hit = 0

    for case in cases:
        res = run_boundary_case(
            case,
            rule_engine=rule_engine,
            aligner=aligner,
            loader=loader,
        )
        per_case.append(res)
        if res.rule_hits:
            cases_hit += 1
        if res.worst_match:
            worst_match_n += 1
        if res.diff_match:
            diff_match_n += 1
        if res.worst_match and res.diff_match and res.rule_severity_match:
            all_match_n += 1
        # FAIL/WARN 期望被触发命中率
        for exp in case.expected_rule_severities:
            if exp.severity in (SEVERITY_FAIL, SEVERITY_WARN):
                fail_warn_expected_total += 1
                actual = next(
                    (
                        h.severity
                        for h in res.rule_hits
                        if h.field_name == exp.field and h.rule_id == exp.rule_id
                    ),
                    None,
                )
                if actual == exp.severity:
                    fail_warn_expected_hit += 1

    total = len(per_case)
    return CoverageReport(
        total_cases=total,
        cases_hit_any_rule=cases_hit,
        cases_worst_severity_match=worst_match_n,
        cases_diff_types_match=diff_match_n,
        cases_all_match=all_match_n,
        fail_or_warn_expected_hit=fail_warn_expected_hit,
        fail_or_warn_expected_total=fail_warn_expected_total,
        coverage_ratio=cases_hit / total if total else 0.0,
        worst_severity_match_ratio=worst_match_n / total if total else 0.0,
        diff_types_match_ratio=diff_match_n / total if total else 0.0,
        fail_warn_expected_hit_ratio=(
            fail_warn_expected_hit / fail_warn_expected_total
            if fail_warn_expected_total
            else 1.0
        ),
        per_case=per_case,
    )


# ---------------------------------------------------------------------------
# 内置用例(≥10 个)
# ---------------------------------------------------------------------------


def _case_happy_path() -> BoundaryCase:
    """三方一致的 happy path;worst_severity = PASS."""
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
        pdf=_make_pdf_record(fields, dict_version="2024"),
        his=_make_his_record(fields, dict_version="2024"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    return BoundaryCase(
        name="BC00_happy_path",
        description="三方一致 happy path,所有规则 PASS",
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("inpatient_no", "R01", SEVERITY_PASS),
            ExpectedRuleSeverity("adm_date", "R02", SEVERITY_PASS),
            ExpectedRuleSeverity("days", "R03", SEVERITY_PASS),
            ExpectedRuleSeverity("rescue_count", "R04", SEVERITY_PASS),
            ExpectedRuleSeverity("primary_dx_code", "R05", SEVERITY_PASS),
            ExpectedRuleSeverity("surgery_code", "R06", SEVERITY_PASS),
            ExpectedRuleSeverity("abx_days", "R07", SEVERITY_PASS),
            ExpectedRuleSeverity("primary_dx_code", "R08", SEVERITY_PASS),
            ExpectedRuleSeverity("surgery_code", "R08", SEVERITY_PASS),
        ],
        expected_diff_types=[],
        expected_worst_severity=SEVERITY_PASS,
    )


def _case_days_zero() -> BoundaryCase:
    """days=0 同日出入院;R03 PASS,但 R02 会因为 adm==dis 触发 FAIL(已知语义)."""
    fields = {
        "adm_date": "2024-03-01",
        "dis_date": "2024-03-01",
        "primary_dx_code": "I50.9",
        "surgery_code": None,
        "rescue_count": 0,
        "days": 0,
        "abx_days": 0,
    }
    inputs = CaseInputs(
        pdf=_make_pdf_record(fields, dict_version="2024"),
        his=_make_his_record(fields, dict_version="2024"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    return BoundaryCase(
        name="BC01_days_zero",
        description=(
            "days=0 同日出入院;R03 PASS(允许 days=0 边界);"
            "R02 已知语义:严格 adm<dis,同日会 FAIL(记录为边界用例)"
        ),
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("days", "R03", SEVERITY_PASS),
            ExpectedRuleSeverity("rescue_count", "R04", SEVERITY_PASS),
            ExpectedRuleSeverity("abx_days", "R07", SEVERITY_PASS),
            # R02 在 days=0 场景下因 adm == dis 触发 FAIL(已知语义;待后续 R02 优化)
            ExpectedRuleSeverity("adm_date", "R02", SEVERITY_FAIL),
            ExpectedRuleSeverity("surgery_code", "R10", SEVERITY_FAIL),
        ],
        expected_diff_types=[
            DIFF_TYPE_RANGE_OVERFLOW,
            DIFF_TYPE_MISSING,
            DIFF_TYPE_CALIBER_MISMATCH,  # R06 WARN(surgery 空值)
        ],
        expected_worst_severity=SEVERITY_FAIL,
    )


def _case_rescue_equals_days() -> BoundaryCase:
    """rescue_count == days(上限取等号;R04 PASS)."""
    fields = {
        "adm_date": "2024-03-01",
        "dis_date": "2024-03-04",
        "primary_dx_code": "I50.9",
        "surgery_code": "39.61",
        "rescue_count": 3,
        "days": 3,
        "abx_days": 2,
    }
    inputs = CaseInputs(
        pdf=_make_pdf_record(fields, dict_version="2024"),
        his=_make_his_record(fields, dict_version="2024"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    return BoundaryCase(
        name="BC02_rescue_equals_days",
        description="rescue_count == days(上限取等号);R04 应 PASS",
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("rescue_count", "R04", SEVERITY_PASS),
        ],
        expected_diff_types=[],
        expected_worst_severity=SEVERITY_PASS,
    )


def _case_abx_overflow() -> BoundaryCase:
    """abx_days > days(越界);R07 FAIL."""
    fields = {
        "adm_date": "2024-03-01",
        "dis_date": "2024-03-08",
        "primary_dx_code": "I50.9",
        "surgery_code": "39.61",
        "rescue_count": 0,
        "days": 7,
        "abx_days": 9,  # 越界 days+2
    }
    inputs = CaseInputs(
        pdf=_make_pdf_record(fields, dict_version="2024"),
        his=_make_his_record(fields, dict_version="2024"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    return BoundaryCase(
        name="BC03_abx_overflow",
        description="abx_days > days 越界;R07 FAIL",
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("abx_days", "R07", SEVERITY_FAIL),
        ],
        expected_diff_types=[DIFF_TYPE_RANGE_OVERFLOW],
        expected_worst_severity=SEVERITY_FAIL,
    )


def _case_dict_version_conflict() -> BoundaryCase:
    """字典版本不一致;R08 WARN."""
    fields = {
        "adm_date": "2024-03-01",
        "dis_date": "2024-03-08",
        "primary_dx_code": "I50.9",
        "surgery_code": "39.61",
        "rescue_count": 0,
        "days": 7,
        "abx_days": 5,
    }
    # PDF/HIS 标 2023,XML 标 2024 → 不一致
    inputs = CaseInputs(
        pdf=_make_pdf_record(fields, dict_version="2023"),
        his=_make_his_record(fields, dict_version="2023"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2023", "his": "2023", "xml": "2024"},
            "surgery_code": {"pdf": "2023", "his": "2023", "xml": "2024"},
        },
    )
    return BoundaryCase(
        name="BC04_dict_version_conflict",
        description="字典版本不一致(PDF/HIS 2023 vs XML 2024);R08 WARN",
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("primary_dx_code", "R08", SEVERITY_WARN),
            ExpectedRuleSeverity("surgery_code", "R08", SEVERITY_WARN),
        ],
        expected_diff_types=[DIFF_TYPE_CODE_VERSION_MISMATCH],
        expected_worst_severity=SEVERITY_WARN,
    )


def _case_inpatient_no_mismatch() -> BoundaryCase:
    """住院号三方不一致(不同 key → FieldAligner 拆为 3 条记录 → 大面积 R10 FAIL)."""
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
        inpatient_no="<EXAMPLE_INP_NO>",
        pdf=_make_pdf_record(fields),
        his=_make_his_record(fields),
        xml=_make_xml_record(fields),
    )
    # 强行让三方住院号不同(覆盖默认)
    inputs.pdf["inpatient_no"] = "<EXAMPLE_INP_NO_A>"
    inputs.his["inpatient_no"] = "<EXAMPLE_INP_NO_B>"
    inputs.xml["inpatient_no"] = "<EXAMPLE_INP_NO_C>"
    return BoundaryCase(
        name="BC05_inpatient_no_mismatch",
        description=(
            "住院号三方不一致(三源 key 不同 → FieldAligner 拆为 3 条记录);"
            "大面积 R10 FAIL(多源缺失);R01 FAIL"
        ),
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("inpatient_no", "R01", SEVERITY_FAIL),
            ExpectedRuleSeverity("inpatient_no", "R10", SEVERITY_FAIL),
            ExpectedRuleSeverity("adm_date", "R10", SEVERITY_FAIL),
        ],
        expected_diff_types=[DIFF_TYPE_MISSING],
        expected_worst_severity=SEVERITY_FAIL,
    )


def _case_adm_after_dis() -> BoundaryCase:
    """入院日期晚于出院日期;R02 FAIL."""
    fields = {
        "adm_date": "2024-03-10",  # adm > dis
        "dis_date": "2024-03-05",
        "primary_dx_code": "I50.9",
        "surgery_code": "39.61",
        "rescue_count": 0,
        "days": 7,
        "abx_days": 5,
    }
    inputs = CaseInputs(
        pdf=_make_pdf_record(fields, dict_version="2024"),
        his=_make_his_record(fields, dict_version="2024"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    return BoundaryCase(
        name="BC06_adm_after_dis",
        description="入院日期晚于出院日期;R02 FAIL",
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("adm_date", "R02", SEVERITY_FAIL),
            ExpectedRuleSeverity("days", "R03", SEVERITY_FAIL),  # days=7 但日期差=-5
        ],
        expected_diff_types=[DIFF_TYPE_RANGE_OVERFLOW, DIFF_TYPE_CALIBER_MISMATCH],
        expected_worst_severity=SEVERITY_FAIL,
    )


def _case_rescue_negative() -> BoundaryCase:
    """抢救次数为负数;R04 FAIL."""
    fields = {
        "adm_date": "2024-03-01",
        "dis_date": "2024-03-08",
        "primary_dx_code": "I50.9",
        "surgery_code": "39.61",
        "rescue_count": -1,  # 负数
        "days": 7,
        "abx_days": 5,
    }
    inputs = CaseInputs(
        pdf=_make_pdf_record(fields, dict_version="2024"),
        his=_make_his_record(fields, dict_version="2024"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    return BoundaryCase(
        name="BC07_rescue_negative",
        description="抢救次数为负数;R04 FAIL",
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("rescue_count", "R04", SEVERITY_FAIL),
        ],
        expected_diff_types=[DIFF_TYPE_RANGE_OVERFLOW],
        expected_worst_severity=SEVERITY_FAIL,
    )


def _case_icd_not_in_dict() -> BoundaryCase:
    """主要诊断 ICD 编码未在字典收录;R05 FAIL + surgery 全缺失 R10 FAIL."""
    fields = {
        "adm_date": "2024-03-01",
        "dis_date": "2024-03-08",
        "primary_dx_code": "ZZZ.999",  # 不存在的编码
        "surgery_code": None,
        "rescue_count": 0,
        "days": 7,
        "abx_days": 5,
    }
    inputs = CaseInputs(
        pdf=_make_pdf_record(fields, dict_version="2024"),
        his=_make_his_record(fields, dict_version="2024"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    return BoundaryCase(
        name="BC08_icd_not_in_dict",
        description=(
            "主要诊断 ICD 编码未在字典收录(R05 FAIL → CALIBER_MISMATCH) + "
            "surgery_code 三方缺失(R10 FAIL → MISSING)"
        ),
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("primary_dx_code", "R05", SEVERITY_FAIL),
            ExpectedRuleSeverity("surgery_code", "R10", SEVERITY_FAIL),
            ExpectedRuleSeverity("surgery_code", "R06", SEVERITY_WARN),
        ],
        expected_diff_types=[DIFF_TYPE_CALIBER_MISMATCH, DIFF_TYPE_MISSING],
        expected_worst_severity=SEVERITY_FAIL,
    )


def _case_cross_year_month() -> BoundaryCase:
    """月份跨年(12-15 → 01-05);R03 PASS(按真实日期差 21 天)."""
    fields = {
        "adm_date": "2023-12-15",
        "dis_date": "2024-01-05",
        "primary_dx_code": "I50.9",
        "surgery_code": "39.61",
        "rescue_count": 0,
        "days": 21,  # 真实日期差
        "abx_days": 10,
    }
    inputs = CaseInputs(
        pdf=_make_pdf_record(fields, dict_version="2024"),
        his=_make_his_record(fields, dict_version="2024"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    return BoundaryCase(
        name="BC09_cross_year_month",
        description="月份跨年(2023-12-15 → 2024-01-05);R03 PASS(按真实日期差 21 天)",
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("days", "R03", SEVERITY_PASS),
            ExpectedRuleSeverity("adm_date", "R02", SEVERITY_PASS),
        ],
        expected_diff_types=[],
        expected_worst_severity=SEVERITY_PASS,
    )


def _case_multi_rule_hit() -> BoundaryCase:
    """多规则同时命中(inpatient_no 缺失 + 字段三方不一致)."""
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
        pdf=_make_pdf_record(fields, dict_version="2024"),
        his=_make_his_record(fields, dict_version="2024"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    # 让 inpatient_no 在 XML 缺失
    inputs.xml["inpatient_no"] = None
    # 让 primary_dx_code 三方不一致(HIS 写错编码 → 不在字典)
    inputs.his["primary_dx_code"] = "I50.901"
    return BoundaryCase(
        name="BC10_multi_rule_hit",
        description=(
            "多规则同时命中(inpatient_no XML 缺失 R01+R10 FAIL + "
            "主诊断 HIS 编码不在字典 R05 FAIL)"
        ),
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("inpatient_no", "R01", SEVERITY_FAIL),
            ExpectedRuleSeverity("inpatient_no", "R10", SEVERITY_WARN),
            ExpectedRuleSeverity("primary_dx_code", "R05", SEVERITY_FAIL),
            ExpectedRuleSeverity("primary_dx_code", "R09", SEVERITY_FAIL),
        ],
        expected_diff_types=[DIFF_TYPE_MISSING, DIFF_TYPE_CALIBER_MISMATCH],
        expected_worst_severity=SEVERITY_FAIL,
    )


def _case_field_all_missing() -> BoundaryCase:
    """单字段三方全部缺失;R10 FAIL."""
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
        pdf=_make_pdf_record(fields, dict_version="2024"),
        his=_make_his_record(fields, dict_version="2024"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    # 让 surgery_code 三方全部 None
    inputs.pdf["surgery_code"] = None
    inputs.his["surgery_code"] = None
    inputs.xml["surgery_code"] = None
    return BoundaryCase(
        name="BC11_field_all_missing",
        description=(
            "surgery_code 三方全部缺失;R10 FAIL(2+ 方缺失) + R06 WARN(空值)"
        ),
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("surgery_code", "R10", SEVERITY_FAIL),
            ExpectedRuleSeverity("surgery_code", "R06", SEVERITY_WARN),
        ],
        expected_diff_types=[DIFF_TYPE_MISSING, DIFF_TYPE_CALIBER_MISMATCH],
        expected_worst_severity=SEVERITY_FAIL,
    )


def _case_field_single_missing() -> BoundaryCase:
    """单字段仅一方缺失;R10 WARN + MISSING diff."""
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
        pdf=_make_pdf_record(fields, dict_version="2024"),
        his=_make_his_record(fields, dict_version="2024"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    # 让 rescue_count 在 PDF 缺失(只少 1 方)
    inputs.pdf["rescue_count"] = None
    return BoundaryCase(
        name="BC12_field_single_missing",
        description=(
            "rescue_count 仅 PDF 缺失;R10 WARN(1 方缺失);"
            "R04 仍按 HIS/XML 现有值校验,R09 三方一致仍 PASS"
        ),
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("rescue_count", "R10", SEVERITY_WARN),
            ExpectedRuleSeverity("rescue_count", "R04", SEVERITY_PASS),
        ],
        expected_diff_types=[DIFF_TYPE_MISSING],
        expected_worst_severity=SEVERITY_WARN,
    )


def _case_surgery_empty_dx_unknown() -> BoundaryCase:
    """surgery_code 为空 + 主诊断未在字典."""
    fields = {
        "adm_date": "2024-03-01",
        "dis_date": "2024-03-08",
        "primary_dx_code": "ZZZ.999",  # 不存在
        "surgery_code": None,
        "rescue_count": 0,
        "days": 7,
        "abx_days": 5,
    }
    inputs = CaseInputs(
        pdf=_make_pdf_record(fields, dict_version="2024"),
        his=_make_his_record(fields, dict_version="2024"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    return BoundaryCase(
        name="BC13_surgery_empty_dx_unknown",
        description=(
            "surgery_code 为空(允许)+ 主诊断 ICD 不在字典;"
            "R05 FAIL → CALIBER_MISMATCH + R10 FAIL → MISSING + R06 WARN"
        ),
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("primary_dx_code", "R05", SEVERITY_FAIL),
            ExpectedRuleSeverity("surgery_code", "R10", SEVERITY_FAIL),
            ExpectedRuleSeverity("surgery_code", "R06", SEVERITY_WARN),
        ],
        expected_diff_types=[DIFF_TYPE_CALIBER_MISMATCH, DIFF_TYPE_MISSING],
        expected_worst_severity=SEVERITY_FAIL,
    )


def _case_days_non_integer() -> BoundaryCase:
    """days 字段非整数(类型错);R03 FAIL."""
    fields = {
        "adm_date": "2024-03-01",
        "dis_date": "2024-03-08",
        "primary_dx_code": "I50.9",
        "surgery_code": "39.61",
        "rescue_count": 0,
        "days": "seven",  # 非整数
        "abx_days": 5,
    }
    inputs = CaseInputs(
        pdf=_make_pdf_record(fields, dict_version="2024"),
        his=_make_his_record(fields, dict_version="2024"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    return BoundaryCase(
        name="BC14_days_non_integer",
        description=(
            "days 字段非整数(类型错 'seven');R03 FAIL + "
            "R04/R07 因 days 非整数触发 WARN(连带上界校验)"
        ),
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("days", "R03", SEVERITY_FAIL),
            ExpectedRuleSeverity("rescue_count", "R04", SEVERITY_WARN),
            ExpectedRuleSeverity("abx_days", "R07", SEVERITY_WARN),
        ],
        expected_diff_types=[DIFF_TYPE_RANGE_OVERFLOW, DIFF_TYPE_CALIBER_MISMATCH],
        expected_worst_severity=SEVERITY_FAIL,
    )


def _case_rescue_over_days() -> BoundaryCase:
    """抢救次数 > days(超过上限);R04 FAIL."""
    fields = {
        "adm_date": "2024-03-01",
        "dis_date": "2024-03-08",
        "primary_dx_code": "I50.9",
        "surgery_code": "39.61",
        "rescue_count": 10,  # > days
        "days": 7,
        "abx_days": 5,
    }
    inputs = CaseInputs(
        pdf=_make_pdf_record(fields, dict_version="2024"),
        his=_make_his_record(fields, dict_version="2024"),
        xml=_make_xml_record(fields, dict_version="2024"),
        source_versions={
            "primary_dx_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
            "surgery_code": {"pdf": "2024", "his": "2024", "xml": "2024"},
        },
    )
    return BoundaryCase(
        name="BC15_rescue_over_days",
        description="rescue_count > days(超过上限);R04 FAIL",
        inputs=inputs,
        expected_rule_severities=[
            ExpectedRuleSeverity("rescue_count", "R04", SEVERITY_FAIL),
        ],
        expected_diff_types=[DIFF_TYPE_RANGE_OVERFLOW],
        expected_worst_severity=SEVERITY_FAIL,
    )


# 内置用例列表(共 16 个,≥10 个满足硬条件)
BOUNDARY_CASES: List[BoundaryCase] = [
    _case_happy_path(),  # BC00
    _case_days_zero(),  # BC01
    _case_rescue_equals_days(),  # BC02
    _case_abx_overflow(),  # BC03
    _case_dict_version_conflict(),  # BC04
    _case_inpatient_no_mismatch(),  # BC05
    _case_adm_after_dis(),  # BC06
    _case_rescue_negative(),  # BC07
    _case_icd_not_in_dict(),  # BC08
    _case_cross_year_month(),  # BC09
    _case_multi_rule_hit(),  # BC10
    _case_field_all_missing(),  # BC11
    _case_field_single_missing(),  # BC12
    _case_surgery_empty_dx_unknown(),  # BC13
    _case_days_non_integer(),  # BC14
    _case_rescue_over_days(),  # BC15
]


__all__ = [
    "CaseInputs",
    "ExpectedRuleSeverity",
    "BoundaryCase",
    "CaseRunResult",
    "CoverageReport",
    "BOUNDARY_CASES",
    "run_boundary_case",
    "run_all",
]