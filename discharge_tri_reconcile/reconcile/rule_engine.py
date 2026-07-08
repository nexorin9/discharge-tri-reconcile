"""M2-1 规则引擎(核心模块 1/2).

按 ``FieldAligner`` 对齐后的三方字段,逐字段跑 ≥8 条硬规则,产出
``RuleHit`` 列表 + ``PASS / FAIL / WARN`` 三态分级。

8 条硬规则:

| 编号 | 规则名                          | 适用字段                | 默认严重度 | 触发条件                                       |
|------|--------------------------------|-------------------------|-----------|-----------------------------------------------|
| R01  | 住院号非空且三方一致           | inpatient_no            | FAIL      | 任一缺失 或 三方不一致                         |
| R02  | 入院日期早于出院日期           | adm_date / dis_date     | FAIL      | dis_date < adm_date                            |
| R03  | 住院天数 = 出院日期 - 入院日期 | days / adm_date / dis_date | FAIL    | days != (dis_date - adm_date) (允许 days=0)    |
| R04  | 抢救次数 ≥ 0 且 ≤ days         | rescue_count / days     | FAIL      | rescue_count 负 或 > days                      |
| R05  | 主要诊断 ICD-10 命中字典        | primary_dx_code         | FAIL      | 不在 ICD-10 字典 (含 alias)                   |
| R06  | 主要手术 ICD-9-CM-3 命中字典    | surgery_code            | WARN      | 不在 ICD-9-CM-3 字典(允许无手术 = None)        |
| R07  | 抗菌药使用天数 ≤ 住院天数      | abx_days / days         | FAIL      | abx_days > days (允许 None)                    |
| R08  | 字典版本号一致                  | 字段元数据               | WARN      | 字段 source_version != 字典 expected_version  |

边界用例覆盖:
- days=0(同日出入院):R03 单独判定 days==0 PASS
- rescue_count == days:R04 上限取等号通过
- abx_days 越界(days+1):R07 FAIL
- 字典版本冲突:R08 WARN
- 多规则同时命中:每条独立 RuleHit 累加
- 住院号三方不一致:R01 FAIL
- 入院日期晚于出院日期:R02 FAIL
- 抢救次数负数:R04 FAIL
- ICD 未编码 / 字典未收录:R05/R06 标记 NOT_FOUND
- 月份跨年:R03 用真实日期差(不按 30 天近似)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..extract.normalizer import (
    CODE_SYSTEM_ICD10,
    CODE_SYSTEM_ICD9CM3,
    LOOKUP_OK,
    LOOKUP_VERSION_MISMATCH,
    DictionaryLoader,
    NormalizeResult,
)
from .aligner import CANONICAL_FIELDS, AlignedField, AlignedRecord


logger = logging.getLogger(__name__)


# 严重度常量
SEVERITY_PASS = "PASS"
SEVERITY_WARN = "WARN"
SEVERITY_FAIL = "FAIL"

ALL_SEVERITIES: tuple[str, ...] = (SEVERITY_PASS, SEVERITY_WARN, SEVERITY_FAIL)


@dataclass
class RuleHit:
    """单条规则命中结果.

    Attributes:
        rule_id: 规则编号,如 ``R01``
        rule_name: 规则中文名
        severity: ``PASS`` / ``WARN`` / ``FAIL``
        field_name: 命中的字段名(``*`` 表示跨字段或全局)
        message: 命中详情(中文,便于人工复核)
        value: 触发该规则时的字段值(便于 audit_log)
        expected: 期望值或期望范围描述
        extra: 额外上下文(可选)
    """

    rule_id: str
    rule_name: str
    severity: str
    field_name: str = "*"
    message: str = ""
    value: Any = None
    expected: Any = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def is_pass(self) -> bool:
        return self.severity == SEVERITY_PASS


@dataclass
class FieldCheckResult:
    """单字段多规则命中汇总.

    Attributes:
        field_name: 字段名
        inpatient_no: 住院号
        hits: 该字段下所有规则命中(含 PASS / WARN / FAIL)
        worst_severity: 命中里最严重的一档(PASS < WARN < FAIL)
    """

    field_name: str
    inpatient_no: str = ""
    hits: List[RuleHit] = field(default_factory=list)

    _SEVERITY_RANK: Dict[str, int] = field(
        default_factory=lambda: {
            SEVERITY_PASS: 0,
            SEVERITY_WARN: 1,
            SEVERITY_FAIL: 2,
        }
    )

    @property
    def worst_severity(self) -> str:
        if not self.hits:
            return SEVERITY_PASS
        return max(
            (h.severity for h in self.hits),
            key=lambda s: self._SEVERITY_RANK.get(s, 0),
        )


# ---------------------------------------------------------------------------
# 规则实现(每条规则是一个可调用,接收 (field, ctx) 返回 RuleHit 或 None)
# ---------------------------------------------------------------------------


def _date_diff_days(adm: Optional[str], dis: Optional[str]) -> Optional[int]:
    """``dis_date - adm_date`` 按真实日期差(YYYY-MM-DD),跨年/闰年正常处理."""
    if not adm or not dis:
        return None
    try:
        a = date.fromisoformat(adm)
        d = date.fromisoformat(dis)
    except ValueError:
        return None
    return (d - a).days


def rule_inpatient_no_consistent(
    field: AlignedField,
    ctx: Dict[str, Any],
) -> Optional[RuleHit]:
    """R01:住院号非空且三方一致.

    任一方缺失/不一致均 FAIL。``inpatient_no`` 是主键,严格三源一致。
    仅在 ``inpatient_no`` 字段触发,其他字段跳过。
    """
    if field.field_name != "inpatient_no":
        return None
    values = [field.pdf_value, field.his_value, field.xml_value]
    present = [v for v in values if v not in (None, "")]
    if not present:
        return RuleHit(
            rule_id="R01",
            rule_name="住院号非空且三方一致",
            severity=SEVERITY_FAIL,
            field_name="inpatient_no",
            message="住院号三方全部缺失,无法对账",
            value=values,
            expected="三方均含非空住院号",
        )
    # 任一缺失 → FAIL
    if any(v in (None, "") for v in values):
        missing_kinds = [
            k for k, v in zip(("pdf", "his", "xml"), values) if v in (None, "")
        ]
        return RuleHit(
            rule_id="R01",
            rule_name="住院号非空且三方一致",
            severity=SEVERITY_FAIL,
            field_name="inpatient_no",
            message=f"住院号在 {missing_kinds} 缺失",
            value=values,
            expected="三方均含非空住院号",
        )
    # 全部存在 → 比一致性
    if len({str(v).strip() for v in values}) != 1:
        return RuleHit(
            rule_id="R01",
            rule_name="住院号非空且三方一致",
            severity=SEVERITY_FAIL,
            field_name="inpatient_no",
            message=f"住院号三方不一致: {values}",
            value=values,
            expected="三方一致",
        )
    return RuleHit(
        rule_id="R01",
        rule_name="住院号非空且三方一致",
        severity=SEVERITY_PASS,
        field_name="inpatient_no",
        message=f"住院号三方一致: {values[0]}",
        value=values[0],
    )


def rule_adm_before_dis(
    field: AlignedField,
    ctx: Dict[str, Any],
) -> Optional[RuleHit]:
    """R02:入院日期早于出院日期.

    仅在 ``adm_date`` 字段上触发(dis_date 由 R03 校验)。
    """
    if field.field_name != "adm_date":
        return None
    adm = field.his_value or field.pdf_value or field.xml_value
    # 取 dis_date 需从 ctx['record'] 取
    record: AlignedRecord = ctx.get("record")  # type: ignore[assignment]
    dis_value: Any = None
    if record is not None:
        for f in record.fields:
            if f.field_name == "dis_date":
                dis_value = f.his_value or f.pdf_value or f.xml_value
                break

    if adm in (None, "") or dis_value in (None, ""):
        return RuleHit(
            rule_id="R02",
            rule_name="入院日期早于出院日期",
            severity=SEVERITY_WARN,
            field_name="adm_date",
            message="入院/出院日期至少一方缺失,无法判定先后",
            value={"adm_date": adm, "dis_date": dis_value},
        )
    if not _is_date_str(adm) or not _is_date_str(dis_value):
        return RuleHit(
            rule_id="R02",
            rule_name="入院日期早于出院日期",
            severity=SEVERITY_FAIL,
            field_name="adm_date",
            message=f"日期格式不合法 adm={adm!r} dis={dis_value!r}",
            value={"adm_date": adm, "dis_date": dis_value},
        )
    if str(adm) >= str(dis_value):
        return RuleHit(
            rule_id="R02",
            rule_name="入院日期早于出院日期",
            severity=SEVERITY_FAIL,
            field_name="adm_date",
            message=f"入院日期 {adm} 不早于出院日期 {dis_value}",
            value={"adm_date": adm, "dis_date": dis_value},
            expected="adm_date < dis_date",
        )
    return RuleHit(
        rule_id="R02",
        rule_name="入院日期早于出院日期",
        severity=SEVERITY_PASS,
        field_name="adm_date",
        message=f"入院 {adm} 早于出院 {dis_value}",
        value={"adm_date": adm, "dis_date": dis_value},
    )


def rule_days_equals_date_diff(
    field: AlignedField,
    ctx: Dict[str, Any],
) -> Optional[RuleHit]:
    """R03:住院天数 = 出院日期 - 入院日期(允许 days=0 同日出入院).

    仅在 ``days`` 字段上触发;按真实日期差(跨年/闰年/月份差均正确)。
    """
    if field.field_name != "days":
        return None
    record: AlignedRecord = ctx.get("record")  # type: ignore[assignment]
    if record is None:
        return None
    adm_value: Any = None
    dis_value: Any = None
    for f in record.fields:
        if f.field_name == "adm_date":
            adm_value = f.his_value or f.pdf_value or f.xml_value
        elif f.field_name == "dis_date":
            dis_value = f.his_value or f.pdf_value or f.xml_value
    days_value = field.his_value if field.his_value is not None else field.pdf_value
    if days_value is None:
        days_value = field.xml_value

    if adm_value in (None, "") or dis_value in (None, "") or days_value is None:
        return RuleHit(
            rule_id="R03",
            rule_name="住院天数等于日期差",
            severity=SEVERITY_WARN,
            field_name="days",
            message="days 或日期缺失,无法校验",
            value={"days": days_value, "adm_date": adm_value, "dis_date": dis_value},
        )
    expected_diff = _date_diff_days(str(adm_value), str(dis_value))
    if expected_diff is None:
        return RuleHit(
            rule_id="R03",
            rule_name="住院天数等于日期差",
            severity=SEVERITY_FAIL,
            field_name="days",
            message=f"日期格式不合法 adm={adm_value!r} dis={dis_value!r}",
            value={"days": days_value},
        )
    try:
        days_int = int(days_value)
    except (TypeError, ValueError):
        return RuleHit(
            rule_id="R03",
            rule_name="住院天数等于日期差",
            severity=SEVERITY_FAIL,
            field_name="days",
            message=f"days 字段非整数: {days_value!r}",
            value={"days": days_value},
        )
    if days_int != expected_diff:
        return RuleHit(
            rule_id="R03",
            rule_name="住院天数等于日期差",
            severity=SEVERITY_FAIL,
            field_name="days",
            message=(
                f"days={days_int} 与 (dis-adm)={expected_diff} 不一致; "
                f"adm={adm_value} dis={dis_value}"
            ),
            value={"days": days_int},
            expected=expected_diff,
        )
    return RuleHit(
        rule_id="R03",
        rule_name="住院天数等于日期差",
        severity=SEVERITY_PASS,
        field_name="days",
        message=f"days={days_int} 与日期差 {expected_diff} 一致",
        value=days_int,
    )


def rule_rescue_count_in_range(
    field: AlignedField,
    ctx: Dict[str, Any],
) -> Optional[RuleHit]:
    """R04:抢救次数 ≥ 0 且 ≤ days(允许 rescue_count == days 边界)."""
    if field.field_name != "rescue_count":
        return None
    record: AlignedRecord = ctx.get("record")  # type: ignore[assignment]
    days_value: Any = None
    if record is not None:
        for f in record.fields:
            if f.field_name == "days":
                days_value = f.his_value
                if days_value is None:
                    days_value = f.pdf_value
                if days_value is None:
                    days_value = f.xml_value
                break
    rescue = field.his_value if field.his_value is not None else field.pdf_value
    if rescue is None:
        rescue = field.xml_value

    if rescue is None:
        return RuleHit(
            rule_id="R04",
            rule_name="抢救次数在合理区间",
            severity=SEVERITY_WARN,
            field_name="rescue_count",
            message="抢救次数缺失,无法校验",
            value=None,
        )
    try:
        rescue_int = int(rescue)
    except (TypeError, ValueError):
        return RuleHit(
            rule_id="R04",
            rule_name="抢救次数在合理区间",
            severity=SEVERITY_FAIL,
            field_name="rescue_count",
            message=f"抢救次数非整数: {rescue!r}",
            value=rescue,
        )
    if rescue_int < 0:
        return RuleHit(
            rule_id="R04",
            rule_name="抢救次数在合理区间",
            severity=SEVERITY_FAIL,
            field_name="rescue_count",
            message=f"抢救次数为负数: {rescue_int}",
            value=rescue_int,
            expected="rescue_count >= 0",
        )
    if days_value is None:
        # 无 days → 仅做非负校验
        return RuleHit(
            rule_id="R04",
            rule_name="抢救次数在合理区间",
            severity=SEVERITY_PASS,
            field_name="rescue_count",
            message=f"抢救次数 {rescue_int} 非负;无 days 不校验上限",
            value=rescue_int,
        )
    try:
        days_int = int(days_value)
    except (TypeError, ValueError):
        return RuleHit(
            rule_id="R04",
            rule_name="抢救次数在合理区间",
            severity=SEVERITY_WARN,
            field_name="rescue_count",
            message=f"days 非整数,无法校验上限: {days_value!r}",
            value=rescue_int,
        )
    if rescue_int > days_int:
        return RuleHit(
            rule_id="R04",
            rule_name="抢救次数在合理区间",
            severity=SEVERITY_FAIL,
            field_name="rescue_count",
            message=f"抢救次数 {rescue_int} > days {days_int}",
            value=rescue_int,
            expected=f"rescue_count <= days({days_int})",
        )
    return RuleHit(
        rule_id="R04",
        rule_name="抢救次数在合理区间",
        severity=SEVERITY_PASS,
        field_name="rescue_count",
        message=f"抢救次数 {rescue_int} 在 [0, days={days_int}] 区间内",
        value=rescue_int,
    )


def rule_primary_dx_in_icd10(
    field: AlignedField,
    ctx: Dict[str, Any],
) -> Optional[RuleHit]:
    """R05:主要诊断 ICD-10 命中字典(含 alias).

    仅在 ``primary_dx_code`` 字段触发;空值时 WARN(允许主诊断未编码场景);
    字典未收录时 FAIL(便于 M2-7 拆分 CALIBER_DX 子类)。
    """
    if field.field_name != "primary_dx_code":
        return None
    loader: Optional[DictionaryLoader] = ctx.get("loader")
    value = field.his_value if field.his_value not in (None, "") else field.pdf_value
    if value is None or value == "":
        value = field.xml_value
    if value is None or value == "":
        return RuleHit(
            rule_id="R05",
            rule_name="主要诊断ICD-10命中字典",
            severity=SEVERITY_WARN,
            field_name="primary_dx_code",
            message="主要诊断编码为空",
            value=None,
        )
    if loader is None:
        # 无字典时跳过校验,降级为 WARN(便于无字典环境跑通)
        return RuleHit(
            rule_id="R05",
            rule_name="主要诊断ICD-10命中字典",
            severity=SEVERITY_WARN,
            field_name="primary_dx_code",
            message="未提供字典加载器,跳过 ICD-10 校验",
            value=value,
        )
    result: NormalizeResult = loader.normalize_icd10(str(value))
    if result.lookup_status == LOOKUP_OK:
        return RuleHit(
            rule_id="R05",
            rule_name="主要诊断ICD-10命中字典",
            severity=SEVERITY_PASS,
            field_name="primary_dx_code",
            message=f"ICD-10 {value} 命中: {result.canonical_name}",
            value=value,
            extra={
                "canonical_code": result.canonical_code,
                "matched_by": result.matched_by,
            },
        )
    if result.lookup_status == LOOKUP_VERSION_MISMATCH:
        return RuleHit(
            rule_id="R05",
            rule_name="主要诊断ICD-10命中字典",
            severity=SEVERITY_WARN,
            field_name="primary_dx_code",
            message=(
                f"ICD-10 {value} 字典版本不一致 "
                f"(expected={result.expected_version}, actual={result.actual_version})"
            ),
            value=value,
            extra={"canonical_code": result.canonical_code},
        )
    # NOT_FOUND 或 format_invalid
    return RuleHit(
        rule_id="R05",
        rule_name="主要诊断ICD-10命中字典",
        severity=SEVERITY_FAIL,
        field_name="primary_dx_code",
        message=f"ICD-10 {value} 未在字典中收录({result.lookup_status})",
        value=value,
        extra={"canonical_code": result.canonical_code},
    )


def rule_surgery_in_icd9cm3(
    field: AlignedField,
    ctx: Dict[str, Any],
) -> Optional[RuleHit]:
    """R06:主要手术 ICD-9-CM-3 命中字典(允许无手术 = None → WARN)."""
    if field.field_name != "surgery_code":
        return None
    loader: Optional[DictionaryLoader] = ctx.get("loader")
    value = field.his_value if field.his_value not in (None, "") else field.pdf_value
    if value is None or value == "":
        value = field.xml_value
    if value is None or value == "":
        return RuleHit(
            rule_id="R06",
            rule_name="主要手术ICD-9-CM-3命中字典",
            severity=SEVERITY_WARN,
            field_name="surgery_code",
            message="主要手术编码为空(允许保守治疗场景)",
            value=None,
        )
    if loader is None:
        return RuleHit(
            rule_id="R06",
            rule_name="主要手术ICD-9-CM-3命中字典",
            severity=SEVERITY_WARN,
            field_name="surgery_code",
            message="未提供字典加载器,跳过 ICD-9-CM-3 校验",
            value=value,
        )
    result: NormalizeResult = loader.normalize_icd9cm3(str(value))
    if result.lookup_status == LOOKUP_OK:
        return RuleHit(
            rule_id="R06",
            rule_name="主要手术ICD-9-CM-3命中字典",
            severity=SEVERITY_PASS,
            field_name="surgery_code",
            message=f"ICD-9-CM-3 {value} 命中: {result.canonical_name}",
            value=value,
            extra={
                "canonical_code": result.canonical_code,
                "matched_by": result.matched_by,
            },
        )
    # 未收录 → WARN(手术可能本就不存在,默认宽容)
    return RuleHit(
        rule_id="R06",
        rule_name="主要手术ICD-9-CM-3命中字典",
        severity=SEVERITY_WARN,
        field_name="surgery_code",
        message=f"ICD-9-CM-3 {value} 未在字典中收录({result.lookup_status})",
        value=value,
        extra={"canonical_code": result.canonical_code},
    )


def rule_abx_days_le_days(
    field: AlignedField,
    ctx: Dict[str, Any],
) -> Optional[RuleHit]:
    """R07:抗菌药使用天数 ≤ 住院天数(允许 abx_days 为 None)."""
    if field.field_name != "abx_days":
        return None
    record: AlignedRecord = ctx.get("record")  # type: ignore[assignment]
    days_value: Any = None
    if record is not None:
        for f in record.fields:
            if f.field_name == "days":
                days_value = f.his_value
                if days_value is None:
                    days_value = f.pdf_value
                if days_value is None:
                    days_value = f.xml_value
                break
    abx = field.his_value if field.his_value is not None else field.pdf_value
    if abx is None:
        abx = field.xml_value

    if abx is None:
        return RuleHit(
            rule_id="R07",
            rule_name="抗菌药使用天数不超住院天数",
            severity=SEVERITY_WARN,
            field_name="abx_days",
            message="抗菌药使用天数缺失,无法校验",
            value=None,
        )
    try:
        abx_int = int(abx)
    except (TypeError, ValueError):
        return RuleHit(
            rule_id="R07",
            rule_name="抗菌药使用天数不超住院天数",
            severity=SEVERITY_FAIL,
            field_name="abx_days",
            message=f"抗菌药使用天数非整数: {abx!r}",
            value=abx,
        )
    if days_value is None:
        return RuleHit(
            rule_id="R07",
            rule_name="抗菌药使用天数不超住院天数",
            severity=SEVERITY_WARN,
            field_name="abx_days",
            message=f"days 缺失,无法校验 abx_days={abx_int} 上限",
            value=abx_int,
        )
    try:
        days_int = int(days_value)
    except (TypeError, ValueError):
        return RuleHit(
            rule_id="R07",
            rule_name="抗菌药使用天数不超住院天数",
            severity=SEVERITY_WARN,
            field_name="abx_days",
            message=f"days 非整数: {days_value!r}",
            value=abx_int,
        )
    if abx_int > days_int:
        return RuleHit(
            rule_id="R07",
            rule_name="抗菌药使用天数不超住院天数",
            severity=SEVERITY_FAIL,
            field_name="abx_days",
            message=f"abx_days={abx_int} > days={days_int}",
            value=abx_int,
            expected=f"abx_days <= days({days_int})",
        )
    return RuleHit(
        rule_id="R07",
        rule_name="抗菌药使用天数不超住院天数",
        severity=SEVERITY_PASS,
        field_name="abx_days",
        message=f"abx_days={abx_int} <= days={days_int}",
        value=abx_int,
    )


def rule_dict_version_consistent(
    field: AlignedField,
    ctx: Dict[str, Any],
) -> Optional[RuleHit]:
    """R08:字典版本号一致.

    仅对 ICD 编码字段(``primary_dx_code`` / ``surgery_code``)触发;
    比对 ``field.source_pdf_version`` / ``source_his_version`` /
    ``source_xml_version``(若存在)与字典 ``__meta__.version``。
    """
    if field.field_name not in ("primary_dx_code", "surgery_code"):
        return None
    loader: Optional[DictionaryLoader] = ctx.get("loader")
    if loader is None:
        return RuleHit(
            rule_id="R08",
            rule_name="字典版本号一致",
            severity=SEVERITY_WARN,
            field_name=field.field_name,
            message="未提供字典加载器,跳过版本一致性校验",
        )
    # 取该字段元版本
    try:
        expected = (
            loader.dict_version(CODE_SYSTEM_ICD10).version
            if field.field_name == "primary_dx_code"
            else loader.dict_version(CODE_SYSTEM_ICD9CM3).version
        )
    except Exception as exc:  # pragma: no cover - 字典缺失
        return RuleHit(
            rule_id="R08",
            rule_name="字典版本号一致",
            severity=SEVERITY_WARN,
            field_name=field.field_name,
            message=f"字典版本查询失败: {exc}",
        )
    sources_versions = []
    for kind in ("pdf", "his", "xml"):
        source = field.sources.get(kind)
        if source is None:
            continue
        v = source.locator.get("dict_version") if source.locator else None
        if v:
            sources_versions.append((kind, v))
    if not sources_versions:
        # 无 source 版本号 → 不校验(WARN,避免误报)
        return RuleHit(
            rule_id="R08",
            rule_name="字典版本号一致",
            severity=SEVERITY_PASS,
            field_name=field.field_name,
            message=f"字段无 dict_version 标注,跳过 (expected={expected})",
        )
    mismatch = [(k, v) for k, v in sources_versions if v != expected]
    if mismatch:
        return RuleHit(
            rule_id="R08",
            rule_name="字典版本号一致",
            severity=SEVERITY_WARN,
            field_name=field.field_name,
            message=(
                f"字典版本不一致: mismatch={mismatch} expected={expected}"
            ),
            value=sources_versions,
            expected=expected,
        )
    return RuleHit(
        rule_id="R08",
        rule_name="字典版本号一致",
        severity=SEVERITY_PASS,
        field_name=field.field_name,
        message=f"字典版本一致 ({expected})",
        value=expected,
    )


# ---------------------------------------------------------------------------
# 扩展规则:R09/R10(为 M2-3 字段级引擎服务的跨源比对)
# ---------------------------------------------------------------------------


def _field_values_eq(a: Any, b: Any) -> bool:
    """字段值一致性快速判定:数值/字符串混合容错,与 ``FieldAligner._value_eq`` 对齐."""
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


def rule_field_value_consistent(
    field: AlignedField,
    ctx: Dict[str, Any],
) -> Optional[RuleHit]:
    """R09:三方字段值一致(非 ``inpatient_no``,由 R01 覆盖).

    跨源比对 canonical 字段值,任一对不一致即 FAIL(由 diff_classifier
    映射为 ``CALIBER_MISMATCH``);用于"按字段分别判定"对"整行一刀切"
    的差异化能力,是 M2-3 benchmark 的关键规则。
    """
    if field.field_name == "inpatient_no":
        return None  # R01 已覆盖
    values = [field.pdf_value, field.his_value, field.xml_value]
    present = [v for v in values if v not in (None, "")]
    if len(present) < 2:
        # 不足 2 方:留给 R10 做缺失判定;R09 不重复
        return None
    first = present[0]
    if all(_field_values_eq(first, v) for v in present[1:]):
        return RuleHit(
            rule_id="R09",
            rule_name="三方字段值一致",
            severity=SEVERITY_PASS,
            field_name=field.field_name,
            message=f"三方字段值一致: {first}",
            value=first,
        )
    return RuleHit(
        rule_id="R09",
        rule_name="三方字段值一致",
        severity=SEVERITY_FAIL,
        field_name=field.field_name,
        message=f"三方字段值不一致: pdf={field.pdf_value!r} his={field.his_value!r} xml={field.xml_value!r}",
        value={"pdf": field.pdf_value, "his": field.his_value, "xml": field.xml_value},
    )


def rule_field_present_in_all_sources(
    field: AlignedField,
    ctx: Dict[str, Any],
) -> Optional[RuleHit]:
    """R10:字段在三方至少两方存在(基本可用性).

    缺失 1 方 → WARN(由 diff_classifier 映射为 ``MISSING``);
    缺失 2 方及以上 → FAIL。
    """
    values = [field.pdf_value, field.his_value, field.xml_value]
    missing_count = sum(1 for v in values if v in (None, ""))
    if missing_count == 0:
        return RuleHit(
            rule_id="R10",
            rule_name="字段在三方至少两方存在",
            severity=SEVERITY_PASS,
            field_name=field.field_name,
            message="三方均含值",
        )
    present_kinds = [k for k, v in zip(("pdf", "his", "xml"), values) if v not in (None, "")]
    missing_kinds = [k for k, v in zip(("pdf", "his", "xml"), values) if v in (None, "")]
    if missing_count == 1:
        return RuleHit(
            rule_id="R10",
            rule_name="字段在三方至少两方存在",
            severity=SEVERITY_WARN,
            field_name=field.field_name,
            message=f"字段在 {missing_kinds} 缺失(其余两方存在),建议复核",
            value={"present": present_kinds, "missing": missing_kinds},
        )
    return RuleHit(
        rule_id="R10",
        rule_name="字段在三方至少两方存在",
        severity=SEVERITY_FAIL,
        field_name=field.field_name,
        message=f"字段在 {missing_kinds} 缺失,仅 {present_kinds} 有值",
        value={"present": present_kinds, "missing": missing_kinds},
    )


# 规则注册表(10 条硬规则;按 R01..R10 编号;R01-R08 为原有 per-source 校验,
# R09/R10 为字段级引擎新增的跨源比对规则)
RULES: Dict[str, Callable[[AlignedField, Dict[str, Any]], Optional[RuleHit]]] = {
    "R01": rule_inpatient_no_consistent,
    "R02": rule_adm_before_dis,
    "R03": rule_days_equals_date_diff,
    "R04": rule_rescue_count_in_range,
    "R05": rule_primary_dx_in_icd10,
    "R06": rule_surgery_in_icd9cm3,
    "R07": rule_abx_days_le_days,
    "R08": rule_dict_version_consistent,
    "R09": rule_field_value_consistent,
    "R10": rule_field_present_in_all_sources,
}


def _is_date_str(s: Any) -> bool:
    """宽松校验 YYYY-MM-DD 格式."""
    if not isinstance(s, str):
        return False
    if len(s) != 10 or s[4] != "-" or s[7] != "-":
        return False
    try:
        date.fromisoformat(s)
        return True
    except ValueError:
        return False


@dataclass
class RuleEngine:
    """M2-1 规则引擎.

    Attributes:
        loader: 可选 ``DictionaryLoader``(R05/R06/R08 需要)
        enabled_rules: 启用的规则 ID 集合(默认全部 8 条)
    """

    loader: Optional[DictionaryLoader] = None
    enabled_rules: Optional[set[str]] = None

    def __post_init__(self) -> None:
        if self.enabled_rules is None:
            self.enabled_rules = set(RULES.keys())

    def enabled_rule_ids(self) -> List[str]:
        return [rid for rid in sorted(RULES) if rid in (self.enabled_rules or set())]

    def check_field(
        self,
        aligned_field: AlignedField,
        record: Optional[AlignedRecord] = None,
    ) -> FieldCheckResult:
        """对单字段跑所有启用规则.

        Args:
            aligned_field: 已对齐的单字段
            record: 字段所在的完整记录(供跨字段规则如 R02/R03/R04/R07 使用)

        Returns:
            ``FieldCheckResult``,含该字段下所有 ``RuleHit`` 与 ``worst_severity``
        """
        ctx: Dict[str, Any] = {
            "loader": self.loader,
            "record": record,
        }
        result = FieldCheckResult(
            field_name=aligned_field.field_name,
            inpatient_no=aligned_field.inpatient_no,
        )
        for rid in self.enabled_rule_ids():
            rule_fn = RULES.get(rid)
            if rule_fn is None:
                continue
            try:
                hit = rule_fn(aligned_field, ctx)
            except Exception as exc:  # pragma: no cover - 防御性
                logger.exception(
                    "规则 %s 执行异常 field=%s: %s",
                    rid,
                    aligned_field.field_name,
                    exc,
                )
                hit = RuleHit(
                    rule_id=rid,
                    rule_name=rule_fn.__name__,
                    severity=SEVERITY_WARN,
                    field_name=aligned_field.field_name,
                    message=f"规则执行异常: {exc}",
                )
            if hit is not None:
                result.hits.append(hit)
        return result

    def check_record(self, record: AlignedRecord) -> List[FieldCheckResult]:
        """对整记录按字段逐个跑规则,返回各字段的 ``FieldCheckResult`` 列表."""
        results: List[FieldCheckResult] = []
        for f in record.fields:
            results.append(self.check_field(f, record=record))
        return results


__all__ = [
    "SEVERITY_PASS",
    "SEVERITY_WARN",
    "SEVERITY_FAIL",
    "ALL_SEVERITIES",
    "RuleHit",
    "FieldCheckResult",
    "RuleEngine",
    "RULES",
    "CANONICAL_FIELDS",
]