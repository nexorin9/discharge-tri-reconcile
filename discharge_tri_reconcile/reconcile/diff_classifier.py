"""M2-2 + M2-7 差异分类 (Diff Classifier).

把规则引擎 ``RuleHit`` 列表映射到 **多级分类树**:

顶层 4 大类(``ALL_DIFF_TYPES``):

| 类别                       | 触发规则                            | 含义                                     |
|----------------------------|-------------------------------------|------------------------------------------|
| ``MISSING``                | R01(缺失部分)/ R10 / 通用三源缺失  | 字段在一方或多方未提供                   |
| ``CALIBER_MISMATCH``       | R01(值不一致)/ R03/R05/R06/R09     | 三方口径/定义不一致(同一字段解释不同)   |
| ``CODE_VERSION_MISMATCH``  | R08 / R05/R06 的字典版本不一致     | 编码字典版本不一致(需复核或升级字典)    |
| ``RANGE_OVERFLOW``         | R02/R04/R07(数值/日期越界)         | 数值/日期超出合理区间(明显数据错误)     |

子类 (M2-7 深度化): ``CALIBER_MISMATCH`` 进一步拆为:

| 子类                     | 适用字段                            | 触发场景                          |
|--------------------------|-------------------------------------|-----------------------------------|
| ``CALIBER_DX``           | primary_dx_code / icd10_code 等   | 主要诊断口径/定义不一致           |
| ``CALIBER_RESCUE``       | rescue_count                        | 抢救次数定义/统计口径不一致       |
| ``CALIBER_ABX``          | abx_days                            | 抗菌药使用天数定义/口径不一致     |

子类是其父类的"特化":``CALIBER_DX ⊂ CALIBER_MISMATCH``。``aggregate_to_parent``
可把子类汇总回父类,便于按"大类"统计分布,同时保留"按子类"诊断细节。

设计要点
========

- **多级分类树**:子类是父类的细化;``get_parent_type(subtype)`` 反查父类
- **多标签**:同一 ``FieldCheckResult`` 可对应多个 ``DiffRecord``(如 R05 既不在字典
  也版本不一致 → ``CALIBER_DX`` + ``CODE_VERSION_MISMATCH``)
- **优先级**:规则 ID → 主类型映射表 ``RULE_TO_DIFF_TYPE``;一条 ``RuleHit`` 映射到
  1 个主类型,字段名命中 ``CALIBER_SUBTYPE_FIELDS`` 时升级为子类
- **细节保留**:``DiffRecord`` 含 ``reason``(中文)/ ``rule_id`` / ``field_name`` /
  ``severity``,便于人工复核与申诉 docx 引用
- **空命中**:若 ``hits`` 为空或全部 PASS,``classify`` 返回空列表(无差异)
- **向后兼容**:
    - 顶层 4 类 ``ALL_DIFF_TYPES`` 不变,旧统计代码无须改动
    - ``DiffRecord.diff_type`` 在子类适用时写入子类标签(如 ``CALIBER_DX``),
      上层若按父类过滤可用 ``is_subtype_of`` / ``get_parent_type`` 自行汇总
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .aligner import AlignedField, AlignedRecord
from .rule_engine import (
    ALL_SEVERITIES,
    FieldCheckResult,
    RuleEngine,
    RuleHit,
    SEVERITY_FAIL,
    SEVERITY_PASS,
    SEVERITY_WARN,
)


# ---------------------------------------------------------------------------
# 差异类型常量(顶层 4 类,向后兼容)
# ---------------------------------------------------------------------------

DIFF_TYPE_MISSING = "MISSING"
DIFF_TYPE_CALIBER_MISMATCH = "CALIBER_MISMATCH"
DIFF_TYPE_CODE_VERSION_MISMATCH = "CODE_VERSION_MISMATCH"
DIFF_TYPE_RANGE_OVERFLOW = "RANGE_OVERFLOW"

ALL_DIFF_TYPES: tuple[str, ...] = (
    DIFF_TYPE_MISSING,
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_CODE_VERSION_MISMATCH,
    DIFF_TYPE_RANGE_OVERFLOW,
)

# ---------------------------------------------------------------------------
# CALIBER 子类(M2-7 多级分类树)
# ---------------------------------------------------------------------------

DIFF_TYPE_CALIBER_DX = "CALIBER_DX"
DIFF_TYPE_CALIBER_RESCUE = "CALIBER_RESCUE"
DIFF_TYPE_CALIBER_ABX = "CALIBER_ABX"

# 子类 → 父类映射(用于 aggregate_to_parent 与 is_subtype_of)
CALIBER_SUBTYPE_TO_PARENT: Dict[str, str] = {
    DIFF_TYPE_CALIBER_DX: DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_CALIBER_RESCUE: DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_CALIBER_ABX: DIFF_TYPE_CALIBER_MISMATCH,
}

ALL_CALIBER_SUBTYPES: tuple[str, ...] = (
    DIFF_TYPE_CALIBER_DX,
    DIFF_TYPE_CALIBER_RESCUE,
    DIFF_TYPE_CALIBER_ABX,
)

# 字段名 → CALIBER 子类启发式映射(规则 ID 命中 R03/R05/R06/R09 时升级为子类)
# 字段命名风格支持中英文别名(如 ICD10 主诊断、抢救次数、抗菌药天数)
_CALIBER_DX_FIELDS = frozenset(
    {
        "primary_dx_code",
        "primary_diagnosis_code",
        "dx_code",
        "icd10_code",
        "diagnosis_code",
        "primary_dx",
        "主要诊断",
        "主诊断",
        "诊断编码",
    }
)
_CALIBER_RESCUE_FIELDS = frozenset(
    {
        "rescue_count",
        "rescue_times",
        "抢救次数",
        "抢救",
    }
)
_CALIBER_ABX_FIELDS = frozenset(
    {
        "abx_days",
        "antibiotic_days",
        "抗菌药使用天数",
        "抗菌药天数",
        "抗生素天数",
    }
)

CALIBER_SUBTYPE_FIELDS: Dict[str, str] = {}
for _f in _CALIBER_DX_FIELDS:
    CALIBER_SUBTYPE_FIELDS[_f] = DIFF_TYPE_CALIBER_DX
for _f in _CALIBER_RESCUE_FIELDS:
    CALIBER_SUBTYPE_FIELDS[_f] = DIFF_TYPE_CALIBER_RESCUE
for _f in _CALIBER_ABX_FIELDS:
    CALIBER_SUBTYPE_FIELDS[_f] = DIFF_TYPE_CALIBER_ABX

# 完整差异类型(顶层 4 + 子类 3),便于遍历 / 全集校验
ALL_DIFF_TYPES_INCLUDING_SUBTYPES: tuple[str, ...] = ALL_DIFF_TYPES + ALL_CALIBER_SUBTYPES

# 规则 ID → 主差异类型(R05/R06 在字典版本不一致时再叠加 CODE_VERSION_MISMATCH)
RULE_TO_DIFF_TYPE: Dict[str, str] = {
    "R01": DIFF_TYPE_MISSING,  # 缺失时为 MISSING,值不一致时切 CALIBER_MISMATCH
    "R02": DIFF_TYPE_RANGE_OVERFLOW,
    "R03": DIFF_TYPE_CALIBER_MISMATCH,
    "R04": DIFF_TYPE_RANGE_OVERFLOW,
    "R05": DIFF_TYPE_CALIBER_MISMATCH,
    "R06": DIFF_TYPE_CALIBER_MISMATCH,
    "R07": DIFF_TYPE_RANGE_OVERFLOW,
    "R08": DIFF_TYPE_CODE_VERSION_MISMATCH,
    "R09": DIFF_TYPE_CALIBER_MISMATCH,  # 三方字段值不一致 → 口径不一致
    "R10": DIFF_TYPE_MISSING,  # 字段在三方中至少一方缺失
}

# 规则 ID → CALIBER 子类候选(仅当字段名命中 CALIBER_SUBTYPE_FIELDS 时升级)
RULE_TO_CALIBER_SUBTYPE: Dict[str, Tuple[str, ...]] = {
    "R03": (DIFF_TYPE_CALIBER_DX, DIFF_TYPE_CALIBER_RESCUE, DIFF_TYPE_CALIBER_ABX),
    "R05": (DIFF_TYPE_CALIBER_DX,),
    "R06": (DIFF_TYPE_CALIBER_DX,),
    "R09": (DIFF_TYPE_CALIBER_DX, DIFF_TYPE_CALIBER_RESCUE, DIFF_TYPE_CALIBER_ABX),
}


@dataclass
class DiffRecord:
    """单条差异记录(字段 × 差异类型).

    Attributes:
        diff_id: 全局唯一差异 ID(UUIDv5 由调用方注入;此处可空)
        inpatient_no: 住院号
        field_name: canonical 字段名
        diff_type: 4 类差异之一(见 ``ALL_DIFF_TYPES``)
        rule_id: 触发该差异的规则 ID(如 R01)
        severity: ``PASS`` / ``WARN`` / ``FAIL``(直接来自 ``RuleHit``)
        reason: 中文原因描述(便于申诉 docx 引用)
        values: 触发该差异的字段值 dict(供审计/复核)
        expected: 期望值/期望范围
        rule_name: 规则中文名
        message: 规则原始 message
    """

    field_name: str
    diff_type: str
    inpatient_no: str = ""
    diff_id: str = ""
    rule_id: str = ""
    severity: str = SEVERITY_WARN
    reason: str = ""
    values: Dict[str, object] = field(default_factory=dict)
    expected: object = None
    rule_name: str = ""
    message: str = ""

    def is_fail(self) -> bool:
        return self.severity == SEVERITY_FAIL

    def is_warn(self) -> bool:
        return self.severity == SEVERITY_WARN

    def to_dict(self) -> Dict[str, object]:
        return {
            "diff_id": self.diff_id,
            "inpatient_no": self.inpatient_no,
            "field_name": self.field_name,
            "diff_type": self.diff_type,
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "severity": self.severity,
            "reason": self.reason,
            "values": self.values,
            "expected": self.expected,
            "message": self.message,
        }


def _is_all_missing_rule01(hit: RuleHit) -> bool:
    """R01 触发且三方全部缺失 → MISSING;否则 CALIBER_MISMATCH(值不一致)."""
    msg = hit.message or ""
    return "全部缺失" in msg or "缺失" in msg


def _is_version_mismatch_rule(hit: RuleHit) -> bool:
    """R05/R06/R08 触发且 message 含版本不一致标记."""
    if hit.rule_id not in {"R05", "R06", "R08"}:
        return False
    msg = hit.message or ""
    return ("版本不一致" in msg) or ("version" in msg.lower() and "mismatch" in msg.lower())


def infer_caliber_subtype(field_name: str, rule_id: str = "") -> Optional[str]:
    """根据字段名 + 规则 ID 推断 CALIBER 子类(M2-7 多级分类).

    判定规则:
        1. 字段名未命中 ``CALIBER_SUBTYPE_FIELDS`` → 返回 ``None``
        2. rule_id 非空且不在 ``RULE_TO_CALIBER_SUBTYPE`` 候选里 → 返回 ``None``
           (避免在不属于该子类的规则上误升级,例如 ``primary_dx_code`` 字段被
           ``R02`` 命中时不升级为 ``CALIBER_DX``)
        3. rule_id 在候选里但该子类不在候选列表 → 返回 ``None``
           (例如 ``rescue_count`` 字段被 ``R05`` 命中时不升级为 ``CALIBER_RESCUE``)
        4. rule_id 为空 → 仅按字段名启发式返回子类

    Args:
        field_name: 字段名(如 ``primary_dx_code`` / ``rescue_count``)
        rule_id: 规则编号(如 ``R03``);空字符串表示不参与判定

    Returns:
        子类字符串(如 ``CALIBER_DX``)或 ``None``(保持父类 ``CALIBER_MISMATCH``)
    """
    if not field_name:
        return None
    subtype = CALIBER_SUBTYPE_FIELDS.get(field_name)
    if subtype is None:
        return None
    if rule_id:
        allowed = RULE_TO_CALIBER_SUBTYPE.get(rule_id)
        # 规则不在候选表 / 子类不在候选列表 → 拒绝升级
        if allowed is None or subtype not in allowed:
            return None
    return subtype


def get_parent_type(diff_type: str) -> str:
    """返回子类对应的父类;若已是顶层类型则原样返回.

    Examples:
        >>> get_parent_type("CALIBER_DX")
        'CALIBER_MISMATCH'
        >>> get_parent_type("MISSING")
        'MISSING'
    """
    if not diff_type:
        return diff_type
    return CALIBER_SUBTYPE_TO_PARENT.get(diff_type, diff_type)


def is_subtype_of(diff_type: str, parent_type: str) -> bool:
    """判断 ``diff_type`` 是否为 ``parent_type`` 的子类(含自身)."""
    if not diff_type or not parent_type:
        return False
    if diff_type == parent_type:
        return True
    return CALIBER_SUBTYPE_TO_PARENT.get(diff_type) == parent_type


def is_caliber_subtype(diff_type: str) -> bool:
    """判断 ``diff_type`` 是否为 CALIBER 三大子类之一."""
    return diff_type in CALIBER_SUBTYPE_TO_PARENT


def aggregate_to_parent(
    diffs: Sequence[DiffRecord],
    *,
    parent_of: Optional[Dict[str, str]] = None,
) -> Dict[str, int]:
    """把子类计数汇总到父类.

    Args:
        diffs: 差异记录列表
        parent_of: 自定义子类→父类映射;``None`` 时使用默认
            ``CALIBER_SUBTYPE_TO_PARENT``

    Returns:
        ``Dict[parent_type, count]``;顶层类型原样计入
    """
    mapping = parent_of if parent_of is not None else CALIBER_SUBTYPE_TO_PARENT
    out: Dict[str, int] = {}
    for d in diffs:
        parent = mapping.get(d.diff_type, d.diff_type)
        out[parent] = out.get(parent, 0) + 1
    return out


def classify_hits(
    field_check: FieldCheckResult,
    *,
    infer_subtypes: bool = True,
) -> List[DiffRecord]:
    """把单字段 ``FieldCheckResult`` 映射到 0..N 条 ``DiffRecord``.

    - PASS 命中不产出 DiffRecord
    - 同一规则可能映射到 1 或 2 个差异类型(如 R05 在版本不一致时叠加
      ``CODE_VERSION_MISMATCH``)
    - 同一字段多规则同时命中:每条规则独立产 DiffRecord,不去重
    - CALIBER 子类(M2-7):当 ``infer_subtypes=True`` 且字段命中
      ``CALIBER_SUBTYPE_FIELDS`` 且规则 ID 命中 ``RULE_TO_CALIBER_SUBTYPE`` 时,
      ``DiffRecord.diff_type`` 直接写入子类(如 ``CALIBER_DX``);
      关闭时回退到父类 ``CALIBER_MISMATCH``

    Args:
        field_check: 规则引擎对单字段的检查结果
        infer_subtypes: 是否启用 CALIBER 子类升级(M2-7 开关;默认 True)

    Returns:
        ``List[DiffRecord]``,空列表表示无差异
    """
    out: List[DiffRecord] = []
    for hit in field_check.hits:
        if hit.severity == SEVERITY_PASS:
            continue

        primary_type = RULE_TO_DIFF_TYPE.get(hit.rule_id, DIFF_TYPE_CALIBER_MISMATCH)
        # R01 缺失分支:切到 MISSING
        if hit.rule_id == "R01" and _is_all_missing_rule01(hit):
            primary_type = DIFF_TYPE_MISSING
        # R01 值不一致(非缺失):切到 CALIBER_MISMATCH
        if hit.rule_id == "R01" and not _is_all_missing_rule01(hit):
            primary_type = DIFF_TYPE_CALIBER_MISMATCH

        # CALIBER 子类升级(M2-7):仅当父类就是 CALIBER_MISMATCH 时升级
        if (
            infer_subtypes
            and primary_type == DIFF_TYPE_CALIBER_MISMATCH
        ):
            subtype = infer_caliber_subtype(field_check.field_name, hit.rule_id)
            if subtype is not None:
                primary_type = subtype

        diff = DiffRecord(
            field_name=field_check.field_name,
            inpatient_no=field_check.inpatient_no,
            diff_type=primary_type,
            rule_id=hit.rule_id,
            severity=hit.severity,
            reason=hit.message,
            values=_extract_values(hit),
            expected=hit.expected,
            rule_name=hit.rule_name,
            message=hit.message,
        )
        out.append(diff)

        # 字典版本不一致:额外叠加 CODE_VERSION_MISMATCH
        if _is_version_mismatch_rule(hit) and primary_type != DIFF_TYPE_CODE_VERSION_MISMATCH:
            out.append(
                DiffRecord(
                    field_name=field_check.field_name,
                    inpatient_no=field_check.inpatient_no,
                    diff_type=DIFF_TYPE_CODE_VERSION_MISMATCH,
                    rule_id=hit.rule_id,
                    severity=hit.severity,
                    reason=hit.message,
                    values=_extract_values(hit),
                    expected=hit.expected,
                    rule_name=hit.rule_name,
                    message=hit.message,
                )
            )

    return out


def _extract_values(hit: RuleHit) -> Dict[str, object]:
    """把 ``RuleHit.value`` 整理为可序列化 dict."""
    v = hit.value
    if isinstance(v, dict):
        return dict(v)
    return {"value": v}


def classify_record(
    record: AlignedRecord,
    engine: RuleEngine,
    *,
    infer_subtypes: bool = True,
) -> List[DiffRecord]:
    """对整条 ``AlignedRecord`` 逐字段跑规则引擎 + 分类.

    Args:
        record: 已字段对齐的住院记录
        engine: 规则引擎实例
        infer_subtypes: 是否启用 CALIBER 子类升级(M2-7 开关;默认 True)

    Returns:
        该记录下所有 ``DiffRecord``(空表示该记录无差异)
    """
    diffs: List[DiffRecord] = []
    for field_check in engine.check_record(record):
        diffs.extend(classify_hits(field_check, infer_subtypes=infer_subtypes))
    return diffs


def classify_records(
    records: Iterable[AlignedRecord],
    engine: RuleEngine,
    *,
    infer_subtypes: bool = True,
) -> List[DiffRecord]:
    """批量 ``classify_record``.

    Args:
        records: 已对齐的住院记录列表
        engine: 规则引擎实例
        infer_subtypes: 是否启用 CALIBER 子类升级(默认 True)

    Returns:
        所有差异记录(扁平)
    """
    out: List[DiffRecord] = []
    for rec in records:
        out.extend(classify_record(rec, engine, infer_subtypes=infer_subtypes))
    return out


def filter_by_type(
    diffs: Sequence[DiffRecord],
    diff_type: str,
) -> List[DiffRecord]:
    """按差异类型过滤(精确匹配)."""
    return [d for d in diffs if d.diff_type == diff_type]


def filter_by_severity(
    diffs: Sequence[DiffRecord],
    severity: str,
) -> List[DiffRecord]:
    """按严重度过滤(PASS/WARN/FAIL)."""
    return [d for d in diffs if d.severity == severity]


def filter_by_parent_type(
    diffs: Sequence[DiffRecord],
    parent_type: str,
) -> List[DiffRecord]:
    """按父类差异类型过滤(M2-7);子类同时命中.

    Examples:
        >>> # 过滤所有 CALIBER_MISMATCH(含 CALIBER_DX/CALIBER_RESCUE/CALIBER_ABX)
        >>> diffs = filter_by_parent_type(diffs, DIFF_TYPE_CALIBER_MISMATCH)
    """
    return [d for d in diffs if is_subtype_of(d.diff_type, parent_type)]


__all__ = [
    # 顶层差异类型
    "DIFF_TYPE_MISSING",
    "DIFF_TYPE_CALIBER_MISMATCH",
    "DIFF_TYPE_CODE_VERSION_MISMATCH",
    "DIFF_TYPE_RANGE_OVERFLOW",
    "ALL_DIFF_TYPES",
    # CALIBER 子类(M2-7)
    "DIFF_TYPE_CALIBER_DX",
    "DIFF_TYPE_CALIBER_RESCUE",
    "DIFF_TYPE_CALIBER_ABX",
    "ALL_CALIBER_SUBTYPES",
    "CALIBER_SUBTYPE_TO_PARENT",
    "CALIBER_SUBTYPE_FIELDS",
    "ALL_DIFF_TYPES_INCLUDING_SUBTYPES",
    "RULE_TO_CALIBER_SUBTYPE",
    # 规则映射
    "RULE_TO_DIFF_TYPE",
    # 数据类
    "DiffRecord",
    # 分类入口
    "classify_hits",
    "classify_record",
    "classify_records",
    # 多级分类辅助
    "infer_caliber_subtype",
    "get_parent_type",
    "is_subtype_of",
    "is_caliber_subtype",
    "aggregate_to_parent",
    # 过滤
    "filter_by_type",
    "filter_by_severity",
    "filter_by_parent_type",
    "ALL_SEVERITIES",
]