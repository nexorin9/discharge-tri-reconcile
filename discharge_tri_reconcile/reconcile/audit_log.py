"""M2-4 对账审计留痕 (Audit Log).

为每一条差异提供**来源定位 + 可重放**的审计痕迹,以满足:

- **医保飞检 / 内审**场景下需要「每条差异都能指回 PDF 页码 + HIS 行号 + 医保
  XML 节点路径」的可追溯要求;
- **重放一致性**:同一份输入文件 + 同一份规则 → 同一份 ``diff_id``(基于
  UUIDv5 + 文件内容 SHA-256),便于现场复算与申诉材料对照;
- **脱敏**:所有字段值在审计日志中保留(原值与三源对照),便于人工复核。

设计要点
========

- **JSONL 落盘**:每行一条 ``AuditEntry``,便于 ``grep`` / ``jq`` / 流式追加
  (append-only, 适合现场工单回放);
- **UUIDv5 命名空间**:使用项目内固定 namespace + 输入文件 SHA-256 → 同一
  输入恒定 ``diff_id``,便于``replay``时校验;
- **来源定位三元组**:``source_pdf_page`` / ``source_pdf_bbox`` /
  ``source_csv_row`` / ``source_xml_xpath``,与 ``FieldSource.locator`` 字段
  保持一致(便于统一回溯);
- **重放协议**:``replay(diff_id, inputs)`` 重新跑对账管线并产出新的
  ``AuditEntry`` 列表;调用方负责比对 ``diff_id`` 是否一致。

约束与边界
==========

- 本模块**不**实现完整对账引擎(那是 ``aligner`` / ``rule_engine`` /
  ``diff_classifier`` 的职责),仅提供审计日志的数据结构 + 持久化 + 重放入口;
- ``inputs`` 字典的合法 key 在 ``INPUT_HASH_KEYS`` 中显式枚举,便于跨调用方
  协议稳定;
- 时间戳默认 UTC ISO-8601(秒级精度),便于跨时区对照。
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# UUIDv5 命名空间:项目内固定值(确保跨进程/跨机器的 diff_id 稳定可对照)
# 选自 random UUIDv4;只要不与其它项目冲突即可,变更会让历史 diff_id 失效。
AUDIT_NAMESPACE = uuid.UUID("c0ffee01-dead-beef-cafe-0000feed5a11")

# 重放一致性允许的字段名(用于 inputs 字典契约校验)
INPUT_HASH_KEYS: tuple[str, ...] = (
    "pdf_path",
    "his_csv_path",
    "medical_xml_path",
    "vendor",
)

# 重放一致率硬验收(由 M2-12 任务定义;此处仅提供默认值便于本地 demo)
DEFAULT_REPLAY_CONSISTENCY_THRESHOLD = 0.995


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass
class AuditEntry:
    """单条差异审计记录(字段级 + 来源定位).

    Attributes:
        diff_id: 全局差异 ID(UUIDv5 由 ``compute_diff_id`` 派生;同一份
            三源输入 + 同一份规则定义下恒定不变)
        inpatient_no: 住院号(占位符允许,如 ``<EXAMPLE_INP_NO>``)
        field_name: canonical 字段名(见 ``CANONICAL_FIELDS``)
        rule_id: 触发该差异的规则 ID(如 ``R01`` / ``R05`` 等)
        diff_type: 4 类差异之一(``DIFF_TYPE_*``)
        severity: 三态分级(``PASS`` / ``WARN`` / ``FAIL``)
        source_pdf_page: PDF 来源页码(1-based;扫描件 OCR 走 ``pdf_page`` 同号)
        source_pdf_bbox: PDF 来源 bbox 字典 ``{x0, top, x1, bottom}``;
            可选,允许 ``None``
        source_csv_row: HIS CSV 行号(1-based 含表头)
        source_xml_xpath: 医保 XML 节点 XPath(本地名,不含 namespace)
        values: 三方原始值快照 ``{"pdf": ..., "his": ..., "xml": ...}``
        message: 中文描述(便于人工复核 + 申诉 docx 引用)
        timestamp: ISO-8601 UTC 时间戳(秒级精度);默认 ``now()``
    """

    diff_id: str
    inpatient_no: Optional[str]
    field_name: str
    rule_id: str
    diff_type: str
    severity: str
    source_pdf_page: Optional[int] = None
    source_pdf_bbox: Optional[Dict[str, float]] = None
    source_csv_row: Optional[int] = None
    source_xml_xpath: Optional[str] = None
    values: Dict[str, Any] = field(default_factory=dict)
    message: str = ""
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        """转 JSON 友好的字典(供 ``json.dumps`` / JSONL 落盘)."""
        d = asdict(self)
        # bbox 已是 dict;values 已为 dict;其它 None 保留即可
        return d


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """UTC ISO-8601 时间戳(秒级精度 + 'Z' 后缀)."""
    return datetime.now(tz=timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def _hash_file(path: Union[str, Path]) -> str:
    """计算文件 SHA-256(用于 inputs 哈希).

    文件缺失/不可读时抛 ``FileNotFoundError``;调用方负责保证三源文件存在。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"audit_log: 输入文件不存在: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(64 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonicalize_inputs(inputs: Mapping[str, Any]) -> str:
    """将 inputs 字典规范化为稳定的字符串(用于哈希).

    规则:
      - 按 ``INPUT_HASH_KEYS`` 顺序遍历,缺 key 视为空串
      - 文件路径类 key 调用 ``_hash_file`` 取 SHA-256(避免硬编码路径泄漏)
      - 其它 key 原值 ``str(...)``
      - 最终以 ``key=value\n`` 形式拼接
    """
    parts: List[str] = []
    for k in INPUT_HASH_KEYS:
        v = inputs.get(k, "")
        if isinstance(v, (str, Path)) and v and Path(v).exists():
            digest = _hash_file(v)
            parts.append(f"{k}={digest}")
        else:
            parts.append(f"{k}={v}")
    # 追加额外 key(非 INPUT_HASH_KEYS,但可能影响 diff_id,如 dict_version)
    extras = {
        k: v
        for k, v in inputs.items()
        if k not in INPUT_HASH_KEYS
    }
    if extras:
        parts.append("--extras--")
        for k in sorted(extras):
            parts.append(f"{k}={extras[k]}")
    return "\n".join(parts)


def compute_diff_id(inputs: Mapping[str, Any]) -> str:
    """基于 inputs 计算稳定的 ``diff_id``(UUIDv5 字符串).

    同一份三源输入 + 同一份 extras(字典版本等)在任何进程/机器下都应产出
    同一 ``diff_id``,便于现场复算与申诉材料对照。

    Args:
        inputs: 字典,至少包含 ``INPUT_HASH_KEYS`` 中的 key;可附加
            ``dict_version`` / ``model_name`` 等 extras 影响哈希

    Returns:
        36 字符 UUIDv5 字符串(标准连字符格式)
    """
    canonical = _canonicalize_inputs(inputs)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    # UUIDv5 的 name 参数必须为 str 或 bytes-like(Python 3.10+ 不接受
    # raw 16 字节 hash,会触发 ``bytes(name, "utf-8")`` 的 TypeError)。
    # 此处用 SHA-256 hex 字符串(64 字符)作为 name;同时 namespace 已固定,
    # 不同 inputs 走不同 hex → 不同 UUID,符合「同输入同 UUID」期望。
    return str(uuid.uuid5(AUDIT_NAMESPACE, digest))


def diff_id_from_records(
    pdf_path: Union[str, Path],
    his_csv_path: Union[str, Path],
    medical_xml_path: Union[str, Path],
    vendor: Optional[str] = None,
    **extras: Any,
) -> str:
    """便捷函数:从三源文件路径直接计算 ``diff_id``.

    Args:
        pdf_path: 出院小结 PDF 路径
        his_csv_path: HIS 结算 CSV 路径
        medical_xml_path: 医保回传 XML 路径
        vendor: HIS 厂商标识(``a`` / ``b`` / ``c``);允许 ``None``
        **extras: 其它影响 diff_id 的参数(如 ``dict_version`` / ``model_name``)
    """
    inputs: Dict[str, Any] = {
        "pdf_path": str(pdf_path),
        "his_csv_path": str(his_csv_path),
        "medical_xml_path": str(medical_xml_path),
        "vendor": vendor or "",
    }
    inputs.update(extras)
    return compute_diff_id(inputs)


# ---------------------------------------------------------------------------
# AuditLog 类
# ---------------------------------------------------------------------------


class AuditLog:
    """审计日志收集器 + JSONL 持久化 + 重放校验.

    用法::

        >>> log = AuditLog()
        >>> log.append(AuditEntry(
        ...     diff_id="...", inpatient_no="<EXAMPLE_INP_NO>",
        ...     field_name="days", rule_id="R03",
        ...     diff_type="CALIBER_MISMATCH", severity="FAIL",
        ...     source_pdf_page=2, source_csv_row=3,
        ...     source_xml_xpath="./Settlement/Records/Record/days",
        ...     values={"pdf": 9, "his": 11, "xml": 9},
        ...     message="住院天数三方不一致",
        ... ))
        >>> log.export("reports/audit.log")

    Attributes:
        diff_id: 当前批次的差异 ID(由 ``set_diff_id`` 或首次 ``append`` 时
            自动计算);为空字符串表示「尚未绑定批次」
        entries: 已收集的 ``AuditEntry`` 列表(append-only)
    """

    def __init__(self, diff_id: Optional[str] = None) -> None:
        self._diff_id: str = diff_id or ""
        self.entries: List[AuditEntry] = []

    # ------------------------------------------------------------------ diff_id

    @property
    def diff_id(self) -> str:
        """当前批次的差异 ID(只读)."""
        return self._diff_id

    def set_diff_id(self, diff_id: str) -> None:
        """显式设置 ``diff_id``;后续 ``append`` 沿用此值.

        通常由 CLI 在 reconcile 开始前根据三源文件路径调用
        ``diff_id_from_records(...)`` 计算并注入。
        """
        self._diff_id = diff_id

    def bind_inputs(self, inputs: Mapping[str, Any]) -> str:
        """根据 inputs 自动计算并绑定 ``diff_id``;返回计算结果.

        等价于 ``self.set_diff_id(compute_diff_id(inputs))``。
        """
        d = compute_diff_id(inputs)
        self._diff_id = d
        return d

    # ------------------------------------------------------------------ append

    def append(
        self,
        diff_id: str = "",
        field: str = "",
        rule_id: str = "",
        diff_type: str = "",
        severity: str = "",
        inpatient_no: Optional[str] = None,
        source_pdf_page: Optional[int] = None,
        source_pdf_bbox: Optional[Dict[str, float]] = None,
        source_csv_row: Optional[int] = None,
        source_xml_xpath: Optional[str] = None,
        values: Optional[Dict[str, Any]] = None,
        message: str = "",
        timestamp: str = "",
    ) -> AuditEntry:
        """追加一条审计记录(完整参数形式).

        为了便于 CLI / 对账引擎调用,采用「全 kwargs」接口;若只想传
        ``AuditEntry`` 也可直接 ``log.entries.append(entry)``。

        Args:
            diff_id: 该条差异的 diff_id;为空时回退到 ``self.diff_id``
            field: canonical 字段名(为兼容 ``field`` 关键字形参名)
            rule_id: 触发该差异的规则 ID
            diff_type: 4 类差异之一
            severity: 三态分级
            inpatient_no: 住院号(允许占位符)
            source_pdf_page / source_pdf_bbox / source_csv_row / source_xml_xpath:
                来源定位四元组
            values: 三方原始值快照
            message: 中文描述
            timestamp: ISO-8601 时间戳;为空时自动取当前 UTC

        Returns:
            新增的 ``AuditEntry``
        """
        effective_diff_id = diff_id or self._diff_id
        entry = AuditEntry(
            diff_id=effective_diff_id,
            inpatient_no=inpatient_no,
            field_name=field,
            rule_id=rule_id,
            diff_type=diff_type,
            severity=severity,
            source_pdf_page=source_pdf_page,
            source_pdf_bbox=source_pdf_bbox,
            source_csv_row=source_csv_row,
            source_xml_xpath=source_xml_xpath,
            values=dict(values) if values else {},
            message=message,
            timestamp=timestamp or _now_iso(),
        )
        self.entries.append(entry)
        return entry

    def append_record(self, entry: AuditEntry) -> AuditEntry:
        """直接追加一条 ``AuditEntry``(便捷入口)."""
        # 若 entry.diff_id 为空,补 self._diff_id
        if not entry.diff_id:
            entry.diff_id = self._diff_id
        if not entry.timestamp:
            entry.timestamp = _now_iso()
        self.entries.append(entry)
        return entry

    # ------------------------------------------------------------------ query

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def by_diff_id(self, diff_id: str) -> List[AuditEntry]:
        """按 diff_id 过滤;常用于重放对比."""
        return [e for e in self.entries if e.diff_id == diff_id]

    def by_field(self, field_name: str) -> List[AuditEntry]:
        """按字段名过滤."""
        return [e for e in self.entries if e.field_name == field_name]

    def by_inpatient_no(self, inpatient_no: Optional[str]) -> List[AuditEntry]:
        """按住院号过滤(``None`` 视为「未指定」,匹配所有)."""
        if inpatient_no is None:
            return list(self.entries)
        return [e for e in self.entries if e.inpatient_no == inpatient_no]

    # ------------------------------------------------------------------ export

    def export(self, path: Union[str, Path]) -> Path:
        """导出为 JSONL 文件(每行一条 ``AuditEntry`` 的 ``to_dict()`` JSON).

        Returns:
            实际写入的路径(``Path``)
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            # header 行:便于人工 ``head`` / ``grep`` 定位
            header = {
                "_kind": "audit_log_header",
                "diff_id": self._diff_id,
                "entry_count": len(self.entries),
                "exported_at": _now_iso(),
            }
            f.write(json.dumps(header, ensure_ascii=False) + "\n")
            for entry in self.entries:
                f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "AuditLog":
        """从 JSONL 文件加载 ``AuditLog``(用于重放校验).

        容忍:
          - 文件首行为 header(``_kind == audit_log_header``)
          - 其它行为 ``AuditEntry`` 的 ``to_dict()`` JSON
          - 空文件返回空 ``AuditLog``
        """
        p = Path(path)
        log = cls()
        if not p.exists():
            return log
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("_kind") == "audit_log_header":
                    log._diff_id = obj.get("diff_id", "") or ""
                    continue
                entry = AuditEntry(
                    diff_id=obj.get("diff_id", ""),
                    inpatient_no=obj.get("inpatient_no"),
                    field_name=obj.get("field_name", ""),
                    rule_id=obj.get("rule_id", ""),
                    diff_type=obj.get("diff_type", ""),
                    severity=obj.get("severity", ""),
                    source_pdf_page=obj.get("source_pdf_page"),
                    source_pdf_bbox=obj.get("source_pdf_bbox"),
                    source_csv_row=obj.get("source_csv_row"),
                    source_xml_xpath=obj.get("source_xml_xpath"),
                    values=dict(obj.get("values") or {}),
                    message=obj.get("message", ""),
                    timestamp=obj.get("timestamp", ""),
                )
                log.entries.append(entry)
        return log

    # ------------------------------------------------------------------ replay

    def replay(
        self,
        diff_id: str,
        inputs: Optional[Mapping[str, Any]] = None,
        runner: Optional["ReplayRunnerProtocol"] = None,
    ) -> "ReplayResult":
        """重放对账管线并校验与历史 ``diff_id`` 是否一致.

        重放协议:

        1. 若传入 ``inputs`` + ``runner``:重新跑对账管线得到新 ``diff_id`` + 新
           ``entries`` 列表,与 ``self`` 中的历史条目比对;
        2. 若仅传入 ``diff_id``:仅在 ``self.entries`` 中查找该 ``diff_id``
           的历史条目,返回 ``ReplayResult(replayed=False, ...)``;
        3. 若 ``runner`` 为 ``None`` 且提供了 ``inputs``:仅用 ``inputs`` 计算
           ``diff_id`` 并与传入的 ``diff_id`` 比对(纯哈希校验,无需真实跑引擎)。

        Args:
            diff_id: 待校验的历史 diff_id
            inputs: 重新计算 diff_id 用的 inputs 字典(可选)
            runner: 可调用的对象 ``runner(inputs) -> (new_diff_id, entries)``;
                通常由 CLI 注入对账管线函数

        Returns:
            ``ReplayResult`` 含 ``match`` / ``consistency_ratio`` / 重放产物等
        """
        historical_entries = self.by_diff_id(diff_id)
        historical_count = len(historical_entries)

        # 路径 1: 仅历史查询
        if inputs is None and runner is None:
            return ReplayResult(
                diff_id=diff_id,
                replayed=False,
                historical_count=historical_count,
                replayed_count=0,
                consistency_ratio=1.0 if historical_count > 0 else 0.0,
                historical_entries=list(historical_entries),
                replayed_entries=[],
                match=(historical_count > 0),
            )

        # 路径 2: 仅哈希校验(无 runner)
        new_diff_id = compute_diff_id(inputs or {})
        if runner is None:
            return ReplayResult(
                diff_id=diff_id,
                replayed=False,
                historical_count=historical_count,
                replayed_count=0,
                consistency_ratio=1.0 if new_diff_id == diff_id else 0.0,
                historical_entries=list(historical_entries),
                replayed_entries=[],
                match=(new_diff_id == diff_id),
                expected_diff_id=new_diff_id,
            )

        # 路径 3: 完整重放(跑 runner 后比对)
        replayed_diff_id, replayed_entries_raw = runner(inputs or {})
        # runner 返回的 entries 可为 AuditEntry 或 dict;统一转 AuditEntry
        replayed_entries: List[AuditEntry] = []
        for e in replayed_entries_raw:
            if isinstance(e, AuditEntry):
                replayed_entries.append(e)
            elif isinstance(e, dict):
                replayed_entries.append(
                    AuditEntry(
                        diff_id=e.get("diff_id", replayed_diff_id),
                        inpatient_no=e.get("inpatient_no"),
                        field_name=e.get("field_name", ""),
                        rule_id=e.get("rule_id", ""),
                        diff_type=e.get("diff_type", ""),
                        severity=e.get("severity", ""),
                        source_pdf_page=e.get("source_pdf_page"),
                        source_pdf_bbox=e.get("source_pdf_bbox"),
                        source_csv_row=e.get("source_csv_row"),
                        source_xml_xpath=e.get("source_xml_xpath"),
                        values=dict(e.get("values") or {}),
                        message=e.get("message", ""),
                        timestamp=e.get("timestamp", ""),
                    )
                )
        # 计算一致性比例(按 field_name+rule_id+diff_type 三元组比对)
        key = lambda e: (e.field_name, e.rule_id, e.diff_type, e.severity)
        hist_keys = {key(e) for e in historical_entries}
        rep_keys = {key(e) for e in replayed_entries}
        if not hist_keys and not rep_keys:
            ratio = 1.0
        elif not hist_keys or not rep_keys:
            ratio = 0.0
        else:
            common = hist_keys & rep_keys
            union = hist_keys | rep_keys
            ratio = len(common) / len(union)
        return ReplayResult(
            diff_id=diff_id,
            replayed=True,
            historical_count=historical_count,
            replayed_count=len(replayed_entries),
            consistency_ratio=ratio,
            historical_entries=list(historical_entries),
            replayed_entries=replayed_entries,
            match=(replayed_diff_id == diff_id) and (ratio
                >= DEFAULT_REPLAY_CONSISTENCY_THRESHOLD),
            expected_diff_id=replayed_diff_id,
        )


# ---------------------------------------------------------------------------
# 重放结果
# ---------------------------------------------------------------------------


@dataclass
class ReplayResult:
    """重放校验结果.

    Attributes:
        diff_id: 待校验的历史 diff_id
        replayed: 是否跑了完整 runner(``True``)还是仅历史查询 / 哈希校验
        historical_count: 历史条目数(``self.by_diff_id(diff_id)`` 长度)
        replayed_count: 重放条目数
        consistency_ratio: 历史与重放条目「字段名+规则ID+差异类型+严重度」
            四元组的 Jaccard 相似度;空集时 1.0
        historical_entries / replayed_entries: 两侧条目副本
        match: 综合判定(``diff_id`` 相等 **且** 一致性 ≥ 阈值)
        expected_diff_id: 重放计算得到的 diff_id(便于人工对照)
    """

    diff_id: str
    replayed: bool
    historical_count: int
    replayed_count: int
    consistency_ratio: float
    historical_entries: List[AuditEntry] = field(default_factory=list)
    replayed_entries: List[AuditEntry] = field(default_factory=list)
    match: bool = False
    expected_diff_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "diff_id": self.diff_id,
            "replayed": self.replayed,
            "historical_count": self.historical_count,
            "replayed_count": self.replayed_count,
            "consistency_ratio": round(self.consistency_ratio, 4),
            "match": self.match,
            "expected_diff_id": self.expected_diff_id,
        }


# ---------------------------------------------------------------------------
# Runner 协议(仅用于类型提示;运行时无强约束)
# ---------------------------------------------------------------------------


class ReplayRunnerProtocol:  # pragma: no cover - 仅类型标注
    """``AuditLog.replay`` 接受的 runner 协议.

    runner(inputs: Mapping[str, Any]) -> (diff_id: str, entries: Iterable[Any])
    """


__all__ = [
    "AUDIT_NAMESPACE",
    "INPUT_HASH_KEYS",
    "DEFAULT_REPLAY_CONSISTENCY_THRESHOLD",
    "AuditEntry",
    "AuditLog",
    "ReplayResult",
    "compute_diff_id",
    "diff_id_from_records",
]