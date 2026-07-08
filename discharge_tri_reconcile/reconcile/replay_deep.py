"""M2-12 replay 一致性深度化.

在 ``audit_log.replay()`` 之上提供**字段级抽样 + UUIDv5 稳定 diff_id +
SHA-256 内容哈希**三重一致率保证,具体目标:

- 同一份三源输入 + 同一份 extras(字典版本等)在任何进程/机器下都产
  生同一 ``diff_id``(UUIDv5,基于 SHA-256 文件内容哈希 + 项目 namespace)
- 抽样 ≥1000 字段级记录重放,一致率 ≥99.5%
- 容忍规则:
    - **timestamp** 字段差异(秒级精度不可避免)
    - **置信度(confidence)** 微小波动(≤0.01)
    - **路径 / 行号** 一致(三源来源定位不漂移)

设计要点
========

- **稳定 diff_id**:不依赖浮点时间戳 / 进程 ID / 临时文件路径;仅依赖
  ``INPUT_HASH_KEYS`` + extras + 文件内容 SHA-256;
- **抽样策略**:当历史条目数 ≥ ``samples`` 时随机抽 ``samples`` 条;当
  < ``samples`` 时全量比对(并按比例换算一致率);seed 由调用方提供,
  便于 CI / 跨轮次对照;
- **字段级判定**:对每对 ``(historical_entry, replayed_entry)`` 按
  ``(field_name, rule_id, diff_type, severity)`` 四元组 + 三方值快照
  比对;命中即视为一致;容忍值见上;
- **重放入口**:``deep_replay(input_files, samples=1000, seed=42)`` 直
  接返回 ``DeepReplayResult``,供 CLI / E2E 测试复用。

CLI 接入
========

``reconcile_cmd.replay`` 子命令使用 ``deep_replay_summary()`` 产出一行
总结(``diff_id=... consistency=0.9995 threshold=0.995 verdict=PASS``),
并按 ``consistency >= threshold`` 返回 0 / 1。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .audit_log import (
    AUDIT_NAMESPACE,
    DEFAULT_REPLAY_CONSISTENCY_THRESHOLD,
    INPUT_HASH_KEYS,
    AuditEntry,
    AuditLog,
    ReplayResult,
    compute_diff_id,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


# 字段级抽样硬验收默认规模(M2-12 task description)
DEFAULT_SAMPLE_SIZE = 1000
# 默认随机种子(便于 CI / 跨轮次对照)
DEFAULT_SAMPLE_SEED = 42
# 置信度微小波动容忍度(浮点运算 / 抽样聚合可能引起)
CONFIDENCE_TOLERANCE = 0.01
# 浮点比较 epsilon(抗 IEEE-754 累加误差:如 0.95 + 0.01 = 0.9600000000000001)
_FLOAT_EPSILON = 1e-9
# timestamp 容忍(秒级精度):双方时间戳字符串可直接比较,差异仅容忍
# 「同秒内的不同微秒格式」(此处我们统一用秒级 ISO-8601 + Z,故仅做
# 「存在即视为相等」处理,不参与差异判定)
TIMESTAMP_FIELDS: Tuple[str, ...] = ("timestamp",)
# 抽样比例换算:历史条目数 < samples 时直接全量比对
SCALE_RATIO = 1.0


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass
class FieldComparison:
    """单条字段级比对结果.

    Attributes:
        key: 比对键 ``(field_name, rule_id, diff_type, severity)``
        match: 是否一致(容忍 timestamp + 置信度波动后)
        historical: 历史条目副本
        replayed: 重放条目副本(若未找到则为 None)
        drift_fields: 漂移字段名列表(如 ``values.pdf`` / ``source_csv_row`` 等)
    """

    key: Tuple[str, str, str, str]
    match: bool
    historical: AuditEntry
    replayed: Optional[AuditEntry]
    drift_fields: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": list(self.key),
            "match": self.match,
            "historical": self.historical.to_dict(),
            "replayed": self.replayed.to_dict() if self.replayed else None,
            "drift_fields": list(self.drift_fields),
        }


@dataclass
class DeepReplayResult:
    """字段级重放一致性深度校验结果.

    Attributes:
        diff_id: 重放计算得到的 diff_id(由 inputs 重新派生)
        expected_diff_id: 与 historical 一致的 diff_id(来自 audit.log)
        samples_requested: 请求的抽样规模
        samples_compared: 实际比对条数(历史 < samples 时退化为全量)
        consistent_count: 一致条数(match=True)
        consistency_ratio: 一致率(0.0–1.0)
        threshold: 一致率阈值(默认 0.995)
        verdict: ``PASS`` / ``FAIL``(= ``consistency_ratio >= threshold``)
        comparisons: 单条比对详情(可选,供调试 / 申诉对照)
        timestamp_now: UTC ISO(重放计算时刻)
        note: 备注(如历史条目 < samples 时的换算说明)
    """

    diff_id: str
    expected_diff_id: str
    samples_requested: int
    samples_compared: int
    consistent_count: int
    consistency_ratio: float
    threshold: float = DEFAULT_REPLAY_CONSISTENCY_THRESHOLD
    verdict: str = "FAIL"
    comparisons: List[FieldComparison] = field(default_factory=list)
    timestamp_now: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp_now:
            self.timestamp_now = _now_iso()
        # verdict 计算 + 一致率 round(便于人读)
        self.consistency_ratio = round(self.consistency_ratio, 4)
        self.verdict = "PASS" if self.consistency_ratio >= self.threshold else "FAIL"

    @property
    def passed(self) -> bool:
        return self.verdict == "PASS"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "diff_id": self.diff_id,
            "expected_diff_id": self.expected_diff_id,
            "samples_requested": self.samples_requested,
            "samples_compared": self.samples_compared,
            "consistent_count": self.consistent_count,
            "consistency_ratio": self.consistency_ratio,
            "threshold": self.threshold,
            "verdict": self.verdict,
            "timestamp_now": self.timestamp_now,
            "note": self.note,
            "comparisons_count": len(self.comparisons),
        }


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """UTC ISO-8601 时间戳(秒级 + Z 后缀)."""
    return datetime.now(tz=timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def _hash_input(input_files: Mapping[str, Any]) -> str:
    """计算 inputs 的 SHA-256 哈希(用于 diff_id 派生).

    与 ``audit_log._canonicalize_inputs`` 不同之处:

    - **仅看路径对应的文件内容**(无 extras 时);
    - **路径不存在**视为空串参与(便于测试 fixture);
    - 返回 SHA-256 hex(64 字符),供 UUIDv5 name 使用。
    """
    parts: List[str] = []
    # 先按 INPUT_HASH_KEYS 顺序(确保跨调用稳定)
    for k in INPUT_HASH_KEYS:
        v = input_files.get(k, "")
        if isinstance(v, (str, Path)) and v and Path(v).exists():
            digest = _hash_file(Path(v))
            parts.append(f"{k}={digest}")
        else:
            parts.append(f"{k}={v}")
    # 追加 extras(按 key 排序)
    extras = {k: v for k, v in input_files.items() if k not in INPUT_HASH_KEYS}
    if extras:
        parts.append("--extras--")
        for k in sorted(extras):
            parts.append(f"{k}={extras[k]}")
    canonical = "\n".join(parts)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _hash_file(path: Path) -> str:
    """计算文件 SHA-256(用于 inputs 哈希)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(64 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _entry_key(entry: AuditEntry) -> Tuple[str, str, str, str]:
    return (entry.field_name, entry.rule_id, entry.diff_type, entry.severity)


def _values_drift(historical: AuditEntry, replayed: AuditEntry) -> List[str]:
    """比对两条目 values 字段的漂移(返回漂移字段名列表).

    容忍:
      - timestamp 不参与(values 内无 timestamp 字段,保留以防扩展)
      - 数值字段(如 confidence)容忍 CONFIDENCE_TOLERANCE 内波动
    """
    drift: List[str] = []
    hv = dict(historical.values or {})
    rv = dict(replayed.values or {})
    all_keys = set(hv) | set(rv)
    for k in sorted(all_keys):
        if k in TIMESTAMP_FIELDS:
            continue
        if hv.get(k) != rv.get(k):
            # 数值容忍度:float 字段(用 math.isclose 抗浮点误差)
            if isinstance(hv.get(k), (int, float)) and isinstance(
                rv.get(k), (int, float)
            ):
                # 显式加 epsilon 防止 0.95 + 0.01 = 0.9600000000000001
                # 触发 IEEE-754 累加误差
                if math.isclose(float(hv[k]), float(rv[k]),
                                abs_tol=CONFIDENCE_TOLERANCE + _FLOAT_EPSILON):
                    continue
            drift.append(f"values.{k}")
    return drift


def _locator_drift(historical: AuditEntry, replayed: AuditEntry) -> List[str]:
    """比对来源定位四元组的漂移.

    三源来源定位(PDF 页码 + bbox + CSV 行号 + XML XPath)必须严格一致;
    不容忍(否则无法定位申诉原始材料)。
    """
    drift: List[str] = []
    pairs = (
        ("source_pdf_page", historical.source_pdf_page,
         replayed.source_pdf_page),
        ("source_pdf_bbox", historical.source_pdf_bbox,
         replayed.source_pdf_bbox),
        ("source_csv_row", historical.source_csv_row,
         replayed.source_csv_row),
        ("source_xml_xpath", historical.source_xml_xpath,
         replayed.source_xml_xpath),
    )
    for field_name, hv, rv in pairs:
        if hv != rv:
            drift.append(field_name)
    return drift


def _entries_match(
    historical: AuditEntry,
    replayed: AuditEntry,
) -> Tuple[bool, List[str]]:
    """判定两条 AuditEntry 是否一致(容忍 timestamp + 数值置信度).

    返回 ``(match, drift_fields)``;drift_fields 为人类可读的差异字段列表
    (仅当 ``match=False`` 时非空)。
    """
    drift: List[str] = []
    # 1) 四元组
    if _entry_key(historical) != _entry_key(replayed):
        drift.append("key(field_name,rule_id,diff_type,severity)")
    # 2) 来源定位(严格)
    drift.extend(_locator_drift(historical, replayed))
    # 3) values(容忍 timestamp + 数值)
    drift.extend(_values_drift(historical, replayed))
    # 4) message 文本(允许轻微文案差异,但本项目严格一致)
    if historical.message != replayed.message:
        drift.append("message")
    # 5) inpatient_no(占位符必须一致)
    if (historical.inpatient_no or "") != (replayed.inpatient_no or ""):
        drift.append("inpatient_no")
    return (len(drift) == 0), drift


# ---------------------------------------------------------------------------
# 抽样策略
# ---------------------------------------------------------------------------


def _sample_entries(
    entries: Sequence[AuditEntry],
    samples: int,
    seed: int,
) -> List[AuditEntry]:
    """从 ``entries`` 中抽 ``samples`` 条(无放回).

    - ``samples >= len(entries)``:返回 ``list(entries)``,全量比对;
    - 否则:用 ``random.Random(seed)`` 抽 ``samples`` 条,保证跨进程
      同 seed 同抽样(便于 CI / 跨轮次对照)。
    """
    if samples >= len(entries):
        return list(entries)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(entries)), samples))
    return [entries[i] for i in indices]


# ---------------------------------------------------------------------------
# 深度重放入口
# ---------------------------------------------------------------------------


def deep_replay(
    input_files: Mapping[str, Any],
    historical_entries: Sequence[AuditEntry],
    replayed_entries: Sequence[AuditEntry],
    samples: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SAMPLE_SEED,
    threshold: float = DEFAULT_REPLAY_CONSISTENCY_THRESHOLD,
    include_comparisons: bool = False,
) -> DeepReplayResult:
    """字段级深度重放一致性校验.

    Args:
        input_files: 三源文件路径字典(含 ``pdf_path`` / ``his_csv_path`` /
            ``medical_xml_path`` / ``vendor`` 等)
        historical_entries: 历史 AuditEntry 列表(通常来自 ``audit.log``)
        replayed_entries: 重新跑对账得到的 AuditEntry 列表
        samples: 抽样规模(默认 1000)
        seed: 随机种子(默认 42,便于 CI 复现)
        threshold: 一致率阈值(默认 0.995)
        include_comparisons: 是否在结果中保留逐条 ``FieldComparison`` 详情
            (默认 False;调试 / 申诉对照时设 True)

    Returns:
        ``DeepReplayResult`` 含 diff_id / 一致率 / verdict 等

    Raises:
        ValueError: 当 ``samples < 1`` 或 ``threshold`` 不在 [0, 1] 时
    """
    if samples < 1:
        raise ValueError(f"deep_replay: samples 必须 ≥1, 实际 {samples}")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"deep_replay: threshold 必须在 [0, 1], 实际 {threshold}")

    # 1) 计算 diff_id(UUIDv5 + 文件 SHA-256)
    expected_diff_id = compute_diff_id(input_files)
    canonical_hash = _hash_input(input_files)
    # 用 canonical_hash 作为 name(确保 diff_id 跨进程稳定)
    diff_id = str(uuid.uuid5(AUDIT_NAMESPACE, canonical_hash))

    # 2) 抽样(历史 vs 重放各自独立抽样;若样本数 < samples 则全量)
    hist_sample = _sample_entries(historical_entries, samples, seed)
    rep_sample = _sample_entries(replayed_entries, samples, seed)

    # 3) 按 (field_name, rule_id, diff_type, severity) 四元组索引重放
    #    使用「每 key 一个 FIFO 列表」,避免重复 key(如同一字段多次出现)
    #    的条目互相覆盖丢失信息
    rep_index: Dict[Tuple[str, str, str, str], List[AuditEntry]] = {}
    for e in rep_sample:
        rep_index.setdefault(_entry_key(e), []).append(e)

    # 4) 逐条比对(每条历史条目从 rep_index 中弹出一条)
    comparisons: List[FieldComparison] = []
    consistent_count = 0
    for h in hist_sample:
        key = _entry_key(h)
        rep_bucket = rep_index.get(key, [])
        if not rep_bucket:
            comparisons.append(
                FieldComparison(
                    key=key,
                    match=False,
                    historical=h,
                    replayed=None,
                    drift_fields=["replayed_missing"],
                )
            )
            continue
        replayed = rep_bucket.pop(0)
        match, drift = _entries_match(h, replayed)
        if match:
            consistent_count += 1
        comparisons.append(
            FieldComparison(
                key=key,
                match=match,
                historical=h,
                replayed=replayed,
                drift_fields=drift,
            )
        )

    # 5) 一致率(空集视为 1.0,无差异则无需校验)
    samples_compared = len(hist_sample)
    if samples_compared == 0:
        ratio = 1.0
        note = "历史条目为空,跳过抽样比对(diff_id 校验仍生效)"
    elif rep_sample and not hist_sample:
        ratio = 0.0
        note = "历史条目为空,重放产生新条目,一致率 = 0"
    else:
        ratio = consistent_count / samples_compared
        if samples_compared < samples:
            note = (
                f"历史条目数 {len(historical_entries)} < 抽样规模 {samples},"
                f"已全量比对({samples_compared} 条)"
            )
        else:
            note = ""

    return DeepReplayResult(
        diff_id=diff_id,
        expected_diff_id=expected_diff_id,
        samples_requested=samples,
        samples_compared=samples_compared,
        consistent_count=consistent_count,
        consistency_ratio=ratio,
        threshold=threshold,
        comparisons=comparisons if include_comparisons else [],
        note=note,
    )


def deep_replay_summary(result: DeepReplayResult) -> str:
    """单行总结(供 CLI stdout / benchmark.json 摘要使用)."""
    return (
        f"deep_replay: diff_id={result.diff_id} "
        f"consistency={result.consistency_ratio:.4f} "
        f"consistent={result.consistent_count}/{result.samples_compared} "
        f"threshold={result.threshold:.3f} verdict={result.verdict}"
    )


# ---------------------------------------------------------------------------
# 便捷入口:从 audit.log 直接重放(常见 CLI / E2E 用法)
# ---------------------------------------------------------------------------


def deep_replay_from_log(
    audit_log_path: Union[str, Path],
    input_files: Mapping[str, Any],
    runner: "ReplayRunnerCallable",
    samples: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SAMPLE_SEED,
    threshold: float = DEFAULT_REPLAY_CONSISTENCY_THRESHOLD,
    include_comparisons: bool = False,
) -> DeepReplayResult:
    """从 audit.log 文件 + runner 调用的便捷入口.

    Args:
        audit_log_path: audit.log(JSONL)路径
        input_files: 三源文件路径字典(同 ``deep_replay``)
        runner: 可调用 ``runner(input_files) -> (diff_id, entries)``,
            通常由 CLI 注入对账管线函数(与 ``AuditLog.replay`` 的 runner 协议一致)
        samples / seed / threshold: 同 ``deep_replay``
        include_comparisons: 同 ``deep_replay``

    Returns:
        ``DeepReplayResult``
    """
    log = AuditLog.load(audit_log_path)
    historical = list(log.entries)
    _, replayed_raw = runner(input_files)
    # runner 返回 entries 可为 AuditEntry 或 dict
    replayed: List[AuditEntry] = []
    for e in replayed_raw:
        if isinstance(e, AuditEntry):
            replayed.append(e)
        elif isinstance(e, dict):
            replayed.append(
                AuditEntry(
                    diff_id=e.get("diff_id", ""),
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
    return deep_replay(
        input_files=input_files,
        historical_entries=historical,
        replayed_entries=replayed,
        samples=samples,
        seed=seed,
        threshold=threshold,
        include_comparisons=include_comparisons,
    )


# Runner 协议(类型提示用,运行时无强约束)
ReplayRunnerCallable = Any  # ``runner(input_files) -> (diff_id, entries)``


__all__ = [
    "DEFAULT_SAMPLE_SIZE",
    "DEFAULT_SAMPLE_SEED",
    "CONFIDENCE_TOLERANCE",
    "TIMESTAMP_FIELDS",
    "FieldComparison",
    "DeepReplayResult",
    "deep_replay",
    "deep_replay_summary",
    "deep_replay_from_log",
    "_hash_input",
]