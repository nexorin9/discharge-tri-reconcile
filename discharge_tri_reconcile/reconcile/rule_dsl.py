"""M2-6 规则 DSL 配置化(YAML 规则定义 + 热加载).

把 ``rule_engine`` 中原本硬编码的 ≥8 条规则(R01..R08)抽象为可在
``config/rules.yaml`` 中声明式配置的 ``RuleDefinition``,支持:

- **声明式定义**:每条规则含 ``id`` / ``name`` / ``description`` /
  ``predicate``(绑定到 ``rule_engine.RULES`` 中的预定义判定函数) /
  ``severity``(默认严重度,``PASS`` / ``WARN`` / ``FAIL``) / ``enabled``;
- **schema 校验**:字段缺失、类型错误、severity 非法、predicate 未注册、
  id 重复等均抛 :class:`RuleSchemaError`,不静默吞掉;
- **热加载**:``RuleSet.hot_reload()`` 监听 YAML 文件 mtime,变化时重新
  解析(无需重启进程),未变化时零成本返回;
- **与引擎衔接**:``RuleSet.enabled_rule_ids()`` 产出启用规则集合,可直接
  构造 ``RuleEngine(enabled_rules=...)``,``enabled=false`` 的规则被跳过。

设计取舍
========

``predicate`` 采用**预定义函数名**(而非任意 python 表达式)绑定到
``rule_engine.RULES``。医保对账语境下规则判定往往跨字段(如 R03 需要
adm/dis/days 三者),纯 YAML 表达式难以安全表达且易注入;因此 DSL 只
负责**开关、命名、严重度与元数据**,判定逻辑仍由经过测试的 Python 谓词
承担。这样既满足"配置化扩展 + 热加载",又不牺牲可测性与安全性。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .rule_engine import ALL_SEVERITIES, RULES


logger = logging.getLogger(__name__)


DEFAULT_RULES_PATH = "config/rules.yaml"

# 允许在 YAML 中引用的预定义谓词(= rule_engine.RULES 的键)。
# DSL 只做开关 / 命名 / 严重度,判定逻辑由这些函数承担。
KNOWN_PREDICATES: frozenset[str] = frozenset(RULES.keys())

# RuleDefinition 必填字段
_REQUIRED_FIELDS = ("id", "name", "predicate", "severity")


class RuleSchemaError(ValueError):
    """rules.yaml 结构不合法(字段缺失 / 类型错误 / severity 非法 / 谓词未注册 / id 重复)."""


@dataclass
class RuleDefinition:
    """单条规则声明.

    Attributes:
        id: 规则编号(如 ``R01``);须与某个已注册谓词对应或经 predicate 绑定
        name: 规则中文名
        description: 规则说明(可空)
        predicate: 绑定的预定义谓词名(须在 :data:`KNOWN_PREDICATES` 中)
        severity: 默认严重度(``PASS`` / ``WARN`` / ``FAIL``)
        enabled: 是否启用(``False`` 时被 :meth:`RuleSet.enabled_rule_ids` 跳过)
    """

    id: str
    name: str
    predicate: str
    severity: str
    description: str = ""
    enabled: bool = True

    def validate(self) -> None:
        """逐字段 schema 校验,不合法抛 :class:`RuleSchemaError`."""
        if not isinstance(self.id, str) or not self.id.strip():
            raise RuleSchemaError(f"规则 id 必须为非空字符串: {self.id!r}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise RuleSchemaError(f"规则 {self.id} 的 name 必须为非空字符串")
        if not isinstance(self.predicate, str) or not self.predicate.strip():
            raise RuleSchemaError(f"规则 {self.id} 的 predicate 必须为非空字符串")
        if self.predicate not in KNOWN_PREDICATES:
            raise RuleSchemaError(
                f"规则 {self.id} 的 predicate={self.predicate!r} 未注册; "
                f"可用谓词: {sorted(KNOWN_PREDICATES)}"
            )
        if self.severity not in ALL_SEVERITIES:
            raise RuleSchemaError(
                f"规则 {self.id} 的 severity={self.severity!r} 非法; "
                f"须为 {ALL_SEVERITIES}"
            )
        if not isinstance(self.enabled, bool):
            raise RuleSchemaError(
                f"规则 {self.id} 的 enabled 必须为布尔值: {self.enabled!r}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "predicate": self.predicate,
            "severity": self.severity,
            "enabled": self.enabled,
        }


def _parse_rule(raw: Any) -> RuleDefinition:
    """把 YAML 中的单条 dict 转为 :class:`RuleDefinition`,并做必填字段检查."""
    if not isinstance(raw, dict):
        raise RuleSchemaError(f"规则项必须为映射(mapping),得到: {type(raw).__name__}")
    for key in _REQUIRED_FIELDS:
        if key not in raw:
            raise RuleSchemaError(f"规则项缺少必填字段 {key!r}: {raw!r}")
    rule = RuleDefinition(
        id=raw["id"],
        name=raw["name"],
        predicate=raw["predicate"],
        severity=raw["severity"],
        description=raw.get("description", ""),
        enabled=raw.get("enabled", True),
    )
    rule.validate()
    return rule


def parse_rules(data: Any) -> List[RuleDefinition]:
    """从已解析的 YAML 数据结构中解析规则列表.

    接受两种顶层形态:

    - ``{"rules": [ {...}, ... ]}``(推荐,可携带其他元数据)
    - ``[ {...}, ... ]``(裸列表)

    校验:非空、每条合法、id 唯一。
    """
    if isinstance(data, dict):
        rules_raw = data.get("rules")
        if rules_raw is None:
            raise RuleSchemaError("rules.yaml 顶层缺少 'rules' 键")
    elif isinstance(data, list):
        rules_raw = data
    else:
        raise RuleSchemaError(
            f"rules.yaml 顶层须为 mapping 或 list,得到: {type(data).__name__}"
        )

    if not isinstance(rules_raw, list) or not rules_raw:
        raise RuleSchemaError("'rules' 必须为非空列表")

    parsed: List[RuleDefinition] = []
    seen_ids: set[str] = set()
    for raw in rules_raw:
        rule = _parse_rule(raw)
        if rule.id in seen_ids:
            raise RuleSchemaError(f"规则 id 重复: {rule.id!r}")
        seen_ids.add(rule.id)
        parsed.append(rule)
    return parsed


def load_rules(path: str | os.PathLike[str] = DEFAULT_RULES_PATH) -> List[RuleDefinition]:
    """读取 YAML 规则文件并返回 :class:`RuleDefinition` 列表(含 schema 校验).

    Args:
        path: rules.yaml 路径

    Raises:
        FileNotFoundError: 文件不存在
        RuleSchemaError: 结构不合法
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"规则文件不存在: {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise RuleSchemaError(f"rules.yaml 解析失败: {exc}") from exc
    return parse_rules(data)


@dataclass
class RuleSet:
    """规则集合 + 热加载状态.

    Attributes:
        path: rules.yaml 路径
        rules: 当前已加载的规则列表
        _mtime: 上次加载时文件 mtime(用于 :meth:`hot_reload` 变化检测)
    """

    path: Path
    rules: List[RuleDefinition] = field(default_factory=list)
    _mtime: Optional[float] = None

    @classmethod
    def from_file(cls, path: str | os.PathLike[str] = DEFAULT_RULES_PATH) -> "RuleSet":
        """从文件构造并立即加载一次."""
        p = Path(path)
        rs = cls(path=p)
        rs._load()
        return rs

    def _load(self) -> None:
        self.rules = load_rules(self.path)
        try:
            self._mtime = self.path.stat().st_mtime
        except OSError:  # pragma: no cover - 竞态兜底
            self._mtime = None

    def hot_reload(self) -> bool:
        """当 rules.yaml 的 mtime 变化时重新加载(无需重启进程).

        Returns:
            ``True`` 表示发生了重载(文件已变化);``False`` 表示无变化。

        Raises:
            RuleSchemaError: 新文件不合法时抛出(旧规则保持不变)。
        """
        try:
            current = self.path.stat().st_mtime
        except OSError as exc:
            logger.warning("热加载探测 mtime 失败: %s", exc)
            return False
        if self._mtime is not None and current == self._mtime:
            return False
        # mtime 变化(或首次):尝试重载;失败则保留旧规则并向上抛。
        new_rules = load_rules(self.path)
        self.rules = new_rules
        self._mtime = current
        logger.info("规则热加载完成: %d 条(启用 %d 条)", len(self.rules), len(self.enabled_rule_ids()))
        return True

    def enabled_rule_ids(self) -> List[str]:
        """启用规则 id 列表(``enabled=True`` 且谓词已注册),按声明顺序去重."""
        ids: List[str] = []
        for r in self.rules:
            if r.enabled and r.id not in ids and r.predicate in KNOWN_PREDICATES:
                ids.append(r.id)
        return ids

    def get(self, rule_id: str) -> Optional[RuleDefinition]:
        for r in self.rules:
            if r.id == rule_id:
                return r
        return None

    def to_engine_enabled_set(self) -> set[str]:
        """产出可直接传给 ``RuleEngine(enabled_rules=...)`` 的谓词集合.

        注意:``RuleEngine`` 按 ``RULES`` 的键(= predicate)启用;因此这里
        映射为**启用规则所绑定的 predicate 集合**。
        """
        return {
            r.predicate
            for r in self.rules
            if r.enabled and r.predicate in KNOWN_PREDICATES
        }

    def summary(self) -> List[Dict[str, Any]]:
        """人类可读的规则清单(供 CLI rule-list)."""
        return [r.to_dict() for r in self.rules]


__all__ = [
    "DEFAULT_RULES_PATH",
    "KNOWN_PREDICATES",
    "RuleSchemaError",
    "RuleDefinition",
    "RuleSet",
    "parse_rules",
    "load_rules",
]
