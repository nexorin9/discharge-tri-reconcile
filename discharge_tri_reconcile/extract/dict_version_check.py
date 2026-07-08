"""M1-7: 字典版本一致性校验(字段级 source_version 与字典 ``__meta__.version`` 对齐).

设计要点
========

- ``DictVersionChecker`` 加载 ``config/dictionaries/`` 下的所有字典 YAML,
  从 ``__meta__.version`` 提取版本号;构建 ``code_system -> version`` 反向索引。
- 字段级 API ``check_field(field_name, source_version)`` 支持
  **隐式映射**(按字段名启发式映射到 ``code_system``,与
  ``normalizer._infer_code_system`` 保持一致)与 **显式 code_system**。
- 集成 ``DictionaryLoader.detect_version_conflict``:当 ``DictionaryLoader``
  实例已就绪时,``DictVersionChecker`` 优先复用其版本号(避免重复解析 YAML),
  并提供 ``with_loader()`` 上下文方法以绑定生命周期。
- 返回 ``FieldVersionStatus`` dataclass:
    - ``version_match: bool``
    - ``expected_version: Optional[str]``
    - ``actual_version: Optional[str]``
    - ``alert_level: Literal["OK", "MISMATCH", "MISSING_SOURCE_VERSION", "UNKNOWN_FIELD", "DICT_MISSING"]``
    - ``alert_message: str``(便于写入 diff 与申诉草稿附录)
- ``aggregate_field_versions(records)`` 接受 ``List[Dict[field, source_version]]``
  或 ``List[Record]``(duck typing),聚合每个字段的所有 ``source_version``,
  返回 ``Dict[field, AggregateVersionStatus]``。
- ``reload()`` 支持热加载(便于在字典文件被替换后重新读取版本号)。
- PyYAML 缺失时抛 ``DictVersionConfigError``(与 ``normalizer.DictConfigError`` 同源)。

合规
----
该模块不评价、不扣分、不定罪,仅做事实陈述式版本错位提示(``alert_message``
内不含"违规/扣分/判定/有罪"等敏感词,与 ``draft/keyword_audit`` 兼容)。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import yaml  # PyYAML
except ImportError:  # pragma: no cover - 真实 PyYAML 缺失时
    yaml = None  # type: ignore[assignment]


# 与 normalizer 共享异常(便于调用方统一捕获)
from .normalizer import (
    CODE_SYSTEM_ICD10,
    CODE_SYSTEM_ICD9CM3,
    CODE_SYSTEM_MEDICARE,
    DEFAULT_DICT_DIR,
    DictConfigError,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 字典文件名(与 normalizer.ICD10_FILENAME 等保持一致;重新声明以便独立加载)
DICT_FILENAMES: Tuple[str, ...] = ("icd10.yaml", "icd9cm3.yaml", "medicare_catalog.yaml")

# 文件名 → 规范 code_system 常量映射
# 独立加载时不依赖 YAML __meta__.code_system(可能写作 "ICD-10" 含连字符),
# 而按文件名归一为 CODE_SYSTEM_ICD10 / CODE_SYSTEM_ICD9CM3 / CODE_SYSTEM_MEDICARE,
# 保证 DictVersionChecker.versions() 与 DictionaryLoader.dict_versions() 键一致。
_FILE_TO_CODE_SYSTEM: Dict[str, str] = {
    "icd10.yaml": CODE_SYSTEM_ICD10,
    "icd9cm3.yaml": CODE_SYSTEM_ICD9CM3,
    "medicare_catalog.yaml": CODE_SYSTEM_MEDICARE,
}

# alert_level 枚举(便于 M2 规则引擎按字符串匹配,与 normalizer 风格一致)
ALERT_OK = "OK"
ALERT_MISMATCH = "MISMATCH"
ALERT_MISSING_SOURCE_VERSION = "MISSING_SOURCE_VERSION"
ALERT_UNKNOWN_FIELD = "UNKNOWN_FIELD"
ALERT_DICT_MISSING = "DICT_MISSING"

VALID_ALERT_LEVELS: Tuple[str, ...] = (
    ALERT_OK,
    ALERT_MISMATCH,
    ALERT_MISSING_SOURCE_VERSION,
    ALERT_UNKNOWN_FIELD,
    ALERT_DICT_MISSING,
)

# 字段名启发式映射(与 normalizer._FIELD_TO_CODE_SYSTEM 一致;此处独立维护以
# 避免 normalizer 内部符号重命名时本模块受牵连)。保持公共 API 兼容。
FIELD_TO_CODE_SYSTEM: Dict[str, str] = {
    "primary_dx_code": CODE_SYSTEM_ICD10,
    "primary_dx": CODE_SYSTEM_ICD10,
    "icd10_code": CODE_SYSTEM_ICD10,
    "dx_code": CODE_SYSTEM_ICD10,
    "surgery_code": CODE_SYSTEM_ICD9CM3,
    "icd9cm3_code": CODE_SYSTEM_ICD9CM3,
    "operation_code": CODE_SYSTEM_ICD9CM3,
    "medicare_code": CODE_SYSTEM_MEDICARE,
    "medicare_item_code": CODE_SYSTEM_MEDICARE,
}


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class DictVersionConfigError(DictConfigError):
    """字典版本校验专属配置错误(YAML 解析 / 路径 / version 缺失等)."""


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass
class FieldVersionStatus:
    """单字段的字典版本校验结果.

    Attributes:
        field_name: 字段名(如 ``primary_dx_code``)
        code_system: 推断的字典系统(``None`` 表示无法推断)
        version_match: 输入的 source_version 与当前字典版本是否一致
        expected_version: 当前 ``DictVersionChecker`` 中该字典的版本号
        actual_version: 输入携带的字典版本号(可为 ``None`` / 空字符串)
        alert_level: ``OK`` / ``MISMATCH`` / ``MISSING_SOURCE_VERSION`` /
                     ``UNKNOWN_FIELD`` / ``DICT_MISSING``
        alert_message: 人类可读的告警文本(便于写入 diff / 申诉 docx 附录)
    """

    field_name: str
    code_system: Optional[str]
    version_match: bool
    expected_version: Optional[str]
    actual_version: Optional[str]
    alert_level: str = ALERT_OK
    alert_message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field_name": self.field_name,
            "code_system": self.code_system,
            "version_match": self.version_match,
            "expected_version": self.expected_version,
            "actual_version": self.actual_version,
            "alert_level": self.alert_level,
            "alert_message": self.alert_message,
        }


@dataclass
class AggregateVersionStatus:
    """字段聚合版本校验结果(同一字段多条记录的不同 ``source_version`` 汇总).

    Attributes:
        field_name: 字段名
        code_system: 推断的字典系统
        expected_version: 当前字典版本号
        unique_actual_versions: 该字段出现过的 ``source_version`` 去重列表
        all_match: 所有 source_version 均与字典一致(且至少有一条记录)
        mismatch_count: 不一致记录数
        missing_count: source_version 缺失记录数
        total_records: 总记录数(含 source_version 为空的)
        statuses: 每条记录对应的 ``FieldVersionStatus`` 列表
    """

    field_name: str
    code_system: Optional[str]
    expected_version: Optional[str]
    unique_actual_versions: List[str]
    all_match: bool
    mismatch_count: int = 0
    missing_count: int = 0
    total_records: int = 0
    statuses: List[FieldVersionStatus] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field_name": self.field_name,
            "code_system": self.code_system,
            "expected_version": self.expected_version,
            "unique_actual_versions": list(self.unique_actual_versions),
            "all_match": self.all_match,
            "mismatch_count": self.mismatch_count,
            "missing_count": self.missing_count,
            "total_records": self.total_records,
            "statuses": [s.to_dict() for s in self.statuses],
        }


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class DictVersionChecker:
    """字典版本一致性校验器(单字段 / 多字段聚合 / 热加载).

    优先复用 ``DictionaryLoader`` 的版本号(若提供);未提供时直接解析
    ``config/dictionaries/`` 下的 YAML 文件,提取 ``__meta__.version``。

    Example:
        >>> checker = DictVersionChecker()
        >>> st = checker.check_field("primary_dx_code", source_version="2024")
        >>> st.alert_level
        'OK'
        >>> st2 = checker.check_field("primary_dx_code", source_version="2023")
        >>> st2.alert_level
        'MISMATCH'
        >>> agg = checker.aggregate_field_versions([
        ...     {"primary_dx_code": "2024"},
        ...     {"primary_dx_code": "2023"},
        ... ])
        >>> agg["primary_dx_code"].all_match
        False
    """

    def __init__(
        self,
        dict_dir: Optional[Union[str, Path]] = None,
        loader: Optional[Any] = None,
    ) -> None:
        """初始化校验器.

        Args:
            dict_dir: 字典目录(``None`` 时使用 ``DEFAULT_DICT_DIR``)
            loader: 可选 ``DictionaryLoader`` 实例(优先复用其版本号)
        """
        if yaml is None and loader is None:  # pragma: no cover
            raise DictVersionConfigError("PyYAML 未安装;请 pip install PyYAML")

        self.dict_dir = Path(dict_dir) if dict_dir else DEFAULT_DICT_DIR
        self._loader = loader

        # code_system -> version(str)
        self._versions: Dict[str, str] = {}
        self._load_dict_versions()

    # ------------------------------------------------------------------
    # 版本加载
    # ------------------------------------------------------------------

    def _load_dict_versions(self) -> None:
        """加载字典版本号;优先复用 ``loader``,否则解析 YAML."""
        if self._loader is not None:
            # 复用 DictionaryLoader.dict_versions()
            try:
                versions = dict(self._loader.dict_versions())
            except Exception as exc:  # pragma: no cover - 防御
                logger.warning("复用 loader 版本号失败: %s;回退到 YAML 解析", exc)
                versions = {}
            if versions:
                self._versions = {s: str(v) for s, v in versions.items()}
                return

        # 校验目录
        if not self.dict_dir.exists():
            raise DictVersionConfigError(f"字典目录不存在: {self.dict_dir}")
        if not self.dict_dir.is_dir():
            raise DictVersionConfigError(f"字典路径不是目录: {self.dict_dir}")

        # 解析每个已知字典 YAML
        for filename in DICT_FILENAMES:
            path = self.dict_dir / filename
            # 按文件名归一 code_system(不依赖 YAML __meta__.code_system 拼写差异)
            canonical_system = _FILE_TO_CODE_SYSTEM.get(filename)
            if not path.exists():
                logger.warning("字典文件缺失: %s", path)
                continue
            try:
                with path.open("r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
            except yaml.YAMLError as exc:
                raise DictVersionConfigError(
                    f"字典 YAML 解析失败: {path} ({exc})"
                ) from exc

            if not isinstance(data, dict):
                raise DictVersionConfigError(
                    f"字典根节点必须是 dict, 实际 {type(data).__name__}: {path}"
                )

            meta = data.get("__meta__") or {}
            version = str(meta.get("version") or "").strip()
            if not version:
                logger.warning("字典 __meta__.version 缺失: %s", path)
                continue
            if canonical_system is None:
                logger.warning("未注册字典文件名: %s", filename)
                continue
            self._versions[canonical_system] = version

    def reload(self) -> None:
        """重新加载字典版本号(便于热加载)."""
        self._versions.clear()
        self._load_dict_versions()
        logger.info("字典版本已重新加载: %s", self._versions)

    # ------------------------------------------------------------------
    # 查询 API
    # ------------------------------------------------------------------

    def versions(self) -> Dict[str, str]:
        """返回 ``{code_system: version}`` 拷贝."""
        return dict(self._versions)

    def version(self, code_system: str) -> Optional[str]:
        """返回单套字典的版本号;未注册时返回 ``None``."""
        return self._versions.get(code_system)

    def infer_code_system(self, field_name: str) -> Optional[str]:
        """按字段名启发式映射到 code_system;未命中返回 ``None``.

        与 ``normalizer._infer_code_system`` 行为一致;此处独立维护便于
        ``DictVersionChecker`` 在无 ``DictionaryLoader`` 场景下使用。
        """
        if not isinstance(field_name, str):
            return None
        return FIELD_TO_CODE_SYSTEM.get(field_name)

    def check_field(
        self,
        field_name: str,
        source_version: Optional[str] = None,
        code_system: Optional[str] = None,
    ) -> FieldVersionStatus:
        """检测单字段的字典版本号是否一致.

        Args:
            field_name: 字段名(便于告警中点名)
            source_version: 输入携带的字典版本号
            code_system: 显式指定字典系统(``None`` 时按 field_name 启发式映射)

        Returns:
            ``FieldVersionStatus`` 含 ``version_match`` / ``expected_version`` /
            ``actual_version`` / ``alert_level`` / ``alert_message``。
        """
        if code_system is None:
            code_system = self.infer_code_system(field_name)

        # 未知字段且未指定 code_system
        if code_system is None:
            return FieldVersionStatus(
                field_name=field_name,
                code_system=None,
                version_match=False,
                expected_version=None,
                actual_version=_normalize_version(source_version),
                alert_level=ALERT_UNKNOWN_FIELD,
                alert_message=(
                    f"字段 {field_name} 无法匹配到已注册字典系统;"
                    f"待人工复核字典版本一致性"
                ),
            )

        # 字典系统未注册(可能对应字典 YAML 缺失)
        if code_system not in self._versions:
            return FieldVersionStatus(
                field_name=field_name,
                code_system=code_system,
                version_match=False,
                expected_version=None,
                actual_version=_normalize_version(source_version),
                alert_level=ALERT_DICT_MISSING,
                alert_message=(
                    f"字段 {field_name} 对应字典系统 {code_system} 未注册 "
                    f"(可能字典文件缺失或未登记);待人工复核"
                ),
            )

        expected = self._versions[code_system]

        # source_version 缺失
        if source_version is None or (
            isinstance(source_version, str) and not source_version.strip()
        ):
            return FieldVersionStatus(
                field_name=field_name,
                code_system=code_system,
                version_match=False,
                expected_version=expected,
                actual_version=None,
                alert_level=ALERT_MISSING_SOURCE_VERSION,
                alert_message=(
                    f"字段 {field_name} 未携带字典版本号;"
                    f"当前字典版本 {expected};待人工复核"
                ),
            )

        actual = _normalize_version(source_version)

        # 版本一致
        if actual == expected:
            return FieldVersionStatus(
                field_name=field_name,
                code_system=code_system,
                version_match=True,
                expected_version=expected,
                actual_version=actual,
                alert_level=ALERT_OK,
                alert_message="",
            )

        # 版本不一致
        return FieldVersionStatus(
            field_name=field_name,
            code_system=code_system,
            version_match=False,
            expected_version=expected,
            actual_version=actual,
            alert_level=ALERT_MISMATCH,
            alert_message=(
                f"字段 {field_name} 字典版本 {actual} 与"
                f"当前 {code_system} v{expected} 不一致;待人工复核"
            ),
        )

    def aggregate_field_versions(
        self,
        records: Iterable[Union[Mapping[str, Any], Any]],
        field_names: Optional[Sequence[str]] = None,
    ) -> Dict[str, AggregateVersionStatus]:
        """聚合多个记录的字段版本一致性.

        Args:
            records: 可迭代;每条记录是 ``Mapping``(如 ``Dict[field, source_version]``)
                或 ``Record`` dataclass(duck typing,通过 ``__dict__`` 读取字段)
            field_names: 仅校验指定字段子集;``None`` 时仅扫描启发式可识别的字段

        Returns:
            ``Dict[field_name, AggregateVersionStatus]``(仅含至少出现一次的字段)。
        """
        agg: Dict[str, AggregateVersionStatus] = {}

        for record in records:
            mapping = _coerce_record(record)
            if field_names is not None:
                targets = [(f, mapping.get(f)) for f in field_names]
            else:
                targets = [
                    (f, mapping[f]) for f in mapping
                    if f in FIELD_TO_CODE_SYSTEM
                ]

            for field_name, source_version in targets:
                status = self.check_field(field_name, source_version)
                bucket = agg.get(field_name)
                if bucket is None:
                    bucket = AggregateVersionStatus(
                        field_name=field_name,
                        code_system=status.code_system,
                        expected_version=status.expected_version,
                        unique_actual_versions=[],
                        all_match=True,
                        mismatch_count=0,
                        missing_count=0,
                        total_records=0,
                        statuses=[],
                    )
                    agg[field_name] = bucket

                bucket.total_records += 1
                bucket.statuses.append(status)
                if status.alert_level == ALERT_MISMATCH:
                    bucket.mismatch_count += 1
                elif status.alert_level == ALERT_MISSING_SOURCE_VERSION:
                    bucket.missing_count += 1

                if status.actual_version is not None and (
                    status.actual_version not in bucket.unique_actual_versions
                ):
                    bucket.unique_actual_versions.append(status.actual_version)

                # all_match 严格定义:无 MISMATCH 且无 MISSING_SOURCE_VERSION
                # (MISSING_SOURCE_VERSION 视为待人工复核,不算"all_match")
                if status.alert_level != ALERT_OK:
                    bucket.all_match = False

        return agg

    def detect_version_conflict(
        self,
        field_name: str,
        source_version: Optional[str],
        code_system: Optional[str] = None,
    ) -> Dict[str, Any]:
        """``DictionaryLoader.detect_version_conflict`` 兼容 shim.

        返回 ``Dict`` 字段集与 ``normalizer.detect_version_conflict`` **完全一致**
        (便于上层替换调用对象而无需修改调用方代码)。

        Returns:
            Dict 含 ``field_name`` / ``version_match`` / ``expected_version`` /
            ``actual_version`` / ``alert_level`` / ``alert_message``(**不含**
            ``code_system`` 字段,与 normalizer shim 对齐)。
        """
        status = self.check_field(field_name, source_version, code_system)
        d = status.to_dict()
        # 删除 shim 与 normalizer 不一致的 code_system 键(后者无该字段)
        d.pop("code_system", None)
        return d

    def with_loader(self, loader: Any) -> "DictVersionChecker":
        """替换底层 ``DictionaryLoader`` 引用,并重新加载版本号.

        Args:
            loader: ``DictionaryLoader`` 实例(其 ``dict_versions()`` 返回新版本号)

        Returns:
            ``self``(便于链式调用)
        """
        self._loader = loader
        self.reload()
        return self


# ---------------------------------------------------------------------------
# 内部辅助
# ---------------------------------------------------------------------------


def _normalize_version(value: Any) -> Optional[str]:
    """规范化版本号输入(去除前后空白;非 str 视为 None)."""
    if value is None:
        return None
    if not isinstance(value, str):
        try:
            value = str(value)
        except Exception:  # pragma: no cover - 防御
            return None
    v = value.strip()
    return v or None


def _coerce_record(record: Any) -> Dict[str, Any]:
    """将 ``Record`` dataclass / ``Mapping`` 统一为 ``Dict`` 形式.

    优先 ``record.__dict__``(dataclass 实例),其次 ``vars(record)``,最后
    ``dict(record)``(覆盖 Mapping 协议);空值字段保留键以便扫描。
    """
    if record is None:
        return {}
    if isinstance(record, Mapping):
        return {str(k): v for k, v in record.items()}
    for attr in ("__dict__",):
        d = getattr(record, attr, None)
        if isinstance(d, dict):
            return {str(k): v for k, v in d.items()}
    try:
        return dict(record)
    except Exception:  # pragma: no cover - 防御
        return {}


__all__ = [
    "DictVersionChecker",
    "FieldVersionStatus",
    "AggregateVersionStatus",
    "DictVersionConfigError",
    "ALERT_OK",
    "ALERT_MISMATCH",
    "ALERT_MISSING_SOURCE_VERSION",
    "ALERT_UNKNOWN_FIELD",
    "ALERT_DICT_MISSING",
    "VALID_ALERT_LEVELS",
    "FIELD_TO_CODE_SYSTEM",
    "DICT_FILENAMES",
]