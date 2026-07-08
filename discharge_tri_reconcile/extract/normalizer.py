"""字典加载与字段归一 (ICD-10 / ICD-9-CM-3 / 医保目录).

设计要点
========

- 字典按 ``code_system`` 拆分(``ICD10`` / ``ICD9CM3`` / ``MEDICARE_CATALOG``),
  每套字典 YAML 顶部带 ``__meta__``(version / language / source);正文为
  ``entries: List[{code, name, category, aliases, ...}]``。
- ``DictionaryLoader`` 默认从 ``config/dictionaries/`` 加载,所有字典在
  ``__init__`` 一次性加载并构造 ``code -> entry`` 反向索引 + ``alias -> code``
  反向索引,后续归一只走内存查表(便于大规模 M2 对账时低延迟)。
- 字段归一返回 ``NormalizeResult``:含 ``canonical_code`` / ``canonical_name`` /
  ``category`` / ``version_match`` / ``source_version`` / ``expected_version`` /
  ``lookup_status``。当字典版本号与字段携带的 ``source_version`` 不一致时,
  ``version_match=False``,便于 M2 规则引擎标记 ``CODE_VERSION_MISMATCH``。
- 字典版本管理通过 ``dict_versions()`` 暴露;``detect_version_conflict()``
  接受字段级 ``source_version`` 输入,返回 ``MISMATCH`` 标签 + 告警消息。
- 所有 PyYAML 导入做容错(lazy import);在无 PyYAML 环境抛 ``DictConfigError``。
- 占位符/未编码处理:返回 ``lookup_status=NOT_FOUND``,字段值原样保留,便于
  M2 规则引擎标记 ``MISSING`` 而非静默归零。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import yaml  # PyYAML
except ImportError:  # pragma: no cover - 允许在无 PyYAML 环境降级
    yaml = None  # type: ignore[assignment]


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 默认配置 & 常量
# ---------------------------------------------------------------------------

# 字典目录(相对项目子目录):与 extract/csv_reader.DEFAULT_CONFIG_DIR 同源
DEFAULT_DICT_DIR = Path(__file__).resolve().parents[2] / "config" / "dictionaries"

# 字典文件名(单一事实来源:新增字典须在此登记)
ICD10_FILENAME = "icd10.yaml"
ICD9CM3_FILENAME = "icd9cm3.yaml"
MEDICARE_FILENAME = "medicare_catalog.yaml"

# code_system 标识(对内对外稳定;不可与字典文件名冲突)
CODE_SYSTEM_ICD10 = "ICD10"
CODE_SYSTEM_ICD9CM3 = "ICD9CM3"
CODE_SYSTEM_MEDICARE = "MEDICARE_CATALOG"

# 归一结果 status 枚举(便于 M2 规则引擎按字符串匹配)
LOOKUP_OK = "OK"
LOOKUP_NOT_FOUND = "NOT_FOUND"
LOOKUP_VERSION_MISMATCH = "VERSION_MISMATCH"
LOOKUP_EMPTY_INPUT = "EMPTY_INPUT"

# ICD-10 编码格式(支持字母+数字+可选点号+1-2 位小数)
_RE_ICD10 = re.compile(r"^[A-Z]\d{1,2}(\.\d{1,2})?$")
# ICD-9-CM-3 编码格式(纯数字 + 1-2 位小数)
_RE_ICD9CM3 = re.compile(r"^\d{1,2}(\.\d{1,2})?$")
# 医保目录编码(字母 + 数字)
_RE_MEDICARE = re.compile(r"^[A-Z]\d{2,4}$")


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class DictConfigError(Exception):
    """字典配置错误(YAML 不存在 / 解析失败 / ``__meta__`` 缺失 / version 缺失)."""


class DictSchemaError(Exception):
    """字典 entries 结构错误(字段类型不对 / 缺 code)."""


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass
class DictVersion:
    """单套字典的元信息(来自 ``__meta__``)."""

    code_system: str
    version: str
    language: Optional[str] = None
    source: Optional[str] = None
    description: Optional[str] = None

    @property
    def label(self) -> str:
        """人类可读标签,例如 ``ICD-10 v2024``."""
        if self.code_system == CODE_SYSTEM_ICD10:
            return f"ICD-10 v{self.version}"
        if self.code_system == CODE_SYSTEM_ICD9CM3:
            return f"ICD-9-CM-3 v{self.version}"
        if self.code_system == CODE_SYSTEM_MEDICARE:
            return f"医保目录 v{self.version}"
        return f"{self.code_system} v{self.version}"


@dataclass
class NormalizeResult:
    """单条字段归一结果.

    Attributes:
        input_code: 原始输入编码(空字符串 / None 时 ``lookup_status`` 为 EMPTY_INPUT)
        canonical_code: 字典命中后的规范编码(未命中时为 ``input_code`` 原值)
        canonical_name: 字典命中后的规范中文名
        category: 一级类别(ICD-10/ICD-9-CM-3)/ 甲乙丙类(医保目录);未命中为空字符串
        restriction: 限制条件(仅医保目录);空字符串表示无限制
        lookup_status: ``OK`` / ``NOT_FOUND`` / ``VERSION_MISMATCH`` / ``EMPTY_INPUT``
        version_match: 输入携带的 source_version 与字典 version 是否一致
        source_version: 输入携带的字典版本号(可为 None)
        expected_version: 当前 ``DictionaryLoader`` 中该字典的版本号
        matched_by: 命中路径 ``"code"`` / ``"alias"`` / ``"format_only"``;未命中为空字符串
    """

    input_code: Optional[str]
    canonical_code: Optional[str] = None
    canonical_name: Optional[str] = ""
    category: Optional[str] = ""
    restriction: Optional[str] = ""
    lookup_status: str = LOOKUP_NOT_FOUND
    version_match: bool = True
    source_version: Optional[str] = None
    expected_version: Optional[str] = None
    matched_by: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_code": self.input_code,
            "canonical_code": self.canonical_code,
            "canonical_name": self.canonical_name,
            "category": self.category,
            "restriction": self.restriction,
            "lookup_status": self.lookup_status,
            "version_match": self.version_match,
            "source_version": self.source_version,
            "expected_version": self.expected_version,
            "matched_by": self.matched_by,
        }


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class DictionaryLoader:
    """字典加载器(一次性加载三套字典 + 提供归一查询).

    Example:
        >>> loader = DictionaryLoader()
        >>> r = loader.normalize_icd10("I50.9", source_version="2024")
        >>> r.canonical_name
        '心力衰竭,未特指'
        >>> r.lookup_status
        'OK'
    """

    # YAML 文件名映射
    _FILE_BY_SYSTEM = {
        CODE_SYSTEM_ICD10: ICD10_FILENAME,
        CODE_SYSTEM_ICD9CM3: ICD9CM3_FILENAME,
        CODE_SYSTEM_MEDICARE: MEDICARE_FILENAME,
    }

    def __init__(self, dict_dir: Optional[Path] = None) -> None:
        if yaml is None:  # pragma: no cover - 真实 PyYAML 缺失时
            raise DictConfigError(
                "PyYAML 未安装;请 pip install PyYAML"
            )

        self.dict_dir = Path(dict_dir) if dict_dir else DEFAULT_DICT_DIR
        if not self.dict_dir.exists():
            raise DictConfigError(
                f"字典目录不存在: {self.dict_dir}"
            )
        if not self.dict_dir.is_dir():
            raise DictConfigError(
                f"字典路径不是目录: {self.dict_dir}"
            )

        # system -> DictVersion
        self._versions: Dict[str, DictVersion] = {}
        # system -> code(str) -> entry(dict)
        self._entries_by_code: Dict[str, Dict[str, Dict[str, Any]]] = {}
        # system -> alias(str, lower) -> canonical code(str)
        self._alias_to_code: Dict[str, Dict[str, str]] = {}

        for system, filename in self._FILE_BY_SYSTEM.items():
            self._load_one(system, filename)

        logger.info(
            "字典加载完成: icd10=%d, icd9cm3=%d, medicare=%d (versions=%s)",
            len(self._entries_by_code.get(CODE_SYSTEM_ICD10, {})),
            len(self._entries_by_code.get(CODE_SYSTEM_ICD9CM3, {})),
            len(self._entries_by_code.get(CODE_SYSTEM_MEDICARE, {})),
            {s: v.version for s, v in self._versions.items()},
        )

    # ------------------------------------------------------------------
    # 内部加载
    # ------------------------------------------------------------------

    def _load_one(self, code_system: str, filename: str) -> None:
        path = self.dict_dir / filename
        if not path.exists():
            raise DictConfigError(
                f"字典文件不存在: {path} (system={code_system})"
            )

        try:
            with path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except yaml.YAMLError as exc:
            raise DictConfigError(
                f"字典 YAML 解析失败: {path} ({exc})"
            ) from exc

        if not isinstance(data, dict):
            raise DictSchemaError(
                f"字典根节点必须是 dict, 实际 {type(data).__name__}: {path}"
            )

        meta = data.get("__meta__") or {}
        version = str(meta.get("version") or "").strip()
        if not version:
            raise DictConfigError(
                f"字典 __meta__.version 缺失: {path}"
            )

        self._versions[code_system] = DictVersion(
            code_system=code_system,
            version=version,
            language=meta.get("language"),
            source=meta.get("source"),
            description=meta.get("description"),
        )

        entries = data.get("entries") or []
        if not isinstance(entries, list):
            raise DictSchemaError(
                f"字典 entries 必须是 list, 实际 {type(entries).__name__}: {path}"
            )

        code_index: Dict[str, Dict[str, Any]] = {}
        alias_index: Dict[str, str] = {}
        for raw in entries:
            if not isinstance(raw, dict):
                raise DictSchemaError(
                    f"字典 entry 必须是 dict: {path}"
                )
            code = str(raw.get("code") or "").strip()
            if not code:
                raise DictSchemaError(
                    f"字典 entry.code 缺失: {path}"
                )
            entry = {
                "code": code,
                "name": str(raw.get("name") or "").strip(),
                "category": str(raw.get("category") or "").strip(),
                "restriction": str(raw.get("restriction") or "").strip(),
                "aliases": [str(a).strip() for a in (raw.get("aliases") or []) if str(a).strip()],
            }
            # code 大写归一(ICD-10 字母大写;ICD-9-CM-3 / 医保编码不动)
            if code_system == CODE_SYSTEM_ICD10:
                norm_code = code.upper()
            else:
                norm_code = code
            code_index[norm_code] = entry
            for alias in entry["aliases"]:
                alias_index[alias.lower()] = norm_code

        self._entries_by_code[code_system] = code_index
        self._alias_to_code[code_system] = alias_index

    # ------------------------------------------------------------------
    # 版本 / 系统查询
    # ------------------------------------------------------------------

    def dict_versions(self) -> Dict[str, str]:
        """返回 ``{code_system: version}``(便于 M1-7 字典版本一致性校验)."""
        return {s: v.version for s, v in self._versions.items()}

    def dict_version(self, code_system: str) -> DictVersion:
        """返回单套字典的 ``DictVersion`` 元信息."""
        if code_system not in self._versions:
            raise DictConfigError(f"未注册字典系统: {code_system}")
        return self._versions[code_system]

    def entry_count(self, code_system: str) -> int:
        return len(self._entries_by_code.get(code_system, {}))

    # ------------------------------------------------------------------
    # 归一查询
    # ------------------------------------------------------------------

    def normalize_icd10(
        self,
        code: Optional[str],
        source_version: Optional[str] = None,
    ) -> NormalizeResult:
        """归一 ICD-10 编码.

        Args:
            code: 原始编码(支持大小写混写 / 多余空白;非 None 也非 str 抛 TypeError)
            source_version: 输入携带的字典版本号(用于版本一致性校验)

        Returns:
            ``NormalizeResult``;字典未命中时 ``canonical_code=input_code``,
            ``lookup_status=NOT_FOUND``。
        """
        return self._normalize(
            code_system=CODE_SYSTEM_ICD10,
            code=code,
            source_version=source_version,
            fmt_check=_RE_ICD10,
        )

    def normalize_icd9cm3(
        self,
        code: Optional[str],
        source_version: Optional[str] = None,
    ) -> NormalizeResult:
        """归一 ICD-9-CM-3 编码."""
        return self._normalize(
            code_system=CODE_SYSTEM_ICD9CM3,
            code=code,
            source_version=source_version,
            fmt_check=_RE_ICD9CM3,
        )

    def normalize_medicare(
        self,
        code: Optional[str],
        source_version: Optional[str] = None,
    ) -> NormalizeResult:
        """归一医保目录编码;返回 ``restriction`` 字段(限制使用条件)."""
        return self._normalize(
            code_system=CODE_SYSTEM_MEDICARE,
            code=code,
            source_version=source_version,
            fmt_check=_RE_MEDICARE,
        )

    def detect_version_conflict(
        self,
        field_name: str,
        source_version: Optional[str],
        code_system: Optional[str] = None,
    ) -> Dict[str, Any]:
        """检测单字段的字典版本号是否与当前 ``DictionaryLoader`` 中版本号一致.

        Args:
            field_name: 字段名(便于告警中点名,如 ``primary_dx_code``)
            source_version: 输入携带的字典版本号
            code_system: 推断对应的字典系统(``None`` 时按 field_name 启发式映射)

        Returns:
            Dict 含:
              - version_match: bool
              - expected_version: str
              - actual_version: Optional[str]
              - alert_level: "MISMATCH" / "OK" / "MISSING_SOURCE_VERSION"
              - alert_message: str(便于 M2 规则引擎写入 diff)

        启发式映射:
            ``primary_dx_code`` → ICD10
            ``surgery_code`` → ICD9CM3
            ``medicare_code`` → MEDICARE_CATALOG
        """
        if code_system is None:
            code_system = _infer_code_system(field_name)

        if code_system is None or code_system not in self._versions:
            return {
                "field_name": field_name,
                "version_match": False,
                "expected_version": None,
                "actual_version": source_version,
                "alert_level": "MISMATCH",
                "alert_message": (
                    f"字段 {field_name} 无法匹配到已注册字典系统 "
                    f"(code_system={code_system});请人工复核"
                ),
            }

        expected = self._versions[code_system].version

        if not source_version:
            return {
                "field_name": field_name,
                "version_match": False,
                "expected_version": expected,
                "actual_version": None,
                "alert_level": "MISSING_SOURCE_VERSION",
                "alert_message": (
                    f"字段 {field_name} 未携带字典版本号;"
                    f"当前字典版本 {self._versions[code_system].label};"
                    f"待人工复核"
                ),
            }

        if str(source_version).strip() != expected:
            return {
                "field_name": field_name,
                "version_match": False,
                "expected_version": expected,
                "actual_version": source_version,
                "alert_level": "MISMATCH",
                "alert_message": (
                    f"字段 {field_name} 字典版本 {source_version} 与"
                    f"当前 {self._versions[code_system].label} 不一致;"
                    f"待人工复核"
                ),
            }

        return {
            "field_name": field_name,
            "version_match": True,
            "expected_version": expected,
            "actual_version": source_version,
            "alert_level": "OK",
            "alert_message": "",
        }

    # ------------------------------------------------------------------
    # 内部归一
    # ------------------------------------------------------------------

    def _normalize(
        self,
        code_system: str,
        code: Optional[str],
        source_version: Optional[str],
        fmt_check: "re.Pattern[str]",
    ) -> NormalizeResult:
        expected_version = self._versions[code_system].version
        version_match = (
            True
            if not source_version
            else str(source_version).strip() == expected_version
        )

        # 空值处理
        if code is None or (isinstance(code, str) and not code.strip()):
            return NormalizeResult(
                input_code=None,
                canonical_code=None,
                lookup_status=LOOKUP_EMPTY_INPUT,
                version_match=version_match,
                source_version=source_version,
                expected_version=expected_version,
                matched_by="",
            )

        if not isinstance(code, str):
            raise TypeError(
                f"code 必须是 str 或 None,实际 {type(code).__name__}"
            )

        # 字符串处理
        raw = code.strip()

        # ICD-10 字母大写归一;其他系统不动大小写
        if code_system == CODE_SYSTEM_ICD10:
            raw_norm = raw.upper()
        else:
            raw_norm = raw

        # 1. 直接按 code 查
        code_index = self._entries_by_code.get(code_system, {})
        entry = code_index.get(raw_norm)
        matched_by = ""
        if entry is not None:
            matched_by = "code"
        else:
            # 2. 按 alias 查(忽略大小写)
            alias_index = self._alias_to_code.get(code_system, {})
            aliased = alias_index.get(raw.lower())
            if aliased:
                entry = code_index.get(aliased)
                matched_by = "alias"

        if entry is not None:
            status = LOOKUP_OK if version_match else LOOKUP_VERSION_MISMATCH
            return NormalizeResult(
                input_code=code,
                canonical_code=entry["code"],
                canonical_name=entry["name"],
                category=entry["category"],
                restriction=entry["restriction"],
                lookup_status=status,
                version_match=version_match,
                source_version=source_version,
                expected_version=expected_version,
                matched_by=matched_by,
            )

        # 3. 字典未命中:格式校验(便于 M2 区分 "未编码" vs "格式错乱")
        if not fmt_check.match(raw_norm):
            return NormalizeResult(
                input_code=code,
                canonical_code=raw_norm,
                canonical_name="",
                category="",
                restriction="",
                lookup_status=LOOKUP_NOT_FOUND,
                version_match=version_match,
                source_version=source_version,
                expected_version=expected_version,
                matched_by="format_invalid",
            )

        return NormalizeResult(
            input_code=code,
            canonical_code=raw_norm,
            canonical_name="",
            category="",
            restriction="",
            lookup_status=LOOKUP_NOT_FOUND,
            version_match=version_match,
            source_version=source_version,
            expected_version=expected_version,
            matched_by="",
        )


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


_FIELD_TO_CODE_SYSTEM: Dict[str, str] = {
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


def _infer_code_system(field_name: str) -> Optional[str]:
    """按字段名启发式映射 code_system;未命中返回 None.

    用于 ``detect_version_conflict`` 在调用方未显式指定 ``code_system`` 时的兜底。
    """
    return _FIELD_TO_CODE_SYSTEM.get(field_name)