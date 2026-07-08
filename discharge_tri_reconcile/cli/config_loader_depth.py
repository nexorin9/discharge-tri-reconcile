"""M4-2 config 加载器深度化(YAML + .env + 多厂商 schema + 字典版本管理).

设计要点
========

1. **单一真源** ``ConfigLoader`` 类:把 YAML 主配置 / 厂商 schema /
   ``.env`` 环境变量 / 命令行 CLI 参数 / 字典 YAML 版本号五类来源合
   并,产出 ``ReconConfig`` + ``_provenance`` 字典(每个字段来源可观测)。
2. **优先级(由高到低)**: ``cli`` > ``env`` > ``yaml_main`` >
   ``vendor_yaml`` > ``dict_yaml_version`` > 默认值。
3. **字典版本自动同步**: 从 ``config/dictionaries/<code_system>.yaml``
   的 ``__meta__.version`` 字段自动读取,作为 ``ReconConfig.icd_version``
   等的默认;若 ``.env`` / CLI 显式覆盖,以显式为准。
4. **多厂商 schema**: ``--vendor {a|b|c|default}`` 自动定位
   ``his_vendor_<id>.yaml``;非法 vendor 静默回退 default,不打
   断 demo 流程。
5. **--offline 强制离线**: CLI 显式传 ``offline=True`` 时跳过任何
   外部依赖路径,即便环境变量 ``OFFLINE_MODE=false`` 也以 CLI 为准。
6. **来源可观测** ``diagnose()``: 返回 ``{field: {value, source,
   location}}`` 结构,便于 ``audit.log`` 记录与 CLI 调试。
7. **热加载** ``reload()``: 监听 ``main.yaml`` / ``his_vendor_*.yaml``
   / 字典 YAML 的 mtime 变化,文件被替换时无需重启进程即可重新加载。

向后兼容
========

- ``ReconConfig`` dataclass 字段保持与基础 ``config_loader`` 一致
  (vendor / offline_mode / model_name / icd_version /
  icd9cm3_version / medicare_catalog_version / hospital_name /
  medical_insurance_office / raw / config_dir);
- 旧 ``load_config()`` 顶层函数仍可用;新 ``ConfigLoader`` 作为
  深度化入口。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 厂商 YAML 文件名映射(vendor id → 文件名;在 config/ 下)
VENDOR_YAML_FILES: Dict[str, str] = {
    "a": "his_vendor_a.yaml",
    "b": "his_vendor_b.yaml",
    "c": "his_vendor_c.yaml",
    "default": "his_vendor_default.yaml",
}

# 主 YAML 配置文件名(项目级统一配置)
MAIN_YAML_FILENAME = "main.yaml"

# 字典 YAML 文件 → code_system 映射(与 extract/dict_version_check.py 对齐)
DICT_YAML_FILES: Dict[str, str] = {
    "icd10.yaml": "icd10",
    "icd9cm3.yaml": "icd9cm3",
    "medicare_catalog.yaml": "medicare",
}

# code_system → ReconConfig 字段映射
CODE_SYSTEM_TO_FIELD: Dict[str, str] = {
    "icd10": "icd_version",
    "icd9cm3": "icd9cm3_version",
    "medicare": "medicare_catalog_version",
}

# 配置加载器版本(便于 spec 引用 / 跨 schema 演进)
CONFIG_LOADER_DEPTH_VERSION = "1.0.0"

# 默认值
DEFAULT_MODEL_NAME = "claude-sonnet-4-6"
DEFAULT_HOSPITAL_NAME = "<EXAMPLE_HOSPITAL>"
DEFAULT_OFFICE_NAME = "<EXAMPLE_OFFICE>"
DEFAULT_VERSION = "2024"

# 环境变量名列表(按优先级遍历)
KNOWN_ENV_KEYS: Tuple[str, ...] = (
    "OFFLINE_MODE",
    "API_KEY",
    "MODEL_NAME",
    "ICD_VERSION",
    "ICD9CM3_VERSION",
    "MEDICARE_CATALOG_VERSION",
    "HOSPITAL_NAME",
    "MEDICAL_INSURANCE_OFFICE",
)


class ConfigSource(str, Enum):
    """字段值的来源(便于 provenance 记录)."""

    CLI = "cli"  # 命令行显式传参(优先级最高)
    ENV = "env"  # .env 文件 / 进程环境
    YAML_MAIN = "yaml_main"  # config/main.yaml
    VENDOR_YAML = "vendor_yaml"  # config/his_vendor_<id>.yaml
    DICT_YAML = "dict_yaml"  # config/dictionaries/<id>.yaml
    DEFAULT = "default"  # 代码内默认值


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class ConfigLoaderError(Exception):
    """config_loader_depth 顶层异常."""


class ConfigSchemaError(ConfigLoaderError):
    """YAML schema 校验失败时抛出."""


class ConfigIOError(ConfigLoaderError):
    """YAML / .env 读取 IO 错误时抛出."""


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------


@dataclass
class ConfigProvenance:
    """单字段的来源记录(便于 audit / 调试).

    Attributes:
        value: 字段最终取值
        source: 来源类型(ConfigSource 枚举值)
        location: 具体文件路径或 "env:KEY" / "cli:--flag" 等定位字符串
    """

    value: Any
    source: ConfigSource
    location: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "source": self.source.value,
            "location": self.location,
        }


@dataclass
class ConfigDiagnostics:
    """配置诊断信息(诊断/审计用)."""

    provenance: Dict[str, ConfigProvenance] = field(default_factory=dict)
    loaded_files: List[str] = field(default_factory=list)
    missing_files: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    mtimes: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provenance": {k: v.to_dict() for k, v in self.provenance.items()},
            "loaded_files": list(self.loaded_files),
            "missing_files": list(self.missing_files),
            "warnings": list(self.warnings),
            "mtimes": {k: v for k, v in self.mtimes.items()},
        }


@dataclass
class LoadResult:
    """load() 返回值(配置 + 诊断)."""

    config: "ReconConfig"
    diagnostics: ConfigDiagnostics
    provenance: Dict[str, ConfigProvenance]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config.to_dict() if hasattr(self.config, "to_dict") else self.config.__dict__,
            "provenance": {k: v.to_dict() for k, v in self.provenance.items()},
            "loaded_files": list(self.diagnostics.loaded_files),
            "missing_files": list(self.diagnostics.missing_files),
            "warnings": list(self.diagnostics.warnings),
        }


# ---------------------------------------------------------------------------
# ReconConfig(与基础 config_loader 字段一致,扩展 to_dict 方法)
# ---------------------------------------------------------------------------


@dataclass
class ReconConfig:
    """对账运行时配置(深度化版本).

    Attributes:
        vendor: HIS 厂商 id(``a``/``b``/``c``/``default``)
        offline_mode: 强制离线模式(``True`` 时跳过 LLM 调用)
        model_name: LLM 模型名(``OFFLINE_MODE=true`` 时未用)
        icd_version: ICD-10 字典版本号
        icd9cm3_version: ICD-9-CM-3 字典版本号
        medicare_catalog_version: 医保目录字典版本号
        hospital_name: 申诉 docx 抬头医院名
        medical_insurance_office: 落款医保办名
        raw: 厂商 YAML 原始 dict(供 csv_reader 等子模块使用)
        config_dir: 加载来源目录(便于 audit / repro)
        api_key: LLM API key(可能为空字符串)
        profile: 配置 profile 名称(prod/test/demo)
    """

    vendor: str = "default"
    offline_mode: bool = True
    model_name: str = DEFAULT_MODEL_NAME
    icd_version: str = DEFAULT_VERSION
    icd9cm3_version: str = DEFAULT_VERSION
    medicare_catalog_version: str = DEFAULT_VERSION
    hospital_name: str = DEFAULT_HOSPITAL_NAME
    medical_insurance_office: str = DEFAULT_OFFICE_NAME
    raw: Dict[str, Any] = field(default_factory=dict)
    config_dir: str = "config"
    api_key: str = ""
    profile: str = "default"

    def vendor_yaml(self) -> str:
        """返回当前 vendor 对应的 YAML 文件名(纯函数)."""
        return VENDOR_YAML_FILES.get(self.vendor, "his_vendor_default.yaml")

    def to_dict(self) -> Dict[str, Any]:
        """转纯 dict(便于 JSON 序列化)."""
        return {
            "vendor": self.vendor,
            "offline_mode": self.offline_mode,
            "model_name": self.model_name,
            "icd_version": self.icd_version,
            "icd9cm3_version": self.icd9cm3_version,
            "medicare_catalog_version": self.medicare_catalog_version,
            "hospital_name": self.hospital_name,
            "medical_insurance_office": self.medical_insurance_office,
            "config_dir": self.config_dir,
            "api_key_set": bool(self.api_key),
            "profile": self.profile,
            "vendor_yaml": self.vendor_yaml(),
        }


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _coerce_bool(v: Any, default: bool = False) -> bool:
    """把字符串 / YAML 值转 bool(支持 'true'/'false'/'1'/'0'/'yes'/'no')."""
    if isinstance(v, bool):
        return v
    if v is None:
        return default
    s = str(v).strip().lower()
    if s in {"true", "1", "yes", "y", "on"}:
        return True
    if s in {"false", "0", "no", "n", "off", ""}:
        return False
    return default


def _load_yaml_file(path: Path) -> Dict[str, Any]:
    """读取 YAML 文件;不存在返回空 dict;失败打 warning 并返回空.

    Raises:
        ConfigSchemaError: 文件存在但解析失败
    """
    if not path.exists():
        return {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning("无法读取 %s: %s", path, exc)
        return {}
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigSchemaError(f"解析 {path} 失败: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        logger.warning("%s 顶层不是 dict,忽略", path)
        return {}
    return data


def _load_env_file(path: Path) -> Dict[str, str]:
    """读取 .env 文件(无 python-dotenv 时手工解析)."""
    out: Dict[str, str] = {}
    if not path.exists():
        return out
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning("无法读取 %s: %s", path, exc)
        return out
    # 优先尝试 python-dotenv
    try:
        from dotenv import dotenv_values  # type: ignore[import-not-found]

        for k, v in dotenv_values(path).items():
            if v is not None:
                out[k] = str(v)
        return out
    except ImportError:
        pass
    # 手工解析
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        v = v.strip()
        if (v.startswith('"') and v.endswith('"')) or (
            v.startswith("'") and v.endswith("'")
        ):
            v = v[1:-1]
        out[k] = v
    return out


def _load_env(env_paths: Optional[List[Path]] = None) -> Dict[str, str]:
    """按顺序加载 .env 文件,后者覆盖前者;最后合并进程环境变量.

    Args:
        env_paths: .env 路径列表;为 ``None`` 时仅合并进程环境变量。
    """
    out: Dict[str, str] = {}
    if env_paths:
        for p in env_paths:
            out.update(_load_env_file(p))
    # 进程环境兜底
    for k in KNOWN_ENV_KEYS:
        if k in os.environ:
            out.setdefault(k, os.environ[k])
    return out


def _load_dict_versions(dict_dir: Path) -> Dict[str, str]:
    """从 ``config/dictionaries/<id>.yaml`` 的 ``__meta__.version`` 读版本.

    Returns:
        ``{code_system: version_str}`` 字典;读不到的文件静默跳过。
    """
    versions: Dict[str, str] = {}
    for fname, code_system in DICT_YAML_FILES.items():
        path = dict_dir / fname
        if not path.exists():
            continue
        data = _load_yaml_file(path)
        meta = data.get("__meta__") if isinstance(data, dict) else None
        if isinstance(meta, dict):
            ver = meta.get("version")
            if isinstance(ver, str) and ver.strip():
                versions[code_system] = ver.strip()
    return versions


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------


def validate_vendor(vendor: str) -> str:
    """校验 vendor id;非法值静默回退 default.

    返回合法 vendor id(便于配置加载链路统一)。
    """
    if vendor in VENDOR_YAML_FILES:
        return vendor
    return "default"


def validate_config(cfg: ReconConfig) -> List[str]:
    """校验 ReconConfig 必填字段;返回警告列表(非致命错误)."""
    warnings: List[str] = []
    if not cfg.vendor:
        warnings.append("vendor 为空,已回退到 default")
        cfg.vendor = "default"
    if cfg.offline_mode is False and not cfg.api_key:
        warnings.append("offline_mode=false 但 api_key 为空,LLM 调用会失败")
    if not cfg.icd_version:
        warnings.append("icd_version 为空,使用默认 2024")
        cfg.icd_version = DEFAULT_VERSION
    if not cfg.icd9cm3_version:
        warnings.append("icd9cm3_version 为空,使用默认 2024")
        cfg.icd9cm3_version = DEFAULT_VERSION
    if not cfg.medicare_catalog_version:
        warnings.append("medicare_catalog_version 为空,使用默认 2024")
        cfg.medicare_catalog_version = DEFAULT_VERSION
    return warnings


# ---------------------------------------------------------------------------
# ConfigLoader 主类
# ---------------------------------------------------------------------------


class ConfigLoader:
    """配置加载器(深度化版本).

    用法::

        loader = ConfigLoader(config_dir="config")
        result = loader.load(vendor="a", offline=True, env_path=Path(".env"))
        cfg = result.config

    Args:
        config_dir: config 目录(相对或绝对路径)
        project_root: 项目根目录(为 ``None`` 时取 CWD)
    """

    def __init__(
        self,
        config_dir: str = "config",
        project_root: Optional[Path] = None,
    ) -> None:
        root = Path(project_root) if project_root is not None else Path.cwd()
        cfg_dir = (
            root / config_dir
            if not Path(config_dir).is_absolute()
            else Path(config_dir)
        )
        self._project_root = root
        self._config_dir = cfg_dir
        self._main_yaml_path = cfg_dir / MAIN_YAML_FILENAME
        self._dict_dir = cfg_dir / "dictionaries"
        self._mtimes: Dict[str, float] = {}
        self._diagnostics = ConfigDiagnostics()

    # ----- 公开属性 -------------------------------------------------------

    @property
    def config_dir(self) -> Path:
        return self._config_dir

    @property
    def project_root(self) -> Path:
        return self._project_root

    @property
    def diagnostics(self) -> ConfigDiagnostics:
        return self._diagnostics

    # ----- 加载 ------------------------------------------------------------

    def _load_yaml(self) -> Dict[str, Any]:
        """加载 ``config/main.yaml``(主配置)."""
        if not self._main_yaml_path.exists():
            self._diagnostics.missing_files.append(str(self._main_yaml_path))
            return {}
        try:
            data = _load_yaml_file(self._main_yaml_path)
            self._diagnostics.loaded_files.append(str(self._main_yaml_path))
            self._mtimes[str(self._main_yaml_path)] = (
                self._main_yaml_path.stat().st_mtime
            )
            return data
        except ConfigSchemaError as exc:
            self._diagnostics.warnings.append(str(exc))
            return {}

    def _load_vendor_schema(self, vendor: str) -> Dict[str, Any]:
        """加载 ``config/his_vendor_<id>.yaml``;非法 vendor 回退 default."""
        vendor_id = validate_vendor(vendor)
        fname = VENDOR_YAML_FILES[vendor_id]
        path = self._config_dir / fname
        if not path.exists():
            # fallback: 试 default
            if vendor_id != "default":
                fallback = self._config_dir / VENDOR_YAML_FILES["default"]
                if fallback.exists():
                    self._diagnostics.warnings.append(
                        f"vendor {vendor} 的 YAML {fname} 不存在,回退到 {fallback.name}"
                    )
                    path = fallback
                    vendor_id = "default"
                else:
                    self._diagnostics.missing_files.append(str(path))
                    return {"_resolved_vendor": vendor_id}
            else:
                self._diagnostics.missing_files.append(str(path))
                return {"_resolved_vendor": vendor_id}
        try:
            data = _load_yaml_file(path)
            self._diagnostics.loaded_files.append(str(path))
            self._mtimes[str(path)] = path.stat().st_mtime
            data["_resolved_vendor"] = vendor_id
            return data
        except ConfigSchemaError as exc:
            self._diagnostics.warnings.append(str(exc))
            return {"_resolved_vendor": vendor_id}

    def _load_dict_versions(self) -> Dict[str, str]:
        """从 ``config/dictionaries/*.yaml`` 读取字典版本号."""
        versions = _load_dict_versions(self._dict_dir)
        for fname in DICT_YAML_FILES:
            path = self._dict_dir / fname
            if path.exists():
                self._diagnostics.loaded_files.append(str(path))
                self._mtimes[str(path)] = path.stat().st_mtime
        return versions

    def _resolve_offline(
        self,
        cli_offline: Optional[bool],
        env: Mapping[str, str],
        yaml_main: Mapping[str, Any],
    ) -> Tuple[bool, ConfigSource, str]:
        """解析 offline_mode 字段;优先级 CLI > ENV > YAML > 默认 True."""
        if cli_offline is not None:
            return bool(cli_offline), ConfigSource.CLI, "cli:--offline/--online"
        if "OFFLINE_MODE" in env:
            return (
                _coerce_bool(env["OFFLINE_MODE"], default=True),
                ConfigSource.ENV,
                "env:OFFLINE_MODE",
            )
        yaml_val = yaml_main.get("offline_mode")
        if yaml_val is not None:
            return _coerce_bool(yaml_val, default=True), ConfigSource.YAML_MAIN, str(
                self._main_yaml_path
            )
        return True, ConfigSource.DEFAULT, "code:default"

    # ----- 合并 ------------------------------------------------------------

    def merge(
        self,
        cli_overrides: Optional[Mapping[str, Any]] = None,
        env: Optional[Mapping[str, str]] = None,
        yaml_main: Optional[Mapping[str, Any]] = None,
        vendor_yaml: Optional[Mapping[str, Any]] = None,
        dict_versions: Optional[Mapping[str, str]] = None,
    ) -> Tuple[ReconConfig, Dict[str, ConfigProvenance]]:
        """合并五层配置;返回 ``(ReconConfig, provenance_dict)``.

        优先级(由高到低):
            ``cli_overrides`` > ``env`` > ``yaml_main`` > ``vendor_yaml`` >
            ``dict_versions`` > 默认值。

        每个字段的 ``ConfigProvenance`` 记录具体来源与定位字符串,
        便于审计与 CLI 调试。
        """
        env = env or {}
        yaml_main = yaml_main or {}
        vendor_yaml = vendor_yaml or {}
        dict_versions = dict_versions or {}
        cli_overrides = cli_overrides or {}

        provenance: Dict[str, ConfigProvenance] = {}

        # ---- vendor ----
        vendor_cli = cli_overrides.get("vendor")
        vendor_env = env.get("HIS_VENDOR")
        vendor_yaml_val = vendor_yaml.get("vendor_id") or vendor_yaml.get(
            "_resolved_vendor"
        )
        if vendor_cli:
            vendor = validate_vendor(str(vendor_cli))
            provenance["vendor"] = ConfigProvenance(
                value=vendor,
                source=ConfigSource.CLI,
                location="cli:--vendor",
            )
        elif vendor_env:
            vendor = validate_vendor(str(vendor_env))
            provenance["vendor"] = ConfigProvenance(
                value=vendor,
                source=ConfigSource.ENV,
                location="env:HIS_VENDOR",
            )
        elif vendor_yaml_val:
            vendor = validate_vendor(str(vendor_yaml_val))
            src = ConfigSource.VENDOR_YAML
            loc = str(self._config_dir / vendor_yaml.get("vendor_yaml", ""))
            provenance["vendor"] = ConfigProvenance(
                value=vendor,
                source=src,
                location=loc,
            )
        else:
            vendor = "default"
            provenance["vendor"] = ConfigProvenance(
                value=vendor,
                source=ConfigSource.DEFAULT,
                location="code:default",
            )

        # ---- offline_mode(特殊处理)----
        cli_offline = cli_overrides.get("offline_mode")
        offline_mode, off_src, off_loc = self._resolve_offline(
            cli_offline, env, yaml_main
        )
        provenance["offline_mode"] = ConfigProvenance(
            value=offline_mode, source=off_src, location=off_loc
        )

        # ---- 字典版本字段(三级回落)----
        def resolve_version(
            field_name: str,
            env_key: str,
            code_system: str,
            default_value: str,
        ) -> Tuple[str, ConfigSource, str]:
            # 1) CLI
            cli_val = cli_overrides.get(field_name)
            if cli_val is not None:
                return (
                    str(cli_val),
                    ConfigSource.CLI,
                    f"cli:{field_name}",
                )
            # 2) ENV
            if env_key in env and env[env_key]:
                return (
                    str(env[env_key]),
                    ConfigSource.ENV,
                    f"env:{env_key}",
                )
            # 3) YAML main
            yaml_main_val = yaml_main.get(field_name)
            if yaml_main_val:
                return (
                    str(yaml_main_val),
                    ConfigSource.YAML_MAIN,
                    str(self._main_yaml_path),
                )
            # 4) dict YAML
            dict_ver = dict_versions.get(code_system)
            if dict_ver:
                return (
                    dict_ver,
                    ConfigSource.DICT_YAML,
                    str(self._dict_dir / f"{code_system.replace('medicare', 'medicare_catalog')}.yaml"),
                )
            # 5) default
            return (default_value, ConfigSource.DEFAULT, "code:default")

        icd_version, icd_src, icd_loc = resolve_version(
            "icd_version", "ICD_VERSION", "icd10", DEFAULT_VERSION
        )
        provenance["icd_version"] = ConfigProvenance(
            value=icd_version, source=icd_src, location=icd_loc
        )

        icd9cm3_version, icd9_src, icd9_loc = resolve_version(
            "icd9cm3_version", "ICD9CM3_VERSION", "icd9cm3", DEFAULT_VERSION
        )
        provenance["icd9cm3_version"] = ConfigProvenance(
            value=icd9cm3_version, source=icd9_src, location=icd9_loc
        )

        medicare_version, mc_src, mc_loc = resolve_version(
            "medicare_catalog_version",
            "MEDICARE_CATALOG_VERSION",
            "medicare",
            DEFAULT_VERSION,
        )
        provenance["medicare_catalog_version"] = ConfigProvenance(
            value=medicare_version, source=mc_src, location=mc_loc
        )

        # ---- MODEL_NAME / HOSPITAL_NAME / OFFICE / API_KEY ----
        def resolve_str_field(
            field_name: str,
            env_key: str,
            yaml_key: str,
            default_value: str,
        ) -> Tuple[str, ConfigSource, str]:
            cli_val = cli_overrides.get(field_name)
            if cli_val is not None:
                return (
                    str(cli_val),
                    ConfigSource.CLI,
                    f"cli:{field_name}",
                )
            if env_key in env and env[env_key]:
                return (
                    str(env[env_key]),
                    ConfigSource.ENV,
                    f"env:{env_key}",
                )
            yaml_val = yaml_main.get(yaml_key)
            if yaml_val:
                return (
                    str(yaml_val),
                    ConfigSource.YAML_MAIN,
                    str(self._main_yaml_path),
                )
            return (default_value, ConfigSource.DEFAULT, "code:default")

        model_name, mn_src, mn_loc = resolve_str_field(
            "model_name", "MODEL_NAME", "model_name", DEFAULT_MODEL_NAME
        )
        provenance["model_name"] = ConfigProvenance(
            value=model_name, source=mn_src, location=mn_loc
        )

        hospital_name, hn_src, hn_loc = resolve_str_field(
            "hospital_name", "HOSPITAL_NAME", "hospital_name", DEFAULT_HOSPITAL_NAME
        )
        provenance["hospital_name"] = ConfigProvenance(
            value=hospital_name, source=hn_src, location=hn_loc
        )

        office_name, of_src, of_loc = resolve_str_field(
            "medical_insurance_office",
            "MEDICAL_INSURANCE_OFFICE",
            "medical_insurance_office",
            DEFAULT_OFFICE_NAME,
        )
        provenance["medical_insurance_office"] = ConfigProvenance(
            value=office_name, source=of_src, location=of_loc
        )

        # ---- API_KEY(只在 ENV / CLI)----
        api_key = ""
        if "api_key" in cli_overrides and cli_overrides["api_key"]:
            api_key = str(cli_overrides["api_key"])
            provenance["api_key"] = ConfigProvenance(
                value="***SET***",
                source=ConfigSource.CLI,
                location="cli:--api-key",
            )
        elif "API_KEY" in env and env["API_KEY"]:
            api_key = str(env["API_KEY"])
            provenance["api_key"] = ConfigProvenance(
                value="***SET***",
                source=ConfigSource.ENV,
                location="env:API_KEY",
            )
        else:
            provenance["api_key"] = ConfigProvenance(
                value="",
                source=ConfigSource.DEFAULT,
                location="code:default",
            )

        # ---- profile(只在 YAML main / CLI)----
        profile = "default"
        if "profile" in cli_overrides and cli_overrides["profile"]:
            profile = str(cli_overrides["profile"])
            provenance["profile"] = ConfigProvenance(
                value=profile,
                source=ConfigSource.CLI,
                location="cli:--profile",
            )
        elif yaml_main.get("profile"):
            profile = str(yaml_main["profile"])
            provenance["profile"] = ConfigProvenance(
                value=profile,
                source=ConfigSource.YAML_MAIN,
                location=str(self._main_yaml_path),
            )
        else:
            provenance["profile"] = ConfigProvenance(
                value=profile,
                source=ConfigSource.DEFAULT,
                location="code:default",
            )

        cfg = ReconConfig(
            vendor=vendor,
            offline_mode=offline_mode,
            model_name=model_name,
            icd_version=icd_version,
            icd9cm3_version=icd9cm3_version,
            medicare_catalog_version=medicare_version,
            hospital_name=hospital_name,
            medical_insurance_office=office_name,
            raw=dict(vendor_yaml),
            config_dir=str(self._config_dir),
            api_key=api_key,
            profile=profile,
        )
        return cfg, provenance

    # ----- 顶层入口 --------------------------------------------------------

    def load(
        self,
        vendor: Optional[str] = None,
        offline: Optional[bool] = None,
        env_path: Optional[Path] = None,
        cli_overrides: Optional[Mapping[str, Any]] = None,
        profile: Optional[str] = None,
    ) -> LoadResult:
        """加载并合并全部配置.

        Args:
            vendor: CLI ``--vendor`` 值;为 ``None`` 时按 YAML / ENV
                / 默认值解析
            offline: CLI ``--offline`` 显式值;为 ``None`` 时按 ENV
                / YAML 推断
            env_path: 额外 .env 文件路径(可选;若提供则按进程环境 →
                env_path 顺序合并)
            cli_overrides: CLI 参数总集(便于调用方一次性传入;
                ``vendor`` / ``offline`` / ``profile`` 已显式参数化)
            profile: CLI ``--profile`` 值

        Returns:
            ``LoadResult`` 含 ``config`` + ``diagnostics`` +
            ``provenance``
        """
        self._diagnostics = ConfigDiagnostics()
        self._mtimes = {}

        # 重置 diagnostics 的 mutable containers
        yaml_main = self._load_yaml()
        vendor_yaml = self._load_vendor_schema(vendor or "default")
        dict_versions = self._load_dict_versions()

        env_paths: List[Path] = []
        if env_path is not None:
            env_paths.append(Path(env_path))
        env_paths.append(self._project_root / ".env")
        env = _load_env(env_paths)

        cli = dict(cli_overrides or {})
        if vendor is not None:
            cli["vendor"] = vendor
        if offline is not None:
            cli["offline_mode"] = offline
        if profile is not None:
            cli["profile"] = profile

        cfg, provenance = self.merge(
            cli_overrides=cli,
            env=env,
            yaml_main=yaml_main,
            vendor_yaml=vendor_yaml,
            dict_versions=dict_versions,
        )

        # 校验 + 收集 warnings
        for w in validate_config(cfg):
            self._diagnostics.warnings.append(w)

        self._diagnostics.provenance = dict(provenance)
        self._diagnostics.mtimes = dict(self._mtimes)

        return LoadResult(
            config=cfg, diagnostics=self._diagnostics, provenance=provenance
        )

    # ----- 诊断 ------------------------------------------------------------

    def diagnose(self, result: LoadResult) -> str:
        """生成可读诊断字符串(便于 CLI 调试)."""
        lines = [
            f"config_dir: {self._config_dir}",
            f"project_root: {self._project_root}",
            f"loaded_files ({len(result.diagnostics.loaded_files)}):",
        ]
        for f in result.diagnostics.loaded_files:
            lines.append(f"  - {f}")
        if result.diagnostics.missing_files:
            lines.append(f"missing_files ({len(result.diagnostics.missing_files)}):")
            for f in result.diagnostics.missing_files:
                lines.append(f"  - {f}")
        if result.diagnostics.warnings:
            lines.append(f"warnings ({len(result.diagnostics.warnings)}):")
            for w in result.diagnostics.warnings:
                lines.append(f"  - {w}")
        lines.append("provenance:")
        for k, prov in sorted(result.provenance.items()):
            lines.append(
                f"  - {k}: {prov.value!r} <- {prov.source.value} ({prov.location})"
            )
        return "\n".join(lines)

    # ----- 热加载 ----------------------------------------------------------

    def has_changes(self) -> bool:
        """检查监控文件 mtime 是否有变化(若变化则需要 reload)."""
        for path_str, prev_mtime in self._mtimes.items():
            p = Path(path_str)
            if not p.exists():
                continue
            cur = p.stat().st_mtime
            if cur != prev_mtime:
                return True
        return False

    def reload(
        self,
        vendor: Optional[str] = None,
        offline: Optional[bool] = None,
        env_path: Optional[Path] = None,
        cli_overrides: Optional[Mapping[str, Any]] = None,
        profile: Optional[str] = None,
    ) -> LoadResult:
        """强制 reload(忽略 mtime 检查,等价于 load)."""
        return self.load(
            vendor=vendor,
            offline=offline,
            env_path=env_path,
            cli_overrides=cli_overrides,
            profile=profile,
        )


# ---------------------------------------------------------------------------
# 便捷函数(与基础 config_loader.load_config 签名兼容)
# ---------------------------------------------------------------------------


def load_config(
    vendor: str = "default",
    offline: Optional[bool] = None,
    config_dir: str = "config",
    project_root: Optional[Path] = None,
    env_path: Optional[str] = None,
    env_overrides: Optional[Mapping[str, str]] = None,
    profile: Optional[str] = None,
) -> ReconConfig:
    """加载并合并 config(深度化便捷入口).

    行为与基础 ``config_loader.load_config`` 等价,但走 ``ConfigLoader``
    完整链路(主 YAML + 字典版本自动同步 + provenance 记录)。
    """
    loader = ConfigLoader(config_dir=config_dir, project_root=project_root)

    # 构造临时 env_overrides dict
    extra_env = dict(env_overrides or {})

    # 临时写入 .env 路径策略:若 env_path 不存在,直接走 project_root/.env
    # 这里直接让 ConfigLoader 内部 load() 处理;env_overrides 通过
    # cli_overrides 通道注入不太合适(语义不对),改为 monkeypatch os.environ
    saved_env: Dict[str, Optional[str]] = {}
    try:
        for k, v in extra_env.items():
            saved_env[k] = os.environ.get(k)
            os.environ[k] = str(v)
        result = loader.load(
            vendor=vendor,
            offline=offline,
            env_path=Path(env_path) if env_path else None,
            profile=profile,
        )
    finally:
        for k, old in saved_env.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
    return result.config


__all__ = [
    "CONFIG_LOADER_DEPTH_VERSION",
    "VENDOR_YAML_FILES",
    "MAIN_YAML_FILENAME",
    "DICT_YAML_FILES",
    "CODE_SYSTEM_TO_FIELD",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_HOSPITAL_NAME",
    "DEFAULT_OFFICE_NAME",
    "DEFAULT_VERSION",
    "KNOWN_ENV_KEYS",
    "ConfigSource",
    "ConfigLoaderError",
    "ConfigSchemaError",
    "ConfigIOError",
    "ConfigProvenance",
    "ConfigDiagnostics",
    "LoadResult",
    "ReconConfig",
    "ConfigLoader",
    "validate_vendor",
    "validate_config",
    "load_config",
    "_coerce_bool",
    "_load_yaml_file",
    "_load_env_file",
    "_load_env",
    "_load_dict_versions",
]