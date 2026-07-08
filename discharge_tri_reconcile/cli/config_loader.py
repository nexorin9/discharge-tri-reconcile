"""M4-1 config 加载器.

合并 YAML 主配置 + ``.env`` 环境变量 + 命令行 ``--vendor`` 参数 + 字典
版本环境变量,产出统一的 ``ReconConfig`` dataclass 供 ``reconcile_cmd``
使用。

优先级(由高到低):

    CLI 参数 (``--vendor`` / ``--offline``)
    > ``.env`` 环境变量 (``OFFLINE_MODE`` / ``API_KEY`` / ...)
    > YAML 厂商 schema (``config/his_vendor_*.yaml``)
    > 默认值(代码内)

支持参数:

- ``--vendor {a|b|c|default}`` 选 HIS 厂商 schema(对应
  ``config/his_vendor_*.yaml``);
- ``--offline`` 强制 ``OFFLINE_MODE=true``,跳过 LLM 调用;
- 环境变量 ``ICD_VERSION`` / ``ICD9CM3_VERSION`` /
  ``MEDICARE_CATALOG_VERSION`` 控制字典版本。

无外部依赖时(无 ``python-dotenv``),仍可工作;仅 ``.env`` 自动加载能力
会退化。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml


logger = logging.getLogger(__name__)


# YAML 厂商 schema 文件名映射(vendor id → 文件名;在 config/ 下)
_VENDOR_YAML_FILES: Dict[str, str] = {
    "a": "his_vendor_a.yaml",
    "b": "his_vendor_b.yaml",
    "c": "his_vendor_c.yaml",
    "default": "his_vendor_default.yaml",
}


@dataclass
class ReconConfig:
    """对账运行时配置.

    Attributes:
        vendor: HIS 厂商 id (``a`` / ``b`` / ``c`` / ``default``)
        offline_mode: 强制离线模式(``True`` 时跳过 LLM 调用)
        model_name: LLM 模型名(``OFFLINE_MODE=true`` 时未用)
        icd_version: ICD-10 字典版本号(占位标记)
        icd9cm3_version: ICD-9-CM-3 字典版本号
        medicare_catalog_version: 医保目录字典版本号
        hospital_name: 申诉 docx 抬头医院名
        medical_insurance_office: 落款医保办名
        raw: 厂商 YAML 原始 dict(供 csv_reader 等子模块使用)
        config_dir: 加载来源目录(便于 audit / repro)
    """

    vendor: str = "default"
    offline_mode: bool = True
    model_name: str = "claude-sonnet-4-6"
    icd_version: str = "2024"
    icd9cm3_version: str = "2024"
    medicare_catalog_version: str = "2024"
    hospital_name: str = "<EXAMPLE_HOSPITAL>"
    medical_insurance_office: str = "<EXAMPLE_OFFICE>"
    raw: Dict[str, Any] = field(default_factory=dict)
    config_dir: str = "config"

    def vendor_yaml(self) -> str:
        """返回当前 vendor 对应的 YAML 文件名(纯函数,供日志/debug)."""
        return _VENDOR_YAML_FILES.get(self.vendor, "his_vendor_default.yaml")


def _load_env(env_path: Optional[Path] = None) -> Dict[str, str]:
    """加载 ``.env`` 文件;若 ``python-dotenv`` 可用,优先走它.

    Args:
        env_path: ``.env`` 路径;为 ``None`` 时不读文件,仅返回进程环境变量
            (符合「无 dotenv 也能跑」的最小依赖原则)。

    Returns:
        ``Dict[str, str]``(所有值转 str;空值保留以便上层判定)
    """
    out: Dict[str, str] = {}
    if env_path is not None and Path(env_path).exists():
        try:
            from dotenv import dotenv_values  # type: ignore[import-not-found]

            for k, v in dotenv_values(env_path).items():
                if v is not None:
                    out[k] = str(v)
            return out
        except ImportError:
            pass  # 退化到手工解析
        # 手工逐行解析(KEY=VALUE,允许空值与注释)
        try:
            for line in Path(env_path).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue
                k, _, v = line.partition("=")
                k = k.strip()
                v = v.strip()
                # 去掉两侧引号
                if (v.startswith('"') and v.endswith('"')) or (
                    v.startswith("'") and v.endswith("'")
                ):
                    v = v[1:-1]
                out[k] = v
        except OSError as exc:  # pragma: no cover - 防御性
            logger.warning("读取 %s 失败: %s", env_path, exc)
    return out


def _coerce_bool(v: Any, default: bool = False) -> bool:
    """把字符串/YAML 值转 bool(支持 'true'/'false'/'1'/'0'/'yes'/'no')."""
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


def _load_vendor_yaml(config_dir: Path, vendor: str) -> Dict[str, Any]:
    """读取 ``config/his_vendor_<id>.yaml``.

    找不到时降级到 ``his_vendor_default.yaml``,再缺则返回空 dict。
    """
    fname = _VENDOR_YAML_FILES.get(vendor, "his_vendor_default.yaml")
    path = Path(config_dir) / fname
    if path.exists():
        try:
            return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (yaml.YAMLError, OSError) as exc:  # pragma: no cover - 防御性
            logger.warning("读取 %s 失败: %s", path, exc)
            return {}
    # fallback: default
    default_path = Path(config_dir) / "his_vendor_default.yaml"
    if default_path.exists():
        try:
            return yaml.safe_load(default_path.read_text(encoding="utf-8")) or {}
        except (yaml.YAMLError, OSError):  # pragma: no cover
            return {}
    return {}


def load_config(
    vendor: str = "default",
    offline: Optional[bool] = None,
    config_dir: str = "config",
    project_root: Optional[Path] = None,
    env_path: Optional[str] = None,
    env_overrides: Optional[Mapping[str, str]] = None,
) -> ReconConfig:
    """加载并合并 config(YAML / .env / CLI 参数).

    Args:
        vendor: CLI ``--vendor`` 值;非法值自动回退 ``default``
        offline: CLI ``--offline`` 显式值;为 ``None`` 时按 ``OFFLINE_MODE``
            环境变量推断
        config_dir: config 目录(相对或绝对路径均可)
        project_root: 根目录(为 ``None`` 时取 CWD)
        env_path: ``.env`` 文件路径(为 ``None`` 时不读)
        env_overrides: 额外的环境变量字典(供测试;显式覆盖优先级最高,
            仅低于显式 CLI 参数)

    Returns:
        ``ReconConfig``
    """
    root = Path(project_root) if project_root is not None else Path.cwd()
    cfg_dir = (root / config_dir) if not Path(config_dir).is_absolute() else Path(config_dir)

    # 1) 厂商 YAML(raw)
    vendor_id = vendor if vendor in _VENDOR_YAML_FILES else "default"
    raw = _load_vendor_yaml(cfg_dir, vendor_id)

    # 2) .env(若指定)
    env: Dict[str, str] = {}
    if env_path:
        env.update(_load_env(Path(env_path)))
    env.update(_load_env(root / ".env"))
    # 进程环境兜底
    for k in (
        "OFFLINE_MODE",
        "API_KEY",
        "MODEL_NAME",
        "ICD_VERSION",
        "ICD9CM3_VERSION",
        "MEDICARE_CATALOG_VERSION",
        "HOSPITAL_NAME",
        "MEDICAL_INSURANCE_OFFICE",
    ):
        if k in os.environ:
            env.setdefault(k, os.environ[k])

    # 3) env_overrides(测试 / 编排层强注入;仅低于显式 CLI)
    if env_overrides:
        for k, v in env_overrides.items():
            env[k] = str(v)

    # 4) 离线优先级:CLI > .env > YAML > 默认 True
    if offline is None:
        if "OFFLINE_MODE" in env:
            offline_val: Optional[bool] = _coerce_bool(env["OFFLINE_MODE"])
        else:
            offline_val = raw.get("offline_mode")
        offline_mode = bool(offline_val) if offline_val is not None else True
    else:
        offline_mode = bool(offline)

    cfg = ReconConfig(
        vendor=vendor_id,
        offline_mode=offline_mode,
        model_name=env.get("MODEL_NAME", "claude-sonnet-4-6"),
        icd_version=env.get("ICD_VERSION", "2024"),
        icd9cm3_version=env.get("ICD9CM3_VERSION", "2024"),
        medicare_catalog_version=env.get(
            "MEDICARE_CATALOG_VERSION", "2024"
        ),
        hospital_name=env.get("HOSPITAL_NAME", "<EXAMPLE_HOSPITAL>"),
        medical_insurance_office=env.get(
            "MEDICAL_INSURANCE_OFFICE", "<EXAMPLE_OFFICE>"
        ),
        raw=raw,
        config_dir=str(cfg_dir),
    )
    return cfg


__all__ = ["ReconConfig", "load_config"]
