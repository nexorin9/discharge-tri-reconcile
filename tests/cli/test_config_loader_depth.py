"""Unit tests for M4-2 config_loader_depth.py.

覆盖:
- ConfigLoader 初始化 / config_dir 解析(相对 / 绝对)
- _load_yaml 主配置(存在 / 不存在 / 损坏)
- _load_vendor_schema(合法 / 非法 vendor / fallback)
- _load_dict_versions(三套字典版本自动读取 / 缺失)
- _load_env(.env 文件 / 进程环境 / python-dotenv 路径)
- merge 五层优先级 CLI > ENV > YAML_MAIN > VENDOR_YAML >
  DICT_YAML > DEFAULT
- provenance 记录(每个字段来源 + location)
- --offline 强制离线(CLI 优先于 ENV / YAML)
- validate_vendor / validate_config 警告
- diagnose() 可读诊断字符串
- has_changes / reload 热加载
- load_config() 便捷函数(与基础签名兼容)
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

import pytest
import yaml

from discharge_tri_reconcile.cli.config_loader_depth import (
    CONFIG_LOADER_DEPTH_VERSION,
    DICT_YAML_FILES,
    KNOWN_ENV_KEYS,
    MAIN_YAML_FILENAME,
    VENDOR_YAML_FILES,
    ConfigDiagnostics,
    ConfigLoader,
    ConfigLoaderError,
    ConfigProvenance,
    ConfigSchemaError,
    ConfigSource,
    LoadResult,
    ReconConfig,
    _coerce_bool,
    _load_dict_versions,
    _load_env,
    _load_env_file,
    _load_yaml_file,
    load_config,
    validate_config,
    validate_vendor,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 临时目录 fixture(自动清理)
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_config_dir(tmp_path: Path) -> Path:
    """构造临时 config 目录(含 main.yaml + 三套字典 + vendor YAML).

    该目录位于 ``tmp_path / "config"``,``tmp_path`` 本身可视为
    project_root。
    """
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    # 三套字典
    dict_dir = cfg_dir / "dictionaries"
    dict_dir.mkdir()
    (dict_dir / "icd10.yaml").write_text(
        yaml.safe_dump(
            {
                "__meta__": {
                    "code_system": "ICD-10",
                    "version": "2024-icd10",
                    "language": "zh-CN",
                },
                "entries": [{"code": "I50.9", "name": "心力衰竭"}],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    (dict_dir / "icd9cm3.yaml").write_text(
        yaml.safe_dump(
            {
                "__meta__": {
                    "code_system": "ICD-9-CM-3",
                    "version": "2024-icd9cm3",
                    "language": "zh-CN",
                },
                "entries": [],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    (dict_dir / "medicare_catalog.yaml").write_text(
        yaml.safe_dump(
            {
                "__meta__": {
                    "code_system": "MEDICARE_CATALOG",
                    "version": "2024-medicare",
                    "language": "zh-CN",
                },
                "entries": [],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    # 三套 vendor YAML
    for vid, fname in VENDOR_YAML_FILES.items():
        (cfg_dir / fname).write_text(
            yaml.safe_dump(
                {
                    "vendor_id": vid,
                    "vendor_name": f"vendor_{vid}",
                    "field_mapping": {
                        "inpatient_no": vid,
                    },
                },
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
    # 主 YAML
    (cfg_dir / "main.yaml").write_text(
        yaml.safe_dump(
            {
                "offline_mode": True,
                "model_name": "claude-sonnet-4-6",
                "profile": "test",
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return cfg_dir


@pytest.fixture
def tmp_project_root(tmp_config_dir: Path) -> Path:
    """临时项目根目录(含 config 子目录).

    等价于 ``tmp_config_dir.parent``(因 ``tmp_config_dir = tmp_path / config``)。
    """
    return tmp_config_dir.parent


# ---------------------------------------------------------------------------
# 常量与导出
# ---------------------------------------------------------------------------


class TestConstants:
    def test_version_constant_is_string(self):
        assert isinstance(CONFIG_LOADER_DEPTH_VERSION, str)
        assert CONFIG_LOADER_DEPTH_VERSION.count(".") >= 2

    def test_vendor_yaml_files_mapping(self):
        assert VENDOR_YAML_FILES["a"] == "his_vendor_a.yaml"
        assert VENDOR_YAML_FILES["b"] == "his_vendor_b.yaml"
        assert VENDOR_YAML_FILES["c"] == "his_vendor_c.yaml"
        assert VENDOR_YAML_FILES["default"] == "his_vendor_default.yaml"

    def test_main_yaml_filename(self):
        assert MAIN_YAML_FILENAME == "main.yaml"

    def test_dict_yaml_files_mapping(self):
        assert DICT_YAML_FILES["icd10.yaml"] == "icd10"
        assert DICT_YAML_FILES["icd9cm3.yaml"] == "icd9cm3"
        assert DICT_YAML_FILES["medicare_catalog.yaml"] == "medicare"

    def test_known_env_keys_has_required(self):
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
            assert k in KNOWN_ENV_KEYS


# ---------------------------------------------------------------------------
# ConfigSource 枚举
# ---------------------------------------------------------------------------


class TestConfigSource:
    def test_all_sources_distinct(self):
        sources = {s.value for s in ConfigSource}
        assert sources == {"cli", "env", "yaml_main", "vendor_yaml", "dict_yaml", "default"}

    def test_config_source_string_inheritance(self):
        # str 枚举:可与 str 直接比较
        assert ConfigSource.CLI == "cli"
        assert ConfigSource.ENV == "env"


# ---------------------------------------------------------------------------
# _coerce_bool 工具函数
# ---------------------------------------------------------------------------


class TestCoerceBool:
    def test_bool_input(self):
        assert _coerce_bool(True) is True
        assert _coerce_bool(False) is False

    def test_none_input(self):
        assert _coerce_bool(None, default=True) is True
        assert _coerce_bool(None, default=False) is False

    def test_string_inputs(self):
        assert _coerce_bool("true") is True
        assert _coerce_bool("True") is True
        assert _coerce_bool("TRUE") is True
        assert _coerce_bool("1") is True
        assert _coerce_bool("yes") is True
        assert _coerce_bool("Y") is True
        assert _coerce_bool("on") is True
        assert _coerce_bool("false") is False
        assert _coerce_bool("0") is False
        assert _coerce_bool("no") is False
        assert _coerce_bool("off") is False
        assert _coerce_bool("") is False

    def test_unknown_value_returns_default(self):
        assert _coerce_bool("garbage", default=True) is True
        assert _coerce_bool("garbage", default=False) is False


# ---------------------------------------------------------------------------
# _load_yaml_file
# ---------------------------------------------------------------------------


class TestLoadYamlFile:
    def test_load_existing_yaml(self, tmp_path: Path):
        p = tmp_path / "test.yaml"
        p.write_text(yaml.safe_dump({"key": "value"}), encoding="utf-8")
        result = _load_yaml_file(p)
        assert result == {"key": "value"}

    def test_missing_file_returns_empty_dict(self, tmp_path: Path):
        result = _load_yaml_file(tmp_path / "nonexistent.yaml")
        assert result == {}

    def test_invalid_yaml_raises_schema_error(self, tmp_path: Path):
        p = tmp_path / "bad.yaml"
        p.write_text("not: valid: yaml: :", encoding="utf-8")
        with pytest.raises(ConfigSchemaError):
            _load_yaml_file(p)

    def test_non_dict_yaml_returns_empty(self, tmp_path: Path):
        p = tmp_path / "list.yaml"
        p.write_text(yaml.safe_dump([1, 2, 3]), encoding="utf-8")
        result = _load_yaml_file(p)
        assert result == {}

    def test_empty_yaml_returns_empty_dict(self, tmp_path: Path):
        p = tmp_path / "empty.yaml"
        p.write_text("", encoding="utf-8")
        result = _load_yaml_file(p)
        assert result == {}


# ---------------------------------------------------------------------------
# _load_env_file
# ---------------------------------------------------------------------------


class TestLoadEnvFile:
    def test_basic_load(self, tmp_path: Path):
        p = tmp_path / ".env"
        p.write_text(
            "FOO=bar\nBAZ=qux\n# comment\n\nEMPTY=\nQUOTED=\"hello world\"\n",
            encoding="utf-8",
        )
        result = _load_env_file(p)
        assert result["FOO"] == "bar"
        assert result["BAZ"] == "qux"
        assert result["EMPTY"] == ""
        assert result["QUOTED"] == "hello world"
        assert "COMMENT" not in result

    def test_missing_file_returns_empty(self, tmp_path: Path):
        result = _load_env_file(tmp_path / ".env")
        assert result == {}

    def test_single_quote_stripping(self, tmp_path: Path):
        p = tmp_path / ".env"
        p.write_text("VAL='quoted value'\n", encoding="utf-8")
        result = _load_env_file(p)
        assert result["VAL"] == "quoted value"

    def test_lines_without_equals_skipped(self, tmp_path: Path):
        p = tmp_path / ".env"
        p.write_text("JUST_KEY\nFOO=bar\n", encoding="utf-8")
        result = _load_env_file(p)
        assert result == {"FOO": "bar"}


# ---------------------------------------------------------------------------
# _load_dict_versions
# ---------------------------------------------------------------------------


class TestLoadDictVersions:
    def test_load_three_versions(self, tmp_config_dir: Path):
        versions = _load_dict_versions(tmp_config_dir / "dictionaries")
        assert versions == {
            "icd10": "2024-icd10",
            "icd9cm3": "2024-icd9cm3",
            "medicare": "2024-medicare",
        }

    def test_missing_dict_dir_returns_empty(self, tmp_path: Path):
        versions = _load_dict_versions(tmp_path / "no_dict")
        assert versions == {}

    def test_partial_dict_load(self, tmp_path: Path):
        dict_dir = tmp_path / "dictionaries"
        dict_dir.mkdir()
        (dict_dir / "icd10.yaml").write_text(
            yaml.safe_dump(
                {"__meta__": {"version": "2023-icd10"}, "entries": []},
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        versions = _load_dict_versions(dict_dir)
        assert versions == {"icd10": "2023-icd10"}

    def test_missing_meta_version_skipped(self, tmp_path: Path):
        dict_dir = tmp_path / "dictionaries"
        dict_dir.mkdir()
        (dict_dir / "icd10.yaml").write_text(
            yaml.safe_dump({"entries": []}, allow_unicode=True),
            encoding="utf-8",
        )
        versions = _load_dict_versions(dict_dir)
        assert versions == {}


# ---------------------------------------------------------------------------
# validate_vendor / validate_config
# ---------------------------------------------------------------------------


class TestValidateVendor:
    def test_known_vendors_kept(self):
        for v in ("a", "b", "c", "default"):
            assert validate_vendor(v) == v

    def test_unknown_vendor_fallback(self):
        assert validate_vendor("x") == "default"
        assert validate_vendor("") == "default"
        assert validate_vendor("Z") == "default"


class TestValidateConfig:
    def test_default_config_valid(self):
        cfg = ReconConfig()
        warnings = validate_config(cfg)
        # 默认应该没什么问题,可能 hospital_name 是占位符但仍合法
        assert isinstance(warnings, list)

    def test_online_without_api_key_warns(self):
        cfg = ReconConfig(offline_mode=False, api_key="")
        warnings = validate_config(cfg)
        assert any("api_key" in w.lower() for w in warnings)

    def test_online_with_api_key_ok(self):
        cfg = ReconConfig(offline_mode=False, api_key="test-key")
        warnings = validate_config(cfg)
        # 没有 api_key 相关警告
        assert not any("api_key" in w.lower() for w in warnings)

    def test_empty_version_filled_with_default(self):
        cfg = ReconConfig(icd_version="", icd9cm3_version="", medicare_catalog_version="")
        warnings = validate_config(cfg)
        assert any("icd_version" in w for w in warnings)
        assert cfg.icd_version == "2024"
        assert cfg.icd9cm3_version == "2024"
        assert cfg.medicare_catalog_version == "2024"

    def test_empty_vendor_filled(self):
        cfg = ReconConfig(vendor="")
        validate_config(cfg)
        assert cfg.vendor == "default"


# ---------------------------------------------------------------------------
# ConfigLoader 初始化
# ---------------------------------------------------------------------------


class TestConfigLoaderInit:
    def test_relative_config_dir(self, tmp_project_root: Path, tmp_config_dir: Path):
        # tmp_config_dir 在 tmp_project_root 下
        # 先把 config 移到 tmp_project_root

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        assert loader.config_dir == tmp_project_root / "config"
        assert loader.project_root == tmp_project_root

    def test_absolute_config_dir(self, tmp_config_dir: Path):
        loader = ConfigLoader(config_dir=str(tmp_config_dir))
        assert loader.config_dir == tmp_config_dir

    def test_default_config_dir_is_config(self):
        loader = ConfigLoader()
        assert loader.config_dir.name == "config"


# ---------------------------------------------------------------------------
# ConfigLoader.load 基本行为
# ---------------------------------------------------------------------------


class TestConfigLoaderLoad:
    def test_load_default(self, tmp_project_root: Path, tmp_config_dir: Path):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load()
        assert isinstance(result, LoadResult)
        assert isinstance(result.config, ReconConfig)
        assert result.config.vendor == "default"
        assert result.config.offline_mode is True

    def test_load_with_vendor(self, tmp_project_root: Path, tmp_config_dir: Path):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load(vendor="a")
        assert result.config.vendor == "a"

    def test_invalid_vendor_falls_back(self, tmp_project_root: Path, tmp_config_dir: Path):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load(vendor="invalid_vendor")
        assert result.config.vendor == "default"

    def test_offline_true_forces_offline(self, tmp_project_root: Path, tmp_config_dir: Path):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        # 即使 yaml main 设置了 offline_mode=false,CLI 应覆盖
        (tmp_project_root / "config" / "main.yaml").write_text(
            yaml.safe_dump({"offline_mode": False}, allow_unicode=True),
            encoding="utf-8",
        )
        result = loader.load(offline=True)
        assert result.config.offline_mode is True
        assert result.provenance["offline_mode"].source == ConfigSource.CLI

    def test_offline_false_allows_online(self, tmp_project_root: Path, tmp_config_dir: Path):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load(offline=False)
        assert result.config.offline_mode is False

    def test_dict_versions_loaded_into_config(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load()
        assert result.config.icd_version == "2024-icd10"
        assert result.config.icd9cm3_version == "2024-icd9cm3"
        assert result.config.medicare_catalog_version == "2024-medicare"
        # provenance 标记为 DICT_YAML
        assert result.provenance["icd_version"].source == ConfigSource.DICT_YAML
        assert result.provenance["icd9cm3_version"].source == ConfigSource.DICT_YAML
        assert result.provenance["medicare_catalog_version"].source == ConfigSource.DICT_YAML

    def test_dict_versions_overridden_by_env(
        self, tmp_project_root: Path, tmp_config_dir: Path, monkeypatch
    ):

        monkeypatch.setenv("ICD_VERSION", "2025-env-override")
        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load()
        assert result.config.icd_version == "2025-env-override"
        assert result.provenance["icd_version"].source == ConfigSource.ENV

    def test_dict_versions_overridden_by_yaml_main(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        (tmp_project_root / "config" / "main.yaml").write_text(
            yaml.safe_dump({"icd_version": "2025-yaml-override"}, allow_unicode=True),
            encoding="utf-8",
        )
        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load()
        assert result.config.icd_version == "2025-yaml-override"
        assert result.provenance["icd_version"].source == ConfigSource.YAML_MAIN


# ---------------------------------------------------------------------------
# ConfigLoader.load - 优先级测试
# ---------------------------------------------------------------------------


class TestConfigLoaderPriority:
    def test_priority_cli_over_env(
        self, tmp_project_root: Path, tmp_config_dir: Path, monkeypatch
    ):

        monkeypatch.setenv("HOSPITAL_NAME", "from-env")
        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load(cli_overrides={"hospital_name": "from-cli"})
        assert result.config.hospital_name == "from-cli"
        assert result.provenance["hospital_name"].source == ConfigSource.CLI

    def test_priority_env_over_yaml_main(
        self, tmp_project_root: Path, tmp_config_dir: Path, monkeypatch
    ):

        (tmp_project_root / "config" / "main.yaml").write_text(
            yaml.safe_dump({"hospital_name": "from-yaml"}, allow_unicode=True),
            encoding="utf-8",
        )
        monkeypatch.setenv("HOSPITAL_NAME", "from-env")
        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load()
        assert result.config.hospital_name == "from-env"
        assert result.provenance["hospital_name"].source == ConfigSource.ENV

    def test_priority_yaml_main_over_default(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        (tmp_project_root / "config" / "main.yaml").write_text(
            yaml.safe_dump({"hospital_name": "from-yaml"}, allow_unicode=True),
            encoding="utf-8",
        )
        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load()
        assert result.config.hospital_name == "from-yaml"
        assert result.provenance["hospital_name"].source == ConfigSource.YAML_MAIN

    def test_priority_vendor_yaml_over_default(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        # 默认 vendor yaml 存在,应该被加载
        result = loader.load()
        assert result.config.vendor == "default"
        assert result.provenance["vendor"].source == ConfigSource.VENDOR_YAML

    def test_priority_full_chain(self, tmp_project_root: Path, tmp_config_dir: Path, monkeypatch):

        # dict yaml: 2024-icd10
        # yaml main: 无 icd_version
        # env: 无
        # cli: 显式 2025-cli
        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load(cli_overrides={"icd_version": "2025-cli"})
        assert result.config.icd_version == "2025-cli"
        assert result.provenance["icd_version"].source == ConfigSource.CLI


# ---------------------------------------------------------------------------
# ConfigLoader.load - vendor YAML fallback
# ---------------------------------------------------------------------------


class TestVendorFallback:
    def test_missing_vendor_yaml_falls_back_to_default(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        # 删除 vendor_a yaml
        (tmp_project_root / "config" / "his_vendor_a.yaml").unlink()
        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load(vendor="a")
        # CLI vendor="a" 是用户显式选择;YAML 缺失时保留 "a"(CLI 优先),
        # 但 raw 内容回退到 default yaml;诊断信息记录 warning
        assert result.config.vendor == "a"
        assert any("回退" in w for w in result.diagnostics.warnings)
        # raw 字段应包含 default yaml 的内容(带 _resolved_vendor=default 标记)
        assert result.config.raw.get("_resolved_vendor") == "default"

    def test_missing_default_yaml_no_warning_fallback(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        (tmp_project_root / "config" / "his_vendor_default.yaml").unlink()
        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load(vendor="default")
        # 即使没有 yaml,仍能加载(空 vendor dict)
        assert isinstance(result.config, ReconConfig)


# ---------------------------------------------------------------------------
# ConfigLoader - provenance 记录
# ---------------------------------------------------------------------------


class TestProvenance:
    def test_provenance_keys_present(self, tmp_project_root: Path, tmp_config_dir: Path):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load()
        for f in (
            "vendor",
            "offline_mode",
            "icd_version",
            "icd9cm3_version",
            "medicare_catalog_version",
            "model_name",
            "hospital_name",
            "medical_insurance_office",
            "api_key",
            "profile",
        ):
            assert f in result.provenance
            assert isinstance(result.provenance[f], ConfigProvenance)

    def test_provenance_to_dict(self):
        prov = ConfigProvenance(value="x", source=ConfigSource.CLI, location="cli:foo")
        d = prov.to_dict()
        assert d == {"value": "x", "source": "cli", "location": "cli:foo"}

    def test_api_key_value_masked(self, tmp_project_root: Path, tmp_config_dir: Path, monkeypatch):

        monkeypatch.setenv("API_KEY", "sk-test-1234567890")
        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load()
        # 实际 config 中保留 key
        assert result.config.api_key == "sk-test-1234567890"
        # provenance 中 mask
        assert result.provenance["api_key"].value == "***SET***"

    def test_loaded_files_tracked(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load(vendor="a")
        loaded = result.diagnostics.loaded_files
        # main.yaml + 3 dict + vendor_a = 5 个文件
        assert len(loaded) == 5
        assert any("main.yaml" in f for f in loaded)
        assert any("icd10.yaml" in f for f in loaded)
        assert any("his_vendor_a.yaml" in f for f in loaded)


# ---------------------------------------------------------------------------
# ConfigLoader - .env 文件加载
# ---------------------------------------------------------------------------


class TestEnvLoading:
    def test_explicit_env_path(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        env_file = tmp_project_root / ".env.test"
        env_file.write_text(
            "HOSPITAL_NAME=Test Hospital\nOFFLINE_MODE=false\n",
            encoding="utf-8",
        )
        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load(env_path=env_file)
        assert result.config.hospital_name == "Test Hospital"
        assert result.config.offline_mode is False
        assert result.provenance["hospital_name"].source == ConfigSource.ENV

    def test_dotenv_in_project_root(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        env_file = tmp_project_root / ".env"
        env_file.write_text("HOSPITAL_NAME=Auto Loaded\n", encoding="utf-8")
        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load()
        assert result.config.hospital_name == "Auto Loaded"


# ---------------------------------------------------------------------------
# ConfigLoader - 诊断输出
# ---------------------------------------------------------------------------


class TestDiagnose:
    def test_diagnose_returns_string(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load()
        diag_str = loader.diagnose(result)
        assert isinstance(diag_str, str)
        assert "config_dir" in diag_str
        assert "loaded_files" in diag_str
        assert "provenance" in diag_str

    def test_diagnose_includes_warnings(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load(offline=False)  # 触发 api_key 警告
        diag_str = loader.diagnose(result)
        assert "warnings" in diag_str or "warning" in diag_str.lower()


# ---------------------------------------------------------------------------
# ConfigLoader - 热加载
# ---------------------------------------------------------------------------


class TestHotReload:
    def test_has_changes_no_change(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        loader.load()
        assert loader.has_changes() is False

    def test_has_changes_after_file_modify(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        loader.load()
        # 模拟 mtime 变化
        main_yaml = tmp_project_root / "config" / "main.yaml"
        new_content = yaml.safe_dump(
            {"offline_mode": False, "model_name": "updated"}, allow_unicode=True
        )
        main_yaml.write_text(new_content, encoding="utf-8")
        # 更新 mtime(确保不同)
        import time

        time.sleep(0.05)
        main_yaml.touch()
        assert loader.has_changes() is True

    def test_reload_returns_new_result(
        self, tmp_project_root: Path, tmp_config_dir: Path, monkeypatch
    ):
        # 清空可能干扰 MODEL_NAME / offline 等字段的进程 env(避免外部
        # 注入如 make test 时的 OFFLINE_MODE=true / MODEL_NAME=... 抢占 YAML)
        for k in KNOWN_ENV_KEYS:
            monkeypatch.delenv(k, raising=False)

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result1 = loader.load()
        # 修改文件
        (tmp_project_root / "config" / "main.yaml").write_text(
            yaml.safe_dump({"model_name": "claude-opus-4-8"}, allow_unicode=True),
            encoding="utf-8",
        )
        result2 = loader.reload()
        assert result2.config.model_name == "claude-opus-4-8"
        # result1 / result2 是不同实例
        assert result1 is not result2


# ---------------------------------------------------------------------------
# ConfigLoader - cli_overrides 与 env_overrides
# ---------------------------------------------------------------------------


class TestCliOverrides:
    def test_cli_overrides_vendor(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load(cli_overrides={"vendor": "b"})
        assert result.config.vendor == "b"

    def test_cli_overrides_profile(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load(cli_overrides={"profile": "prod"})
        assert result.config.profile == "prod"

    def test_explicit_vendor_arg_takes_precedence(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        # vendor="a" 显式覆盖 cli_overrides 中的 vendor="b"
        result = loader.load(vendor="a", cli_overrides={"vendor": "b"})
        assert result.config.vendor == "a"


# ---------------------------------------------------------------------------
# ReconConfig 方法
# ---------------------------------------------------------------------------


class TestReconConfigMethods:
    def test_vendor_yaml_method(self):
        cfg = ReconConfig(vendor="a")
        assert cfg.vendor_yaml() == "his_vendor_a.yaml"

    def test_vendor_yaml_method_default(self):
        cfg = ReconConfig(vendor="default")
        assert cfg.vendor_yaml() == "his_vendor_default.yaml"

    def test_vendor_yaml_method_invalid(self):
        cfg = ReconConfig(vendor="invalid")
        assert cfg.vendor_yaml() == "his_vendor_default.yaml"

    def test_to_dict(self):
        cfg = ReconConfig(vendor="a", offline_mode=True, api_key="secret")
        d = cfg.to_dict()
        assert d["vendor"] == "a"
        assert d["offline_mode"] is True
        assert d["api_key_set"] is True
        assert d["vendor_yaml"] == "his_vendor_a.yaml"

    def test_to_dict_no_api_key(self):
        cfg = ReconConfig(api_key="")
        d = cfg.to_dict()
        assert d["api_key_set"] is False


# ---------------------------------------------------------------------------
# LoadResult.to_dict
# ---------------------------------------------------------------------------


class TestLoadResultToDict:
    def test_to_dict_basic(self, tmp_project_root: Path, tmp_config_dir: Path):

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load()
        d = result.to_dict()
        assert "config" in d
        assert "provenance" in d
        assert "loaded_files" in d
        assert "missing_files" in d
        assert "warnings" in d


# ---------------------------------------------------------------------------
# ConfigDiagnostics
# ---------------------------------------------------------------------------


class TestConfigDiagnostics:
    def test_to_dict_empty(self):
        diag = ConfigDiagnostics()
        d = diag.to_dict()
        assert d == {
            "provenance": {},
            "loaded_files": [],
            "missing_files": [],
            "warnings": [],
            "mtimes": {},
        }


# ---------------------------------------------------------------------------
# load_config 便捷函数
# ---------------------------------------------------------------------------


class TestLoadConfigFunction:
    def test_load_config_default(self, tmp_project_root: Path, tmp_config_dir: Path):

        cfg = load_config(
            vendor="default",
            project_root=tmp_project_root,
        )
        assert isinstance(cfg, ReconConfig)
        assert cfg.vendor == "default"

    def test_load_config_with_vendor(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        cfg = load_config(vendor="a", project_root=tmp_project_root)
        assert cfg.vendor == "a"

    def test_load_config_invalid_vendor(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        cfg = load_config(vendor="x", project_root=tmp_project_root)
        assert cfg.vendor == "default"

    def test_load_config_env_overrides(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        cfg = load_config(
            vendor="default",
            project_root=tmp_project_root,
            env_overrides={"HOSPITAL_NAME": "Overridden"},
        )
        assert cfg.hospital_name == "Overridden"

    def test_load_config_offline_explicit(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):

        cfg = load_config(
            vendor="default",
            project_root=tmp_project_root,
            offline=True,
        )
        assert cfg.offline_mode is True


# ---------------------------------------------------------------------------
# 主包导入可达性
# ---------------------------------------------------------------------------


class TestModuleExports:
    def test_import_from_cli_package(self):
        from discharge_tri_reconcile.cli import ConfigLoader, ReconConfig, load_config

        assert ConfigLoader is not None
        assert ReconConfig is not None
        assert load_config is not None

    def test_import_specific_symbols(self):
        from discharge_tri_reconcile.cli import (
            ConfigProvenance,
            ConfigSource,
            ConfigDiagnostics,
            LoadResult,
            MAIN_YAML_FILENAME,
            VENDOR_YAML_FILES,
        )

        assert ConfigProvenance is not None
        assert ConfigSource is not None
        assert ConfigSource.CLI.value == "cli"
        assert ConfigDiagnostics is not None
        assert LoadResult is not None
        assert MAIN_YAML_FILENAME == "main.yaml"
        assert "a" in VENDOR_YAML_FILES


# ---------------------------------------------------------------------------
# 端到端集成测试
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_full_pipeline_load(
        self, tmp_project_root: Path, tmp_config_dir: Path, monkeypatch
    ):
        """端到端:加载完整配置并验证所有字段 + provenance."""

        # 模拟 .env
        env_file = tmp_project_root / ".env"
        env_file.write_text(
            "HOSPITAL_NAME=端到端测试医院\n"
            "MEDICAL_INSURANCE_OFFICE=测试医保办\n"
            "API_KEY=test-api-key\n",
            encoding="utf-8",
        )
        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load(
            vendor="b",
            offline=False,
            cli_overrides={"profile": "e2e"},
        )
        # 校验字段
        cfg = result.config
        assert cfg.vendor == "b"
        assert cfg.offline_mode is False
        assert cfg.hospital_name == "端到端测试医院"
        assert cfg.medical_insurance_office == "测试医保办"
        assert cfg.api_key == "test-api-key"
        assert cfg.profile == "e2e"
        # 校验字典版本(从 yaml)
        assert cfg.icd_version == "2024-icd10"
        assert cfg.icd9cm3_version == "2024-icd9cm3"
        assert cfg.medicare_catalog_version == "2024-medicare"
        # 校验 provenance
        assert result.provenance["vendor"].source == ConfigSource.CLI
        assert result.provenance["offline_mode"].source == ConfigSource.CLI
        assert result.provenance["hospital_name"].source == ConfigSource.ENV
        assert result.provenance["api_key"].source == ConfigSource.ENV
        assert result.provenance["profile"].source == ConfigSource.CLI
        assert result.provenance["icd_version"].source == ConfigSource.DICT_YAML

    def test_warnings_for_online_no_api_key(
        self, tmp_project_root: Path, tmp_config_dir: Path
    ):
        """online 模式但无 api_key 时应有警告."""

        loader = ConfigLoader(config_dir="config", project_root=tmp_project_root)
        result = loader.load(offline=False)
        assert any("api_key" in w.lower() for w in result.diagnostics.warnings)

    def test_real_project_config_loads(self):
        """真实项目 config 目录加载(兼容性测试)."""
        real_config = PROJECT_ROOT / "config"
        if not real_config.exists():
            pytest.skip("真实项目 config 目录不存在")
        loader = ConfigLoader(config_dir=str(real_config))
        result = loader.load(vendor="default")
        assert isinstance(result.config, ReconConfig)
        # 真实字典版本应能读到
        assert result.config.icd_version != ""