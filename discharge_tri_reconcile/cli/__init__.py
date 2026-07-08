"""M4: click CLI + config loader."""

from .config_loader import ReconConfig as _BaseReconConfig, load_config as _base_load_config
from .config_loader_depth import (
    CONFIG_LOADER_DEPTH_VERSION,
    ConfigDiagnostics,
    ConfigLoader,
    ConfigLoaderError,
    ConfigProvenance,
    ConfigSchemaError,
    ConfigSource,
    DICT_YAML_FILES,
    KNOWN_ENV_KEYS,
    MAIN_YAML_FILENAME,
    ReconConfig,
    VENDOR_YAML_FILES,
    LoadResult,
    load_config,
    validate_config,
    validate_vendor,
)
from .reconcile_cmd import EXIT_DATA_MISSING, EXIT_ERROR, EXIT_HAS_DIFF, EXIT_OK, main

__version__ = CONFIG_LOADER_DEPTH_VERSION

__all__ = [
    "main",
    # 基础 config_loader 兼容导出
    "_BaseReconConfig",
    "_base_load_config",
    # 深度化 config_loader_depth 导出
    "CONFIG_LOADER_DEPTH_VERSION",
    "ConfigLoader",
    "ConfigLoaderError",
    "ConfigSchemaError",
    "ConfigSource",
    "ConfigProvenance",
    "ConfigDiagnostics",
    "LoadResult",
    "ReconConfig",
    "VENDOR_YAML_FILES",
    "DICT_YAML_FILES",
    "MAIN_YAML_FILENAME",
    "KNOWN_ENV_KEYS",
    "load_config",
    "validate_config",
    "validate_vendor",
    # CLI 退出码
    "EXIT_OK",
    "EXIT_HAS_DIFF",
    "EXIT_DATA_MISSING",
    "EXIT_ERROR",
]