"""HIS 厂商 CSV 解析器 (≥3 厂商 schema 适配).

读取 HIS 厂商结算 CSV,通过 YAML 配置 (config/his_*.yaml) 把不同厂商的
字段名/日期格式/编码/分隔符归一化为统一 ``Record`` 结构;必填字段缺失
时按 strategy (warn / error / silent) 记录,默认 warn(不抛异常)。

设计要点:
- schema 完全由 YAML 驱动,新增厂商只需新增 yaml 文件,无需改代码
- 日期解析按 date_formats 顺序尝试,全部失败标 DATE_PARSE_ERROR
- 必填字段缺失不阻断流水线,留给 M2 规则引擎标记 MISSING
- 数值字段清洗:strip + 整数优先,空字符串统一为 None
- ``source_row_no`` 用于 audit_log 回溯 CSV 来源行号
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import yaml  # PyYAML
except ImportError:  # pragma: no cover - 允许在无 PyYAML 环境降级
    yaml = None  # type: ignore[assignment]


logger = logging.getLogger(__name__)


# 默认的 schema 搜索目录(相对项目子目录)
DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"

# 缺字段时 3 种策略
MISSING_STRATEGY_WARN = "warn"
MISSING_STRATEGY_ERROR = "error"
MISSING_STRATEGY_SILENT = "silent"
_MISSING_STRATEGIES = {
    MISSING_STRATEGY_WARN,
    MISSING_STRATEGY_ERROR,
    MISSING_STRATEGY_SILENT,
}


class HisCsvConfigError(Exception):
    """HIS 厂商 yaml 配置错误(找不到 / 解析失败 / 字段缺失)."""


class HisCsvStructureError(Exception):
    """HIS CSV 文件结构错误(空文件 / 表头错乱 / 不可读)."""


@dataclass
class Record:
    """单条 HIS 记录(归一化后).

    Attributes:
        inpatient_no: 住院号(主键)
        adm_date: 入院日期(str, 原始格式归一为 ``YYYY-MM-DD``;失败时为 ``None``)
        dis_date: 出院日期
        primary_dx_code: 主要诊断编码(ICD-10)
        surgery_code: 主要手术编码(ICD-9-CM-3)
        rescue_count: 抢救次数(int)
        days: 住院天数(int)
        abx_days: 抗菌药使用天数(int)
        source_row_no: 所在 CSV 行号(1-based,不含表头)
        source_vendor: 厂商标识(vendor_id)
        missing_fields: 本行归一化后仍为空的 canonical 字段列表
        raw: 原始行 dict(供 audit 回溯 / debug)
    """

    inpatient_no: Optional[str] = None
    adm_date: Optional[str] = None
    dis_date: Optional[str] = None
    primary_dx_code: Optional[str] = None
    surgery_code: Optional[str] = None
    rescue_count: Optional[int] = None
    days: Optional[int] = None
    abx_days: Optional[int] = None
    source_row_no: int = 0
    source_vendor: str = ""
    missing_fields: List[str] = field(default_factory=list)
    raw: Dict[str, str] = field(default_factory=dict)


# canonical 字段(供 Record 直接写)
_CANONICAL_FIELDS = (
    "inpatient_no",
    "adm_date",
    "dis_date",
    "primary_dx_code",
    "surgery_code",
    "rescue_count",
    "days",
    "abx_days",
)


class HisCsvReader:
    """HIS 厂商 CSV 解析器.

    用法::

        reader = HisCsvReader(
            "samples/case_001/his.csv",
            vendor_config_path="config/his_vendor_a.yaml",
        )
        records = reader.read()
        for r in records:
            print(r.inpatient_no, r.adm_date, r.missing_fields)

    Attributes:
        path: CSV 文件路径
        vendor_config_path: YAML schema 路径;若为 None,按 vendor_id 在
            DEFAULT_CONFIG_DIR 下找 ``his_vendor_<id>.yaml``
        vendor_id: 当 vendor_config_path 为 None 时使用的厂商标识
        config: 已加载的 schema 配置字典(供上层扩展 / debug)
    """

    def __init__(
        self,
        path: str | Path,
        vendor_config_path: Optional[str | Path] = None,
        vendor_id: Optional[str] = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"HIS CSV 文件不存在: {self.path}")
        if vendor_config_path is None:
            if not vendor_id:
                raise HisCsvConfigError(
                    "HisCsvReader 必须提供 vendor_config_path 或 vendor_id"
                )
            vendor_config_path = DEFAULT_CONFIG_DIR / f"his_vendor_{vendor_id}.yaml"
        self.vendor_config_path = Path(vendor_config_path)
        if not self.vendor_config_path.exists():
            raise HisCsvConfigError(
                f"HIS 厂商 schema 不存在: {self.vendor_config_path}"
            )
        self.config = self._load_vendor_config()
        self._validate_config()

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def read(self) -> List[Record]:
        """读取并归一化全部行.

        Returns:
            List[Record],逐行归一化结果;空文件返回 [];每行均包含
            ``source_row_no`` / ``missing_fields`` 供 M2 规则引擎回溯。
        """
        encoding = self.config.get("encoding", "utf-8")
        delimiter = self.config.get("delimiter", ",")
        quoting = self._resolve_quoting(self.config.get("quoting", "QUOTE_MINIMAL"))

        try:
            with self.path.open("r", encoding=encoding, newline="") as f:
                reader = csv.reader(f, delimiter=delimiter, quoting=quoting)
                rows = [row for row in reader]
        except UnicodeDecodeError as exc:
            raise HisCsvStructureError(
                f"HIS CSV 解码失败,encoding={encoding!r}: {exc}"
            ) from exc
        except csv.Error as exc:
            raise HisCsvStructureError(f"HIS CSV 结构错误: {exc}") from exc

        if not rows:
            return []

        # header(可能跳过前 N 行,但默认 0)
        header_row_idx = int(self.config.get("header_row", 0))
        if header_row_idx >= len(rows):
            raise HisCsvStructureError(
                f"header_row={header_row_idx} 超出文件行数 {len(rows)}"
            )
        headers = [h.strip() for h in rows[header_row_idx]]
        data_rows = rows[header_row_idx + 1 :]

        mapping: Dict[str, str] = self.config.get("field_mapping") or {}
        if not mapping:
            raise HisCsvConfigError(
                f"HIS 厂商 schema 缺少 field_mapping: {self.vendor_config_path}"
            )

        records: List[Record] = []
        for offset, raw_row in enumerate(data_rows, start=1):
            row_no = header_row_idx + offset + 1  # 1-based, 含表头
            record = self._normalize_row(raw_row, headers, mapping, row_no)
            records.append(record)
        return records

    # ------------------------------------------------------------------
    # 内部:配置加载与校验
    # ------------------------------------------------------------------

    def _load_vendor_config(self) -> Dict[str, Any]:
        if yaml is None:  # pragma: no cover - 显式提示
            raise HisCsvConfigError(
                "PyYAML 未安装,无法加载 HIS 厂商 schema;请安装 pyyaml"
            )
        try:
            with self.vendor_config_path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise HisCsvConfigError(
                f"YAML 解析失败 {self.vendor_config_path}: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise HisCsvConfigError(
                f"HIS schema 顶层必须是 mapping: {self.vendor_config_path}"
            )
        return data

    def _validate_config(self) -> None:
        missing_top = [k for k in ("field_mapping", "date_formats") if k not in self.config]
        if missing_top:
            raise HisCsvConfigError(
                f"HIS schema 缺少必要字段: {missing_top} "
                f"in {self.vendor_config_path}"
            )
        strategy = self.config.get("missing_field_strategy", MISSING_STRATEGY_WARN)
        if strategy not in _MISSING_STRATEGIES:
            raise HisCsvConfigError(
                f"missing_field_strategy 非法: {strategy!r}, 应在 {_MISSING_STRATEGIES}"
            )

    @staticmethod
    def _resolve_quoting(name: str) -> int:
        return {
            "QUOTE_ALL": csv.QUOTE_ALL,
            "QUOTE_MINIMAL": csv.QUOTE_MINIMAL,
            "QUOTE_NONNUMERIC": csv.QUOTE_NONNUMERIC,
            "QUOTE_NONE": csv.QUOTE_NONE,
        }.get(name, csv.QUOTE_MINIMAL)

    # ------------------------------------------------------------------
    # 内部:行归一化
    # ------------------------------------------------------------------

    def _normalize_row(
        self,
        raw_row: List[str],
        headers: List[str],
        mapping: Dict[str, str],
        row_no: int,
    ) -> Record:
        # 把 header → value 对齐成 dict,只保留 mapping 中出现的字段
        row_dict: Dict[str, str] = {}
        # 处理 header 与行长度不一致(截断 / 填空)
        for idx, header in enumerate(headers):
            value = raw_row[idx] if idx < len(raw_row) else ""
            row_dict[header] = (value or "").strip()

        # 字段映射 → canonical
        canonical: Dict[str, Any] = {field: None for field in _CANONICAL_FIELDS}
        # 保留一份 raw(只含 mapping 中出现的字段,便于 audit)
        raw_mapped: Dict[str, str] = {}
        for source_field, target_field in mapping.items():
            value = row_dict.get(source_field, "")
            raw_mapped[source_field] = value
            if target_field in canonical:
                canonical[target_field] = self._cast_value(target_field, value)

        # 必填字段缺失判定
        required = list(self.config.get("required_fields") or [])
        missing: List[str] = []
        for req in required:
            if canonical.get(req) in (None, ""):
                missing.append(req)

        if missing:
            self._handle_missing(row_no=row_no, missing=missing, raw=row_dict)

        return Record(
            inpatient_no=canonical.get("inpatient_no"),
            adm_date=canonical.get("adm_date"),
            dis_date=canonical.get("dis_date"),
            primary_dx_code=canonical.get("primary_dx_code"),
            surgery_code=canonical.get("surgery_code"),
            rescue_count=canonical.get("rescue_count"),
            days=canonical.get("days"),
            abx_days=canonical.get("abx_days"),
            source_row_no=row_no,
            source_vendor=self.config.get("vendor_id", ""),
            missing_fields=missing,
            raw=raw_mapped,
        )

    def _cast_value(self, target_field: str, raw: str) -> Any:
        """按目标字段类型做类型转换:日期 / 整数 / 字符串."""
        if raw is None or raw == "":
            return None
        if target_field in ("adm_date", "dis_date"):
            return self._parse_date(raw)
        if target_field in ("rescue_count", "days", "abx_days"):
            return self._parse_int(raw)
        # 其他:字符串(ICD 编码 / 住院号)
        return raw.strip()

    def _parse_date(self, raw: str) -> Optional[str]:
        """按 date_formats 顺序尝试解析;成功返回 ``YYYY-MM-DD``,失败 None."""
        text = raw.strip()
        if not text:
            return None
        formats: List[str] = list(self.config.get("date_formats") or [])
        # datetime.strptime 不支持所有字符串,加一道常见容错:把 '/' '-' '.' 视为等价分隔
        normalized = text.replace("/", "-").replace(".", "-")
        for fmt in formats:
            try:
                from datetime import datetime

                return datetime.strptime(normalized, fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue
        # 兜底:形如 20240901 → 也尝试
        try:
            from datetime import datetime

            if len(text) == 8 and text.isdigit():
                return datetime.strptime(text, "%Y%m%d").strftime("%Y-%m-%d")
        except ValueError:
            pass
        logger.warning("HIS 日期解析失败: %r (formats=%s)", raw, formats)
        return None

    @staticmethod
    def _parse_int(raw: str) -> Optional[int]:
        text = (raw or "").strip()
        if not text:
            return None
        # 处理 "1.0" / "2,000" / 全角数字
        text = text.replace(",", "").replace("，", "").replace(" ", "")
        try:
            return int(float(text))
        except ValueError:
            logger.warning("HIS 整数解析失败: %r", raw)
            return None

    def _handle_missing(
        self,
        row_no: int,
        missing: List[str],
        raw: Dict[str, str],
    ) -> None:
        strategy = self.config.get(
            "missing_field_strategy", MISSING_STRATEGY_WARN
        )
        if strategy == MISSING_STRATEGY_WARN:
            logger.warning(
                "HIS CSV 行 %d 必填字段缺失: %s (raw=%s)",
                row_no,
                missing,
                raw,
            )
        elif strategy == MISSING_STRATEGY_ERROR:
            raise HisCsvStructureError(
                f"HIS CSV 行 {row_no} 必填字段缺失: {missing}"
            )
        # silent:不做事,留给上层规则引擎标 MISSING


__all__ = [
    "HisCsvReader",
    "HisCsvConfigError",
    "HisCsvStructureError",
    "Record",
    "MISSING_STRATEGY_WARN",
    "MISSING_STRATEGY_ERROR",
    "MISSING_STRATEGY_SILENT",
    "DEFAULT_CONFIG_DIR",
]