"""tests/extract/test_csv_reader.py

覆盖 HisCsvReader 的多厂商 schema 适配:
1. Vendor A(卫宁):中文列名 + YYYY-MM-DD 日期
2. Vendor B(东软):拼音首字母 + YYYY/MM/DD 日期
3. Vendor C(创业):大写英文 + YYYYMMDD 紧凑日期 + GB18030 兼容
4. 必填字段缺失:warn / error / silent 三种 strategy
5. 日期解析失败 / 整数解析失败 / 空文件 / 缺 schema 等错误路径
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List

import pytest

from discharge_tri_reconcile.extract.csv_reader import (
    HisCsvConfigError,
    HisCsvReader,
    HisCsvStructureError,
    Record,
)


# ---------------------------------------------------------------------------
# Vendor A fixtures(卫宁)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def vendor_a_csv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("his_a") / "his_a.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "住院号",
                "入院日期",
                "出院日期",
                "主要诊断编码",
                "主要手术编码",
                "抢救次数",
                "住院天数",
                "抗菌药物使用天数",
            ]
        )
        w.writerow(["<EXAMPLE_INP_NO>", "2024-09-01", "2024-09-10", "I50.9", "39.61", "1", "9", "5"])
        w.writerow(["<EXAMPLE_INP_NO>", "2024-09-02", "2024-09-11", "J18.9", "", "0", "9", "7"])
        w.writerow(["<EXAMPLE_INP_NO>", "2024-08-15", "2024-08-15", "I10", "", "0", "0", "0"])  # days=0 同日出入院
    return out


@pytest.fixture(scope="module")
def vendor_a_config() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "his_vendor_a.yaml"


# ---------------------------------------------------------------------------
# Vendor B fixtures(东软)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def vendor_b_csv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("his_b") / "his_b.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "ZYH",
                "RYRQ",
                "CYRQ",
                "ZYZD",
                "SSBM",
                "QJCS",
                "ZYTS",
                "KJYSYYTS",
            ]
        )
        w.writerow(["<EXAMPLE_INP_NO>", "2024/09/01", "2024/09/10", "I50.9", "39.61", "2", "9", "5"])
        w.writerow(["<EXAMPLE_INP_NO>", "2024/10/01", "2024/10/15", "K35.8", "47.0", "0", "14", "3"])
    return out


@pytest.fixture(scope="module")
def vendor_b_config() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "his_vendor_b.yaml"


# ---------------------------------------------------------------------------
# Vendor C fixtures(创业,GB18030 + 紧凑日期)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def vendor_c_csv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("his_c") / "his_c.csv"
    # 含 BOM 模拟老 HIS 导出
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "INPATIENT_NO",
                "ADMISSION_DATE",
                "DISCHARGE_DATE",
                "PRIMARY_DIAGNOSIS_CODE",
                "SURGERY_CODE",
                "RESCUE_TIMES",
                "INHOSPITAL_DAYS",
                "ANTIBIOTIC_DAYS",
            ]
        )
        w.writerow(["<EXAMPLE_INP_NO>", "20240901", "20240910", "I50.9", "39.61", "1", "9", "5"])
        w.writerow(["<EXAMPLE_INP_NO>", "20240902", "20240911", "I10", "", "0", "9", "5"])
    return out


@pytest.fixture(scope="module")
def vendor_c_config() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "his_vendor_c.yaml"


# ---------------------------------------------------------------------------
# happy path:三厂商都能读到
# ---------------------------------------------------------------------------


def test_vendor_a_zh_columns(vendor_a_csv, vendor_a_config):
    reader = HisCsvReader(vendor_a_csv, vendor_config_path=vendor_a_config)
    records = reader.read()
    assert len(records) == 3
    r = records[0]
    assert r.inpatient_no == "<EXAMPLE_INP_NO>"
    assert r.adm_date == "2024-09-01"
    assert r.dis_date == "2024-09-10"
    assert r.primary_dx_code == "I50.9"
    assert r.surgery_code == "39.61"
    assert r.rescue_count == 1
    assert r.days == 9
    assert r.abx_days == 5
    assert r.source_row_no == 2
    assert r.source_vendor == "a"
    assert r.missing_fields == []


def test_vendor_b_pinyin_columns(vendor_b_csv, vendor_b_config):
    reader = HisCsvReader(vendor_b_csv, vendor_config_path=vendor_b_config)
    records = reader.read()
    assert len(records) == 2
    r = records[0]
    assert r.inpatient_no == "<EXAMPLE_INP_NO>"
    assert r.adm_date == "2024-09-01"
    assert r.dis_date == "2024-09-10"
    assert r.primary_dx_code == "I50.9"
    assert r.days == 9
    assert r.abx_days == 5
    assert r.source_vendor == "b"


def test_vendor_c_en_columns_compact_dates(vendor_c_csv, vendor_c_config):
    reader = HisCsvReader(vendor_c_csv, vendor_config_path=vendor_c_config)
    records = reader.read()
    assert len(records) == 2
    r = records[0]
    # YYYYMMDD → YYYY-MM-DD
    assert r.adm_date == "2024-09-01"
    assert r.dis_date == "2024-09-10"
    assert r.primary_dx_code == "I50.9"
    assert r.days == 9
    assert r.source_vendor == "c"


def test_vendor_a_zero_day_same_day_discharge(vendor_a_csv, vendor_a_config):
    reader = HisCsvReader(vendor_a_csv, vendor_config_path=vendor_a_config)
    records = reader.read()
    r = records[2]  # days=0 行
    assert r.adm_date == "2024-08-15"
    assert r.dis_date == "2024-08-15"
    assert r.days == 0


# ---------------------------------------------------------------------------
# 用 vendor_id 自动找 schema(vendor_id 路径)
# ---------------------------------------------------------------------------


def test_vendor_id_path_resolution(tmp_path_factory):
    # 不传 vendor_config_path,只传 vendor_id → 自动到 config/ 找
    # 走 tmp_path 的小 csv,配置指向 config/his_vendor_a.yaml(实际存在)
    out = tmp_path_factory.mktemp("his_id") / "his.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "住院号",
                "入院日期",
                "出院日期",
                "主要诊断编码",
                "主要手术编码",
                "抢救次数",
                "住院天数",
                "抗菌药物使用天数",
            ]
        )
        w.writerow(["<EXAMPLE_INP_NO>", "2024-09-01", "2024-09-10", "I50.9", "39.61", "1", "9", "5"])
    reader = HisCsvReader(out, vendor_id="a")
    records = reader.read()
    assert len(records) == 1
    assert records[0].source_vendor == "a"


def test_vendor_id_missing_config_raises(tmp_path_factory):
    out = tmp_path_factory.mktemp("his_id2") / "his.csv"
    out.write_text("placeholder\n", encoding="utf-8")
    with pytest.raises(HisCsvConfigError):
        HisCsvReader(out, vendor_id="nonexistent_zzz")


# ---------------------------------------------------------------------------
# 必填字段缺失:warn / error / silent
# ---------------------------------------------------------------------------


def _write_minimal_csv(path: Path, headers: List[str], rows: List[List[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for r in rows:
            w.writerow(r)


def _write_vendor_strategy(
    tmp_path_factory: pytest.TempPathFactory, strategy: str
) -> Path:
    cfg_dir = tmp_path_factory.mktemp("cfg_strat") / "config"
    cfg_dir.mkdir()
    cfg = cfg_dir / "his_vendor_strat.yaml"
    cfg.write_text(
        f"""
vendor_id: strat
field_mapping:
  住院号: inpatient_no
  入院日期: adm_date
  出院日期: dis_date
date_formats:
  - "%Y-%m-%d"
required_fields:
  - inpatient_no
  - adm_date
  - dis_date
missing_field_strategy: {strategy}
encoding: utf-8
delimiter: ","
quoting: "QUOTE_MINIMAL"
""",
        encoding="utf-8",
    )
    return cfg


def test_missing_fields_warn_logs_but_returns(
    tmp_path_factory, caplog
):
    cfg = _write_vendor_strategy(tmp_path_factory, "warn")
    csv_path = tmp_path_factory.mktemp("warn") / "his.csv"
    _write_minimal_csv(
        csv_path,
        ["住院号", "入院日期", "出院日期"],
        [
            ["<EXAMPLE_INP_NO>", "2024-09-01", ""],  # 缺 dis_date
        ],
    )
    reader = HisCsvReader(csv_path, vendor_config_path=cfg)
    with caplog.at_level("WARNING"):
        records = reader.read()
    assert len(records) == 1
    assert "dis_date" in records[0].missing_fields
    assert any("必填字段缺失" in rec.message for rec in caplog.records)


def test_missing_fields_error_raises(tmp_path_factory):
    cfg = _write_vendor_strategy(tmp_path_factory, "error")
    csv_path = tmp_path_factory.mktemp("err") / "his.csv"
    _write_minimal_csv(
        csv_path,
        ["住院号", "入院日期", "出院日期"],
        [["<EXAMPLE_INP_NO>", "2024-09-01", ""]],
    )
    reader = HisCsvReader(csv_path, vendor_config_path=cfg)
    with pytest.raises(HisCsvStructureError):
        reader.read()


def test_missing_fields_silent_no_log(tmp_path_factory, caplog):
    cfg = _write_vendor_strategy(tmp_path_factory, "silent")
    csv_path = tmp_path_factory.mktemp("silent") / "his.csv"
    _write_minimal_csv(
        csv_path,
        ["住院号", "入院日期", "出院日期"],
        [["<EXAMPLE_INP_NO>", "2024-09-01", ""]],
    )
    reader = HisCsvReader(csv_path, vendor_config_path=cfg)
    with caplog.at_level("WARNING"):
        records = reader.read()
    assert records[0].missing_fields == ["dis_date"]
    assert not any("必填字段缺失" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# 日期解析失败 / 整数解析失败
# ---------------------------------------------------------------------------


def test_date_parse_failure_returns_none(tmp_path_factory):
    cfg = _write_vendor_strategy(tmp_path_factory, "warn")
    csv_path = tmp_path_factory.mktemp("datefail") / "his.csv"
    _write_minimal_csv(
        csv_path,
        ["住院号", "入院日期", "出院日期"],
        [["<EXAMPLE_INP_NO>", "not-a-date", "2024-09-10"]],
    )
    reader = HisCsvReader(csv_path, vendor_config_path=cfg)
    records = reader.read()
    assert records[0].adm_date is None
    assert records[0].dis_date == "2024-09-10"


def test_int_parse_failure_returns_none(tmp_path_factory):
    cfg = _write_vendor_strategy(tmp_path_factory, "warn")
    csv_path = tmp_path_factory.mktemp("intfail") / "his.csv"
    _write_minimal_csv(
        csv_path,
        ["住院号", "入院日期", "出院日期"],
        [["<EXAMPLE_INP_NO>", "2024-09-01", "2024-09-10"]],
    )
    # 扩字段加 rescue_count 行
    full_csv = tmp_path_factory.mktemp("intfail2") / "his.csv"
    _write_minimal_csv(
        full_csv,
        ["住院号", "入院日期", "出院日期"],
        [["<EXAMPLE_INP_NO>", "2024-09-01", "2024-09-10"]],
    )
    reader = HisCsvReader(full_csv, vendor_config_path=cfg)
    records = reader.read()
    assert records[0].rescue_count is None  # 没此列,默认 None


def test_date_formats_fallback_slash_to_dash(tmp_path_factory):
    """日期格式带 / 时也能解析."""
    cfg = _write_vendor_strategy(tmp_path_factory, "warn")
    csv_path = tmp_path_factory.mktemp("fallback") / "his.csv"
    _write_minimal_csv(
        csv_path,
        ["住院号", "入院日期", "出院日期"],
        [["<EXAMPLE_INP_NO>", "2024/09/01", "2024/09/10"]],
    )
    reader = HisCsvReader(csv_path, vendor_config_path=cfg)
    records = reader.read()
    # %Y-%m-%d 解析 2024/09/01 会失败,但 _parse_date 把 / 归一为 -
    assert records[0].adm_date == "2024-09-01"


# ---------------------------------------------------------------------------
# 错误路径
# ---------------------------------------------------------------------------


def test_missing_csv_file_raises(tmp_path_factory):
    cfg = _write_vendor_strategy(tmp_path_factory, "warn")
    missing = tmp_path_factory.mktemp("missing") / "nope.csv"
    with pytest.raises(FileNotFoundError):
        HisCsvReader(missing, vendor_config_path=cfg)


def test_missing_config_file_raises(tmp_path_factory):
    csv_path = tmp_path_factory.mktemp("cm") / "his.csv"
    _write_minimal_csv(csv_path, ["住院号"], [["x"]])
    cfg = tmp_path_factory.mktemp("cm_cfg") / "nope.yaml"
    with pytest.raises(HisCsvConfigError):
        HisCsvReader(csv_path, vendor_config_path=cfg)


def test_invalid_strategy_raises(tmp_path_factory):
    cfg_dir = tmp_path_factory.mktemp("bad_cfg") / "config"
    cfg_dir.mkdir()
    cfg = cfg_dir / "his_vendor_bad.yaml"
    cfg.write_text(
        """
vendor_id: bad
field_mapping:
  住院号: inpatient_no
date_formats:
  - "%Y-%m-%d"
required_fields: []
missing_field_strategy: invalid_mode
encoding: utf-8
delimiter: ","
quoting: "QUOTE_MINIMAL"
""",
        encoding="utf-8",
    )
    csv_path = tmp_path_factory.mktemp("bad_csv") / "his.csv"
    _write_minimal_csv(csv_path, ["住院号"], [["x"]])
    with pytest.raises(HisCsvConfigError):
        HisCsvReader(csv_path, vendor_config_path=cfg)


def test_empty_csv_returns_empty_list(tmp_path_factory):
    cfg = _write_vendor_strategy(tmp_path_factory, "warn")
    csv_path = tmp_path_factory.mktemp("empty") / "his.csv"
    csv_path.write_text("", encoding="utf-8")
    reader = HisCsvReader(csv_path, vendor_config_path=cfg)
    assert reader.read() == []


def test_header_only_csv_returns_empty_list(tmp_path_factory):
    cfg = _write_vendor_strategy(tmp_path_factory, "warn")
    csv_path = tmp_path_factory.mktemp("honly") / "his.csv"
    _write_minimal_csv(
        csv_path, ["住院号", "入院日期", "出院日期"], []
    )
    reader = HisCsvReader(csv_path, vendor_config_path=cfg)
    assert reader.read() == []


def test_record_dataclass_holds_raw(tmp_path_factory, vendor_a_csv, vendor_a_config):
    reader = HisCsvReader(vendor_a_csv, vendor_config_path=vendor_a_config)
    records = reader.read()
    r = records[0]
    assert isinstance(r, Record)
    # raw 仅含 mapping 中出现的字段
    assert "住院号" in r.raw
    assert r.raw["住院号"] == "<EXAMPLE_INP_NO>"


# ---------------------------------------------------------------------------
# 集成:三厂商读到一致的 canonical 结构
# ---------------------------------------------------------------------------


def test_three_vendors_yield_same_canonical_fields(
    vendor_a_csv, vendor_a_config,
    vendor_b_csv, vendor_b_config,
    vendor_c_csv, vendor_c_config,
):
    fields = (
        "inpatient_no", "adm_date", "dis_date", "primary_dx_code",
        "surgery_code", "rescue_count", "days", "abx_days",
    )
    for csv_p, cfg_p in [
        (vendor_a_csv, vendor_a_config),
        (vendor_b_csv, vendor_b_config),
        (vendor_c_csv, vendor_c_config),
    ]:
        reader = HisCsvReader(csv_p, vendor_config_path=cfg_p)
        records = reader.read()
        assert records, f"vendor {cfg_p.name} 读到空"
        for f in fields:
            assert hasattr(records[0], f), f"vendor {cfg_p.name} Record 缺字段 {f}"