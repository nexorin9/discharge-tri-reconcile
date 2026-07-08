"""M2-9 差异类型分布 Top-K 报告(stats_topk.py)单测.

覆盖:
    - by_field_top: 降序 / k 截断 / ratio / examples 上限
    - by_diff_type_top: 含 CALIBER 子类 / k 截断 / 零值不出现
    - by_source_missing: 三源识别 / 多种 key 命名 / None 兜底 / 单值包裹不计入
    - render_ascii_bar: 空数据 / 单条 / 多条 / width 边界 / 全 0
    - render_summary_line_topk: 字段 / 类型 / missing 三段拼接
    - export_diff_stats: JSON 落盘 / 父目录自动建 / encoding 正确
    - DiffStatsTopK.__post_init__: 自动聚合 base_stats
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from discharge_tri_reconcile.reconcile.diff_classifier import (
    ALL_DIFF_TYPES_INCLUDING_SUBTYPES,
    DIFF_TYPE_CALIBER_ABX,
    DIFF_TYPE_CALIBER_DX,
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_CALIBER_RESCUE,
    DIFF_TYPE_CODE_VERSION_MISMATCH,
    DIFF_TYPE_MISSING,
    DIFF_TYPE_RANGE_OVERFLOW,
    DiffRecord,
)
from discharge_tri_reconcile.reconcile.stats_topk import (
    ALL_SOURCES,
    ASCII_BAR_EMPTY,
    ASCII_BAR_FILLED,
    DiffStatsTopK,
    SOURCE_HIS,
    SOURCE_PDF,
    SOURCE_XML,
    SourceMissingStats,
    TopKEntry,
    export_diff_stats,
    render_ascii_bar,
    render_summary_line_topk,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _dr(
    field_name: str,
    diff_type: str,
    *,
    values: dict | None = None,
    severity: str = "FAIL",
    inpatient_no: str = "<EXAMPLE_INP_NO>",
    diff_id: str = "",
    rule_id: str = "R09",
) -> DiffRecord:
    """构造一条 DiffRecord 的便捷 helper."""
    return DiffRecord(
        field_name=field_name,
        diff_type=diff_type,
        inpatient_no=inpatient_no,
        diff_id=diff_id,
        rule_id=rule_id,
        severity=severity,
        reason=f"{field_name} 触发 {rule_id}",
        values=values if values is not None else {},
        expected=None,
        rule_name=f"rule_{rule_id}",
        message=f"{rule_id} triggered",
    )


@pytest.fixture
def mixed_diffs() -> list[DiffRecord]:
    """混合场景差异样例:
        - 5 条 primary_dx_code (2 CALIBER_DX, 1 CALIBER_MISMATCH, 2 RANGE_OVERFLOW)
        - 3 条 rescue_count (3 CALIBER_RESCUE)
        - 3 条 abx_days (2 CALIBER_ABX, 1 MISSING)
        - 2 条 surgery_code (2 CODE_VERSION_MISMATCH)
        - 1 条 days (1 RANGE_OVERFLOW)
        - 1 条 adm_date (1 MISSING)

    total = 15; by_field_top[primary_dx_code] = 5; by_diff_type_top[CALIBER_DX] = 2
    """
    out: list[DiffRecord] = []
    # primary_dx_code: 5
    out.append(_dr("primary_dx_code", DIFF_TYPE_CALIBER_DX, rule_id="R05"))
    out.append(_dr("primary_dx_code", DIFF_TYPE_CALIBER_DX, rule_id="R09"))
    out.append(_dr("primary_dx_code", DIFF_TYPE_CALIBER_MISMATCH, rule_id="R09"))
    out.append(_dr("primary_dx_code", DIFF_TYPE_RANGE_OVERFLOW, rule_id="R02"))
    out.append(_dr("primary_dx_code", DIFF_TYPE_RANGE_OVERFLOW, rule_id="R04"))
    # rescue_count: 3
    for _ in range(3):
        out.append(_dr("rescue_count", DIFF_TYPE_CALIBER_RESCUE, rule_id="R04"))
    # abx_days: 3
    out.append(_dr("abx_days", DIFF_TYPE_CALIBER_ABX, rule_id="R07"))
    out.append(_dr("abx_days", DIFF_TYPE_CALIBER_ABX, rule_id="R07"))
    out.append(_dr("abx_days", DIFF_TYPE_MISSING, rule_id="R10"))
    # surgery_code: 2
    out.append(_dr("surgery_code", DIFF_TYPE_CODE_VERSION_MISMATCH, rule_id="R08"))
    out.append(_dr("surgery_code", DIFF_TYPE_CODE_VERSION_MISMATCH, rule_id="R08"))
    # days: 1
    out.append(_dr("days", DIFF_TYPE_RANGE_OVERFLOW, rule_id="R02"))
    # adm_date: 1
    out.append(_dr("adm_date", DIFF_TYPE_MISSING, rule_id="R10"))
    return out


@pytest.fixture
def three_source_diffs() -> list[DiffRecord]:
    """构造含三源 values 的差异样例,用于 by_source_missing 测试.

    字段缺失分布(每条 values 含 pdf/his/xml 三 key):
        - inpatient_no: PDF 缺 / HIS 有 / XML 有 → PDF missing
        - days:         三源都有 → 0 missing
        - adm_date:     XML 缺 / PDF 有 / HIS 有 → XML missing
        - dis_date:     PDF 缺字符串("") / HIS=None / XML 有 → PDF & HIS missing
        - surgery_code: 单值包裹({"value": "x"}) → 三源都不参与 total_diffs
        - rescue_count: 旧键名 PDF → PDF 没值
    """
    return [
        # 1) PDF 缺失
        _dr(
            "inpatient_no",
            DIFF_TYPE_MISSING,
            values={"pdf_value": None, "his_value": "X1", "xml_value": "X1"},
            rule_id="R10",
        ),
        # 2) 三源都有
        _dr(
            "days",
            DIFF_TYPE_RANGE_OVERFLOW,
            values={"pdf_value": 9, "his_value": 9, "xml_value": 10},
            rule_id="R02",
        ),
        # 3) XML 缺失
        _dr(
            "adm_date",
            DIFF_TYPE_MISSING,
            values={"pdf_value": "2024-01-01", "his_value": "2024-01-01", "xml_value": None},
            rule_id="R10",
        ),
        # 4) PDF & HIS 缺失(空字符串 + None)
        _dr(
            "dis_date",
            DIFF_TYPE_MISSING,
            values={"pdf_value": "", "his_value": None, "xml_value": "2024-01-10"},
            rule_id="R10",
        ),
        # 5) 单值包裹 → 三源都不参与
        _dr(
            "surgery_code",
            DIFF_TYPE_CODE_VERSION_MISMATCH,
            values={"value": "00.09"},
            rule_id="R08",
        ),
        # 6) 旧键名(PDF/HIS/XML 大写) → 仍可识别
        _dr(
            "rescue_count",
            DIFF_TYPE_RANGE_OVERFLOW,
            values={"PDF": None, "HIS": 2, "XML": 2},
            rule_id="R04",
        ),
    ]


# ---------------------------------------------------------------------------
# DiffStatsTopK 初始化
# ---------------------------------------------------------------------------


class TestDiffStatsTopKInit:
    def test_post_init_aggregates_base_stats(self):
        diffs = [_dr("days", DIFF_TYPE_RANGE_OVERFLOW)]
        topk = DiffStatsTopK(diffs)
        assert topk.base_stats.total == 1
        assert topk.base_stats.by_type[DIFF_TYPE_RANGE_OVERFLOW].count == 1

    def test_empty_diffs_yield_zero_total(self):
        topk = DiffStatsTopK([])
        assert topk.base_stats.total == 0
        assert topk.by_field_top() == []
        assert topk.by_diff_type_top() == []


# ---------------------------------------------------------------------------
# by_field_top
# ---------------------------------------------------------------------------


class TestByFieldTop:
    def test_descending_order(self, mixed_diffs):
        topk = DiffStatsTopK(mixed_diffs)
        items = topk.by_field_top(k=10)
        counts = [e.count for e in items]
        assert counts == sorted(counts, reverse=True)

    def test_top_field_is_primary_dx_code(self, mixed_diffs):
        topk = DiffStatsTopK(mixed_diffs)
        items = topk.by_field_top()
        assert items[0].key == "primary_dx_code"
        assert items[0].count == 5

    def test_k_truncates(self, mixed_diffs):
        topk = DiffStatsTopK(mixed_diffs)
        items = topk.by_field_top(k=2)
        assert len(items) == 2
        assert items[0].key == "primary_dx_code"
        assert items[1].key == "rescue_count" or items[1].key == "abx_days"

    def test_k_larger_than_unique_returns_all(self, mixed_diffs):
        topk = DiffStatsTopK(mixed_diffs)
        # 唯一字段 = 6 (primary_dx_code, rescue_count, abx_days, surgery_code, days, adm_date)
        items = topk.by_field_top(k=100)
        assert len(items) == 6

    def test_ratio_calculated_correctly(self, mixed_diffs):
        topk = DiffStatsTopK(mixed_diffs)
        total = len(mixed_diffs)  # 15
        for e in topk.by_field_top():
            assert e.ratio == pytest.approx(e.count / total)

    def test_examples_capped_at_three(self, mixed_diffs):
        topk = DiffStatsTopK(mixed_diffs)
        items = topk.by_field_top()
        for e in items:
            assert len(e.examples) <= 3

    def test_examples_present_for_top_field(self, mixed_diffs):
        topk = DiffStatsTopK(mixed_diffs)
        items = topk.by_field_top()
        assert items[0].key == "primary_dx_code"
        assert len(items[0].examples) == 3
        assert all(isinstance(ex, DiffRecord) for ex in items[0].examples)

    def test_top_k_entry_to_dict(self):
        e = TopKEntry(key="days", count=5, ratio=0.5, examples=[])
        d = e.to_dict()
        assert d["key"] == "days"
        assert d["count"] == 5
        assert d["ratio"] == 0.5
        assert d["examples"] == []


# ---------------------------------------------------------------------------
# by_diff_type_top
# ---------------------------------------------------------------------------


class TestByDiffTypeTop:
    def test_includes_caliber_subtypes(self, mixed_diffs):
        topk = DiffStatsTopK(mixed_diffs)
        items = topk.by_diff_type_top(k=10)
        keys = [e.key for e in items]
        # 子类 CALIBER_DX / CALIBER_RESCUE / CALIBER_ABX 均在结果中
        assert DIFF_TYPE_CALIBER_DX in keys
        assert DIFF_TYPE_CALIBER_RESCUE in keys
        assert DIFF_TYPE_CALIBER_ABX in keys

    def test_caliber_dx_count_matches(self, mixed_diffs):
        topk = DiffStatsTopK(mixed_diffs)
        items = topk.by_diff_type_top(k=10)
        by_key = {e.key: e.count for e in items}
        assert by_key[DIFF_TYPE_CALIBER_DX] == 2
        assert by_key[DIFF_TYPE_CALIBER_RESCUE] == 3
        assert by_key[DIFF_TYPE_CALIBER_ABX] == 2
        assert by_key[DIFF_TYPE_CALIBER_MISMATCH] == 1
        assert by_key[DIFF_TYPE_RANGE_OVERFLOW] == 3
        assert by_key[DIFF_TYPE_CODE_VERSION_MISMATCH] == 2
        assert by_key[DIFF_TYPE_MISSING] == 2

    def test_descending_order_by_count(self, mixed_diffs):
        topk = DiffStatsTopK(mixed_diffs)
        items = topk.by_diff_type_top(k=10)
        counts = [e.count for e in items]
        assert counts == sorted(counts, reverse=True)

    def test_k_truncates(self, mixed_diffs):
        topk = DiffStatsTopK(mixed_diffs)
        items = topk.by_diff_type_top(k=3)
        assert len(items) == 3

    def test_zero_count_type_not_aggregated(self):
        """仅出现 0 次的差异类型不应进入 Top-K 结果(没有数据=不出现在统计中)."""
        diffs = [_dr("days", DIFF_TYPE_RANGE_OVERFLOW)]
        topk = DiffStatsTopK(diffs)
        items = topk.by_diff_type_top(k=10)
        keys = [e.key for e in items]
        assert DIFF_TYPE_RANGE_OVERFLOW in keys
        assert DIFF_TYPE_MISSING not in keys  # 0 出现 → 不进入
        assert DIFF_TYPE_CALIBER_DX not in keys

    def test_full_7_types_available_when_all_present(self):
        """当全部 7 种差异类型都出现时,Top-K 应能覆盖全部."""
        diffs = [
            _dr("f1", DIFF_TYPE_MISSING),
            _dr("f2", DIFF_TYPE_CALIBER_MISMATCH),
            _dr("f3", DIFF_TYPE_CODE_VERSION_MISMATCH),
            _dr("f4", DIFF_TYPE_RANGE_OVERFLOW),
            _dr("f5", DIFF_TYPE_CALIBER_DX),
            _dr("f6", DIFF_TYPE_CALIBER_RESCUE),
            _dr("f7", DIFF_TYPE_CALIBER_ABX),
        ]
        topk = DiffStatsTopK(diffs)
        items = topk.by_diff_type_top(k=10)
        assert len(items) == 7
        assert set(e.key for e in items) == set(ALL_DIFF_TYPES_INCLUDING_SUBTYPES)


# ---------------------------------------------------------------------------
# by_source_missing
# ---------------------------------------------------------------------------


class TestBySourceMissing:
    def test_invalid_source_raises(self):
        topk = DiffStatsTopK([])
        with pytest.raises(ValueError):
            topk.by_source_missing("invalid_source")

    def test_pdf_missing_count(self, three_source_diffs):
        topk = DiffStatsTopK(three_source_diffs)
        sm = topk.by_source_missing(SOURCE_PDF)
        # 三源 PDFs: inpatient_no(None) + days(9) + adm_date(...) + dis_date("") + rescue_count(None) = 5
        # PDF missing: inpatient_no + dis_date + rescue_count = 3
        assert sm.source == SOURCE_PDF
        assert sm.total_diffs == 5
        assert sm.missing_count == 3
        assert sm.missing_ratio == pytest.approx(3 / 5)

    def test_his_missing_count(self, three_source_diffs):
        topk = DiffStatsTopK(three_source_diffs)
        sm = topk.by_source_missing(SOURCE_HIS)
        # HIS missing: dis_date(None) = 1
        assert sm.total_diffs == 5
        assert sm.missing_count == 1
        assert sm.missing_by_field == {"dis_date": 1}

    def test_xml_missing_count(self, three_source_diffs):
        topk = DiffStatsTopK(three_source_diffs)
        sm = topk.by_source_missing(SOURCE_XML)
        # XML missing: adm_date(None) = 1
        assert sm.total_diffs == 5
        assert sm.missing_count == 1
        assert sm.missing_by_field == {"adm_date": 1}

    def test_missing_by_field_correctness(self, three_source_diffs):
        topk = DiffStatsTopK(three_source_diffs)
        sm = topk.by_source_missing(SOURCE_PDF)
        # PDF 缺失字段: inpatient_no, dis_date, rescue_count
        assert sm.missing_by_field["inpatient_no"] == 1
        assert sm.missing_by_field["dis_date"] == 1
        assert sm.missing_by_field["rescue_count"] == 1
        assert len(sm.missing_by_field) == 3

    def test_single_value_wrap_not_counted(self, three_source_diffs):
        """values={"value": x} 单值包裹 → 不参与任何 source 统计."""
        topk = DiffStatsTopK(three_source_diffs)
        for src in ALL_SOURCES:
            sm = topk.by_source_missing(src)
            # surgery_code 不在任何 source 的 missing_by_field 中
            assert "surgery_code" not in sm.missing_by_field

    def test_alternate_key_naming_recognized(self, three_source_diffs):
        """PDF/HIS/XML 大写键名应被识别为对应 source."""
        topk = DiffStatsTopK(three_source_diffs)
        sm = topk.by_source_missing(SOURCE_PDF)
        # rescue_count 用 PDF key → PDF 总数+1,missing +1
        assert sm.total_diffs == 5  # 含 rescue_count
        assert sm.missing_by_field["rescue_count"] == 1

    def test_empty_diffs_yield_zero(self):
        topk = DiffStatsTopK([])
        sm = topk.by_source_missing(SOURCE_PDF)
        assert sm.total_diffs == 0
        assert sm.missing_count == 0
        assert sm.missing_ratio == 0.0
        assert sm.missing_by_field == {}

    def test_by_source_missing_all_returns_all_sources(self, three_source_diffs):
        topk = DiffStatsTopK(three_source_diffs)
        all_stats = topk.by_source_missing_all()
        assert set(all_stats.keys()) == set(ALL_SOURCES)
        assert all(isinstance(v, SourceMissingStats) for v in all_stats.values())

    def test_empty_string_treated_as_missing(self):
        """空字符串视为缺失(不仅仅是 None)."""
        diffs = [
            _dr(
                "days",
                DIFF_TYPE_RANGE_OVERFLOW,
                values={"pdf_value": "", "his_value": 5, "xml_value": 5},
            ),
            _dr(
                "days",
                DIFF_TYPE_RANGE_OVERFLOW,
                values={"pdf_value": "   ", "his_value": 5, "xml_value": 5},
            ),
        ]
        topk = DiffStatsTopK(diffs)
        sm = topk.by_source_missing(SOURCE_PDF)
        assert sm.total_diffs == 2
        assert sm.missing_count == 2

    def test_source_missing_stats_to_dict(self):
        sm = SourceMissingStats(
            source=SOURCE_PDF,
            missing_count=2,
            total_diffs=4,
            missing_ratio=0.5,
            missing_by_field={"f1": 1, "f2": 1},
        )
        d = sm.to_dict()
        assert d["source"] == "pdf"
        assert d["missing_count"] == 2
        assert d["total_diffs"] == 4
        assert d["missing_ratio"] == 0.5
        assert d["missing_by_field"] == {"f1": 1, "f2": 1}


# ---------------------------------------------------------------------------
# render_ascii_bar
# ---------------------------------------------------------------------------


class TestRenderAsciiBar:
    def test_empty_data(self):
        assert render_ascii_bar([]) == "(no data)"

    def test_all_zero_data(self):
        assert render_ascii_bar([("a", 0), ("b", 0)]) == "(no data)"

    def test_single_entry(self):
        out = render_ascii_bar([("days", 5)], width=40)
        lines = out.split("\n")
        assert len(lines) == 1
        assert "days" in lines[0]
        assert "5" in lines[0]

    def test_multiple_entries_descending_bars(self):
        data = [("a", 10), ("b", 5), ("c", 1)]
        out = render_ascii_bar(data, width=40)
        lines = out.split("\n")
        assert len(lines) == 3
        # 第一行应满填充,第三行应仅 1 字符填充
        assert lines[0].count(ASCII_BAR_FILLED) > lines[1].count(ASCII_BAR_FILLED)
        assert lines[1].count(ASCII_BAR_FILLED) > lines[2].count(ASCII_BAR_FILLED)

    def test_bar_uses_filled_and_empty_chars(self):
        out = render_ascii_bar([("x", 3)], width=20)
        assert ASCII_BAR_FILLED in out
        assert ASCII_BAR_EMPTY in out

    def test_label_left_aligned(self):
        out = render_ascii_bar([("ab", 1), ("abc", 1)], width=30)
        lines = out.split("\n")
        # label 列宽 = max(2, 3) = 3
        # "ab " → "ab " (3 字符); "abc" → "abc"
        assert lines[0].startswith("ab ")
        assert lines[1].startswith("abc")

    def test_width_clamped(self):
        # width=1 → bar_width 至少为 1(不为 0)
        out = render_ascii_bar([("a", 1)], width=1)
        assert ASCII_BAR_FILLED in out

    def test_negative_width_fallback(self):
        # width=0 → max(1, ...) 兜底为 1
        out = render_ascii_bar([("a", 1)], width=0)
        assert "a" in out


# ---------------------------------------------------------------------------
# render_summary_line_topk
# ---------------------------------------------------------------------------


class TestRenderSummaryLineTopk:
    def test_basic_format(self, mixed_diffs):
        topk = DiffStatsTopK(mixed_diffs)
        line = render_summary_line_topk(topk)
        assert line.startswith("topk: ")
        assert "diffs=15" in line
        assert "field_top=" in line
        assert "type_top=" in line
        assert "missing=" in line

    def test_empty_diffs(self):
        topk = DiffStatsTopK([])
        line = render_summary_line_topk(topk)
        assert "diffs=0" in line
        assert "field_top=<none>" in line
        assert "type_top=<none>" in line
        assert "missing=" in line

    def test_missing_section_format(self, three_source_diffs):
        topk = DiffStatsTopK(three_source_diffs)
        line = render_summary_line_topk(topk)
        # missing=<pdf:3/5,his:1/5,xml:1/5>
        assert "pdf:3/5" in line
        assert "his:1/5" in line
        assert "xml:1/5" in line

    def test_k_truncates_field_top(self, mixed_diffs):
        topk = DiffStatsTopK(mixed_diffs)
        line = render_summary_line_topk(topk, k_field=2)
        # field_top 只显示前 2 条
        seg = line.split("field_top=")[1].split(">")[0]
        items = seg.split(",")
        assert len(items) == 2


# ---------------------------------------------------------------------------
# export_diff_stats
# ---------------------------------------------------------------------------


class TestExportDiffStats:
    def test_writes_valid_json(self, mixed_diffs, tmp_path: Path):
        topk = DiffStatsTopK(mixed_diffs)
        out_path = tmp_path / "diff_stats.json"
        returned = export_diff_stats(topk, out_path)
        assert returned == out_path
        assert out_path.exists()
        data = json.loads(out_path.read_text(encoding="utf-8"))
        assert data["total_diffs"] == 15
        assert "by_field_top" in data
        assert "by_diff_type_top" in data
        assert "by_source_missing" in data
        assert set(data["by_source_missing"].keys()) == set(ALL_SOURCES)

    def test_creates_parent_directory(self, tmp_path: Path):
        topk = DiffStatsTopK([])
        out_path = tmp_path / "deep" / "nested" / "stats.json"
        export_diff_stats(topk, out_path)
        assert out_path.exists()

    def test_json_contains_caliber_subtypes(self, mixed_diffs, tmp_path: Path):
        topk = DiffStatsTopK(mixed_diffs)
        out_path = tmp_path / "diff_stats.json"
        export_diff_stats(topk, out_path)
        data = json.loads(out_path.read_text(encoding="utf-8"))
        keys = [e["key"] for e in data["by_diff_type_top"]]
        assert DIFF_TYPE_CALIBER_DX in keys
        assert DIFF_TYPE_CALIBER_RESCUE in keys
        assert DIFF_TYPE_CALIBER_ABX in keys

    def test_accepts_string_path(self, mixed_diffs, tmp_path: Path):
        topk = DiffStatsTopK(mixed_diffs)
        out_path = str(tmp_path / "stats.json")
        export_diff_stats(topk, out_path)
        assert Path(out_path).exists()

    def test_k_parameters_propagate(self, mixed_diffs, tmp_path: Path):
        topk = DiffStatsTopK(mixed_diffs)
        out_path = tmp_path / "stats.json"
        export_diff_stats(topk, out_path, k_field=3, k_type=2)
        data = json.loads(out_path.read_text(encoding="utf-8"))
        assert len(data["by_field_top"]) == 3
        assert len(data["by_diff_type_top"]) == 2


# ---------------------------------------------------------------------------
# to_dict 整体序列化
# ---------------------------------------------------------------------------


class TestToDict:
    def test_full_structure(self, mixed_diffs, three_source_diffs):
        # 合并两份样例
        combined = mixed_diffs + three_source_diffs
        topk = DiffStatsTopK(combined)
        d = topk.to_dict()
        assert "total_diffs" in d
        assert "by_severity" in d
        assert "by_field_top" in d
        assert "by_diff_type_top" in d
        assert "by_source_missing" in d
        assert "by_field_total" in d

    def test_round_trip_jsonable(self, mixed_diffs):
        topk = DiffStatsTopK(mixed_diffs)
        d = topk.to_dict()
        # 必须能 json.dumps 不报错
        s = json.dumps(d, ensure_ascii=False)
        assert isinstance(s, str)
        assert len(s) > 0

    def test_default_k_values(self, mixed_diffs):
        """to_dict() 默认 k_field=10 / k_type=5;unique 不足时返回全部(6 字段 / 7 类型)."""
        topk = DiffStatsTopK(mixed_diffs)
        d = topk.to_dict()
        # 6 唯一字段 → 返回 6 条(不足 k_field=10 时返回全部)
        assert len(d["by_field_top"]) == 6
        # 7 唯一差异类型 → 截断到 k_type=5
        assert len(d["by_diff_type_top"]) == 5


# ---------------------------------------------------------------------------
# 模块导出完整性
# ---------------------------------------------------------------------------


class TestModuleExports:
    def test_constants_exported(self):
        from discharge_tri_reconcile.reconcile.stats_topk import (
            ALL_SOURCES,
            ASCII_BAR_EMPTY,
            ASCII_BAR_FILLED,
            SOURCE_HIS,
            SOURCE_PDF,
            SOURCE_XML,
        )

        assert SOURCE_PDF == "pdf"
        assert SOURCE_HIS == "his"
        assert SOURCE_XML == "xml"
        assert len(ALL_SOURCES) == 3
        assert isinstance(ASCII_BAR_FILLED, str) and len(ASCII_BAR_FILLED) == 1
        assert isinstance(ASCII_BAR_EMPTY, str) and len(ASCII_BAR_EMPTY) == 1

    def test_main_package_imports_work(self):
        from discharge_tri_reconcile.reconcile import (
            ALL_SOURCES as _ALL_SOURCES,
            DiffStatsTopK as _DiffStatsTopK,
            SourceMissingStats as _SourceMissingStats,
            TopKEntry as _TopKEntry,
            export_diff_stats as _export_diff_stats,
            render_ascii_bar as _render_ascii_bar,
            render_summary_line_topk as _render_summary_line_topk,
        )

        assert _ALL_SOURCES == ALL_SOURCES
        assert _DiffStatsTopK is DiffStatsTopK
        assert _SourceMissingStats is SourceMissingStats
        assert _TopKEntry is TopKEntry


# ---------------------------------------------------------------------------
# 端到端:模拟 CLI 跑 reports/diff_stats.json
# ---------------------------------------------------------------------------


class TestEndToEndCli:
    def test_cli_run_produces_consumable_json(self, mixed_diffs, tmp_path: Path):
        """模拟 CLI run: DiffRecords → export_diff_stats → JSON 可读."""
        topk = DiffStatsTopK(mixed_diffs)
        out_path = tmp_path / "reports" / "diff_stats.json"
        export_diff_stats(topk, out_path)

        # 读回验证
        data = json.loads(out_path.read_text(encoding="utf-8"))

        # 1) total 与 base 一致
        assert data["total_diffs"] == 15

        # 2) 字段 Top-K 第一位 = primary_dx_code
        assert data["by_field_top"][0]["key"] == "primary_dx_code"
        assert data["by_field_top"][0]["count"] == 5

        # 3) 类型 Top-K 第一位 = CALIBER_RESCUE(3 条)或 CALIBER_ABX(2)/RANGE(3)
        top_types = {e["key"]: e["count"] for e in data["by_diff_type_top"]}
        # CALIBER_RESCUE 出现 3 次,与其他 3 字段并列,Top-K 取前 5
        assert DIFF_TYPE_CALIBER_RESCUE in top_types
        assert top_types[DIFF_TYPE_CALIBER_RESCUE] == 3

        # 4) 三源缺失统计字段齐全
        assert set(data["by_source_missing"].keys()) == {"pdf", "his", "xml"}

        # 5) 一行 stdout 总结格式正确
        summary = render_summary_line_topk(topk)
        assert summary.startswith("topk: ")
        assert "field_top=" in summary

        # 6) ASCII bar 渲染可读
        field_top_pairs = [(e.key, e.count) for e in topk.by_field_top(k=5)]
        bar = render_ascii_bar(field_top_pairs, width=40)
        assert "primary_dx_code" in bar
        assert ASCII_BAR_FILLED in bar