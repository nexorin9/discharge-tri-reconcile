"""M2-3 baseline_compare 单元测试.

覆盖:
- BaselineRowAligner 整行匹配 + 字段不一致退化粒度
- compute_metrics 在不同 gt/pred/universe 下的 F1 / FPR / FNR
- compare() 在已知差异清单上的对照(field-level 应全部命中)
- generate_synthetic_records 场景分布 + ground truth 一致性
- run_benchmark() 端到端:CSV → benchmark.json + stdout 总结 + 硬验收
- assert_hard_pass 在 F1 不达标时抛 BenchmarkAssertionError
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pytest

from discharge_tri_reconcile.extract.csv_reader import Record
from discharge_tri_reconcile.extract.xml_reader import MedicalRecord
from discharge_tri_reconcile.reconcile.aligner import CANONICAL_FIELDS, FieldAligner
from discharge_tri_reconcile.reconcile.baseline_compare import (
    ALL_SCENARIOS,
    BenchmarkAssertionError,
    BenchmarkResult,
    BaselineRowAligner,
    DELTA_F1_THRESHOLD,
    MetricsResult,
    RowAlignment,
    SCENARIO_CALIBER_MISMATCH,
    SCENARIO_CODE_VERSION_MISMATCH,
    SCENARIO_MISSING,
    SCENARIO_NORMAL,
    SCENARIO_RANGE_OVERFLOW,
    assert_hard_pass,
    build_default_engine,
    compare,
    compute_metrics,
    generate_synthetic_records,
    load_synthetic_csv,
    run_benchmark,
    write_synthetic_csv,
)
from discharge_tri_reconcile.reconcile.diff_classifier import (
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_CODE_VERSION_MISMATCH,
    DIFF_TYPE_MISSING,
    DIFF_TYPE_RANGE_OVERFLOW,
)


# ---------------------------------------------------------------------------
# helpers:构造三源记录(单个住院号)
# ---------------------------------------------------------------------------


def _make_triplet(
    inpatient_no: str,
    *,
    pdf_overrides: Dict[str, object] | None = None,
    his_overrides: Dict[str, object] | None = None,
    xml_overrides: Dict[str, object] | None = None,
    base: Dict[str, object] | None = None,
) -> tuple[dict, Record, MedicalRecord]:
    """生成 (pdf_dict, his_record, xml_record) 三源记录.

    默认值与 ``_base_record`` 对齐(7 天住院,主要诊断 I50.9)。
    """
    base = base or {
        "inpatient_no": inpatient_no,
        "adm_date": "2024-09-01",
        "dis_date": "2024-09-08",
        "primary_dx_code": "I50.9",
        "surgery_code": "36.06",
        "rescue_count": 0,
        "days": 7,
        "abx_days": 5,
    }
    pdf = dict(base)
    his_d = dict(base)
    xml_d = dict(base)
    if pdf_overrides:
        pdf.update(pdf_overrides)
    if his_overrides:
        his_d.update(his_overrides)
    if xml_overrides:
        xml_d.update(xml_overrides)

    his_rec = Record(
        inpatient_no=his_d["inpatient_no"],
        adm_date=his_d["adm_date"],
        dis_date=his_d["dis_date"],
        primary_dx_code=his_d["primary_dx_code"],
        surgery_code=his_d["surgery_code"],
        rescue_count=his_d["rescue_count"],
        days=his_d["days"],
        abx_days=his_d["abx_days"],
        source_row_no=2,
        source_vendor="test",
    )
    xml_rec = MedicalRecord(
        inpatient_no=xml_d["inpatient_no"],
        adm_date=xml_d["adm_date"],
        dis_date=xml_d["dis_date"],
        primary_dx_code=xml_d["primary_dx_code"],
        surgery_code=xml_d["surgery_code"],
        rescue_count=xml_d["rescue_count"],
        days=xml_d["days"],
        abx_days=xml_d["abx_days"],
        source_row_no="Records/Record[1]",
        source_vendor="test_xml",
    )
    return pdf, his_rec, xml_rec


# ---------------------------------------------------------------------------
# BaselineRowAligner
# ---------------------------------------------------------------------------


class TestBaselineRowAligner:
    def test_three_way_consistent_all_pass(self):
        """三方一致 → 所有 row.fields_agree=True, row_fail=False."""
        pdf, his, xml = _make_triplet("INP001")
        ba = BaselineRowAligner()
        rows = ba.align([pdf], [his], [xml])
        assert len(rows) == 1
        r = rows[0]
        assert r.inpatient_no == "INP001"
        assert r.fields_agree is True
        assert r.row_fail is False
        assert r.mismatched_fields == []

    def test_single_field_mismatch_marks_row_fail(self):
        """任一字段不一致 → row_fail=True, mismatched_fields 含出错字段."""
        pdf, his, xml = _make_triplet(
            "INP002", his_overrides={"surgery_code": "99.99"}
        )
        ba = BaselineRowAligner()
        rows = ba.align([pdf], [his], [xml])
        r = rows[0]
        assert r.row_fail is True
        assert "surgery_code" in r.mismatched_fields

    def test_missing_field_marks_row_fail(self):
        """一方缺值 → row_fail=True."""
        pdf, his, xml = _make_triplet(
            "INP003", pdf_overrides={"abx_days": None}
        )
        ba = BaselineRowAligner()
        rows = ba.align([pdf], [his], [xml])
        r = rows[0]
        assert r.row_fail is True
        assert "abx_days" in r.mismatched_fields

    def test_record_appears_only_in_one_source_still_counted(self):
        """仅一方有该住院号时,其余字段全视为缺值 → row_fail=True."""
        pdf, his, xml = _make_triplet("INP004")
        ba = BaselineRowAligner()
        rows = ba.align([pdf], [], [xml])
        assert len(rows) == 1
        # 三方均缺 → row_fail
        assert rows[0].row_fail is True

    def test_sorted_by_inpatient_no(self):
        """输出按 inpatient_no 字典序."""
        records = [_make_triplet(f"INP{i:03d}") for i in (3, 1, 2)]
        pdf_list = [r[0] for r in records]
        his_list = [r[1] for r in records]
        xml_list = [r[2] for r in records]
        ba = BaselineRowAligner()
        rows = ba.align(pdf_list, his_list, xml_list)
        assert [r.inpatient_no for r in rows] == ["INP001", "INP002", "INP003"]


# ---------------------------------------------------------------------------
# compute_metrics
# ---------------------------------------------------------------------------


class TestComputeMetrics:
    def test_perfect_prediction(self):
        gt = {("INP1", "f1"), ("INP1", "f2")}
        pred = set(gt)
        universe = {("INP1", "f1"), ("INP1", "f2"), ("INP1", "f3")}
        m = compute_metrics(gt, pred, universe)
        assert m.tp == 2
        assert m.fp == 0
        assert m.fn == 0
        assert m.tn == 1
        assert m.f1 == 1.0

    def test_all_missed(self):
        gt = {("INP1", "f1"), ("INP1", "f2")}
        pred = set()
        universe = {("INP1", "f1"), ("INP1", "f2"), ("INP1", "f3")}
        m = compute_metrics(gt, pred, universe)
        assert m.tp == 0
        assert m.fp == 0
        assert m.fn == 2
        assert m.tn == 1
        assert m.f1 == 0.0
        assert m.recall == 0.0

    def test_partial_with_fp(self):
        gt = {("INP1", "f1"), ("INP1", "f2")}
        pred = {("INP1", "f1"), ("INP1", "f3")}  # TP=1, FP=1, FN=1
        universe = {("INP1", f) for f in ("f1", "f2", "f3", "f4")}
        m = compute_metrics(gt, pred, universe)
        assert m.tp == 1
        assert m.fp == 1
        assert m.fn == 1
        assert m.tn == 1
        # precision = 1/2 = 0.5; recall = 1/2 = 0.5; f1 = 0.5
        assert m.precision == 0.5
        assert m.recall == 0.5
        assert m.f1 == 0.5

    def test_empty_universe(self):
        m = compute_metrics(set(), set(), set())
        assert m.tp == 0
        assert m.f1 == 0.0


# ---------------------------------------------------------------------------
# compare() 字段级引擎对照
# ---------------------------------------------------------------------------


class TestCompare:
    def test_compare_clean_records_high_field_f1(self):
        """三方完全一致 → field-level 与 naive 都 0 FP/0 FN;
        precision/recall 在 0/0 时退化为 0,F1 = 0;hard_pass 应为 False."""
        pdf, his, xml = _make_triplet("INP001")
        result = compare([pdf], [his], [xml], ground_truth={}, engine=build_default_engine())
        assert result.field_level.tp == 0
        assert result.field_level.fp == 0
        assert result.field_level.f1 == 0.0
        # 但我们要求 hard_pass=False(因为 naive F1 也是 0.0, delta_f1=0)
        assert result.hard_pass is False

    def test_compare_field_level_detects_known_diff(self):
        """已知的"surgery_code 不一致"差异 → field-level 应能定位到具体字段."""
        pdf, his, xml = _make_triplet(
            "INP001",
            his_overrides={"surgery_code": "99.99"},  # 不在 ICD-9-CM-3 字典
        )
        gt = {"INP001": ["surgery_code"]}
        result = compare([pdf], [his], [xml], gt, engine=build_default_engine())
        # field-level 应该至少抓到 surgery_code
        assert result.field_level.tp >= 1
        assert result.field_level.fn == 0
        # 朴素 baseline 把整行 8 个字段都预测为有差异 → FP = 7
        assert result.naive.tp == 1
        assert result.naive.fp == 7
        # 字段级 F1 应明显高于朴素
        assert result.delta_f1 > 0.5

    def test_compare_mixed_scenarios(self):
        """混合场景:normal + missing + caliber + range."""
        # normal
        p1, h1, x1 = _make_triplet("INP01")
        # missing(pdf 缺 primary_dx_code)
        p2, h2, x2 = _make_triplet(
            "INP02", pdf_overrides={"primary_dx_code": None}
        )
        # caliber(his surgery 不一致)
        p3, h3, x3 = _make_triplet(
            "INP03", his_overrides={"surgery_code": "45.23"}
        )
        # range(他的 rescue_count 越界)
        p4, h4, x4 = _make_triplet(
            "INP04", his_overrides={"rescue_count": 999}
        )
        records_pdf = [p1, p2, p3, p4]
        records_his = [h1, h2, h3, h4]
        records_xml = [x1, x2, x3, x4]
        gt = {
            "INP02": ["primary_dx_code"],
            "INP03": ["surgery_code"],
            "INP04": ["rescue_count"],
        }
        result = compare(records_pdf, records_his, records_xml, gt, engine=build_default_engine())
        # 字段级应全部命中
        assert result.field_level.tp == 3
        assert result.field_level.fn == 0
        # naive 整行失败:3 行 × 8 字段 = 24,真实差异 3 → TP=3, FP=21
        assert result.naive.tp == 3
        assert result.naive.fp == 21


# ---------------------------------------------------------------------------
# generate_synthetic_records
# ---------------------------------------------------------------------------


class TestGenerateSyntheticRecords:
    def test_default_n_rows(self):
        pdf, his, xml, gt, scenarios = generate_synthetic_records(n_rows=200, seed=42)
        assert len(pdf) == 200
        assert len(his) == 200
        assert len(xml) == 200
        assert len(scenarios) == 200
        # 默认 60% 是 dirty(40% missing/caliber/codever/range 各 15%)
        # 4 * 15% = 60% → 120 dirty records
        assert len(gt) == 120

    def test_all_scenarios_present(self):
        """合成样例应覆盖 5 种 scenario."""
        pdf, his, xml, gt, scenarios = generate_synthetic_records(n_rows=200, seed=42)
        seen = set(scenarios)
        for sc in ALL_SCENARIOS:
            assert sc in seen, f"scenario={sc} 应出现在 scenarios 列表中"
        assert len(gt) > 0
        # 显式断言:每条 dirty 记录都有非空 field_diff
        for inp, fields in gt.items():
            assert isinstance(inp, str)
            assert isinstance(fields, list)
            assert len(fields) >= 1

    def test_synthetic_with_engine_hits_hard_pass(self):
        """200 行合成样例 → 字段级 F1 ≥ 朴素 F1 + 0.2(硬验收)."""
        pdf, his, xml, gt, _scenarios = generate_synthetic_records(n_rows=200, seed=42)
        result = compare(pdf, his, xml, gt, engine=build_default_engine())
        assert result.hard_pass, (
            f"硬验收失败:field_f1={result.field_level.f1:.3f} "
            f"naive_f1={result.naive.f1:.3f} delta_f1={result.delta_f1:.3f}"
        )

    def test_seed_reproducibility(self):
        """相同 seed → 相同 gt."""
        _, _, _, gt1, sc1 = generate_synthetic_records(n_rows=50, seed=7)
        _, _, _, gt2, sc2 = generate_synthetic_records(n_rows=50, seed=7)
        assert gt1 == gt2
        assert sc1 == sc2


# ---------------------------------------------------------------------------
# write_synthetic_csv + load_synthetic_csv
# ---------------------------------------------------------------------------


class TestSyntheticCsvIO:
    def test_write_and_load_roundtrip(self, tmp_path: Path):
        csv_path = tmp_path / "benchmark_synth.csv"
        n_rows, gt = write_synthetic_csv(csv_path, n_rows=80, seed=42)
        assert n_rows == 80
        assert csv_path.exists()

        rows = load_synthetic_csv(csv_path)
        assert len(rows) == 80
        # 检查表头
        assert rows[0]["inpatient_no"].startswith("INP")
        # 至少包含 5 种 scenario
        scenarios = {r["scenario"] for r in rows}
        for sc in ALL_SCENARIOS:
            assert sc in scenarios, f"scenario={sc} 应在 CSV 中"

    def test_load_missing_file(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_synthetic_csv(tmp_path / "no_such.csv")


# ---------------------------------------------------------------------------
# run_benchmark end-to-end
# ---------------------------------------------------------------------------


class TestRunBenchmark:
    def test_run_benchmark_writes_json_and_passes(self, tmp_path: Path):
        csv_path = tmp_path / "benchmark_synth.csv"
        out_path = tmp_path / "benchmark.json"
        n_rows, gt = write_synthetic_csv(csv_path, n_rows=200, seed=42)
        result = run_benchmark(csv_path, out_path, gt_dict=gt, seed=42)
        assert out_path.exists()
        assert result.hard_pass is True
        assert result.delta_f1 >= DELTA_F1_THRESHOLD

        # JSON 可读 + 含关键字段
        with out_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        assert payload["n_rows"] == 200
        assert payload["benchmark"]["hard_pass"] is True
        assert "naive" in payload["benchmark"]
        assert "field_level" in payload["benchmark"]

    def test_run_benchmark_summary_line(self, tmp_path, capsys):
        csv_path = tmp_path / "benchmark_synth.csv"
        out_path = tmp_path / "benchmark.json"
        _, gt = write_synthetic_csv(csv_path, n_rows=60, seed=42)
        run_benchmark(csv_path, out_path, gt_dict=gt, seed=42)
        captured = capsys.readouterr()
        assert "benchmark:" in captured.out
        assert "naive_f1=" in captured.out
        assert "field_f1=" in captured.out
        assert "delta_f1=" in captured.out
        assert "hard_pass=" in captured.out


# ---------------------------------------------------------------------------
# assert_hard_pass
# ---------------------------------------------------------------------------


class TestAssertHardPass:
    def test_passing_result_does_not_raise(self):
        result = BenchmarkResult(
            naive=MetricsResult(f1=0.2),
            field_level=MetricsResult(f1=0.5),
            delta_f1=0.3,
            hard_pass=True,
        )
        assert_hard_pass(result)  # 不抛

    def test_failing_result_raises(self):
        result = BenchmarkResult(
            naive=MetricsResult(f1=0.5),
            field_level=MetricsResult(f1=0.55),
            delta_f1=0.05,
            hard_pass=False,
        )
        with pytest.raises(BenchmarkAssertionError) as exc_info:
            assert_hard_pass(result)
        assert "字段级引擎 F1" in str(exc_info.value)
        assert "+ 0.2" in str(exc_info.value)


# ---------------------------------------------------------------------------
# build_default_engine
# ---------------------------------------------------------------------------


class TestBuildDefaultEngine:
    def test_loads_dictionary_by_default(self):
        """默认引擎应加载项目内置字典,R05 走 ICD-10 真实校验路径."""
        eng = build_default_engine()
        # R05 在 primary_dx_code='I50.9'(字典内)应 PASS
        from discharge_tri_reconcile.reconcile.aligner import AlignedField
        af = AlignedField(
            field_name="primary_dx_code",
            inpatient_no="INP_TEST",
            pdf_value="I50.9",
            his_value="I50.9",
            xml_value="I50.9",
        )
        result = eng.check_field(af)
        r05 = next((h for h in result.hits if h.rule_id == "R05"), None)
        assert r05 is not None
        assert r05.severity == "PASS"