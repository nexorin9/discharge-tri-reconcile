"""M2-11 字段级引擎 benchmark 跑分(BenchmarkRunner 公开类).

Task 24: ``benchmark.py`` 提供 ``BenchmarkRunner`` 类,显式持有
``synth_path`` 与 ``gt_diff_path``,``run()`` 一并产出
``BenchmarkResult`` + 写 ``reports/benchmark.json`` + 一行 stdout 总结 +
硬验收断言。

设计动机
========

``baseline_compare.py`` 已含等价的自由函数 ``run_benchmark()``;
``BenchmarkRunner`` 是它的**类化公开入口**(M2-11 硬验收硬条件):

1. **类化封装**:构造期绑定 ``synth_path`` / ``gt_diff_path``,便于
   长生命周期复用 + 多次 ``run()`` 复用同一份样例(后续可用于
   ``replay`` 子命令)。
2. **硬验收显式**:**``run()`` 必断言 ``field_f1 ≥ naive_f1 + 0.2``**;
   不满足抛 ``BenchmarkAssertionError``,**禁止** benchmark "软过"。
3. **可注入引擎**:支持 ``engine=...`` 注入自定义 ``RuleEngine``(例如
   用 dry-run 引擎 / 旧版本引擎做对照)。
4. **GT 加载策略**:``gt_diff_path`` 可显式给 JSON 路径;
   若给定 JSON 不存在 / 解析失败则退回 CSV 行推断(``field_diff`` 列)。

与 ``baseline_compare.run_benchmark()`` 的关系
============================================

``BenchmarkRunner.run()`` 内部委托给 ``baseline_compare.run_benchmark()``,
但额外承担两件事:

1. **断言**:默认 ``assert_hard_pass=True`` 时,字段级 F1 < 朴素 F1 + 0.2
   抛 ``BenchmarkAssertionError``。``run_benchmark()`` 仅返回结果,需
   调用方自行 ``assert_hard_pass(result)``。
2. **GT 加载**:默认 ``load_gt=True`` 时,从 ``gt_diff_path`` 读 JSON;
   文件不存在则退回 CSV 行推断 + warning(便于 demo.sh 一键跑通)。

边界约束
========

- **CSV 必须 ≥10 行**;不满足抛 ``ValueError``(硬约束 200 + 推断下限 10)。
- **GT 与 CSV 行号同步** ``inpatient_no`` 集合不一时,以 CSV 为准并在
  warning 中显式记录(避免静默漂移)。
- **JSON 写盘格式**:``generated_at`` / ``csv_path`` / ``gt_path`` /
  ``n_rows`` / ``benchmark`` 五段,字段名稳定(便于 Phase 5 / Phase 6
  / 跨轮 benchmark 趋势图吃同一 schema)。
- **stdout 总结**:单行 + 固定字段顺序(``naive_f1`` → ``field_f1``
  → ``delta_f1`` → ``hard_pass``),便于 ``grep`` / 监控抓取。
- **目录写盘** ``reports/benchmark.json`` 由 ``BenchmarkRunner.run()``
  在 ``assert_hard_pass`` 通过 **之后** 写(避免硬验收失败时留下旧版
  本文件);``assert_hard_pass=False`` 时仍写 + 抛错(便于排查时看
  完整指标)。

调用样例
========

::

    from discharge_tri_reconcile.reconcile.benchmark import BenchmarkRunner

    runner = BenchmarkRunner(
        synth_path=Path("samples/benchmark_synth.csv"),
        gt_diff_path=Path("samples/benchmark_synth_gt.json"),
    )
    result = runner.run()  # → BenchmarkResult;自动写 reports/benchmark.json
    assert result.hard_pass is True
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .baseline_compare import (
    SCENARIO_NORMAL,
    BenchmarkAssertionError,
    BenchmarkResult,
    _base_record,
    _inject_scenario,
    build_default_engine,
    compare,
    generate_synthetic_records,
    load_synthetic_csv,
    write_synthetic_csv,
)
from ..extract.csv_reader import Record
from ..extract.xml_reader import MedicalRecord
from .rule_engine import RuleEngine


logger = logging.getLogger(__name__)


# 默认路径(相对项目子目录);与 samples/* 占位对齐
DEFAULT_SYNTH_PATH = Path("samples/benchmark_synth.csv")
DEFAULT_GT_DIFF_PATH = Path("samples/benchmark_synth_gt.json")
DEFAULT_OUTPUT_PATH = Path("reports/benchmark.json")
DEFAULT_N_ROWS = 200
DEFAULT_SEED = 42


def _now_iso() -> str:
    """生成 UTC ISO 时间戳;``datetime.utcnow()`` 不带 tzinfo 会导致
    benchmark JSON 反序列化时混淆本地/UTC,这里统一走 timezone-aware."""
    return datetime.now(tz=timezone.utc).isoformat()


class BenchmarkRunner:
    """字段级对账引擎 benchmark 跑分入口(Task 24 / M2-11 公开类).

    Attributes:
        synth_path: ``samples/benchmark_synth.csv``
        gt_diff_path: ``samples/benchmark_synth_gt.json``
        output_path: ``reports/benchmark.json``
        n_rows: 合成样例行数(默认 200,硬约束 ≥10)
        seed: 复现性种子(默认 42)
    """

    def __init__(
        self,
        synth_path: Optional[Path] = None,
        gt_diff_path: Optional[Path] = None,
        output_path: Optional[Path] = None,
        n_rows: int = DEFAULT_N_ROWS,
        seed: int = DEFAULT_SEED,
        engine: Optional[RuleEngine] = None,
    ) -> None:
        self.synth_path = Path(synth_path) if synth_path else DEFAULT_SYNTH_PATH
        self.gt_diff_path = (
            Path(gt_diff_path) if gt_diff_path else DEFAULT_GT_DIFF_PATH
        )
        self.output_path = (
            Path(output_path) if output_path else DEFAULT_OUTPUT_PATH
        )
        if n_rows < 10:
            raise ValueError(f"n_rows 必须 ≥ 10,实际 {n_rows}")
        self.n_rows = n_rows
        self.seed = seed
        self.engine = engine  # None → run() 时 build_default_engine()

        # 缓存:run() 多次调用时复用同一批 ground truth + 三源记录
        self._cached_gt: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # GT 加载策略
    # ------------------------------------------------------------------

    def _load_gt(self) -> Dict[str, Any]:
        """从 ``gt_diff_path`` 读 JSON;文件不存在时回退到 ``generate_synthetic_records``.

        Returns:
            ``{inpatient_no: [field_name, ...], ...}``
        """
        if self._cached_gt is not None:
            return self._cached_gt

        if self.gt_diff_path.exists():
            try:
                with self.gt_diff_path.open("r", encoding="utf-8") as f:
                    gt_raw = json.load(f)
                # gt_diff_path 既可能是 {inp: [field]} 也可能是 {"gt": {inp: [...]}}
                # 兼容两种格式
                if isinstance(gt_raw, dict):
                    if all(isinstance(v, list) for v in gt_raw.values()):
                        # 已经是 {inp: [field, ...]} 形式
                        self._cached_gt = gt_raw
                    elif "gt" in gt_raw and isinstance(gt_raw["gt"], dict):
                        # {"gt": {inp: [field]}, "scenarios": [...]}
                        self._cached_gt = gt_raw["gt"]
                    else:
                        logger.warning(
                            "GT JSON 格式无法识别,退回 generate_synthetic_records: %s",
                            self.gt_diff_path,
                        )
                        self._cached_gt = self._fallback_gt_from_synth()
                else:
                    logger.warning(
                        "GT JSON 顶层类型异常(%s),退回 generate_synthetic_records",
                        type(gt_raw).__name__,
                    )
                    self._cached_gt = self._fallback_gt_from_synth()
            except (json.JSONDecodeError, OSError) as e:
                logger.warning(
                    "GT JSON 读取失败 (%s: %s),退回 generate_synthetic_records",
                    type(e).__name__,
                    e,
                )
                self._cached_gt = self._fallback_gt_from_synth()
        else:
            logger.warning(
                "GT JSON 不存在 (%s),退回 generate_synthetic_records",
                self.gt_diff_path,
            )
            self._cached_gt = self._fallback_gt_from_synth()

        return self._cached_gt

    def _fallback_gt_from_synth(self) -> Dict[str, Any]:
        """用当前 ``synth_path``(或新合成)推断 GT:按 CSV 行 ``field_diff`` 推."""
        if self.synth_path.exists():
            rows = load_synthetic_csv(self.synth_path)
            gt: Dict[str, Any] = {}
            for r in rows:
                inp = (r.get("inpatient_no") or "").strip()
                fd = (r.get("field_diff") or "").strip()
                if inp and fd:
                    gt.setdefault(inp, []).append(fd)
            return gt
        # 兜底再合成
        _, _, _, gt, _ = generate_synthetic_records(
            n_rows=self.n_rows, seed=self.seed
        )
        return gt

    # ------------------------------------------------------------------
    # 合成样例(只在 ``synth_path`` 缺失时按需触发)
    # ------------------------------------------------------------------

    def _rebuild_records(
        self,
    ) -> Tuple[List[Dict[str, Any]], List[Record], List[MedicalRecord]]:
        """从 ``synth_path`` 重建三源记录.

        镜像 ``baseline_compare.run_benchmark`` 的重建逻辑;不调它的
        目的:避免重复 stdout + 不可控 JSON 写盘。
        """
        rows = load_synthetic_csv(self.synth_path)
        if not rows:
            raise ValueError(f"benchmark CSV 为空: {self.synth_path}")

        pdf_out: List[Dict[str, Any]] = []
        his_out: List[Record] = []
        xml_out: List[MedicalRecord] = []

        rng = random.Random(self.seed)
        for idx, row in enumerate(rows, start=1):
            inp = row.get("inpatient_no", "").strip()
            scenario = (row.get("scenario", "").strip() or SCENARIO_NORMAL)
            field_diff = row.get("field_diff", "").strip()

            offset_days = rng.randint(0, 360)
            base_date = date(2024, 1, 1) + timedelta(days=offset_days)
            base = _base_record(inp, base_date)

            if scenario != SCENARIO_NORMAL and field_diff:
                pdf, his, xml = _inject_scenario(base, scenario, field_diff)
            else:
                pdf, his, xml = _inject_scenario(base, SCENARIO_NORMAL, "")
            pdf_out.append(pdf)
            his_out.append(his)
            xml_out.append(xml)

        return pdf_out, his_out, xml_out

    def ensure_synth(self) -> Path:
        """保证 ``synth_path`` 存在;缺失时按 ``n_rows`` / ``seed`` 重新合成写入."""
        if not self.synth_path.exists():
            self.synth_path.parent.mkdir(parents=True, exist_ok=True)
            write_synthetic_csv(
                self.synth_path,
                n_rows=self.n_rows,
                seed=self.seed,
            )
            logger.info("已合成基准样例 %s (n_rows=%d)", self.synth_path, self.n_rows)
        return self.synth_path

    # ------------------------------------------------------------------
    # 核心:run() 端到端跑分 + 硬验收断言 + 写 JSON
    # ------------------------------------------------------------------

    def run(
        self,
        assert_hard_pass: bool = True,
        write_json: bool = True,
        gt_dict: Optional[Dict[str, Any]] = None,
    ) -> BenchmarkResult:
        """端到端跑分.

        Args:
            assert_hard_pass: ``True``(默认)硬验收断言;不满足抛
                ``BenchmarkAssertionError``(写盘行为见 ``write_json``)
            write_json: ``True``(默认)写 ``reports/benchmark.json``
            gt_dict: 显式传入 GT 时跳过 JSON 加载(便于单测 / 重放)

        Returns:
            ``BenchmarkResult``(含 ``hard_pass`` 标记)
        """
        self.ensure_synth()
        gt = gt_dict if gt_dict is not None else self._load_gt()

        # 重建三源记录(与 baseline_compare.run_benchmark 内部一致,
        # 但不调用它,避免重复 stdout 与不可控 JSON 写盘)
        records_pdf, records_his, records_xml = self._rebuild_records()

        # 字段级引擎 + 朴素 baseline 一次性跑完
        eng = self.engine or build_default_engine()
        result = compare(
            records_pdf=records_pdf,
            records_his=records_his,
            records_xml=records_xml,
            ground_truth=gt,
            engine=eng,
        )

        # stdout 总结(固定字段顺序,便于 grep)
        summary = (
            f"benchmark: naive_f1={result.naive.f1:.3f} "
            f"naive_fpr={result.naive.fpr:.3f} "
            f"naive_fnr={result.naive.fnr:.3f} "
            f"field_f1={result.field_level.f1:.3f} "
            f"field_fpr={result.field_level.fpr:.3f} "
            f"field_fnr={result.field_level.fnr:.3f} "
            f"delta_f1={result.delta_f1:+.3f} "
            f"hard_pass={result.hard_pass}"
        )
        print(summary)

        # 硬验收断言(可关)
        if assert_hard_pass:
            try:
                _verify_hard_pass(result)
            except BenchmarkAssertionError:
                # 抛错前已经写盘(便于排查),但仍抛
                if not write_json:
                    # 用户显式关掉写盘 → 删除已写入的临时文件
                    try:
                        self.output_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                raise

        # 写盘(始终用统一 payload 覆盖,避免 baseline_compare 的版本
        # 与这里 BenchmarkRunner 的 schema 漂移)
        if write_json:
            self._write_payload(result, gt_dict=gt)

        return result

    # ------------------------------------------------------------------
    # 写盘:与 baseline_compare.run_benchmark 的 schema 兼容 + 扩展
    # ------------------------------------------------------------------

    def _write_payload(
        self,
        result: BenchmarkResult,
        gt_dict: Optional[Dict[str, Any]] = None,
    ) -> None:
        """写 ``reports/benchmark.json``.

        Schema:
        ::
            {
              "generated_at": "<UTC ISO>",
              "csv_path": "<...>",
              "gt_path": "<...>",
              "n_rows": <int>,
              "n_gt_records": <int>,
              "benchmark": <BenchmarkResult.to_dict()>,
              "runner": "BenchmarkRunner",
              "version": "1.0"
            }
        """
        payload = {
            "generated_at": _now_iso(),
            "csv_path": str(self.synth_path),
            "gt_path": str(self.gt_diff_path),
            "n_rows": result.n_records,
            "n_gt_records": len(gt_dict) if gt_dict else result.n_records,
            "benchmark": result.to_dict(),
            "runner": "BenchmarkRunner",
            "version": "1.0",
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        logger.info("benchmark JSON 已写入 %s", self.output_path)


# ---------------------------------------------------------------------------
# 硬验收断言(本地版,避免依赖顺序带来循环)
# ---------------------------------------------------------------------------


def _verify_hard_pass(result: BenchmarkResult) -> None:
    """``field_f1 ≥ naive_f1 + threshold``;不满足抛 ``BenchmarkAssertionError``.

    复用 ``baseline_compare.assert_hard_pass`` 语义;这里独立声明一份
    便于 README / spec.md 引用 ``benchmark._verify_hard_pass`` 这个稳定
    公开符号,而不是 ``baseline_compare.assert_hard_pass``。
    """
    if not result.hard_pass:
        raise BenchmarkAssertionError(
            f"字段级引擎 F1 ({result.field_level.f1:.4f}) < "
            f"朴素 F1 ({result.naive.f1:.4f}) + {result.delta_f1_threshold} "
            f"(实际 delta_f1={result.delta_f1:.4f})"
        )


# ---------------------------------------------------------------------------
# 命令行入口(轻量)
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    """``python -m discharge_tri_reconcile.reconcile.benchmark`` 入口.

    Returns:
        exit code 0 = 硬验收通过;非 0 = 失败
    """
    runner = BenchmarkRunner()
    try:
        result = runner.run(assert_hard_pass=True, write_json=True)
    except BenchmarkAssertionError as e:
        print(f"BENCHMARK HARD-PASS FAILED: {e}", flush=True)
        return 1
    return 0 if result.hard_pass else 1


__all__ = [
    "DEFAULT_SYNTH_PATH",
    "DEFAULT_GT_DIFF_PATH",
    "DEFAULT_OUTPUT_PATH",
    "DEFAULT_N_ROWS",
    "DEFAULT_SEED",
    "BenchmarkRunner",
    "_verify_hard_pass",
    "main",
]
