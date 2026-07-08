"""M2-12 replay_deep 一致性深度化测试.

覆盖:

- UUIDv5 diff_id 在跨调用下的稳定性(同输入 → 同 UUID)
- 文件内容变化 → diff_id 变化
- _hash_input / _canonical_hash 与 compute_diff_id 的一致性
- _entries_match 容忍(timestamp + 置信度波动)
- 抽样策略(样本数 < samples 时退化为全量)
- deep_replay 一致率 ≥99.5% 硬验收(≥1000 字段级抽样)
- deep_replay_summary 输出格式
- deep_replay_from_log 从 JSONL 文件加载 + runner 调用
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from discharge_tri_reconcile.reconcile.audit_log import (
    AUDIT_NAMESPACE,
    AuditEntry,
    AuditLog,
    compute_diff_id,
)
from discharge_tri_reconcile.reconcile.diff_classifier import (
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_MISSING,
    DIFF_TYPE_RANGE_OVERFLOW,
)
from discharge_tri_reconcile.reconcile.rule_engine import (
    SEVERITY_FAIL,
    SEVERITY_PASS,
    SEVERITY_WARN,
)
from discharge_tri_reconcile.reconcile.replay_deep import (
    CONFIDENCE_TOLERANCE,
    DEFAULT_SAMPLE_SEED,
    DEFAULT_SAMPLE_SIZE,
    DeepReplayResult,
    FieldComparison,
    _entries_match,
    _entry_key,
    _hash_input,
    _sample_entries,
    deep_replay,
    deep_replay_from_log,
    deep_replay_summary,
)


def _make_entry(
    field_name: str = "days",
    rule_id: str = "R03",
    diff_type: str = DIFF_TYPE_CALIBER_MISMATCH,
    severity: str = SEVERITY_FAIL,
    inpatient_no: str = "<EXAMPLE_INP_NO>",
    source_pdf_page: int = 2,
    source_pdf_bbox: Dict[str, float] = None,
    source_csv_row: int = 3,
    source_xml_xpath: str = "./Settlement/Records/Record/days",
    values: Dict[str, Any] = None,
    message: str = "测试差异",
    timestamp: str = "2026-07-08T00:00:00Z",
    diff_id: str = "",
) -> AuditEntry:
    return AuditEntry(
        diff_id=diff_id,
        inpatient_no=inpatient_no,
        field_name=field_name,
        rule_id=rule_id,
        diff_type=diff_type,
        severity=severity,
        source_pdf_page=source_pdf_page,
        source_pdf_bbox=source_pdf_bbox
        or {"x0": 10, "top": 20, "x1": 100, "bottom": 50},
        source_csv_row=source_csv_row,
        source_xml_xpath=source_xml_xpath,
        values=dict(values) if values else {"pdf": 9, "his": 11, "xml": 9},
        message=message,
        timestamp=timestamp,
    )


# ---------------------------------------------------------------------------
# diff_id / UUIDv5 / _hash_input
# ---------------------------------------------------------------------------


class TestHashInput(unittest.TestCase):
    """_hash_input 与 compute_diff_id 的一致性 + 稳定性."""

    def test_hash_input_is_sha256_hex(self):
        h = _hash_input({"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                          "medical_xml_path": "c.xml", "vendor": "a"})
        self.assertEqual(len(h), 64)
        # hex 字符
        int(h, 16)

    def test_hash_input_stable_across_calls(self):
        h1 = _hash_input({"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                          "medical_xml_path": "c.xml", "vendor": "a"})
        h2 = _hash_input({"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                          "medical_xml_path": "c.xml", "vendor": "a"})
        self.assertEqual(h1, h2)

    def test_hash_input_changes_when_content_changes(self):
        with tempfile.TemporaryDirectory() as td:
            pdf = Path(td) / "a.pdf"
            csv = Path(td) / "b.csv"
            xml = Path(td) / "c.xml"
            pdf.write_bytes(b"v1")
            csv.write_text("h\n", encoding="utf-8")
            xml.write_text("<x/>", encoding="utf-8")
            inputs = {"pdf_path": str(pdf), "his_csv_path": str(csv),
                      "medical_xml_path": str(xml), "vendor": "a"}
            h1 = _hash_input(inputs)
            pdf.write_bytes(b"v2")
            h2 = _hash_input(inputs)
            self.assertNotEqual(h1, h2)

    def test_hash_input_missing_files_permissive(self):
        h1 = _hash_input({"pdf_path": "/nonexistent/a.pdf",
                          "his_csv_path": "/nonexistent/b.csv",
                          "medical_xml_path": "/nonexistent/c.xml",
                          "vendor": "a"})
        h2 = _hash_input({"pdf_path": "/nonexistent/a.pdf",
                          "his_csv_path": "/nonexistent/b.csv",
                          "medical_xml_path": "/nonexistent/c.xml",
                          "vendor": "a"})
        self.assertEqual(h1, h2)
        # 路径变化 → hash 变化
        h3 = _hash_input({"pdf_path": "/nonexistent/a2.pdf",
                          "his_csv_path": "/nonexistent/b.csv",
                          "medical_xml_path": "/nonexistent/c.xml",
                          "vendor": "a"})
        self.assertNotEqual(h1, h3)

    def test_hash_input_extras_influence(self):
        base = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                "medical_xml_path": "c.xml", "vendor": "a"}
        h1 = _hash_input(base)
        h2 = _hash_input({**base, "dict_version": "2024"})
        h3 = _hash_input({**base, "dict_version": "2025"})
        self.assertNotEqual(h1, h2)
        self.assertNotEqual(h2, h3)


class TestDeepReplayUUIDv5(unittest.TestCase):
    """deep_replay 产出的 diff_id 在跨调用下稳定(基于 _hash_input)."""

    def _entries(self, n: int = 3) -> List[AuditEntry]:
        return [
            _make_entry(
                field_name="days" if i % 2 == 0 else "rescue_count",
                rule_id="R03" if i % 2 == 0 else "R04",
            )
            for i in range(n)
        ]

    def test_diff_id_stable_across_calls(self):
        inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                  "medical_xml_path": "c.xml", "vendor": "a"}
        r1 = deep_replay(inputs, self._entries(), self._entries())
        r2 = deep_replay(inputs, self._entries(), self._entries())
        self.assertEqual(r1.diff_id, r2.diff_id)
        self.assertEqual(len(r1.diff_id), 36)
        # UUIDv5 版本位
        version = int(r1.diff_id.split("-")[2][0])
        self.assertEqual(version, 5)

    def test_diff_id_matches_compute_diff_id(self):
        """deep_replay.diff_id 与 audit_log.compute_diff_id 同一 inputs 同 UUID."""
        inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                  "medical_xml_path": "c.xml", "vendor": "a"}
        result = deep_replay(inputs, self._entries(), self._entries())
        # expected_diff_id 与 compute_diff_id(inputs) 应完全一致
        self.assertEqual(result.expected_diff_id, compute_diff_id(inputs))

    def test_diff_id_changes_when_input_changes(self):
        base = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                "medical_xml_path": "c.xml", "vendor": "a"}
        r_a = deep_replay(base, self._entries(), self._entries())
        r_b = deep_replay({**base, "vendor": "b"}, self._entries(),
                           self._entries())
        self.assertNotEqual(r_a.diff_id, r_b.diff_id)

    def test_diff_id_changes_when_file_content_changes(self):
        with tempfile.TemporaryDirectory() as td:
            pdf = Path(td) / "a.pdf"
            csv = Path(td) / "b.csv"
            xml = Path(td) / "c.xml"
            pdf.write_bytes(b"v1")
            csv.write_text("h\n", encoding="utf-8")
            xml.write_text("<x/>", encoding="utf-8")
            inputs = {"pdf_path": str(pdf), "his_csv_path": str(csv),
                      "medical_xml_path": str(xml), "vendor": "a"}
            r1 = deep_replay(inputs, self._entries(), self._entries())
            pdf.write_bytes(b"v2")
            r2 = deep_replay(inputs, self._entries(), self._entries())
            self.assertNotEqual(r1.diff_id, r2.diff_id)


# ---------------------------------------------------------------------------
# _entries_match:容忍逻辑
# ---------------------------------------------------------------------------


class TestEntriesMatch(unittest.TestCase):
    """_entries_match 容忍 timestamp + 数值置信度,严格比对来源定位 + message."""

    def test_identical_entries_match(self):
        h = _make_entry()
        r = _make_entry()
        match, drift = _entries_match(h, r)
        self.assertTrue(match)
        self.assertEqual(drift, [])

    def test_timestamp_does_not_cause_drift(self):
        # 我们的比对不直接比对 timestamp 字段(values 内也无 timestamp),
        # 但即便 message 旁挂载 timestamp 差异,也不应误报 message 漂移
        h = _make_entry(timestamp="2026-07-08T00:00:00Z")
        r = _make_entry(timestamp="2026-07-08T00:00:01Z")
        match, _ = _entries_match(h, r)
        self.assertTrue(match)

    def test_confidence_within_tolerance_matches(self):
        # 数值 confidence 字段差异 ≤ CONFIDENCE_TOLERANCE → 一致
        h = _make_entry(values={"pdf": 9, "his": 11, "xml": 9,
                                  "confidence": 0.95})
        r = _make_entry(values={"pdf": 9, "his": 11, "xml": 9,
                                  "confidence": 0.95 + CONFIDENCE_TOLERANCE})
        match, _ = _entries_match(h, r)
        self.assertTrue(match)

    def test_confidence_outside_tolerance_mismatches(self):
        h = _make_entry(values={"pdf": 9, "his": 11, "xml": 9,
                                  "confidence": 0.95})
        r = _make_entry(values={"pdf": 9, "his": 11, "xml": 9,
                                  "confidence": 0.95 + CONFIDENCE_TOLERANCE + 0.05})
        match, drift = _entries_match(h, r)
        self.assertFalse(match)
        self.assertIn("values.confidence", drift)

    def test_source_locator_mismatch_detected(self):
        h = _make_entry(source_csv_row=3)
        r = _make_entry(source_csv_row=4)
        match, drift = _entries_match(h, r)
        self.assertFalse(match)
        self.assertIn("source_csv_row", drift)

    def test_source_pdf_page_mismatch_detected(self):
        h = _make_entry(source_pdf_page=2)
        r = _make_entry(source_pdf_page=3)
        match, drift = _entries_match(h, r)
        self.assertFalse(match)
        self.assertIn("source_pdf_page", drift)

    def test_source_xml_xpath_mismatch_detected(self):
        h = _make_entry(source_xml_xpath="./Settlement/days")
        r = _make_entry(source_xml_xpath="./Settlement/Records/Record/days")
        match, drift = _entries_match(h, r)
        self.assertFalse(match)
        self.assertIn("source_xml_xpath", drift)

    def test_message_mismatch_detected(self):
        h = _make_entry(message="msg-1")
        r = _make_entry(message="msg-2")
        match, drift = _entries_match(h, r)
        self.assertFalse(match)
        self.assertIn("message", drift)

    def test_inpatient_no_mismatch_detected(self):
        h = _make_entry(inpatient_no="<EXAMPLE_INP_NO_A>")
        r = _make_entry(inpatient_no="<EXAMPLE_INP_NO_B>")
        match, drift = _entries_match(h, r)
        self.assertFalse(match)
        self.assertIn("inpatient_no", drift)

    def test_field_name_mismatch_detected(self):
        h = _make_entry(field_name="days")
        r = _make_entry(field_name="rescue_count")
        match, drift = _entries_match(h, r)
        self.assertFalse(match)
        self.assertIn("key(field_name,rule_id,diff_type,severity)", drift)


# ---------------------------------------------------------------------------
# _sample_entries
# ---------------------------------------------------------------------------


class TestSampleEntries(unittest.TestCase):
    """抽样策略 + 退化路径."""

    def test_sample_full_when_less_than_requested(self):
        entries = [_make_entry(field_name=f"f{i}") for i in range(5)]
        out = _sample_entries(entries, samples=10, seed=42)
        self.assertEqual(len(out), 5)

    def test_sample_partial_with_seed_reproducible(self):
        entries = [_make_entry(field_name=f"f{i}") for i in range(100)]
        out1 = _sample_entries(entries, samples=10, seed=42)
        out2 = _sample_entries(entries, samples=10, seed=42)
        self.assertEqual([e.field_name for e in out1],
                         [e.field_name for e in out2])

    def test_sample_size_matches_request(self):
        entries = [_make_entry(field_name=f"f{i}") for i in range(200)]
        out = _sample_entries(entries, samples=50, seed=42)
        self.assertEqual(len(out), 50)


# ---------------------------------------------------------------------------
# deep_replay:一致率计算
# ---------------------------------------------------------------------------


class TestDeepReplayConsistency(unittest.TestCase):
    """deep_replay 一致率 + 硬验收."""

    def _build_entries(self, n: int, base_diff_type: str = DIFF_TYPE_CALIBER_MISMATCH,
                        base_field: str = "days", base_rule: str = "R03") -> List[AuditEntry]:
        return [
            _make_entry(
                field_name=base_field,
                rule_id=base_rule,
                diff_type=base_diff_type,
            )
            for _ in range(n)
        ]

    def test_perfect_consistency_when_identical(self):
        n = 100
        entries = self._build_entries(n)
        inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                  "medical_xml_path": "c.xml", "vendor": "a"}
        result = deep_replay(inputs, entries, entries, samples=50)
        self.assertEqual(result.consistent_count, 50)
        self.assertEqual(result.samples_compared, 50)
        self.assertEqual(result.consistency_ratio, 1.0)
        self.assertEqual(result.verdict, "PASS")

    def test_zero_consistency_when_no_match(self):
        h = self._build_entries(10)
        r = self._build_entries(10, base_field="different_field",
                                  base_rule="R99")
        inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                  "medical_xml_path": "c.xml", "vendor": "a"}
        result = deep_replay(inputs, h, r, samples=10)
        self.assertEqual(result.consistent_count, 0)
        self.assertEqual(result.consistency_ratio, 0.0)
        self.assertEqual(result.verdict, "FAIL")

    def test_partial_consistency_with_some_drift(self):
        h = self._build_entries(10)
        # 7 条完全一致 + 3 条 message 不同
        r = list(h)
        for i in (1, 3, 5):
            r[i] = _make_entry(
                field_name=h[i].field_name,
                rule_id=h[i].rule_id,
                diff_type=h[i].diff_type,
                message="different",
            )
        inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                  "medical_xml_path": "c.xml", "vendor": "a"}
        result = deep_replay(inputs, h, r, samples=10)
        self.assertEqual(result.consistent_count, 7)
        self.assertAlmostEqual(result.consistency_ratio, 0.7, places=4)
        self.assertEqual(result.verdict, "FAIL")

    def test_threshold_pass_at_995(self):
        # 995/1000 → ratio=0.995 → PASS(默认 threshold)
        h = self._build_entries(1000)
        r = list(h)
        # 5 条 message 不同 → 995/1000 = 0.995
        for i in range(5):
            r[i] = _make_entry(
                field_name=h[i].field_name,
                rule_id=h[i].rule_id,
                diff_type=h[i].diff_type,
                message="drift",
            )
        inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                  "medical_xml_path": "c.xml", "vendor": "a"}
        result = deep_replay(inputs, h, r, samples=1000, seed=42)
        self.assertEqual(result.consistent_count, 995)
        self.assertEqual(result.samples_compared, 1000)
        self.assertEqual(result.consistency_ratio, 0.995)
        self.assertEqual(result.verdict, "PASS")

    def test_threshold_fail_below_995(self):
        # 994/1000 → ratio=0.994 → FAIL
        h = self._build_entries(1000)
        r = list(h)
        for i in range(6):
            r[i] = _make_entry(
                field_name=h[i].field_name,
                rule_id=h[i].rule_id,
                diff_type=h[i].diff_type,
                message="drift",
            )
        inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                  "medical_xml_path": "c.xml", "vendor": "a"}
        result = deep_replay(inputs, h, r, samples=1000, seed=42)
        self.assertEqual(result.consistent_count, 994)
        self.assertEqual(result.consistency_ratio, 0.994)
        self.assertEqual(result.verdict, "FAIL")

    def test_fallback_to_full_comparison_when_under_sample(self):
        """历史条目数 < samples → 全量比对 + note 说明."""
        h = self._build_entries(50)
        r = list(h)
        r[0] = _make_entry(field_name=h[0].field_name,
                            rule_id=h[0].rule_id,
                            diff_type=h[0].diff_type,
                            message="drift")
        inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                  "medical_xml_path": "c.xml", "vendor": "a"}
        result = deep_replay(inputs, h, r, samples=1000, seed=42)
        # 全量比对:49/50 一致
        self.assertEqual(result.samples_compared, 50)
        self.assertEqual(result.consistent_count, 49)
        self.assertAlmostEqual(result.consistency_ratio, 0.98, places=4)
        self.assertIn("全量比对", result.note)

    def test_empty_historical_returns_perfect_ratio(self):
        inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                  "medical_xml_path": "c.xml", "vendor": "a"}
        result = deep_replay(inputs, [], self._build_entries(3), samples=1000)
        # 空集视为 1.0(无差异则无需校验)
        self.assertEqual(result.consistency_ratio, 1.0)
        self.assertIn("历史条目为空", result.note)

    def test_invalid_samples_raises(self):
        with self.assertRaises(ValueError):
            deep_replay({}, [], [], samples=0)

    def test_invalid_threshold_raises(self):
        with self.assertRaises(ValueError):
            deep_replay({}, [], [], samples=10, threshold=1.5)
        with self.assertRaises(ValueError):
            deep_replay({}, [], [], samples=10, threshold=-0.1)

    def test_include_comparisons_flag(self):
        h = self._build_entries(3)
        r = list(h)
        r[0] = _make_entry(field_name=h[0].field_name,
                            rule_id=h[0].rule_id,
                            diff_type=h[0].diff_type,
                            message="drift")
        inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                  "medical_xml_path": "c.xml", "vendor": "a"}
        # 默认不返回 comparisons
        r1 = deep_replay(inputs, h, r, samples=3)
        self.assertEqual(r1.comparisons, [])
        # include_comparisons=True 返回明细
        r2 = deep_replay(inputs, h, r, samples=3, include_comparisons=True)
        self.assertEqual(len(r2.comparisons), 3)
        # 第 1 条 drift
        self.assertFalse(r2.comparisons[0].match)
        self.assertIn("message", r2.comparisons[0].drift_fields)


# ---------------------------------------------------------------------------
# deep_replay_summary
# ---------------------------------------------------------------------------


class TestDeepReplaySummary(unittest.TestCase):
    """单行总结格式 + verdict."""

    def test_summary_format_pass(self):
        h = [_make_entry()] * 100
        inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                  "medical_xml_path": "c.xml", "vendor": "a"}
        result = deep_replay(inputs, h, h, samples=100)
        summary = deep_replay_summary(result)
        self.assertIn("diff_id=", summary)
        self.assertIn("consistency=", summary)
        self.assertIn("verdict=PASS", summary)
        self.assertIn("threshold=", summary)

    def test_summary_format_fail(self):
        h = [_make_entry()] * 5
        r = [_make_entry(field_name="different")] * 5
        inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                  "medical_xml_path": "c.xml", "vendor": "a"}
        result = deep_replay(inputs, h, r, samples=5)
        summary = deep_replay_summary(result)
        self.assertIn("verdict=FAIL", summary)


# ---------------------------------------------------------------------------
# deep_replay_from_log
# ---------------------------------------------------------------------------


class TestDeepReplayFromLog(unittest.TestCase):
    """从 audit.log JSONL 文件加载 + runner 调用 + 一致率."""

    def _write_audit_log(self, td: Path, entries: List[AuditEntry]) -> Path:
        log = AuditLog(diff_id="diff-from-log")
        for e in entries:
            log.entries.append(e)
        path = td / "audit.log"
        log.export(path)
        return path

    def test_perfect_consistency_from_log(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            entries = [_make_entry()] * 50
            path = self._write_audit_log(td_p, entries)
            # runner 返回与历史完全相同的条目
            def runner(inputs):
                return ("diff-from-log", entries)
            inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                      "medical_xml_path": "c.xml", "vendor": "a"}
            result = deep_replay_from_log(path, inputs, runner, samples=50)
            self.assertEqual(result.samples_compared, 50)
            self.assertEqual(result.consistent_count, 50)
            self.assertEqual(result.verdict, "PASS")

    def test_runner_returns_dict_entries(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            entries = [_make_entry()] * 10
            path = self._write_audit_log(td_p, entries)
            # runner 返回 dict 列表(兼容历史调用方);包含完整来源定位四元组
            def runner(inputs):
                return ("diff-from-log", [
                    {"field_name": "days", "rule_id": "R03",
                     "diff_type": DIFF_TYPE_CALIBER_MISMATCH,
                     "severity": SEVERITY_FAIL,
                     "inpatient_no": "<EXAMPLE_INP_NO>",
                     "source_pdf_page": 2,
                     "source_pdf_bbox": {"x0": 10, "top": 20, "x1": 100,
                                          "bottom": 50},
                     "source_csv_row": 3,
                     "source_xml_xpath": "./Settlement/Records/Record/days",
                     "message": "测试差异",
                     "values": {"pdf": 9, "his": 11, "xml": 9}}
                ] * 10)
            inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                      "medical_xml_path": "c.xml", "vendor": "a"}
            result = deep_replay_from_log(path, inputs, runner, samples=10)
            self.assertEqual(result.samples_compared, 10)
            self.assertEqual(result.consistency_ratio, 1.0)

    def test_empty_log_returns_perfect_ratio(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            path = self._write_audit_log(td_p, [])
            def runner(inputs):
                return ("diff-empty", [])
            inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                      "medical_xml_path": "c.xml", "vendor": "a"}
            result = deep_replay_from_log(path, inputs, runner, samples=1000)
            self.assertEqual(result.consistency_ratio, 1.0)


# ---------------------------------------------------------------------------
# DeepReplayResult 数据类
# ---------------------------------------------------------------------------


class TestDeepReplayResult(unittest.TestCase):
    """DeepReplayResult dataclass + passed/to_dict."""

    def test_to_dict_keys(self):
        result = DeepReplayResult(
            diff_id="diff-x",
            expected_diff_id="diff-x",
            samples_requested=100,
            samples_compared=50,
            consistent_count=50,
            consistency_ratio=1.0,
        )
        d = result.to_dict()
        for key in ("diff_id", "expected_diff_id", "samples_requested",
                    "samples_compared", "consistent_count",
                    "consistency_ratio", "threshold", "verdict",
                    "timestamp_now", "note", "comparisons_count"):
            self.assertIn(key, d)

    def test_passed_property_pass(self):
        result = DeepReplayResult(
            diff_id="d", expected_diff_id="d",
            samples_requested=10, samples_compared=10,
            consistent_count=10, consistency_ratio=1.0,
        )
        self.assertTrue(result.passed)

    def test_passed_property_fail(self):
        result = DeepReplayResult(
            diff_id="d", expected_diff_id="d",
            samples_requested=10, samples_compared=10,
            consistent_count=5, consistency_ratio=0.5,
        )
        self.assertFalse(result.passed)

    def test_verdict_auto_computed_in_post_init(self):
        result = DeepReplayResult(
            diff_id="d", expected_diff_id="d",
            samples_requested=10, samples_compared=10,
            consistent_count=10, consistency_ratio=0.999,
        )
        self.assertEqual(result.verdict, "PASS")
        self.assertTrue(result.passed)

        result2 = DeepReplayResult(
            diff_id="d", expected_diff_id="d",
            samples_requested=10, samples_compared=10,
            consistent_count=9, consistency_ratio=0.99,
        )
        self.assertEqual(result2.verdict, "FAIL")

    def test_timestamp_now_auto_filled(self):
        result = DeepReplayResult(
            diff_id="d", expected_diff_id="d",
            samples_requested=10, samples_compared=10,
            consistent_count=10, consistency_ratio=1.0,
        )
        self.assertNotEqual(result.timestamp_now, "")
        self.assertTrue(result.timestamp_now.endswith("Z"))

    def test_consistency_ratio_rounded(self):
        result = DeepReplayResult(
            diff_id="d", expected_diff_id="d",
            samples_requested=10, samples_compared=3,
            consistent_count=2, consistency_ratio=2 / 3,
        )
        self.assertEqual(result.consistency_ratio, 0.6667)


# ---------------------------------------------------------------------------
# 导入路径
# ---------------------------------------------------------------------------


class TestImports(unittest.TestCase):
    """模块导出与默认常量."""

    def test_default_sample_size_is_1000(self):
        self.assertEqual(DEFAULT_SAMPLE_SIZE, 1000)

    def test_default_seed_is_42(self):
        self.assertEqual(DEFAULT_SAMPLE_SEED, 42)

    def test_confidence_tolerance_reasonable(self):
        self.assertGreater(CONFIDENCE_TOLERANCE, 0)
        self.assertLess(CONFIDENCE_TOLERANCE, 0.05)

    def test_via_package_import(self):
        from discharge_tri_reconcile.reconcile import (
            DeepReplayResult as DRR,
            deep_replay as dr,
            deep_replay_summary as drs,
            deep_replay_from_log as drfl,
        )
        self.assertIs(DRR, DeepReplayResult)
        self.assertIs(dr, deep_replay)
        self.assertIs(drs, deep_replay_summary)
        self.assertIs(drfl, deep_replay_from_log)


if __name__ == "__main__":
    unittest.main()