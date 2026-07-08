"""M2-4 audit_log 留痕测试."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from discharge_tri_reconcile.reconcile.audit_log import (
    AUDIT_NAMESPACE,
    DEFAULT_REPLAY_CONSISTENCY_THRESHOLD,
    INPUT_HASH_KEYS,
    AuditEntry,
    AuditLog,
    ReplayResult,
    compute_diff_id,
    diff_id_from_records,
)
from discharge_tri_reconcile.reconcile.diff_classifier import (
    DIFF_TYPE_CALIBER_MISMATCH,
    DIFF_TYPE_MISSING,
    DIFF_TYPE_RANGE_OVERFLOW,
)
from discharge_tri_reconcile.reconcile.rule_engine import (
    SEVERITY_FAIL,
    SEVERITY_WARN,
)


class TestComputeDiffId(unittest.TestCase):
    """UUIDv5 diff_id 计算的稳定性测试."""

    def test_diff_id_is_uuid_string(self):
        inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                  "medical_xml_path": "c.xml", "vendor": "a"}
        d = compute_diff_id(inputs)
        self.assertEqual(len(d), 36)
        self.assertEqual(d.count("-"), 4)
        # 应是 UUIDv5(版本位为 5 → 倒数第二段首位)
        version = int(d.split("-")[2][0])
        self.assertEqual(version, 5)

    def test_diff_id_stable_across_calls(self):
        inputs = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                  "medical_xml_path": "c.xml", "vendor": "a"}
        d1 = compute_diff_id(inputs)
        d2 = compute_diff_id(inputs)
        d3 = compute_diff_id(dict(inputs))
        self.assertEqual(d1, d2)
        self.assertEqual(d1, d3)

    def test_diff_id_changes_when_vendor_changes(self):
        base = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                "medical_xml_path": "c.xml"}
        d_a = compute_diff_id({**base, "vendor": "a"})
        d_b = compute_diff_id({**base, "vendor": "b"})
        self.assertNotEqual(d_a, d_b)

    def test_diff_id_changes_when_path_changes(self):
        d1 = compute_diff_id({"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                              "medical_xml_path": "c.xml", "vendor": "a"})
        d2 = compute_diff_id({"pdf_path": "a2.pdf", "his_csv_path": "b.csv",
                              "medical_xml_path": "c.xml", "vendor": "a"})
        self.assertNotEqual(d1, d2)

    def test_diff_id_extras_influence(self):
        base = {"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                "medical_xml_path": "c.xml", "vendor": "a"}
        d1 = compute_diff_id(base)
        d2 = compute_diff_id({**base, "dict_version": "2024"})
        d3 = compute_diff_id({**base, "dict_version": "2025"})
        self.assertNotEqual(d1, d2)
        self.assertNotEqual(d2, d3)

    def test_diff_id_missing_keys_are_blank(self):
        # 缺 key 视为空串,不抛异常
        d = compute_diff_id({"pdf_path": "a.pdf"})
        self.assertEqual(len(d), 36)

    def test_diff_id_from_records_signature(self):
        with tempfile.TemporaryDirectory() as td:
            pdf = Path(td) / "a.pdf"
            csv = Path(td) / "b.csv"
            xml = Path(td) / "c.xml"
            pdf.write_bytes(b"PDF-CONTENT-v1")
            csv.write_text("h\n", encoding="utf-8")
            xml.write_text("<x/>", encoding="utf-8")
            d1 = diff_id_from_records(pdf, csv, xml, vendor="a")
            d2 = diff_id_from_records(pdf, csv, xml, vendor="a")
            self.assertEqual(d1, d2)
            # 内容变化 → hash 变化
            pdf.write_bytes(b"PDF-CONTENT-v2")
            d3 = diff_id_from_records(pdf, csv, xml, vendor="a")
            self.assertNotEqual(d1, d3)

    def test_diff_id_from_records_missing_file_is_permissive(self):
        # 文件缺失不应抛异常:diff_id 仅用于标识与回放,不应成为阻断路径;
        # 缺失文件会被当作「普通字符串」参与哈希。
        d1 = diff_id_from_records(
            "/nonexistent/a.pdf",
            "/nonexistent/b.csv",
            "/nonexistent/c.xml",
            vendor="a",
        )
        d2 = diff_id_from_records(
            "/nonexistent/a.pdf",
            "/nonexistent/b.csv",
            "/nonexistent/c.xml",
            vendor="a",
        )
        self.assertEqual(d1, d2)
        # 路径变化 → hash 变化
        d3 = diff_id_from_records(
            "/nonexistent/a2.pdf",
            "/nonexistent/b.csv",
            "/nonexistent/c.xml",
            vendor="a",
        )
        self.assertNotEqual(d1, d3)

    def test_diff_id_hash_order_independent(self):
        # key 顺序不影响 hash(按 INPUT_HASH_KEYS 规范排序)
        d1 = compute_diff_id({"pdf_path": "a", "his_csv_path": "b",
                              "medical_xml_path": "c", "vendor": "a"})
        d2 = compute_diff_id({"vendor": "a", "medical_xml_path": "c",
                              "his_csv_path": "b", "pdf_path": "a"})
        self.assertEqual(d1, d2)


class TestAuditEntry(unittest.TestCase):
    """AuditEntry dataclass 字段完整性测试."""

    def test_default_timestamp_auto_filled(self):
        e = AuditEntry(
            diff_id="d1", inpatient_no="X", field_name="days",
            rule_id="R03", diff_type=DIFF_TYPE_CALIBER_MISMATCH,
            severity=SEVERITY_FAIL,
        )
        self.assertNotEqual(e.timestamp, "")
        self.assertTrue(e.timestamp.endswith("Z"))

    def test_to_dict_contains_all_keys(self):
        e = AuditEntry(
            diff_id="d1", inpatient_no="X", field_name="days",
            rule_id="R03", diff_type=DIFF_TYPE_CALIBER_MISMATCH,
            severity=SEVERITY_FAIL,
            source_pdf_page=2, source_pdf_bbox={"x0": 10, "top": 20,
                                                  "x1": 100, "bottom": 50},
            source_csv_row=3, source_xml_xpath="./Settlement/Records/Record/days",
            values={"pdf": 9, "his": 11, "xml": 9},
            message="住院天数三方不一致",
        )
        d = e.to_dict()
        for key in ("diff_id", "inpatient_no", "field_name", "rule_id",
                    "diff_type", "severity", "source_pdf_page",
                    "source_pdf_bbox", "source_csv_row", "source_xml_xpath",
                    "values", "message", "timestamp"):
            self.assertIn(key, d)
        self.assertEqual(d["values"]["pdf"], 9)
        self.assertEqual(d["source_pdf_bbox"]["x0"], 10)


class TestAuditLogAppend(unittest.TestCase):
    """append() 全 kwargs 接口 + append_record() 便捷入口测试."""

    def setUp(self):
        self.log = AuditLog(diff_id="diff-test-1")

    def test_append_full_kwargs(self):
        e = self.log.append(
            diff_id="",
            field="days",
            rule_id="R03",
            diff_type=DIFF_TYPE_CALIBER_MISMATCH,
            severity=SEVERITY_FAIL,
            inpatient_no="<EXAMPLE_INP_NO>",
            source_pdf_page=2,
            source_pdf_bbox={"x0": 10, "top": 20, "x1": 100, "bottom": 50},
            source_csv_row=3,
            source_xml_xpath="./Settlement/Records/Record/days",
            values={"pdf": 9, "his": 11, "xml": 9},
            message="住院天数三方不一致",
        )
        self.assertEqual(len(self.log), 1)
        # diff_id 空时回退到 self._diff_id
        self.assertEqual(e.diff_id, "diff-test-1")
        self.assertEqual(e.field_name, "days")

    def test_append_explicit_diff_id_overrides(self):
        e = self.log.append(
            diff_id="custom-diff",
            field="rescue_count",
            rule_id="R04",
            diff_type=DIFF_TYPE_RANGE_OVERFLOW,
            severity=SEVERITY_FAIL,
        )
        self.assertEqual(e.diff_id, "custom-diff")

    def test_append_record_uses_self_diff_id_when_blank(self):
        entry = AuditEntry(
            diff_id="", inpatient_no="X", field_name="days",
            rule_id="R03", diff_type=DIFF_TYPE_CALIBER_MISMATCH,
            severity=SEVERITY_FAIL,
        )
        self.log.append_record(entry)
        self.assertEqual(self.log.entries[0].diff_id, "diff-test-1")

    def test_append_multiple_entries(self):
        for i in range(5):
            self.log.append(
                field=f"f{i}",
                rule_id="R01",
                diff_type=DIFF_TYPE_MISSING,
                severity=SEVERITY_FAIL,
            )
        self.assertEqual(len(self.log), 5)


class TestAuditLogQuery(unittest.TestCase):
    """by_diff_id / by_field / by_inpatient_no 过滤测试."""

    def setUp(self):
        self.log = AuditLog()
        self.log.append(diff_id="d1", field="days", rule_id="R03",
                        diff_type=DIFF_TYPE_CALIBER_MISMATCH,
                        severity=SEVERITY_FAIL,
                        inpatient_no="X1")
        self.log.append(diff_id="d1", field="rescue_count", rule_id="R04",
                        diff_type=DIFF_TYPE_RANGE_OVERFLOW,
                        severity=SEVERITY_FAIL,
                        inpatient_no="X1")
        self.log.append(diff_id="d2", field="days", rule_id="R03",
                        diff_type=DIFF_TYPE_CALIBER_MISMATCH,
                        severity=SEVERITY_FAIL,
                        inpatient_no="X2")

    def test_by_diff_id(self):
        d1 = self.log.by_diff_id("d1")
        self.assertEqual(len(d1), 2)
        d2 = self.log.by_diff_id("d2")
        self.assertEqual(len(d2), 1)
        self.assertEqual(self.log.by_diff_id("d-nonexistent"), [])

    def test_by_field(self):
        days = self.log.by_field("days")
        self.assertEqual(len(days), 2)

    def test_by_inpatient_no(self):
        x1 = self.log.by_inpatient_no("X1")
        self.assertEqual(len(x1), 2)
        self.assertEqual(len(self.log.by_inpatient_no(None)), 3)


class TestAuditLogExport(unittest.TestCase):
    """JSONL 落盘 + load 往返 + header 解析测试."""

    def setUp(self):
        self.log = AuditLog(diff_id="diff-export-test")
        self.log.append(diff_id="", field="days", rule_id="R03",
                        diff_type=DIFF_TYPE_CALIBER_MISMATCH,
                        severity=SEVERITY_FAIL,
                        inpatient_no="<EXAMPLE_INP_NO>",
                        source_pdf_page=2, source_csv_row=3,
                        source_xml_xpath="./Settlement/Records/Record/days",
                        values={"pdf": 9, "his": 11, "xml": 9},
                        message="住院天数三方不一致")
        self.log.append(diff_id="", field="rescue_count", rule_id="R04",
                        diff_type=DIFF_TYPE_RANGE_OVERFLOW,
                        severity=SEVERITY_WARN,
                        inpatient_no="<EXAMPLE_INP_NO>",
                        source_pdf_page=2, source_csv_row=3,
                        source_xml_xpath="./Settlement/Records/Record/rescue_count",
                        values={"pdf": 0, "his": 1, "xml": 0},
                        message="抢救次数三方不一致")

    def test_export_jsonl_format(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.log"
            self.log.export(path)
            self.assertTrue(path.exists())
            lines = [l for l in path.read_text(encoding="utf-8").splitlines()
                     if l.strip()]
            self.assertEqual(len(lines), 3)  # 1 header + 2 entries
            # 首行 header
            header = json.loads(lines[0])
            self.assertEqual(header["_kind"], "audit_log_header")
            self.assertEqual(header["diff_id"], "diff-export-test")
            self.assertEqual(header["entry_count"], 2)
            # 后续行为 AuditEntry
            entry1 = json.loads(lines[1])
            self.assertEqual(entry1["diff_id"], "diff-export-test")
            self.assertEqual(entry1["field_name"], "days")
            self.assertEqual(entry1["values"]["pdf"], 9)

    def test_export_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.log"
            self.log.export(path)
            loaded = AuditLog.load(path)
            self.assertEqual(loaded.diff_id, "diff-export-test")
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded.entries[0].field_name, "days")
            self.assertEqual(loaded.entries[0].values["his"], 11)
            self.assertEqual(loaded.entries[1].rule_id, "R04")

    def test_load_empty_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "empty.log"
            path.write_text("", encoding="utf-8")
            log = AuditLog.load(path)
            self.assertEqual(len(log), 0)
            self.assertEqual(log.diff_id, "")

    def test_load_nonexistent_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "nope.log"
            log = AuditLog.load(path)
            self.assertEqual(len(log), 0)

    def test_export_creates_parent_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            nested = Path(td) / "deep" / "nested" / "audit.log"
            self.log.export(nested)
            self.assertTrue(nested.exists())


class TestAuditLogReplay(unittest.TestCase):
    """replay() 三条路径:历史查询 / 哈希校验 / 完整重放."""

    def setUp(self):
        self.log = AuditLog()
        self.log.append(diff_id="d1", field="days", rule_id="R03",
                        diff_type=DIFF_TYPE_CALIBER_MISMATCH,
                        severity=SEVERITY_FAIL,
                        inpatient_no="X1")
        self.log.append(diff_id="d1", field="rescue_count", rule_id="R04",
                        diff_type=DIFF_TYPE_RANGE_OVERFLOW,
                        severity=SEVERITY_WARN,
                        inpatient_no="X1")

    def test_replay_historical_query_only(self):
        # 路径 1: 无 inputs 无 runner → 历史查询
        result = self.log.replay("d1")
        self.assertFalse(result.replayed)
        self.assertEqual(result.historical_count, 2)
        self.assertEqual(result.replayed_count, 0)
        self.assertTrue(result.match)

    def test_replay_historical_query_not_found(self):
        result = self.log.replay("d-nonexistent")
        self.assertEqual(result.historical_count, 0)
        self.assertFalse(result.match)

    def test_replay_hash_only_match(self):
        # 路径 2: 有 inputs 无 runner → 哈希校验
        with tempfile.TemporaryDirectory() as td:
            pdf = Path(td) / "a.pdf"
            csv = Path(td) / "b.csv"
            xml = Path(td) / "c.xml"
            pdf.write_bytes(b"P")
            csv.write_text("h\n", encoding="utf-8")
            xml.write_text("<x/>", encoding="utf-8")
            inputs = {"pdf_path": str(pdf), "his_csv_path": str(csv),
                      "medical_xml_path": str(xml), "vendor": "a"}
            target_diff_id = compute_diff_id(inputs)
            result = self.log.replay(target_diff_id, inputs=inputs)
            self.assertFalse(result.replayed)
            self.assertEqual(result.expected_diff_id, target_diff_id)
            self.assertTrue(result.match)

    def test_replay_hash_only_mismatch(self):
        # 哈希校验不匹配
        result = self.log.replay(
            "wrong-diff-id",
            inputs={"pdf_path": "a.pdf", "his_csv_path": "b.csv",
                    "medical_xml_path": "c.xml", "vendor": "a"},
        )
        self.assertFalse(result.match)
        self.assertNotEqual(result.expected_diff_id, "wrong-diff-id")

    def test_replay_full_runner_match(self):
        # 路径 3: 跑 runner 后比对
        # runner 返回与历史条目完全相同 → match=True
        runner = lambda inputs: ("d1", [
            {"field_name": "days", "rule_id": "R03",
             "diff_type": DIFF_TYPE_CALIBER_MISMATCH,
             "severity": SEVERITY_FAIL},
            {"field_name": "rescue_count", "rule_id": "R04",
             "diff_type": DIFF_TYPE_RANGE_OVERFLOW,
             "severity": SEVERITY_WARN},
        ])
        result = self.log.replay("d1", inputs={}, runner=runner)
        self.assertTrue(result.replayed)
        self.assertEqual(result.replayed_count, 2)
        self.assertEqual(result.consistency_ratio, 1.0)
        self.assertTrue(result.match)

    def test_replay_full_runner_partial_match(self):
        # runner 返回部分条目 → consistency_ratio < 1.0 但 match 视阈值而定
        runner = lambda inputs: ("d1", [
            {"field_name": "days", "rule_id": "R03",
             "diff_type": DIFF_TYPE_CALIBER_MISMATCH,
             "severity": SEVERITY_FAIL},
        ])
        result = self.log.replay("d1", inputs={}, runner=runner)
        # 历史 2 项 ∪ 重放 1 项 = 2 项,交集 1 项 → ratio = 0.5
        self.assertAlmostEqual(result.consistency_ratio, 0.5, places=4)

    def test_replay_full_runner_diff_id_mismatch(self):
        # runner 返回不同 diff_id → match=False
        runner = lambda inputs: ("different-id", [])
        result = self.log.replay("d1", inputs={}, runner=runner)
        self.assertFalse(result.match)
        self.assertEqual(result.expected_diff_id, "different-id")

    def test_replay_result_to_dict(self):
        result = self.log.replay("d1")
        d = result.to_dict()
        for key in ("diff_id", "replayed", "historical_count",
                    "replayed_count", "consistency_ratio", "match",
                    "expected_diff_id"):
            self.assertIn(key, d)


class TestAuditLogBindInputs(unittest.TestCase):
    """bind_inputs + set_diff_id 测试."""

    def test_bind_inputs_sets_diff_id(self):
        with tempfile.TemporaryDirectory() as td:
            pdf = Path(td) / "a.pdf"
            csv = Path(td) / "b.csv"
            xml = Path(td) / "c.xml"
            pdf.write_bytes(b"P")
            csv.write_text("h\n", encoding="utf-8")
            xml.write_text("<x/>", encoding="utf-8")
            log = AuditLog()
            d = log.bind_inputs({
                "pdf_path": str(pdf), "his_csv_path": str(csv),
                "medical_xml_path": str(xml), "vendor": "a",
            })
            self.assertEqual(log.diff_id, d)
            self.assertEqual(len(d), 36)
            # 后续 append 自动绑定该 diff_id
            log.append(field="days", rule_id="R03",
                       diff_type=DIFF_TYPE_CALIBER_MISMATCH,
                       severity=SEVERITY_FAIL)
            self.assertEqual(log.entries[0].diff_id, d)


class TestExports(unittest.TestCase):
    """模块导出与常量测试."""

    def test_input_hash_keys_content(self):
        self.assertIn("pdf_path", INPUT_HASH_KEYS)
        self.assertIn("his_csv_path", INPUT_HASH_KEYS)
        self.assertIn("medical_xml_path", INPUT_HASH_KEYS)
        self.assertIn("vendor", INPUT_HASH_KEYS)

    def test_audit_namespace_is_uuid(self):
        # AUDIT_NAMESPACE 应为 uuid.UUID 实例
        import uuid as _uuid
        self.assertIsInstance(AUDIT_NAMESPACE, _uuid.UUID)

    def test_default_threshold_reasonable(self):
        self.assertEqual(DEFAULT_REPLAY_CONSISTENCY_THRESHOLD, 0.995)
        self.assertGreater(DEFAULT_REPLAY_CONSISTENCY_THRESHOLD, 0.9)

    def test_via_package_import(self):
        # 从主包导入也能拿到
        from discharge_tri_reconcile.reconcile import (
            AuditLog as _AL,
            AuditEntry as _AE,
            compute_diff_id as _cdi,
        )
        self.assertIs(_AL, AuditLog)
        self.assertIs(_AE, AuditEntry)
        self.assertIs(_cdi, compute_diff_id)


if __name__ == "__main__":
    unittest.main()