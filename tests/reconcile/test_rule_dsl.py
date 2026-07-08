"""M2-6 规则 DSL 单元测试:schema 校验、热加载、enabled=false 跳过、引擎衔接."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from discharge_tri_reconcile.reconcile.rule_dsl import (
    KNOWN_PREDICATES,
    RuleDefinition,
    RuleSchemaError,
    RuleSet,
    load_rules,
    parse_rules,
)
from discharge_tri_reconcile.reconcile.rule_engine import RuleEngine


REPO_RULES = Path(__file__).resolve().parents[2] / "config" / "rules.yaml"


# ---------------------------------------------------------------------------
# 打包的 config/rules.yaml 应可加载且 ≥8 条
# ---------------------------------------------------------------------------
def test_load_repo_rules_at_least_8():
    rules = load_rules(REPO_RULES)
    assert len(rules) >= 8
    ids = {r.id for r in rules}
    # 至少覆盖 R01..R08
    for rid in ("R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08"):
        assert rid in ids


def test_repo_rules_all_predicates_registered():
    rules = load_rules(REPO_RULES)
    for r in rules:
        assert r.predicate in KNOWN_PREDICATES


# ---------------------------------------------------------------------------
# schema 校验
# ---------------------------------------------------------------------------
def test_missing_required_field_raises():
    data = {"rules": [{"id": "R01", "name": "x", "severity": "FAIL"}]}  # 缺 predicate
    with pytest.raises(RuleSchemaError):
        parse_rules(data)


def test_bad_severity_raises():
    data = {
        "rules": [
            {"id": "R01", "name": "x", "predicate": "R01", "severity": "BOGUS"}
        ]
    }
    with pytest.raises(RuleSchemaError):
        parse_rules(data)


def test_unknown_predicate_raises():
    data = {
        "rules": [
            {"id": "RX", "name": "x", "predicate": "does_not_exist", "severity": "FAIL"}
        ]
    }
    with pytest.raises(RuleSchemaError):
        parse_rules(data)


def test_duplicate_id_raises():
    data = {
        "rules": [
            {"id": "R01", "name": "a", "predicate": "R01", "severity": "FAIL"},
            {"id": "R01", "name": "b", "predicate": "R02", "severity": "FAIL"},
        ]
    }
    with pytest.raises(RuleSchemaError):
        parse_rules(data)


def test_empty_rules_raises():
    with pytest.raises(RuleSchemaError):
        parse_rules({"rules": []})


def test_non_bool_enabled_raises():
    rule = RuleDefinition(
        id="R01", name="x", predicate="R01", severity="FAIL", enabled="yes"  # type: ignore[arg-type]
    )
    with pytest.raises(RuleSchemaError):
        rule.validate()


def test_bare_list_top_level_ok():
    data = [{"id": "R01", "name": "x", "predicate": "R01", "severity": "FAIL"}]
    rules = parse_rules(data)
    assert len(rules) == 1
    assert rules[0].id == "R01"


def test_missing_rules_key_raises():
    with pytest.raises(RuleSchemaError):
        parse_rules({"version": "1"})


def test_load_rules_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_rules(Path("/nonexistent/rules.yaml"))


# ---------------------------------------------------------------------------
# enabled=false 跳过
# ---------------------------------------------------------------------------
def test_enabled_false_skipped():
    data = {
        "rules": [
            {"id": "R01", "name": "a", "predicate": "R01", "severity": "FAIL", "enabled": True},
            {"id": "R02", "name": "b", "predicate": "R02", "severity": "FAIL", "enabled": False},
        ]
    }
    rs = RuleSet(path=Path("mem"), rules=parse_rules(data))
    assert rs.enabled_rule_ids() == ["R01"]
    assert rs.to_engine_enabled_set() == {"R01"}


def test_enabled_set_feeds_rule_engine():
    """启用集合可直接构造 RuleEngine 并限制生效规则."""
    data = {
        "rules": [
            {"id": "R01", "name": "a", "predicate": "R01", "severity": "FAIL"},
            {"id": "R10", "name": "b", "predicate": "R10", "severity": "WARN", "enabled": False},
        ]
    }
    rs = RuleSet(path=Path("mem"), rules=parse_rules(data))
    engine = RuleEngine(enabled_rules=rs.to_engine_enabled_set())
    assert engine.enabled_rule_ids() == ["R01"]


# ---------------------------------------------------------------------------
# 热加载
# ---------------------------------------------------------------------------
def _write_rules(path: Path, enabled_r02: bool) -> None:
    path.write_text(
        "rules:\n"
        "  - id: R01\n    name: a\n    predicate: R01\n    severity: FAIL\n    enabled: true\n"
        f"  - id: R02\n    name: b\n    predicate: R02\n    severity: FAIL\n    enabled: {str(enabled_r02).lower()}\n",
        encoding="utf-8",
    )


def test_hot_reload_detects_change(tmp_path: Path):
    p = tmp_path / "rules.yaml"
    _write_rules(p, enabled_r02=False)
    rs = RuleSet.from_file(p)
    assert rs.enabled_rule_ids() == ["R01"]

    # 未改动 → 无重载
    assert rs.hot_reload() is False

    # 改动并推进 mtime
    time.sleep(0.01)
    _write_rules(p, enabled_r02=True)
    # 强制 mtime 前进(某些文件系统精度低)
    import os

    st = p.stat()
    os.utime(p, (st.st_atime, st.st_mtime + 5))

    assert rs.hot_reload() is True
    assert rs.enabled_rule_ids() == ["R01", "R02"]


def test_hot_reload_invalid_keeps_raising(tmp_path: Path):
    p = tmp_path / "rules.yaml"
    _write_rules(p, enabled_r02=True)
    rs = RuleSet.from_file(p)

    import os

    p.write_text(
        "rules:\n  - id: R01\n    name: a\n    predicate: nope\n    severity: FAIL\n",
        encoding="utf-8",
    )
    st = p.stat()
    os.utime(p, (st.st_atime, st.st_mtime + 5))

    with pytest.raises(RuleSchemaError):
        rs.hot_reload()


def test_get_and_summary(tmp_path: Path):
    p = tmp_path / "rules.yaml"
    _write_rules(p, enabled_r02=True)
    rs = RuleSet.from_file(p)
    assert rs.get("R01").name == "a"
    assert rs.get("MISSING") is None
    summary = rs.summary()
    assert len(summary) == 2
    assert summary[0]["id"] == "R01"
