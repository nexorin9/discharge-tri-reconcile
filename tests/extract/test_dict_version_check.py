"""tests/extract/test_dict_version_check.py

覆盖 DictVersionChecker 的字典版本一致性校验:

1. 加载路径:默认 config/dictionaries/ 三套字典版本加载成功
2. 单字段 check_field:
   - 版本一致 → OK + version_match=True
   - 版本不一致 → MISMATCH + version_match=False + alert_message 非空
   - source_version 缺失 → MISSING_SOURCE_VERSION
   - 未知字段名(未启发式映射)→ UNKNOWN_FIELD
   - 字典系统未注册(对应字典 YAML 缺失)→ DICT_MISSING
   - 显式 code_system 参数(覆盖启发式映射)
3. 聚合 aggregate_field_versions:
   - 多条记录中部分一致 / 部分不一致 / 部分缺失
   - Mapping / dataclass 两种输入形式
   - all_match 严格定义(无 MISMATCH + 无 MISSING_SOURCE_VERSION)
   - field_names 过滤参数
4. detect_version_conflict shim:返回字段集与 normalizer 一致
5. 热加载 reload():更新字典版本后版本号随之刷新
6. with_loader():绑定 DictionaryLoader 后版本号同步
7. 错误路径:PyYAML 缺失抛 DictVersionConfigError / 字典目录不存在
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import yaml

from discharge_tri_reconcile.extract.dict_version_check import (
    ALERT_DICT_MISSING,
    ALERT_MISMATCH,
    ALERT_MISSING_SOURCE_VERSION,
    ALERT_OK,
    ALERT_UNKNOWN_FIELD,
    DICT_FILENAMES,
    FIELD_TO_CODE_SYSTEM,
    VALID_ALERT_LEVELS,
    AggregateVersionStatus,
    DictVersionChecker,
    DictVersionConfigError,
    FieldVersionStatus,
)
from discharge_tri_reconcile.extract.normalizer import (
    CODE_SYSTEM_ICD10,
    CODE_SYSTEM_ICD9CM3,
    CODE_SYSTEM_MEDICARE,
    DictionaryLoader,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def checker() -> DictVersionChecker:
    """默认字典目录版本校验器(模块级单例,避免重复 IO)."""
    return DictVersionChecker()


@pytest.fixture()
def tmp_dict_dir(tmp_path: Path) -> Path:
    """为单测试生成临时字典目录(可被写入)."""
    return tmp_path


def _write_dict(
    path: Path,
    *,
    version: str = "2024",
    code_system: str = "ICD10",
) -> Path:
    payload: Dict[str, Any] = {
        "__meta__": {
            "code_system": code_system,
            "version": version,
            "language": "zh-CN",
            "source": "test-fixture",
        },
        "entries": [],
    }
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def _write_minimal_dicts(tmp_dict_dir: Path, *, version: str = "2024") -> None:
    """写齐三个最小字典 YAML(便于 DictVersionChecker 独立加载)."""
    _write_dict(tmp_dict_dir / "icd10.yaml", version=version, code_system=CODE_SYSTEM_ICD10)
    _write_dict(tmp_dict_dir / "icd9cm3.yaml", version=version, code_system=CODE_SYSTEM_ICD9CM3)
    _write_dict(
        tmp_dict_dir / "medicare_catalog.yaml",
        version=version,
        code_system=CODE_SYSTEM_MEDICARE,
    )


@pytest.fixture()
def tmp_checker(tmp_dict_dir: Path) -> DictVersionChecker:
    """基于临时字典目录的 DictVersionChecker."""
    _write_minimal_dicts(tmp_dict_dir)
    return DictVersionChecker(dict_dir=tmp_dict_dir)


# ---------------------------------------------------------------------------
# 1. 加载路径
# ---------------------------------------------------------------------------


class TestLoadVersions:
    def test_default_dict_dir_loads_three_versions(self, checker: DictVersionChecker) -> None:
        versions = checker.versions()
        assert set(versions.keys()) == {
            CODE_SYSTEM_ICD10,
            CODE_SYSTEM_ICD9CM3,
            CODE_SYSTEM_MEDICARE,
        }
        for v in versions.values():
            assert isinstance(v, str) and v

    def test_versions_match_normalizer_dict_versions(
        self, checker: DictVersionChecker
    ) -> None:
        """DictVersionChecker 加载的版本号应与 DictionaryLoader 一致."""
        loader = DictionaryLoader()
        assert checker.versions() == loader.dict_versions()

    def test_versions_returns_copy(self, checker: DictVersionChecker) -> None:
        v = checker.versions()
        v["HACK"] = "x"
        assert "HACK" not in checker.versions()

    def test_version_returns_none_for_unknown_system(
        self, checker: DictVersionChecker
    ) -> None:
        assert checker.version("NOT_A_SYSTEM") is None

    def test_valid_alert_levels_complete(self) -> None:
        # 防止未来新增 alert_level 忘记加入 VALID_ALERT_LEVELS
        assert set(VALID_ALERT_LEVELS) == {
            ALERT_OK,
            ALERT_MISMATCH,
            ALERT_MISSING_SOURCE_VERSION,
            ALERT_UNKNOWN_FIELD,
            ALERT_DICT_MISSING,
        }


# ---------------------------------------------------------------------------
# 2. check_field 单字段
# ---------------------------------------------------------------------------


class TestCheckField:
    def test_version_match_ok(self, tmp_checker: DictVersionChecker) -> None:
        st = tmp_checker.check_field("primary_dx_code", source_version="2024")
        assert isinstance(st, FieldVersionStatus)
        assert st.alert_level == ALERT_OK
        assert st.version_match is True
        assert st.expected_version == "2024"
        assert st.actual_version == "2024"
        assert st.code_system == CODE_SYSTEM_ICD10
        assert st.alert_message == ""

    def test_version_mismatch(self, tmp_checker: DictVersionChecker) -> None:
        st = tmp_checker.check_field("primary_dx_code", source_version="2023")
        assert st.alert_level == ALERT_MISMATCH
        assert st.version_match is False
        assert st.expected_version == "2024"
        assert st.actual_version == "2023"
        assert st.code_system == CODE_SYSTEM_ICD10
        assert "字典版本" in st.alert_message
        assert "2023" in st.alert_message
        assert "2024" in st.alert_message

    def test_version_mismatch_surgery(self, tmp_checker: DictVersionChecker) -> None:
        st = tmp_checker.check_field("surgery_code", source_version="v2023-legacy")
        assert st.alert_level == ALERT_MISMATCH
        assert st.code_system == CODE_SYSTEM_ICD9CM3
        assert st.expected_version == "2024"

    def test_missing_source_version(self, tmp_checker: DictVersionChecker) -> None:
        st = tmp_checker.check_field("primary_dx_code", source_version=None)
        assert st.alert_level == ALERT_MISSING_SOURCE_VERSION
        assert st.version_match is False
        assert st.expected_version == "2024"
        assert st.actual_version is None

    def test_empty_string_source_version_treated_as_missing(
        self, tmp_checker: DictVersionChecker
    ) -> None:
        st = tmp_checker.check_field("medicare_code", source_version="   ")
        assert st.alert_level == ALERT_MISSING_SOURCE_VERSION
        assert st.actual_version is None

    def test_unknown_field_no_heuristic_match(self, tmp_checker: DictVersionChecker) -> None:
        st = tmp_checker.check_field("random_custom_field", source_version="2024")
        assert st.alert_level == ALERT_UNKNOWN_FIELD
        assert st.version_match is False
        assert st.code_system is None
        assert "无法匹配到已注册字典系统" in st.alert_message

    def test_explicit_code_system_override(self, tmp_checker: DictVersionChecker) -> None:
        # 即使字段名不能启发式映射,显式 code_system 也能跑通
        st = tmp_checker.check_field(
            "weird_name",
            source_version="2024",
            code_system=CODE_SYSTEM_MEDICARE,
        )
        assert st.code_system == CODE_SYSTEM_MEDICARE
        assert st.alert_level == ALERT_OK

    def test_explicit_code_system_unknown(self, tmp_checker: DictVersionChecker) -> None:
        st = tmp_checker.check_field(
            "primary_dx_code",
            source_version="2024",
            code_system="FAKE_SYSTEM",
        )
        assert st.alert_level == ALERT_DICT_MISSING
        assert st.version_match is False

    def test_dict_missing_when_yaml_absent(self, tmp_dict_dir: Path) -> None:
        """仅写两个字典 YAML,缺失 medicare → MEDICARE 字段返回 DICT_MISSING."""
        _write_dict(
            tmp_dict_dir / "icd10.yaml",
            version="2024",
            code_system=CODE_SYSTEM_ICD10,
        )
        _write_dict(
            tmp_dict_dir / "icd9cm3.yaml",
            version="2024",
            code_system=CODE_SYSTEM_ICD9CM3,
        )
        c = DictVersionChecker(dict_dir=tmp_dict_dir)
        assert CODE_SYSTEM_MEDICARE not in c.versions()

        st = c.check_field("medicare_code", source_version="2024")
        assert st.alert_level == ALERT_DICT_MISSING
        assert st.expected_version is None

    def test_to_dict_round_trip(self, tmp_checker: DictVersionChecker) -> None:
        st = tmp_checker.check_field("primary_dx_code", source_version="2023")
        d = st.to_dict()
        assert d["field_name"] == "primary_dx_code"
        assert d["alert_level"] == ALERT_MISMATCH
        assert d["version_match"] is False
        assert d["expected_version"] == "2024"
        assert d["actual_version"] == "2023"

    def test_detect_version_conflict_shim_keys(self, tmp_checker: DictVersionChecker) -> None:
        """detect_version_conflict 返回 dict 字段集与 normalizer 一致."""
        d = tmp_checker.detect_version_conflict("primary_dx_code", "2024")
        assert set(d.keys()) == {
            "field_name",
            "version_match",
            "expected_version",
            "actual_version",
            "alert_level",
            "alert_message",
        }
        assert d["alert_level"] == ALERT_OK


# ---------------------------------------------------------------------------
# 3. aggregate_field_versions
# ---------------------------------------------------------------------------


@dataclass
class _FakeRecord:
    """用于测试 duck typing 的简易 Record."""

    primary_dx_code: Optional[str] = None
    surgery_code: Optional[str] = None
    medicare_code: Optional[str] = None


class TestAggregateFieldVersions:
    def test_aggregate_all_match(self, tmp_checker: DictVersionChecker) -> None:
        records = [
            {"primary_dx_code": "2024"},
            {"primary_dx_code": "2024"},
            {"primary_dx_code": "2024"},
        ]
        agg = tmp_checker.aggregate_field_versions(records)
        assert "primary_dx_code" in agg
        a = agg["primary_dx_code"]
        assert isinstance(a, AggregateVersionStatus)
        assert a.all_match is True
        assert a.mismatch_count == 0
        assert a.missing_count == 0
        assert a.total_records == 3
        assert a.unique_actual_versions == ["2024"]
        assert a.expected_version == "2024"

    def test_aggregate_with_mismatch_and_missing(self, tmp_checker: DictVersionChecker) -> None:
        records = [
            {"primary_dx_code": "2024"},  # OK
            {"primary_dx_code": "2023"},  # MISMATCH
            {"primary_dx_code": None},  # MISSING
            {"primary_dx_code": "2024"},
        ]
        agg = tmp_checker.aggregate_field_versions(records)
        a = agg["primary_dx_code"]
        assert a.total_records == 4
        assert a.mismatch_count == 1
        assert a.missing_count == 1
        assert a.all_match is False  # 有 MISMATCH 或 MISSING → False
        assert sorted(a.unique_actual_versions) == ["2023", "2024"]

    def test_aggregate_dataclass_input(self, tmp_checker: DictVersionChecker) -> None:
        records = [
            _FakeRecord(primary_dx_code="2024", surgery_code="2024"),
            _FakeRecord(primary_dx_code="2023", surgery_code="2024"),
        ]
        agg = tmp_checker.aggregate_field_versions(records)
        assert agg["primary_dx_code"].all_match is False
        assert agg["primary_dx_code"].mismatch_count == 1
        assert agg["surgery_code"].all_match is True

    def test_aggregate_field_names_filter(self, tmp_checker: DictVersionChecker) -> None:
        records = [
            {"primary_dx_code": "2024", "surgery_code": "2024", "unknown": "x"},
        ]
        # 显式只校验 primary_dx_code
        agg = tmp_checker.aggregate_field_versions(
            records, field_names=["primary_dx_code"]
        )
        assert set(agg.keys()) == {"primary_dx_code"}

    def test_aggregate_default_skips_unknown_fields(self, tmp_checker: DictVersionChecker) -> None:
        records = [{"primary_dx_code": "2024", "random_xyz": "2024"}]
        agg = tmp_checker.aggregate_field_versions(records)
        # 未在 FIELD_TO_CODE_SYSTEM 的字段默认不扫描
        assert "random_xyz" not in agg
        assert "primary_dx_code" in agg

    def test_aggregate_empty_records(self, tmp_checker: DictVersionChecker) -> None:
        agg = tmp_checker.aggregate_field_versions([])
        assert agg == {}

    def test_aggregate_to_dict_round_trip(self, tmp_checker: DictVersionChecker) -> None:
        records = [{"primary_dx_code": "2024"}]
        agg = tmp_checker.aggregate_field_versions(records)
        d = agg["primary_dx_code"].to_dict()
        assert d["field_name"] == "primary_dx_code"
        assert d["all_match"] is True
        assert isinstance(d["statuses"], list)
        assert len(d["statuses"]) == 1

    def test_aggregate_preserves_actual_version_order_first_seen(
        self, tmp_checker: DictVersionChecker
    ) -> None:
        records = [
            {"primary_dx_code": "2023"},
            {"primary_dx_code": "2024"},
            {"primary_dx_code": "2023"},
        ]
        agg = tmp_checker.aggregate_field_versions(records)
        # 首次出现的顺序
        assert agg["primary_dx_code"].unique_actual_versions == ["2023", "2024"]


# ---------------------------------------------------------------------------
# 4. reload / with_loader
# ---------------------------------------------------------------------------


class TestReloadAndWithLoader:
    def test_reload_picks_up_new_version(self, tmp_dict_dir: Path) -> None:
        _write_minimal_dicts(tmp_dict_dir, version="2024")
        c = DictVersionChecker(dict_dir=tmp_dict_dir)
        assert c.version(CODE_SYSTEM_ICD10) == "2024"

        # 改写字典版本号
        _write_minimal_dicts(tmp_dict_dir, version="2025")
        c.reload()
        assert c.version(CODE_SYSTEM_ICD10) == "2025"
        assert c.version(CODE_SYSTEM_ICD9CM3) == "2025"

    def test_with_loader_reuses_versions(self) -> None:
        loader = DictionaryLoader()
        expected = dict(loader.dict_versions())
        c = DictVersionChecker().with_loader(loader)
        assert c.versions() == expected

    def test_with_loader_then_reload_re_reads_loader(self) -> None:
        # 验证 with_loader 之后 reload 仍走 loader 路径
        loader = DictionaryLoader()
        c = DictVersionChecker().with_loader(loader)
        c.reload()
        assert c.versions() == dict(loader.dict_versions())


# ---------------------------------------------------------------------------
# 5. 错误路径
# ---------------------------------------------------------------------------


class TestErrorPaths:
    def test_dict_dir_not_exists(self, tmp_path: Path) -> None:
        missing = tmp_path / "no_such_dir"
        with pytest.raises(DictVersionConfigError):
            DictVersionChecker(dict_dir=missing)

    def test_dict_dir_is_file(self, tmp_path: Path) -> None:
        f = tmp_path / "not_a_dir.yaml"
        f.write_text("x: 1", encoding="utf-8")
        with pytest.raises(DictVersionConfigError):
            DictVersionChecker(dict_dir=f)

    def test_missing_version_field_in_yaml(self, tmp_dict_dir: Path) -> None:
        """__meta__.version 缺失的字典被跳过,不影响其他字典加载."""
        payload = {
            "__meta__": {"code_system": CODE_SYSTEM_ICD10, "language": "zh-CN"},
            "entries": [],
        }
        (tmp_dict_dir / "icd10.yaml").write_text(
            yaml.safe_dump(payload, allow_unicode=True),
            encoding="utf-8",
        )
        _write_dict(
            tmp_dict_dir / "icd9cm3.yaml",
            version="2024",
            code_system=CODE_SYSTEM_ICD9CM3,
        )
        _write_dict(
            tmp_dict_dir / "medicare_catalog.yaml",
            version="2024",
            code_system=CODE_SYSTEM_MEDICARE,
        )
        c = DictVersionChecker(dict_dir=tmp_dict_dir)
        # icd10 因 version 缺失未注册
        assert CODE_SYSTEM_ICD10 not in c.versions()
        assert c.version(CODE_SYSTEM_ICD9CM3) == "2024"


# ---------------------------------------------------------------------------
# 6. 启发式映射一致性
# ---------------------------------------------------------------------------


class TestHeuristicMapping:
    """保证 ``FIELD_TO_CODE_SYSTEM`` 与 normalizer 启发式映射保持一致."""

    def test_known_field_mappings(self, tmp_checker: DictVersionChecker) -> None:
        # 主诊断 → ICD10
        assert (
            tmp_checker.infer_code_system("primary_dx_code") == CODE_SYSTEM_ICD10
        )
        # 手术 → ICD9CM3
        assert (
            tmp_checker.infer_code_system("surgery_code") == CODE_SYSTEM_ICD9CM3
        )
        # 医保 → MEDICARE_CATALOG
        assert (
            tmp_checker.infer_code_system("medicare_code") == CODE_SYSTEM_MEDICARE
        )

    def test_unknown_field_returns_none(self, tmp_checker: DictVersionChecker) -> None:
        assert tmp_checker.infer_code_system("not_a_field") is None

    def test_non_string_input_returns_none(self, tmp_checker: DictVersionChecker) -> None:
        assert tmp_checker.infer_code_system(None) is None  # type: ignore[arg-type]
        assert tmp_checker.infer_code_system(123) is None  # type: ignore[arg-type]

    def test_field_to_code_system_keys_complete(self) -> None:
        # 防止未来删除字段启发式映射后此测试静默失败
        assert "primary_dx_code" in FIELD_TO_CODE_SYSTEM
        assert "surgery_code" in FIELD_TO_CODE_SYSTEM
        assert "medicare_code" in FIELD_TO_CODE_SYSTEM


# ---------------------------------------------------------------------------
# 7. 与 normalizer.detect_version_conflict 接口兼容
# ---------------------------------------------------------------------------


class TestNormalizerIntegration:
    """verify DictVersionChecker 在字段级返回结果与 normalizer 一致."""

    def test_check_field_matches_normalizer(self) -> None:
        c = DictVersionChecker()
        n = DictionaryLoader()
        # 同一字段同一 source_version 应给出相同的 alert_level / version_match
        for field_name in ("primary_dx_code", "surgery_code", "medicare_code"):
            for ver in ("2024", "2023", None, ""):
                st = c.check_field(field_name, ver)
                d = n.detect_version_conflict(field_name, ver)
                assert st.alert_level == d["alert_level"], (
                    f"{field_name} ver={ver!r}: "
                    f"checker={st.alert_level} vs normalizer={d['alert_level']}"
                )
                assert st.version_match == d["version_match"]
                assert st.expected_version == d["expected_version"]
                assert st.actual_version == d["actual_version"]