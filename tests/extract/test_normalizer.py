"""tests/extract/test_normalizer.py

覆盖 DictionaryLoader 的字典加载与字段归一:

1. 加载路径:默认 config/dictionaries/ 三套字典加载成功
2. 归一结果:
   - ICD-10 code 命中 / alias 命中 / 未编码 / 大小写归一
   - ICD-9-CM-3 code 命中 / 未编码
   - 医保目录 code 命中 / 甲乙丙类 / restriction
3. 版本一致性:
   - source_version 与字典版本一致 → OK + version_match=True
   - 不一致 → VERSION_MISMATCH + version_match=False
   - source_version=None → 不视为不一致(version_match=True;lookup OK 优先)
   - detect_version_conflict:字段名启发式映射 / 显式 code_system / 未知字段
4. 错误路径:
   - 字典目录不存在 / 字典文件缺失 / YAML 损坏 / __meta__.version 缺失
   - 非 str/None 类型输入 → TypeError
5. 元信息:
   - dict_versions() 返回三套字典版本号
   - entry_count() 反映加载条目数
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest
import yaml

from discharge_tri_reconcile.extract.normalizer import (
    CODE_SYSTEM_ICD10,
    CODE_SYSTEM_ICD9CM3,
    CODE_SYSTEM_MEDICARE,
    LOOKUP_EMPTY_INPUT,
    LOOKUP_NOT_FOUND,
    LOOKUP_OK,
    LOOKUP_VERSION_MISMATCH,
    DictConfigError,
    DictSchemaError,
    DictionaryLoader,
    NormalizeResult,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def loader() -> DictionaryLoader:
    """默认字典目录加载器(模块级单例,避免重复 IO)."""
    return DictionaryLoader()


@pytest.fixture()
def tmp_dict_dir(tmp_path: Path) -> Path:
    """为单测试生成临时字典目录(可被写入)."""
    return tmp_path


def _write_dict(
    path: Path,
    *,
    version: str = "2024",
    code_system: str = "ICD10",
    entries: list = None,
) -> Path:
    payload: Dict[str, Any] = {
        "__meta__": {
            "code_system": code_system,
            "version": version,
            "language": "zh-CN",
            "source": "test-fixture",
        },
        "entries": entries or [],
    }
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# 默认加载
# ---------------------------------------------------------------------------


class TestDefaultLoad:
    def test_default_dir_exists(self, loader: DictionaryLoader) -> None:
        assert loader.dict_dir.exists()
        assert loader.dict_dir.is_dir()

    def test_three_dicts_loaded(self, loader: DictionaryLoader) -> None:
        versions = loader.dict_versions()
        assert CODE_SYSTEM_ICD10 in versions
        assert CODE_SYSTEM_ICD9CM3 in versions
        assert CODE_SYSTEM_MEDICARE in versions
        assert versions[CODE_SYSTEM_ICD10] == "2024"
        assert versions[CODE_SYSTEM_ICD9CM3] == "2024"
        assert versions[CODE_SYSTEM_MEDICARE] == "2024"

    def test_dict_version_returns_meta(self, loader: DictionaryLoader) -> None:
        v = loader.dict_version(CODE_SYSTEM_ICD10)
        assert v.version == "2024"
        assert v.code_system == CODE_SYSTEM_ICD10
        assert "ICD-10" in v.label

    def test_entry_counts_positive(self, loader: DictionaryLoader) -> None:
        # 默认示例字典每套至少 10 条
        assert loader.entry_count(CODE_SYSTEM_ICD10) >= 10
        assert loader.entry_count(CODE_SYSTEM_ICD9CM3) >= 10
        assert loader.entry_count(CODE_SYSTEM_MEDICARE) >= 7


# ---------------------------------------------------------------------------
# ICD-10 归一
# ---------------------------------------------------------------------------


class TestNormalizeIcd10:
    def test_hit_by_code(self, loader: DictionaryLoader) -> None:
        r = loader.normalize_icd10("I50.9", source_version="2024")
        assert r.lookup_status == LOOKUP_OK
        assert r.canonical_code == "I50.9"
        assert r.canonical_name == "心力衰竭,未特指"
        assert r.category == "心血管系统"
        assert r.matched_by == "code"
        assert r.version_match is True
        assert r.expected_version == "2024"

    def test_hit_by_alias(self, loader: DictionaryLoader) -> None:
        # I50.9 的 alias: I509 / 心衰
        r = loader.normalize_icd10("心衰", source_version="2024")
        assert r.lookup_status == LOOKUP_OK
        assert r.canonical_code == "I50.9"
        assert r.canonical_name == "心力衰竭,未特指"
        assert r.matched_by == "alias"

    def test_case_insensitive_code(self, loader: DictionaryLoader) -> None:
        r = loader.normalize_icd10("i50.9", source_version="2024")
        assert r.lookup_status == LOOKUP_OK
        assert r.canonical_code == "I50.9"
        assert r.matched_by == "code"

    def test_not_in_dict_but_valid_format(self, loader: DictionaryLoader) -> None:
        # Z99.9 格式合法但不在示例字典中
        r = loader.normalize_icd10("Z99.9", source_version="2024")
        assert r.lookup_status == LOOKUP_NOT_FOUND
        assert r.canonical_code == "Z99.9"
        assert r.canonical_name == ""
        assert r.matched_by == ""

    def test_invalid_format_marks_format_invalid(
        self, loader: DictionaryLoader
    ) -> None:
        # 1234 不符合 ICD-10 字母开头规则
        r = loader.normalize_icd10("1234", source_version="2024")
        assert r.lookup_status == LOOKUP_NOT_FOUND
        assert r.matched_by == "format_invalid"

    def test_empty_input(self, loader: DictionaryLoader) -> None:
        r = loader.normalize_icd10("", source_version="2024")
        assert r.lookup_status == LOOKUP_EMPTY_INPUT
        assert r.input_code is None  # 空值统一为 None
        r2 = loader.normalize_icd10(None, source_version="2024")
        assert r2.lookup_status == LOOKUP_EMPTY_INPUT
        assert r2.input_code is None

    def test_non_str_input_raises_typeerror(
        self, loader: DictionaryLoader
    ) -> None:
        with pytest.raises(TypeError):
            loader.normalize_icd10(123)  # type: ignore[arg-type]

    def test_strip_whitespace(self, loader: DictionaryLoader) -> None:
        r = loader.normalize_icd10("  I50.9  ", source_version="2024")
        assert r.lookup_status == LOOKUP_OK
        assert r.canonical_code == "I50.9"


# ---------------------------------------------------------------------------
# ICD-9-CM-3 归一
# ---------------------------------------------------------------------------


class TestNormalizeIcd9cm3:
    def test_hit(self, loader: DictionaryLoader) -> None:
        r = loader.normalize_icd9cm3("39.61", source_version="2024")
        assert r.lookup_status == LOOKUP_OK
        assert r.canonical_name == "体外循环辅助开放性心脏手术"
        assert r.category == "循环系统手术"

    def test_hit_by_alias(self, loader: DictionaryLoader) -> None:
        # 51.23 alias: 腹腔镜胆囊切除 / LC
        r = loader.normalize_icd9cm3("LC", source_version="2024")
        assert r.lookup_status == LOOKUP_OK
        assert r.canonical_code == "51.23"
        assert r.matched_by == "alias"

    def test_not_in_dict(self, loader: DictionaryLoader) -> None:
        r = loader.normalize_icd9cm3("99.99", source_version="2024")
        assert r.lookup_status == LOOKUP_NOT_FOUND
        assert r.canonical_code == "99.99"
        assert r.matched_by == ""

    def test_invalid_format_letter_prefix(
        self, loader: DictionaryLoader
    ) -> None:
        # ICD-9-CM-3 不允许字母开头
        r = loader.normalize_icd9cm3("A50.9", source_version="2024")
        assert r.lookup_status == LOOKUP_NOT_FOUND
        assert r.matched_by == "format_invalid"


# ---------------------------------------------------------------------------
# 医保目录归一
# ---------------------------------------------------------------------------


class TestNormalizeMedicare:
    def test_hit_category_jia(self, loader: DictionaryLoader) -> None:
        r = loader.normalize_medicare("A001", source_version="2024")
        assert r.lookup_status == LOOKUP_OK
        assert r.category == "甲类"
        assert r.restriction == ""

    def test_hit_category_yi_with_restriction(
        self, loader: DictionaryLoader
    ) -> None:
        r = loader.normalize_medicare("B100", source_version="2024")
        assert r.lookup_status == LOOKUP_OK
        assert r.category == "乙类"
        assert "急性心肌梗死" in r.restriction

    def test_hit_category_bing(self, loader: DictionaryLoader) -> None:
        r = loader.normalize_medicare("C001", source_version="2024")
        assert r.lookup_status == LOOKUP_OK
        assert r.category == "丙类"
        assert r.canonical_name == "PET-CT 检查"

    def test_not_in_dict(self, loader: DictionaryLoader) -> None:
        r = loader.normalize_medicare("Z999", source_version="2024")
        assert r.lookup_status == LOOKUP_NOT_FOUND

    def test_invalid_format_digit_only(
        self, loader: DictionaryLoader
    ) -> None:
        # 纯数字无字母前缀视为格式错乱
        r = loader.normalize_medicare("123", source_version="2024")
        assert r.lookup_status == LOOKUP_NOT_FOUND
        assert r.matched_by == "format_invalid"


# ---------------------------------------------------------------------------
# 版本一致性
# ---------------------------------------------------------------------------


class TestVersionConsistency:
    def test_match_ok(self, loader: DictionaryLoader) -> None:
        r = loader.normalize_icd10("I50.9", source_version="2024")
        assert r.version_match is True
        assert r.lookup_status == LOOKUP_OK
        assert r.expected_version == "2024"
        assert r.source_version == "2024"

    def test_mismatch_marks_status(self, loader: DictionaryLoader) -> None:
        r = loader.normalize_icd10("I50.9", source_version="2023")
        assert r.version_match is False
        assert r.lookup_status == LOOKUP_VERSION_MISMATCH
        assert r.expected_version == "2024"
        assert r.source_version == "2023"
        # 字典仍命中(只是版本不一致)
        assert r.canonical_code == "I50.9"
        assert r.canonical_name == "心力衰竭,未特指"

    def test_none_source_version_treated_as_match(
        self, loader: DictionaryLoader
    ) -> None:
        # source_version 缺失:不视为 mismatch(M2 规则引擎另由
        # detect_version_conflict 显式标记 MISSING_SOURCE_VERSION)
        r = loader.normalize_icd10("I50.9", source_version=None)
        assert r.version_match is True
        assert r.lookup_status == LOOKUP_OK

    def test_whitespace_in_source_version(self, loader: DictionaryLoader) -> None:
        r = loader.normalize_icd10("I50.9", source_version=" 2024 ")
        assert r.version_match is True


# ---------------------------------------------------------------------------
# detect_version_conflict
# ---------------------------------------------------------------------------


class TestDetectVersionConflict:
    def test_match(self, loader: DictionaryLoader) -> None:
        out = loader.detect_version_conflict(
            field_name="primary_dx_code",
            source_version="2024",
        )
        assert out["version_match"] is True
        assert out["alert_level"] == "OK"
        assert out["expected_version"] == "2024"
        assert out["actual_version"] == "2024"

    def test_mismatch(self, loader: DictionaryLoader) -> None:
        out = loader.detect_version_conflict(
            field_name="primary_dx_code",
            source_version="2023",
        )
        assert out["version_match"] is False
        assert out["alert_level"] == "MISMATCH"
        assert "不一致" in out["alert_message"]

    def test_missing_source_version(self, loader: DictionaryLoader) -> None:
        out = loader.detect_version_conflict(
            field_name="primary_dx_code",
            source_version=None,
        )
        assert out["version_match"] is False
        assert out["alert_level"] == "MISSING_SOURCE_VERSION"
        assert "未携带字典版本号" in out["alert_message"]

    def test_inferred_code_system_surgery(
        self, loader: DictionaryLoader
    ) -> None:
        out = loader.detect_version_conflict(
            field_name="surgery_code",
            source_version="2024",
        )
        assert out["version_match"] is True
        # 推断为 ICD-9-CM-3
        # expected_version 应等于 icd9cm3 当前版本号
        icd9cm3_ver = loader.dict_version(CODE_SYSTEM_ICD9CM3).version
        assert out["expected_version"] == icd9cm3_ver

    def test_inferred_code_system_medicare(
        self, loader: DictionaryLoader
    ) -> None:
        out = loader.detect_version_conflict(
            field_name="medicare_code",
            source_version="2024",
        )
        medicare_ver = loader.dict_version(CODE_SYSTEM_MEDICARE).version
        assert out["expected_version"] == medicare_ver

    def test_unknown_field_name(self, loader: DictionaryLoader) -> None:
        out = loader.detect_version_conflict(
            field_name="random_field",
            source_version="2024",
        )
        assert out["version_match"] is False
        assert out["alert_level"] == "MISMATCH"
        assert "无法匹配到已注册字典系统" in out["alert_message"]

    def test_explicit_code_system(self, loader: DictionaryLoader) -> None:
        out = loader.detect_version_conflict(
            field_name="any_field",
            source_version="2024",
            code_system=CODE_SYSTEM_ICD10,
        )
        assert out["version_match"] is True
        assert out["expected_version"] == "2024"


# ---------------------------------------------------------------------------
# 错误路径
# ---------------------------------------------------------------------------


class TestErrorPaths:
    def test_missing_dict_dir(self, tmp_path: Path) -> None:
        with pytest.raises(DictConfigError, match="字典目录不存在"):
            DictionaryLoader(dict_dir=tmp_path / "does_not_exist")

    def test_path_is_file(self, tmp_path: Path) -> None:
        f = tmp_path / "not_a_dir"
        f.write_text("x", encoding="utf-8")
        with pytest.raises(DictConfigError, match="不是目录"):
            DictionaryLoader(dict_dir=f)

    def test_missing_dict_file(self, tmp_path: Path) -> None:
        # 只创建 2 个字典,缺一个 → 应抛 DictConfigError
        _write_dict(
            tmp_path / "icd10.yaml",
            version="2024",
            code_system="ICD10",
            entries=[{"code": "I50.9", "name": "x"}],
        )
        _write_dict(
            tmp_path / "icd9cm3.yaml",
            version="2024",
            code_system="ICD9CM3",
            entries=[{"code": "39.61", "name": "y"}],
        )
        # 缺 medicare_catalog.yaml
        with pytest.raises(DictConfigError, match="字典文件不存在"):
            DictionaryLoader(dict_dir=tmp_path)

    def test_missing_version_in_meta(self, tmp_path: Path) -> None:
        _write_dict(tmp_path / "icd10.yaml", version="", code_system="ICD10")
        _write_dict(
            tmp_path / "icd9cm3.yaml", version="2024", code_system="ICD9CM3",
            entries=[{"code": "39.61", "name": "y"}],
        )
        _write_dict(
            tmp_path / "medicare_catalog.yaml",
            version="2024",
            code_system="MEDICARE_CATALOG",
            entries=[{"code": "A001", "name": "z"}],
        )
        with pytest.raises(DictConfigError, match="__meta__.version 缺失"):
            DictionaryLoader(dict_dir=tmp_path)

    def test_corrupted_yaml(self, tmp_path: Path) -> None:
        (tmp_path / "icd10.yaml").write_text(
            "__meta__:\n  version: 2024\nentries:\n  - : :\n    invalid: [",
            encoding="utf-8",
        )
        _write_dict(
            tmp_path / "icd9cm3.yaml",
            version="2024",
            code_system="ICD9CM3",
            entries=[{"code": "39.61", "name": "y"}],
        )
        _write_dict(
            tmp_path / "medicare_catalog.yaml",
            version="2024",
            code_system="MEDICARE_CATALOG",
            entries=[{"code": "A001", "name": "z"}],
        )
        with pytest.raises(DictConfigError, match="YAML 解析失败"):
            DictionaryLoader(dict_dir=tmp_path)

    def test_entry_missing_code(self, tmp_path: Path) -> None:
        _write_dict(
            tmp_path / "icd10.yaml",
            version="2024",
            code_system="ICD10",
            entries=[{"name": "无 code 字段"}],  # 缺 code
        )
        _write_dict(
            tmp_path / "icd9cm3.yaml",
            version="2024",
            code_system="ICD9CM3",
            entries=[{"code": "39.61", "name": "y"}],
        )
        _write_dict(
            tmp_path / "medicare_catalog.yaml",
            version="2024",
            code_system="MEDICARE_CATALOG",
            entries=[{"code": "A001", "name": "z"}],
        )
        with pytest.raises(DictSchemaError, match="entry.code 缺失"):
            DictionaryLoader(dict_dir=tmp_path)

    def test_empty_entries_ok(self, tmp_path: Path) -> None:
        # 空 entries 允许:dict 加载但所有归一都返回 NOT_FOUND
        for name, sys_id in [
            ("icd10.yaml", "ICD10"),
            ("icd9cm3.yaml", "ICD9CM3"),
            ("medicare_catalog.yaml", "MEDICARE_CATALOG"),
        ]:
            _write_dict(tmp_path / name, version="2024", code_system=sys_id, entries=[])
        loader = DictionaryLoader(dict_dir=tmp_path)
        assert loader.entry_count(CODE_SYSTEM_ICD10) == 0
        r = loader.normalize_icd10("I50.9")
        assert r.lookup_status == LOOKUP_NOT_FOUND


# ---------------------------------------------------------------------------
# NormalizeResult.to_dict
# ---------------------------------------------------------------------------


class TestNormalizeResult:
    def test_to_dict_round_trip(self, loader: DictionaryLoader) -> None:
        r = loader.normalize_icd10("I50.9", source_version="2024")
        d = r.to_dict()
        assert d["input_code"] == "I50.9"
        assert d["canonical_code"] == "I50.9"
        assert d["canonical_name"] == "心力衰竭,未特指"
        assert d["lookup_status"] == LOOKUP_OK
        assert d["version_match"] is True
        assert d["matched_by"] == "code"

    def test_dataclass_field_completeness(self) -> None:
        # NormalizeResult 必须暴露以下字段(供 M2 规则引擎直接读)
        r = NormalizeResult(input_code="X")
        for f in (
            "input_code", "canonical_code", "canonical_name", "category",
            "restriction", "lookup_status", "version_match",
            "source_version", "expected_version", "matched_by",
        ):
            assert hasattr(r, f), f"NormalizeResult 缺字段: {f}"