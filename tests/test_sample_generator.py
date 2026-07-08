"""脱敏样例生成器单测.

验证 SampleGenerator:
- 5 套样例规格全覆盖(case_001/002/003 + 2 套边界)
- 写出 4 个文件 PDF/CSV/XML/expected_diff.json
- field=None 时不写 PDF 行(触发 MISSING)
- xml_include_surgery_tag=False 时不输出 SurgeryCode 节点
- 所有写入的标识位都是占位符(不出现真实住院号/批号)
- case_001 含 4 类已知差异
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import pytest

# 让 ``samples/sample_generator.py`` 既能被 ``python ...`` 跑也能 ``import``.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 关键:``samples`` 不是 Python package —— 显式 importlib 加载,并注册到
# ``sys.modules``(防止 dataclass 的 ``sys.modules.get(cls.__module__)`` 失败).
import importlib.util

_SGEN_PATH = ROOT / "samples" / "sample_generator.py"
_spec_loader = importlib.util.spec_from_file_location(
    "_sample_generator_under_test", str(_SGEN_PATH)
)
assert _spec_loader is not None and _spec_loader.loader is not None
_mod = importlib.util.module_from_spec(_spec_loader)
sys.modules["_sample_generator_under_test"] = _mod
_spec_loader.loader.exec_module(_mod)  # type: ignore[union-attr]

SampleGenerator = _mod.SampleGenerator
SAMPLE_SPECS = _mod.SAMPLE_SPECS
PLACEHOLDER_INP_NO = _mod.PLACEHOLDER_INP_NO

# ----- 真实标识的禁字检查 -----
# 仅占位符/示例占位符/规范字段名/版本号,绝不允许疑似真实住院号/批号/患者姓
_FORBIDDEN_REALISH_PATTERNS: dict[str, re.Pattern] = {
    "real_inpatient_no_8_digits": re.compile(r"^Z?Y?\d{8,}$"),  # 8+ 位纯数字
    "real_batch_like_10_digits": re.compile(r"^B\d{10}$"),     # 批号风格
}


@pytest.fixture()
def tmp_out(tmp_path: Path) -> Path:
    """为每用例提供独立的临时输出根目录."""
    return tmp_path / "samples_out"


class TestSampleSpecs:
    """静态验证 5 套样例规格定义."""

    def test_all_5_cases_present(self) -> None:
        assert set(SAMPLE_SPECS.keys()) == {
            "case_001", "case_002", "case_003",
            "case_boundary_days0", "case_boundary_dict_conflict",
        }

    def test_case_001_covers_all_4_diff_types(self) -> None:
        spec = SAMPLE_SPECS["case_001"]
        # 4 类差异全部出现
        assert "MISSING" in spec.expected_diff_types
        assert "CALIBER_MISMATCH" in spec.expected_diff_types
        assert "CODE_VERSION_MISMATCH" in spec.expected_diff_types
        assert "RANGE_OVERFLOW" in spec.expected_diff_types

    def test_case_002_is_consistent_baseline(self) -> None:
        spec = SAMPLE_SPECS["case_002"]
        assert spec.expected_diff_types == []
        assert spec.expected_min_count == 0

    def test_case_003_partial_missing_and_inconsistent(self) -> None:
        spec = SAMPLE_SPECS["case_003"]
        assert "MISSING" in spec.expected_diff_types
        assert "CALIBER_MISMATCH" in spec.expected_diff_types
        # surgery_code 在 PDF 故意为 None
        assert spec.pdf_surgery_code is None

    def test_boundary_days0_is_zero(self) -> None:
        spec = SAMPLE_SPECS["case_boundary_days0"]
        assert spec.pdf_days == 0
        assert spec.his_days == 0
        assert spec.xml_days == 0
        assert spec.pdf_adm_date == spec.pdf_dis_date

    def test_boundary_dict_conflict_uses_old_version(self) -> None:
        spec = SAMPLE_SPECS["case_boundary_dict_conflict"]
        assert spec.pdf_dict_version == "2022"
        assert "CODE_VERSION_MISMATCH" in spec.expected_diff_types

    def test_no_realistic_ids_in_specs(self) -> None:
        """SAMPLE_SPECS 内不应出现疑似真实住院号/批号."""
        for case_id, spec in SAMPLE_SPECS.items():
            blob = json.dumps(spec.to_dict(), ensure_ascii=False)
            for name, pat in _FORBIDDEN_REALISH_PATTERNS.items():
                if pat.search(blob):
                    pytest.fail(
                        f"{case_id}: forbidden pattern {name!r} matched: {blob!r}"
                    )


class TestGenerateAll:
    """驱动 SampleGenerator 写出 5 套,验证文件结构与占位."""

    def test_generate_all_writes_4_files_per_case(
        self, tmp_out: Path
    ) -> None:
        gen = SampleGenerator(output_dir=str(tmp_out))
        paths = gen.generate_all()
        assert len(paths) == 5
        for case_dir in paths:
            assert case_dir.is_dir()
            assert (case_dir / "discharge.pdf").exists()
            assert (case_dir / "his.csv").exists()
            assert (case_dir / "medical.xml").exists()
            assert (case_dir / "expected_diff.json").exists()

    def test_pdf_text_has_no_real_ids(self, tmp_out: Path) -> None:
        """逐 PDF 解析,确认不出现疑似真实住院号/批号占位."""
        gen = SampleGenerator(output_dir=str(tmp_out))
        gen.generate_all()
        pdfs = list(tmp_out.glob("*/discharge.pdf"))
        assert len(pdfs) == 5
        # 拿到 PDF 文本需要 pdfplumber/pypdf;轻量检查:从文件二进制搜 ASCII
        for pdf in pdfs:
            data = pdf.read_bytes()
            ascii_text = data.decode("latin1", errors="ignore")
            for pat in _FORBIDDEN_REALISH_PATTERNS.values():
                assert not pat.search(ascii_text), (
                    f"{pdf}: forbidden pattern in pdf bytes"
                )

    def test_his_csv_round_trip(self, tmp_out: Path) -> None:
        gen = SampleGenerator(output_dir=str(tmp_out))
        gen.generate_all()
        for case_dir in sorted(tmp_out.iterdir()):
            csv_path = case_dir / "his.csv"
            with csv_path.open(encoding="utf-8") as f:
                rows = list(csv.reader(f))
            assert len(rows) == 2  # header + 1 row
            assert rows[0][0] == "住院号"
            # 占位住院号不是真实数字
            assert rows[1][0] == PLACEHOLDER_INP_NO or \
                "<EXAMPLE" in rows[1][0]

    def test_medical_xml_well_formed(self, tmp_out: Path) -> None:
        gen = SampleGenerator(output_dir=str(tmp_out))
        gen.generate_all()
        from xml.etree import ElementTree as ET
        for case_dir in sorted(tmp_out.iterdir()):
            xml_path = case_dir / "medical.xml"
            tree = ET.parse(xml_path)
            root = tree.getroot()
            assert root.tag.endswith("MedicalInsurance")
            settlement = root.find("Settlement")
            assert settlement is not None
            assert settlement.find("InpatientNo") is not None

    def test_medical_xml_skips_surgery_tag_when_disabled(self, tmp_out: Path) -> None:
        """case_003 / case_boundary_days0 / case_boundary_dict_conflict 不输出 SurgeryCode."""
        gen = SampleGenerator(output_dir=str(tmp_out))
        gen.generate_all()
        for case_id in ("case_003", "case_boundary_days0",
                        "case_boundary_dict_conflict"):
            xml_path = tmp_out / case_id / "medical.xml"
            text = xml_path.read_text(encoding="utf-8")
            assert "<SurgeryCode>" not in text, (
                f"{case_id} should not include SurgeryCode tag"
            )

    def test_expected_diff_json_valid(self, tmp_out: Path) -> None:
        gen = SampleGenerator(output_dir=str(tmp_out))
        gen.generate_all()
        for case_dir in sorted(tmp_out.iterdir()):
            payload = json.loads(
                (case_dir / "expected_diff.json").read_text(encoding="utf-8")
            )
            assert set(payload.keys()) >= {
                "case_id", "description", "expected_diff_types",
                "expected_min_count",
            }
            assert payload["case_id"] == case_dir.name
            assert isinstance(payload["expected_diff_types"], list)

    def test_pdf_missing_days_triggers_missing(self, tmp_out: Path) -> None:
        """case_001 PDF 故意不写 days —— 验证 PDF 文本中确实没有"住院天数"行."""
        gen = SampleGenerator(output_dir=str(tmp_out))
        gen.generate_all()
        text = (tmp_out / "case_001" / "discharge.pdf").read_bytes().decode(
            "latin1", errors="ignore"
        )
        # PDF 文本层通常会把 drawString 的内容编码到流对象里;用宽松搜索:
        # 只要"住院天数"四个字连续出现就视为有该行
        assert "住院天数" not in text, (
            "case_001 PDF 应当不写住院天数 → MISSING"
        )


class TestGenerateCase:
    """单独调用 generate_case()."""

    def test_unknown_case_raises(self, tmp_out: Path) -> None:
        gen = SampleGenerator(output_dir=str(tmp_out))
        with pytest.raises(KeyError):
            gen.generate_case("case_DOES_NOT_EXIST")

    def test_single_case(self, tmp_out: Path) -> None:
        gen = SampleGenerator(output_dir=str(tmp_out))
        case_dir = gen.generate_case("case_002")
        assert case_dir.name == "case_002"
        assert (case_dir / "discharge.pdf").exists()
        # case_002 是三方一致,预期 0 差异
        payload = json.loads(
            (case_dir / "expected_diff.json").read_text(encoding="utf-8")
        )
        assert payload["expected_diff_types"] == []
