"""Tests for M3-2 · template_depth.py（事实陈述式 jinja2 模板深度化）.

覆盖范围：

- 4 大场景子模板（MISSING / CALIBER_MISMATCH / CODE_VERSION_MISMATCH /
  RANGE_OVERFLOW）的渲染与字段注入
- CALIBER_* 子类（CALIBER_DX / CALIBER_RESCUE / CALIBER_ABX）正确归一到
  CALIBER_MISMATCH 场景
- 多标签渲染（同一 diff 命中多个差异类型 → 多段拼接）
- 多医院适配（hospital_default / hospital_tertiary_a）
- 未知医院回退默认
- 事实陈述审计：模板默认渲染 5 条样例无敏感词
- 自定义 forbidden_words 命中抛 FactualSentenceError
- 缓存命中（场景 + 医院）
- list_scenarios / list_hospitals 探测
- to_template_vars 字段抽取（含 source_* 字段）
- 渲染结果不出现「扣分 / 违规 / 判定 / 有罪 / 检察官 / 法官」等 15 词族
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import pytest

from discharge_tri_reconcile.draft.template_depth import (
    DEFAULT_HOSPITAL_ID,
    FactualSentenceError,
    HospitalTemplate,
    SCENARIO_RENDER_ORDER,
    SCENARIO_TEMPLATE_FILES,
    TemplateRenderer,
    default_hospital_template,
)
from discharge_tri_reconcile.draft.keyword_audit import DEFAULT_FORBIDDEN_WORDS


# ---------------------------------------------------------------------------
# 路径常量：测试以仓库根为 cwd，所以模板目录用绝对路径
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = REPO_ROOT / "config" / "templates"


# ---------------------------------------------------------------------------
# Fixtures: 模拟 DiffRecord（与 reconcile.diff_classifier.DiffRecord 同名字段）
# ---------------------------------------------------------------------------


@dataclass
class FakeDiff:
    """与 reconcile.diff_classifier.DiffRecord 同名字段."""

    inpatient_no: str = "<EXAMPLE_INP_NO>"
    field_name: str = "primary_dx_code"
    diff_type: str = "CALIBER_MISMATCH"
    rule_id: str = "R05"
    rule_name: str = "主要诊断 ICD-10 命中字典"
    reason: str = "三方取值分别为 I50.9 / I50.900 / I50.90"
    values: Dict[str, Any] = field(
        default_factory=lambda: {
            "pdf": "I50.9",
            "his": "I50.900",
            "xml": "I50.90",
            "source_pdf_page": "p3",
            "source_csv_row": "42",
            "source_xml_xpath": "/Settlement/InpatientNo",
        }
    )
    diff_id: str = ""
    severity: str = "FAIL"
    message: str = ""
    expected: str = ""


def make_diff(**overrides) -> FakeDiff:
    base = FakeDiff()
    for k, v in overrides.items():
        setattr(base, k, v)
    return base


# ---------------------------------------------------------------------------
# 4 场景样例：覆盖每种差异类型 + CALIBER 子类
# ---------------------------------------------------------------------------

SCENARIO_SAMPLES: List[FakeDiff] = [
    make_diff(
        field_name="days",
        diff_type="RANGE_OVERFLOW",
        rule_id="R02",
        rule_name="住院天数范围",
        reason="天数 = 0 但 adm_date == dis_date，三方一致但越界",
        values={"pdf": "0", "his": "0", "xml": "0"},
    ),
    make_diff(
        field_name="primary_dx_code",
        diff_type="MISSING",
        rule_id="R01",
        rule_name="主诊断字段缺失",
        reason="PDF 出院小结未明确给出主诊断",
        values={"pdf": "", "his": "I50.9", "xml": "I50.9"},
    ),
    make_diff(
        field_name="icd10_code",
        diff_type="CODE_VERSION_MISMATCH",
        rule_id="R08",
        rule_name="字典版本一致",
        reason="院内字典版本 2023，医保平台字典 2024",
        values={"pdf": "I50.9", "his": "I50.9", "xml": "I50.900"},
    ),
    make_diff(
        field_name="rescue_count",
        diff_type="CALIBER_DX",  # 子类应归一到父类场景
        rule_id="R03",
        rule_name="抢救次数定义",
        reason="PDF 统计 5 次，HIS 统计 3 次",
        values={"pdf": "5", "his": "3", "xml": "3"},
    ),
    make_diff(
        field_name="abx_days",
        diff_type="CALIBER_ABX",
        rule_id="R06",
        rule_name="抗菌药使用天数定义",
        reason="PDF 10 天，HIS 7 天，XML 7 天",
        values={"pdf": "10", "his": "7", "xml": "7"},
    ),
]


# ---------------------------------------------------------------------------
# 基础 TemplateRenderer
# ---------------------------------------------------------------------------


@pytest.fixture
def renderer() -> TemplateRenderer:
    return TemplateRenderer(template_dir=str(TEMPLATE_DIR))


@pytest.fixture
def renderer_no_audit() -> TemplateRenderer:
    return TemplateRenderer(template_dir=str(TEMPLATE_DIR), auto_factual_check=False)


# ---------------------------------------------------------------------------
# 场景渲染
# ---------------------------------------------------------------------------


class TestScenarioRendering:
    """4 大场景子模板渲染 + CALIBER 子类归一."""

    def test_missing_scenario(self, renderer: TemplateRenderer) -> None:
        diff = make_diff(diff_type="MISSING")
        text = renderer.render_scenario(diff)
        assert "字段缺失事实陈述" in text
        assert "<EXAMPLE_INP_NO>" in text
        assert "primary_dx_code" in text
        assert "MISSING" in text
        # 关键事实元素都在
        assert "PDF" in text
        assert "HIS" in text
        assert "XML" in text

    def test_caliber_mismatch_scenario(self, renderer: TemplateRenderer) -> None:
        diff = make_diff(diff_type="CALIBER_MISMATCH")
        text = renderer.render_scenario(diff)
        assert "口径不一致事实陈述" in text
        assert "CALIBER_MISMATCH" in text

    def test_code_version_mismatch_scenario(self, renderer: TemplateRenderer) -> None:
        diff = make_diff(diff_type="CODE_VERSION_MISMATCH")
        text = renderer.render_scenario(diff)
        assert "编码字典版本不一致事实陈述" in text
        assert "CODE_VERSION_MISMATCH" in text

    def test_range_overflow_scenario(self, renderer: TemplateRenderer) -> None:
        diff = make_diff(diff_type="RANGE_OVERFLOW")
        text = renderer.render_scenario(diff)
        assert "数值或日期范围越界事实陈述" in text
        assert "RANGE_OVERFLOW" in text

    def test_caliber_subtype_normalizes_to_parent(
        self, renderer: TemplateRenderer
    ) -> None:
        """CALIBER_DX / CALIBER_RESCUE / CALIBER_ABX 复用 CALIBER_MISMATCH 场景模板."""
        for subtype in ("CALIBER_DX", "CALIBER_RESCUE", "CALIBER_ABX"):
            diff = make_diff(diff_type=subtype, field_name="rescue_count")
            text = renderer.render_scenario(diff, diff_type=subtype)
            assert "口径不一致事实陈述" in text, f"subtype={subtype} 未归一到 CALIBER_MISMATCH"
            assert "CALIBER_MISMATCH" in text

    def test_unknown_scenario_raises(self, renderer: TemplateRenderer) -> None:
        diff = make_diff(diff_type="MISSING")
        with pytest.raises(ValueError, match="未知差异类型"):
            renderer.render_scenario(diff, diff_type="NONSENSE_TYPE")

    def test_scenario_template_cache(self, renderer: TemplateRenderer) -> None:
        """二次访问应命中缓存（同一 filename）."""
        diff = make_diff()
        renderer.render_scenario(diff, diff_type="MISSING")
        assert "MISSING" in renderer._scenario_cache
        # 第二次不重新加载
        renderer._load_scenario_template("MISSING")  # noqa: SLF001


# ---------------------------------------------------------------------------
# 多标签渲染
# ---------------------------------------------------------------------------


class TestMultiLabelRendering:
    def test_multi_label_renders_all_scenarios(self, renderer: TemplateRenderer) -> None:
        diff = make_diff(diff_type="MISSING")  # primary
        text = renderer.render_scenarios(diff, ["MISSING", "RANGE_OVERFLOW"])
        assert "字段缺失事实陈述" in text
        assert "数值或日期范围越界事实陈述" in text
        # 渲染顺序：MISSING → RANGE_OVERFLOW
        idx_miss = text.index("字段缺失事实陈述")
        idx_over = text.index("数值或日期范围越界事实陈述")
        assert idx_miss < idx_over

    def test_multi_label_dedup(self, renderer: TemplateRenderer) -> None:
        diff = make_diff(diff_type="MISSING")
        text = renderer.render_scenarios(diff, ["MISSING", "MISSING", "MISSING"])
        # 三个 MISSING 应当只渲染一次（去重）
        assert text.count("字段缺失事实陈述") == 1

    def test_multi_label_caliber_subtype_dedup(self, renderer: TemplateRenderer) -> None:
        """CALIBER_DX + CALIBER_ABX → 都归一到 CALIBER_MISMATCH，只渲染一次."""
        diff = make_diff(diff_type="CALIBER_DX")
        text = renderer.render_scenarios(diff, ["CALIBER_DX", "CALIBER_ABX"])
        assert text.count("口径不一致事实陈述") == 1

    def test_render_scenarios_default_uses_diff_type(
        self, renderer: TemplateRenderer
    ) -> None:
        diff = make_diff(diff_type="CODE_VERSION_MISMATCH")
        text = renderer.render_scenarios(diff)  # 不传 diff_types
        assert "编码字典版本不一致事实陈述" in text


# ---------------------------------------------------------------------------
# 医院适配
# ---------------------------------------------------------------------------


class TestHospitalTemplates:
    def test_default_hospital(self, renderer: TemplateRenderer) -> None:
        ht = renderer._load_hospital_template(DEFAULT_HOSPITAL_ID)
        assert ht.hospital_id == DEFAULT_HOSPITAL_ID
        assert ht.hospital_name == "某三甲医院"
        assert ht.department == "医保办"

    def test_tertiary_a_hospital(self, renderer: TemplateRenderer) -> None:
        ht = renderer._load_hospital_template("tertiary_a")
        assert ht.hospital_id == "tertiary_a"
        assert "示例三甲医院 A" in ht.hospital_name
        assert ht.contact == "内线 8801"
        assert ht.report_no_prefix == "TA-RPT"
        assert ht.extra.get("region") == "直辖市"

    def test_unknown_hospital_falls_back_to_default(
        self, renderer: TemplateRenderer
    ) -> None:
        ht = renderer._load_hospital_template("nonexistent_hospital")
        # 未指定 → 回退默认
        assert ht.hospital_id == DEFAULT_HOSPITAL_ID

    def test_hospital_id_case_insensitive(self, renderer: TemplateRenderer) -> None:
        ht1 = renderer._load_hospital_template("TERTIARY_A")
        ht2 = renderer._load_hospital_template("tertiary_a")
        assert ht1.hospital_name == ht2.hospital_name

    def test_hospital_template_cache(self, renderer: TemplateRenderer) -> None:
        renderer._load_hospital_template("tertiary_a")
        assert "tertiary_a" in renderer._hospital_cache

    def test_list_hospitals_includes_default_and_yaml(
        self, renderer: TemplateRenderer
    ) -> None:
        ids = renderer.list_hospitals()
        assert DEFAULT_HOSPITAL_ID in ids
        assert "tertiary_a" in ids

    def test_list_scenarios(self, renderer: TemplateRenderer) -> None:
        scenarios = renderer.list_scenarios()
        assert set(scenarios) == set(SCENARIO_TEMPLATE_FILES.keys())
        # 渲染顺序：MISSING → CALIBER_MISMATCH → CODE_VERSION_MISMATCH → RANGE_OVERFLOW
        assert scenarios.index("MISSING") < scenarios.index("CALIBER_MISMATCH")


# ---------------------------------------------------------------------------
# 抬头 / 落款
# ---------------------------------------------------------------------------


class TestHeaderFooter:
    def test_header_default(self, renderer: TemplateRenderer) -> None:
        out = renderer.render_header(
            {"report_no": "RPT-2026-0001", "report_date": "2026-07-08",
             "inpatient_no": "<EXAMPLE_INP_NO>"},
        )
        assert "某三甲医院" in out
        assert "医保办" in out
        assert "RPT-RPT-2026-0001" in out  # prefix + report_no
        assert "2026-07-08" in out
        assert "<EXAMPLE_INP_NO>" in out

    def test_header_tertiary_a(self, renderer: TemplateRenderer) -> None:
        out = renderer.render_header(
            {"report_no": "2026-0007", "report_date": "2026-07-08",
             "inpatient_no": "<EXAMPLE_INP_NO>"},
            hospital_id="tertiary_a",
        )
        assert "示例三甲医院 A" in out
        assert "TA-RPT-2026-0007" in out
        assert "医疗保险办公室" in out

    def test_footer_default(self, renderer: TemplateRenderer) -> None:
        out = renderer.render_footer(
            {"contact": "内线 1234", "sign_date": "2026-07-08"},
        )
        assert "—— 完 ——" in out
        assert "医保办" in out
        assert "内线 1234" in out
        assert "2026-07-08" in out

    def test_footer_tertiary_a_no_department_in_footer(
        self, renderer: TemplateRenderer, tmp_path: Path
    ) -> None:
        """临时改写 tertiary_a 模板，验证 show_department_in_footer=false."""
        # 直接复用渲染器，但构造一个新的 HospitalTemplate
        ht = HospitalTemplate(
            hospital_id="custom",
            hospital_name="测试医院",
            department="测试科",
            contact="x",
            show_department_in_footer=False,
            show_finish_separator=False,
        )
        renderer._hospital_cache["custom"] = ht  # noqa: SLF001
        out = renderer.render_footer({"sign_date": "2026-07-08"}, hospital_id="custom")
        # show_finish_separator=false → 不应出现 "—— 完 ——"
        assert "—— 完 ——" not in out
        # show_department_in_footer=false → 不应出现 "落款单位"
        assert "落款单位" not in out


# ---------------------------------------------------------------------------
# 完整 render（多 diffs）
# ---------------------------------------------------------------------------


class TestFullRender:
    def test_render_single_diff(self, renderer: TemplateRenderer) -> None:
        diff = make_diff(diff_type="MISSING")
        out = renderer.render(
            [diff],
            header_vars={"report_no": "RPT-2026-0001", "report_date": "2026-07-08"},
        )
        assert "某三甲医院" in out
        assert "字段缺失事实陈述" in out
        assert "—— 完 ——" in out

    def test_render_multiple_diffs(self, renderer: TemplateRenderer) -> None:
        diffs = [
            make_diff(diff_type="MISSING", field_name="days"),
            make_diff(diff_type="RANGE_OVERFLOW", field_name="abx_days"),
        ]
        out = renderer.render(
            diffs,
            header_vars={"report_no": "RPT-2026-0002", "report_date": "2026-07-08"},
        )
        assert "字段缺失事实陈述" in out
        assert "数值或日期范围越界事实陈述" in out

    def test_render_with_tertiary_a(self, renderer: TemplateRenderer) -> None:
        diff = make_diff(diff_type="CALIBER_MISMATCH")
        out = renderer.render(
            [diff],
            header_vars={"report_no": "2026-0007", "report_date": "2026-07-08"},
            hospital_id="tertiary_a",
        )
        assert "示例三甲医院 A" in out
        assert "医疗保险办公室" in out
        assert "口径不一致事实陈述" in out

    def test_render_auto_inpatient_no(self, renderer: TemplateRenderer) -> None:
        diff = make_diff(inpatient_no="<EXAMPLE_INP_NO_X>")
        out = renderer.render([diff])
        assert "<EXAMPLE_INP_NO_X>" in out


# ---------------------------------------------------------------------------
# 事实陈述审计
# ---------------------------------------------------------------------------


class TestFactualAudit:
    def test_default_render_5_samples_no_forbidden(
        self, renderer: TemplateRenderer
    ) -> None:
        """5 条样例渲染后均不包含敏感词族."""
        for diff in SCENARIO_SAMPLES:
            text = renderer.render_scenarios(diff)
            for bad in DEFAULT_FORBIDDEN_WORDS:
                assert bad not in text, (
                    f"diff={diff.field_name}/{diff.diff_type} 模板泄漏敏感词 {bad}："
                    f"{text!r}"
                )

    def test_full_render_no_forbidden(self, renderer: TemplateRenderer) -> None:
        out = renderer.render(SCENARIO_SAMPLES, header_vars={"report_date": "2026-07-08"})
        for bad in DEFAULT_FORBIDDEN_WORDS:
            assert bad not in out, f"完整渲染泄漏敏感词 {bad}：{out!r}"

    def test_forbidden_word_in_data_raises(self, renderer: TemplateRenderer) -> None:
        """业务数据中包含敏感词（diff.reason）应抛错."""
        diff = make_diff(
            diff_type="MISSING",
            reason="字段被判定为缺失",  # 含「判定」
        )
        with pytest.raises(FactualSentenceError) as excinfo:
            renderer.render_scenario(diff)
        assert "判定" in excinfo.value.hits

    def test_forbidden_word_in_reason_full_render_raises(
        self, renderer: TemplateRenderer
    ) -> None:
        diff = make_diff(reason="此字段违规未上传")
        with pytest.raises(FactualSentenceError):
            renderer.render([diff])

    def test_auto_audit_off_does_not_raise(
        self, renderer_no_audit: TemplateRenderer
    ) -> None:
        diff = make_diff(reason="此字段违规")
        # 不审计 → 不抛错
        text = renderer_no_audit.render_scenario(diff)
        assert "违规" in text  # 但渲染结果仍含原数据

    def test_custom_forbidden_words(self, renderer: TemplateRenderer) -> None:
        custom = ("核减", "申诉失败")  # 自定义词
        r = TemplateRenderer(
            template_dir=str(TEMPLATE_DIR),
            forbidden_words=custom,
        )
        diff = make_diff(reason="本字段核减失败")
        with pytest.raises(FactualSentenceError):
            r.render_scenario(diff)

    def test_factual_sentence_error_attributes(self) -> None:
        err = FactualSentenceError("test", hits=("扣分", "违规"))
        assert err.hits == ("扣分", "违规")
        assert "test" in str(err)


# ---------------------------------------------------------------------------
# 字段抽取
# ---------------------------------------------------------------------------


class TestToTemplateVars:
    def test_extract_source_from_values(self, renderer: TemplateRenderer) -> None:
        diff = make_diff()
        vars = renderer.to_template_vars(diff)
        assert vars["source"]["pdf"] == "p3"
        assert vars["source"]["csv"] == "42"
        assert vars["source"]["xml"] == "/Settlement/InpatientNo"

    def test_extract_values_from_dict(self, renderer: TemplateRenderer) -> None:
        diff = make_diff()
        vars = renderer.to_template_vars(diff)
        assert vars["values"] == {"pdf": "I50.9", "his": "I50.900", "xml": "I50.90"}

    def test_handles_missing_values(self, renderer: TemplateRenderer) -> None:
        diff = FakeDiff()
        diff.values = None
        vars = renderer.to_template_vars(diff)
        assert vars["values"] == {"pdf": "", "his": "", "xml": ""}
        assert vars["source"] == {"pdf": "", "csv": "", "xml": ""}

    def test_canonical_diff_type_passed_through(
        self, renderer: TemplateRenderer
    ) -> None:
        diff = make_diff(diff_type="CALIBER_DX")
        # 即使传入 diff_type="MISSING"，render_scenario 显式归一
        text = renderer.render_scenario(diff, diff_type="CALIBER_DX")
        assert "CALIBER_MISMATCH" in text


# ---------------------------------------------------------------------------
# 诊断辅助
# ---------------------------------------------------------------------------


class TestDiagnose:
    def test_diagnose_no_hit(self, renderer: TemplateRenderer) -> None:
        diff = make_diff(diff_type="MISSING")
        info = renderer.diagnose(diff)
        assert info["canonical_scenario"] == "MISSING"
        assert info["forbidden_hit"] is False
        assert info["forbidden_hits"] == []
        assert info["rendered_length"] > 0

    def test_diagnose_with_hit(self, renderer: TemplateRenderer) -> None:
        diff = make_diff(reason="此字段违规")
        info = renderer.diagnose(diff)
        assert info["forbidden_hit"] is True
        assert "违规" in info["forbidden_hits"]


# ---------------------------------------------------------------------------
# 模板目录缺失 / 默认医院模板
# ---------------------------------------------------------------------------


class TestErrorsAndDefaults:
    def test_template_dir_missing_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            TemplateRenderer(template_dir=str(tmp_path / "nonexistent"))

    def test_default_hospital_template(self) -> None:
        ht = default_hospital_template()
        assert ht.hospital_id == DEFAULT_HOSPITAL_ID
        assert ht.show_report_no is True


# ---------------------------------------------------------------------------
# SCENARIO_TEMPLATE_FILES / SCENARIO_RENDER_ORDER 常量
# ---------------------------------------------------------------------------


class TestConstants:
    def test_scenario_files_map(self) -> None:
        assert SCENARIO_TEMPLATE_FILES["MISSING"] == "missing.md.j2"
        assert SCENARIO_TEMPLATE_FILES["CALIBER_MISMATCH"] == "caliber_mismatch.md.j2"
        assert SCENARIO_TEMPLATE_FILES["CODE_VERSION_MISMATCH"] == "code_version_mismatch.md.j2"
        assert SCENARIO_TEMPLATE_FILES["RANGE_OVERFLOW"] == "range_overflow.md.j2"

    def test_scenario_render_order(self) -> None:
        assert SCENARIO_RENDER_ORDER[0] == "MISSING"
        assert SCENARIO_RENDER_ORDER[-1] == "RANGE_OVERFLOW"

    def test_default_hospital_id(self) -> None:
        assert DEFAULT_HOSPITAL_ID == "default"