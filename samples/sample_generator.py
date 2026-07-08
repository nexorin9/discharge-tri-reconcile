"""脱敏三源样例生成器.

为 ``discharge-tri-reconcile`` 项目合成可重放的脱敏样例,覆盖:

- ``case_001`` —— 故意命中 4 类差异(MISSING / CALIBER_MISMATCH /
  CODE_VERSION_MISMATCH / RANGE_OVERFLOW)
- ``case_002`` —— 三方一致基线(全部 canonical 字段值一致)
- ``case_003`` —— 部分缺失 + 部分不一致
- ``case_boundary_days0`` —— ``days = 0`` 同日出入院边界
- ``case_boundary_dict_conflict`` —— 字典版本冲突边界

每套样例在 ``samples/<case_id>/`` 下写出 4 个文件:

- ``discharge.pdf`` —— 出院小结 PDF(reportlab + 中文字体回退)
- ``his.csv`` —— HIS 结算 CSV(卫宁风格 schema 头)
- ``medical.xml`` —— 医保平台回传 XML(简化 GB/T 38961 风格)
- ``expected_diff.json`` —— 差异 ground truth(供 CLI E2E 校验)

所有病人/批次/住院号等真实标识全部使用占位符(如 ``<EXAMPLE_INP_NO>``),
**禁止**写入真实批号/真实住院号/患者化名。

驱动::

    python samples/sample_generator.py            # 生成全部 5 套
    python samples/sample_generator.py case_001 case_002

也可作为库调用::

    from samples.sample_generator import SampleGenerator
    gen = SampleGenerator(output_dir='samples')
    gen.generate_all()                      # 全部 5 套
    gen.generate_case('case_002')           # 单独生成
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape as xml_escape

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

# ---------------------------------------------------------------------------
# 占位符常量 —— **禁止** 写真实住院号/真实批号/患者化名
# ---------------------------------------------------------------------------
PLACEHOLDER_INP_NO = "<EXAMPLE_INP_NO>"  # 住院号占位


_CJK_FONT_NAME = "STHeitiLight"
_CJK_FONT_PATH = "/System/Library/Fonts/STHeiti Light.ttc"
_CJK_FONT_REGISTERED: Optional[bool] = None


def _register_cjk_font() -> str:
    """注册 macOS STHeiti Light 中文字体;失败回退 Helvetica.

    由于 ``sample_generator.py`` 也可能在 Linux/CI 环境运行,字体不可用
    时不能阻断生成,因此采用 try/except 形式,且**只注册一次**。
    """
    global _CJK_FONT_REGISTERED
    if _CJK_FONT_REGISTERED is True:
        return _CJK_FONT_NAME
    try:
        pdfmetrics.registerFont(TTFont(_CJK_FONT_NAME, _CJK_FONT_PATH))
        _CJK_FONT_REGISTERED = True
        return _CJK_FONT_NAME
    except Exception:
        _CJK_FONT_REGISTERED = False
        return "Helvetica"


# ---------------------------------------------------------------------------
# 样例规格(spec)数据结构
# ---------------------------------------------------------------------------

@dataclass
class SampleSpec:
    """单套样例的源端值规格.

    - ``pdf_*`` 字段值用于写 PDF;``None`` 表示**故意不写**(触发 MISSING)
    - ``his_*`` / ``xml_*`` 字段值用于写 CSV / XML
    - ``expected_diff_types`` 期望命中的差异类型集合(供 E2E 校验)
    - ``expected_min_count`` 期望最少命中差异数
    """

    case_id: str
    description: str
    pdf_inpatient_no: str = PLACEHOLDER_INP_NO
    pdf_adm_date: Optional[str] = None
    pdf_dis_date: Optional[str] = None
    pdf_primary_dx_code: Optional[str] = None
    pdf_surgery_code: Optional[str] = None
    pdf_rescue_count: Optional[int] = None
    pdf_days: Optional[int] = None
    pdf_abx_days: Optional[int] = None
    pdf_dict_version: Optional[str] = None  # None 表示不写"字典版本"行,=2024 表示与字典一致

    his_inpatient_no: str = PLACEHOLDER_INP_NO
    his_adm_date: str = ""
    his_dis_date: str = ""
    his_primary_dx_code: str = ""
    his_surgery_code: str = ""
    his_rescue_count: int = 0
    his_days: int = 0
    his_abx_days: int = 0

    xml_inpatient_no: str = PLACEHOLDER_INP_NO
    xml_adm_date: str = ""
    xml_dis_date: str = ""
    xml_primary_dx_code: str = ""
    xml_surgery_code: str = ""
    xml_rescue_count: int = 0
    xml_days: int = 0
    xml_abx_days: int = 0
    xml_drg_group: str = ""
    xml_dip_group: str = ""
    xml_payment_standard: float = 0.0
    xml_include_surgery_tag: bool = True

    expected_diff_types: List[str] = field(default_factory=list)
    expected_min_count: int = 0

    # 报告/医保办元信息(可选,落地 docx 抬头时使用)
    drg_group: str = ""  # for dedupe convenience
    dip_group: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 5 套样例规格表 —— **唯一** 真实数据真源(占位符域除外)
# ---------------------------------------------------------------------------

SAMPLE_SPECS: Dict[str, SampleSpec] = {
    "case_001": SampleSpec(
        case_id="case_001",
        description=(
            "故意在 PDF 侧触发 4 类已知差异:MISSING(days) + "
            "RANGE_OVERFLOW(abx_days=99) + RANGE_OVERFLOW(rescue=99) + "
            "CALIBER_MISMATCH(primary_dx=I50 vs 字典 I50.9) + "
            "CODE_VERSION_MISMATCH(PDF 字典版本=2023 vs 字典当前 2024)"
        ),
        # PDF 故意不写 days(触发 MISSING);abx/rescue 故意=99(触发 R07/R04)
        # primary_dx 故意写无小数点的 I50,与字典 I50.9 不一致
        pdf_adm_date="2024-05-01",
        pdf_dis_date="2024-05-08",
        pdf_primary_dx_code="I50",
        pdf_surgery_code="36.06",
        pdf_rescue_count=99,
        pdf_abx_days=99,
        pdf_dict_version="2023",
        his_adm_date="2024-05-01",
        his_dis_date="2024-05-08",
        his_primary_dx_code="I50.9",
        his_surgery_code="36.06",
        his_rescue_count=99,
        his_days=7,
        his_abx_days=99,
        xml_adm_date="2024-05-01",
        xml_dis_date="2024-05-08",
        xml_primary_dx_code="I50.9",
        xml_surgery_code="36.06",
        xml_rescue_count=99,
        xml_days=7,
        xml_abx_days=99,
        xml_drg_group="FR21",
        xml_dip_group="呼吸系统疾病",
        xml_payment_standard=12800.00,
        expected_diff_types=["MISSING", "CALIBER_MISMATCH",
                             "CODE_VERSION_MISMATCH", "RANGE_OVERFLOW"],
        expected_min_count=6,
    ),

    "case_002": SampleSpec(
        case_id="case_002",
        description="三方一致基线:PDF / HIS CSV / 医保 XML 在 8 个 canonical 字段上完全对齐",
        pdf_adm_date="2024-06-10",
        pdf_dis_date="2024-06-15",
        pdf_primary_dx_code="I50.9",
        pdf_surgery_code="36.06",
        pdf_rescue_count=0,
        pdf_days=5,
        pdf_abx_days=3,
        pdf_dict_version="2024",
        his_adm_date="2024-06-10",
        his_dis_date="2024-06-15",
        his_primary_dx_code="I50.9",
        his_surgery_code="36.06",
        his_rescue_count=0,
        his_days=5,
        his_abx_days=3,
        xml_adm_date="2024-06-10",
        xml_dis_date="2024-06-15",
        xml_primary_dx_code="I50.9",
        xml_surgery_code="36.06",
        xml_rescue_count=0,
        xml_days=5,
        xml_abx_days=3,
        xml_drg_group="FR21",
        xml_dip_group="心血管疾病",
        xml_payment_standard=8800.00,
        expected_diff_types=[],
        expected_min_count=0,
    ),

    "case_003": SampleSpec(
        case_id="case_003",
        description=(
            "部分缺失 + 部分不一致:PDF 缺失 surgery_code → MISSING; "
            "PDF 的 abx_days=8 与 HIS/XML=4 不一致 → CALIBER_MISMATCH"
        ),
        pdf_adm_date="2024-07-01",
        pdf_dis_date="2024-07-10",
        pdf_primary_dx_code="I10",
        pdf_surgery_code=None,        # 故意不写 → MISSING
        pdf_rescue_count=0,
        pdf_days=9,
        pdf_abx_days=8,                # 与 HIS/XML=4 不一致 → CALIBER_MISMATCH
        pdf_dict_version="2024",
        his_adm_date="2024-07-01",
        his_dis_date="2024-07-10",
        his_primary_dx_code="I10",
        his_surgery_code="",
        his_rescue_count=0,
        his_days=9,
        his_abx_days=4,
        xml_adm_date="2024-07-01",
        xml_dis_date="2024-07-10",
        xml_primary_dx_code="I10",
        xml_surgery_code="",
        xml_include_surgery_tag=False,  # XML 也故意不写 surgery 节点
        xml_rescue_count=0,
        xml_days=9,
        xml_abx_days=4,
        xml_drg_group="FR29",
        xml_dip_group="循环系统疾病",
        xml_payment_standard=6500.00,
        expected_diff_types=["MISSING", "CALIBER_MISMATCH"],
        expected_min_count=2,
    ),

    # ----------------- 边界样例 -----------------

    "case_boundary_days0": SampleSpec(
        case_id="case_boundary_days0",
        description=(
            "边界:days = 0 同日出入院;adm_date == dis_date; "
            "rescue_count = 0, abx_days = 0;三方一致"
        ),
        pdf_adm_date="2024-08-15",
        pdf_dis_date="2024-08-15",     # 同日
        pdf_primary_dx_code="J18.9",
        pdf_surgery_code="",
        pdf_rescue_count=0,
        pdf_days=0,
        pdf_abx_days=0,
        pdf_dict_version="2024",
        his_adm_date="2024-08-15",
        his_dis_date="2024-08-15",
        his_primary_dx_code="J18.9",
        his_surgery_code="",
        his_rescue_count=0,
        his_days=0,
        his_abx_days=0,
        xml_adm_date="2024-08-15",
        xml_dis_date="2024-08-15",
        xml_primary_dx_code="J18.9",
        xml_surgery_code="",
        xml_include_surgery_tag=False,
        xml_rescue_count=0,
        xml_days=0,
        xml_abx_days=0,
        xml_drg_group="",
        xml_dip_group="呼吸系统疾病",
        xml_payment_standard=0.00,
        expected_diff_types=[],
        expected_min_count=0,
    ),

    "case_boundary_dict_conflict": SampleSpec(
        case_id="case_boundary_dict_conflict",
        description=(
            "边界:三源字典版本 = 2022 与字典当前版本 2024 不一致; "
            "其他字段三方一致;触发 CODE_VERSION_MISMATCH"
        ),
        pdf_adm_date="2024-09-01",
        pdf_dis_date="2024-09-05",
        pdf_primary_dx_code="I10",
        pdf_surgery_code="",
        pdf_rescue_count=0,
        pdf_days=4,
        pdf_abx_days=0,
        pdf_dict_version="2022",       # 与字典 2024 不一致 → R08
        his_adm_date="2024-09-01",
        his_dis_date="2024-09-05",
        his_primary_dx_code="I10",
        his_surgery_code="",
        his_rescue_count=0,
        his_days=4,
        his_abx_days=0,
        xml_adm_date="2024-09-01",
        xml_dis_date="2024-09-05",
        xml_primary_dx_code="I10",
        xml_surgery_code="",
        xml_include_surgery_tag=False,
        xml_rescue_count=0,
        xml_days=4,
        xml_abx_days=0,
        xml_drg_group="FR29",
        xml_dip_group="循环系统疾病",
        xml_payment_standard=5200.00,
        expected_diff_types=["CODE_VERSION_MISMATCH"],
        expected_min_count=1,
    ),
}


# ---------------------------------------------------------------------------
# 渲染器 —— PDF / CSV / XML / expected_diff
# ---------------------------------------------------------------------------

class SampleGenerator:
    """脱敏三源样例生成器.

    Parameters
    ----------
    output_dir:
        输出根目录;默认 ``samples``,落盘时在 ``<output_dir>/<case_id>/`` 下。
    """

    def __init__(self, output_dir: str = "samples") -> None:
        self.output_dir = Path(output_dir)

    # -------- 公开 API --------

    def generate_all(self) -> List[Path]:
        """生成全部 5 套样例,返回每套输出目录路径列表."""
        out_paths: List[Path] = []
        for case_id in SAMPLE_SPECS:
            out_paths.append(self.generate_case(case_id))
        return out_paths

    def generate_case(self, case_id: str) -> Path:
        """生成单套样例;返回 ``samples/<case_id>/`` 目录."""
        if case_id not in SAMPLE_SPECS:
            raise KeyError(f"unknown case_id: {case_id!r}; valid: {sorted(SAMPLE_SPECS)}")
        spec = SAMPLE_SPECS[case_id]
        case_dir = self.output_dir / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        self._generate_discharge_pdf(spec, case_dir / "discharge.pdf")
        self._generate_his_csv(spec, case_dir / "his.csv")
        self._generate_medical_xml(spec, case_dir / "medical.xml")
        self._generate_expected_diff(spec, case_dir / "expected_diff.json")
        return case_dir

    # -------- 单源生成 --------

    def _generate_discharge_pdf(self, spec: SampleSpec, out_path: Path) -> Path:
        """生成出院小结 PDF(A4 单页).

        - ``None`` 字段**不写**到 PDF(触发下游 MISSING 检测)
        - ``pdf_dict_version`` 不为 None 时追加"字典版本"行;为 None 时不写
        """
        font = _register_cjk_font()
        c = canvas.Canvas(str(out_path), pagesize=A4)
        _, height = A4

        def _w(text: str, y: int) -> None:
            c.setFont(font, 11)
            c.drawString(60, y, text)

        _w(f"出院小结 (示例脱敏样例 {spec.case_id})", height - 60)

        # 住院号永不缺
        _w(f"住院号: {spec.pdf_inpatient_no}", height - 100)

        # 8 个 canonical 字段 —— None 不写
        if spec.pdf_adm_date is not None:
            _w(f"入院日期: {spec.pdf_adm_date}", height - 130)
        if spec.pdf_dis_date is not None:
            _w(f"出院日期: {spec.pdf_dis_date}", height - 160)
        if spec.pdf_primary_dx_code is not None:
            _w(f"主要诊断 ICD-10: {spec.pdf_primary_dx_code}", height - 190)
        if spec.pdf_surgery_code is not None:
            _w(f"主要手术 ICD-9-CM-3: {spec.pdf_surgery_code or '(无)'}", height - 220)
        if spec.pdf_rescue_count is not None:
            _w(f"抢救次数: {spec.pdf_rescue_count}", height - 250)
        if spec.pdf_days is not None:
            _w(f"住院天数: {spec.pdf_days}", height - 280)
        if spec.pdf_abx_days is not None:
            _w(f"抗菌药物使用天数: {spec.pdf_abx_days}", height - 310)
        if spec.pdf_dict_version is not None:
            _w(f"字典版本: {spec.pdf_dict_version}", height - 340)

        c.showPage()
        c.save()
        return out_path

    def _generate_his_csv(self, spec: SampleSpec, out_path: Path) -> Path:
        """生成 HIS 结算 CSV(卫宁风格 schema)."""
        row = [
            spec.his_inpatient_no,
            spec.his_adm_date,
            spec.his_dis_date,
            spec.his_primary_dx_code,
            spec.his_surgery_code,
            spec.his_rescue_count,
            spec.his_days,
            spec.his_abx_days,
        ]
        header = "住院号,入院日期,出院日期,主要诊断编码,主要手术编码,抢救次数,住院天数,抗菌药物使用天数\n"
        lines = [header, ",".join(str(v) for v in row) + "\n"]
        out_path.write_text("".join(lines), encoding="utf-8")
        return out_path

    def _generate_medical_xml(self, spec: SampleSpec, out_path: Path) -> Path:
        """生成医保平台回传 XML.

        - 默认结构:``<MedicalInsurance><Settlement>...</Settlement></MedicalInsurance>``
        - ``xml_include_surgery_tag=False`` 时,不输出 ``<SurgeryCode>`` 节点
          (用于模拟 XML 节点缺失)
        - 所有文本节点走 ``xml_escape`` 防止占位符内的 ``<...>`` 破坏 XML.
        """
        surgery_node = ""
        if spec.xml_include_surgery_tag:
            surgery_node = (
                f"    <SurgeryCode>{xml_escape(spec.xml_surgery_code)}</SurgeryCode>\n"
            )

        body = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<MedicalInsurance version="2024">\n'
            "  <Settlement>\n"
            f"    <InpatientNo>{xml_escape(spec.xml_inpatient_no)}</InpatientNo>\n"
            f"    <AdmDate>{xml_escape(spec.xml_adm_date)}</AdmDate>\n"
            f"    <DisDate>{xml_escape(spec.xml_dis_date)}</DisDate>\n"
            f"    <PrimaryDx>{xml_escape(spec.xml_primary_dx_code)}</PrimaryDx>\n"
            f"{surgery_node}"
            f"    <RescueCount>{spec.xml_rescue_count}</RescueCount>\n"
            f"    <Days>{spec.xml_days}</Days>\n"
            f"    <AbxDays>{spec.xml_abx_days}</AbxDays>\n"
            f"    <DrgGroup>{xml_escape(spec.xml_drg_group)}</DrgGroup>\n"
            f"    <DipGroup>{xml_escape(spec.xml_dip_group)}</DipGroup>\n"
            f"    <PaymentStandard>{spec.xml_payment_standard}</PaymentStandard>\n"
            "  </Settlement>\n"
            "</MedicalInsurance>\n"
        )
        out_path.write_text(body, encoding="utf-8")
        return out_path

    def _generate_expected_diff(self, spec: SampleSpec, out_path: Path) -> Path:
        """生成 expected_diff.json(供 E2E 校验)."""
        payload = {
            "case_id": spec.case_id,
            "description": spec.description,
            "inpatient_no": PLACEHOLDER_INP_NO,
            "expected_diff_types": list(spec.expected_diff_types),
            "expected_min_count": int(spec.expected_min_count),
        }
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return out_path


# ---------------------------------------------------------------------------
# CLI: ``python samples/sample_generator.py [case_id ...]``
# ---------------------------------------------------------------------------

def _cli(argv: Optional[List[str]] = None) -> int:
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        args = list(SAMPLE_SPECS.keys())

    gen = SampleGenerator(output_dir="samples")
    paths: List[Path] = []
    for cid in args:
        paths.append(gen.generate_case(cid))
    print(f"generated {len(paths)} cases: {[p.name for p in paths]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
