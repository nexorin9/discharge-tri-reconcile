"""case_003 出院小结 PDF 生成脚本.

部分缺失 + 部分不一致:
- ``surgery_code`` 字段 PDF 故意缺失 → MISSING
- ``abx_days`` 字段 PDF 与 HIS 不一致(PDF=8, HIS=4, XML=4) → CALIBER_MISMATCH
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

OUTPUT_PATH = (
    Path(__file__).resolve().parent / "discharge.pdf"
)


_CJK_FONT_NAME = "STHeitiLight"
_CJK_FONT_PATH = "/System/Library/Fonts/STHeiti Light.ttc"


def _register_cjk_font() -> str:
    try:
        pdfmetrics.registerFont(TTFont(_CJK_FONT_NAME, _CJK_FONT_PATH))
        return _CJK_FONT_NAME
    except Exception:
        return "Helvetica"


def _draw_text(c: canvas.Canvas, text: str, x: int, y: int, font: str) -> None:
    c.setFont(font, 11)
    c.drawString(x, y, text)


def build_discharge_pdf(output_path: Path = OUTPUT_PATH) -> Path:
    """生成 case_003 出院小结 PDF."""
    font = _register_cjk_font()
    c = canvas.Canvas(str(output_path), pagesize=A4)
    width, height = A4

    _draw_text(c, "出院小结 (示例脱敏样例 case_003)", 60, height - 60, font)
    _draw_text(c, "住院号: <EXAMPLE_INP_NO>", 60, height - 100, font)
    _draw_text(c, "入院日期: 2024-07-01", 60, height - 130, font)
    _draw_text(c, "出院日期: 2024-07-10", 60, height - 160, font)
    _draw_text(c, "主要诊断 ICD-10: I10", 60, height - 190, font)
    # 故意不写手术编码 → 触发 R06 / R10 MISSING
    _draw_text(c, "抢救次数: 0", 60, height - 250, font)
    _draw_text(c, "住院天数: 9", 60, height - 280, font)
    _draw_text(c, "抗菌药物使用天数: 8", 60, height - 310, font)

    c.showPage()
    c.save()
    return output_path


if __name__ == "__main__":
    out = build_discharge_pdf()
    print(f"wrote: {out}")