"""case_002 出院小结 PDF 生成脚本.

三方一致场景:HIS CSV / 医保 XML / PDF 三源所有 canonical 字段值一致,
CLI 跑完应输出 0 条差异(EXIT_OK)。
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
    """生成 case_002 出院小结 PDF (A4 单页,三方一致基线)."""
    font = _register_cjk_font()
    c = canvas.Canvas(str(output_path), pagesize=A4)
    width, height = A4

    _draw_text(c, "出院小结 (示例脱敏样例 case_002)", 60, height - 60, font)
    _draw_text(c, "住院号: <EXAMPLE_INP_NO>", 60, height - 100, font)
    _draw_text(c, "入院日期: 2024-06-10", 60, height - 130, font)
    _draw_text(c, "出院日期: 2024-06-15", 60, height - 160, font)
    _draw_text(c, "主要诊断 ICD-10: I50.9", 60, height - 190, font)
    _draw_text(c, "主要手术 ICD-9-CM-3: 36.06", 60, height - 220, font)
    _draw_text(c, "抢救次数: 0", 60, height - 250, font)
    _draw_text(c, "住院天数: 5", 60, height - 280, font)
    _draw_text(c, "抗菌药物使用天数: 3", 60, height - 310, font)

    c.showPage()
    c.save()
    return output_path


if __name__ == "__main__":
    out = build_discharge_pdf()
    print(f"wrote: {out}")