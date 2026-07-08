"""case_001 出院小结 PDF 生成脚本.

字段故意含 4 类已知差异的对应源端值,供 CLI E2E 验证:

- MISSING:    ``days`` 字段在 PDF 中缺失(本占位文件不含 ``days`` 行)
- CALIBER_MISMATCH:   ``abx_days`` 与 HIS / XML 不一致(此处=99,故意越界)
- CODE_VERSION_MISMATCH: ``primary_dx_code`` 用旧版本字典格式
                     ``I50``(缺小数点),与字典 ``I50.9`` 版本不一致
- RANGE_OVERFLOW:     ``rescue_count`` 字段故意=99(>>days=7,触发 R04 越界)

所有住院号等真实标识均用 ``<EXAMPLE_INP_NO>`` 等占位。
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
    """注册 macOS STHeiti Light 中文字体,失败回退 Helvetica."""
    try:
        pdfmetrics.registerFont(TTFont(_CJK_FONT_NAME, _CJK_FONT_PATH))
        return _CJK_FONT_NAME
    except Exception:
        return "Helvetica"


def _draw_text(c: canvas.Canvas, text: str, x: int, y: int, font: str) -> None:
    c.setFont(font, 11)
    c.drawString(x, y, text)


def build_discharge_pdf(output_path: Path = OUTPUT_PATH) -> Path:
    """生成 case_001 出院小结 PDF (A4 单页)."""
    font = _register_cjk_font()
    c = canvas.Canvas(str(output_path), pagesize=A4)
    width, height = A4

    _draw_text(c, "出院小结 (示例脱敏样例 case_001)", 60, height - 60, font)
    _draw_text(c, "住院号: <EXAMPLE_INP_NO>", 60, height - 100, font)
    _draw_text(c, "入院日期: 2024-05-01", 60, height - 130, font)
    _draw_text(c, "出院日期: 2024-05-08", 60, height - 160, font)
    _draw_text(c, "主要诊断 ICD-10: I50", 60, height - 190, font)
    _draw_text(c, "主要手术 ICD-9-CM-3: 36.06", 60, height - 220, font)
    _draw_text(c, "抢救次数: 99", 60, height - 250, font)
    # 故意不写住院天数 → 触发 R03 MISSING
    _draw_text(c, "抗菌药物使用天数: 99", 60, height - 310, font)
    # 故意标旧版本字典 → 触发 R08 CODE_VERSION_MISMATCH (字典当前=2024)
    _draw_text(c, "字典版本: 2023", 60, height - 340, font)

    c.showPage()
    c.save()
    return output_path


if __name__ == "__main__":
    out = build_discharge_pdf()
    print(f"wrote: {out}")