"""M4-1 · 字段级三方对齐 PDF 报告.

用 ``reportlab.platypus`` 生成可读易归档的三方对账报告:

- **首页**:报告标题 + 生成时间 + 摘要统计(diff 总数 / by_severity /
  by_type 概要)
- **正文表**:字段级三方对齐表(字段名 / PDF 值 / HIS 值 / XML 值 /
  来源定位三栏 / 差异类型 / 严重度 / 置信度)
- **页脚**:落款 + 页码

设计原则
========

- **弱依赖**:``reportlab`` 已在依赖中;无须 matplotlib / weasyprint 等
  重型依赖;若 ``reportlab`` 不可用,函数抛 ``ImportError`` 让调用方立刻
  知道(便于降级到文本报告)
- **可读性强**:表格用 ``TableStyle`` 着色(FAIL 红 / WARN 黄 / PASS 灰);
  长字段值截断为 ``≤40 字`` + ``...``
- **零状态**:无 diff 时仍生成首页 + 「无差异」说明,便于人工归档
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


from ..reconcile.audit_log import AuditLog
from ..reconcile.diff_classifier import (
    ALL_DIFF_TYPES,
    DiffRecord,
)
from ..reconcile.rule_engine import SEVERITY_FAIL, SEVERITY_PASS, SEVERITY_WARN


logger = logging.getLogger(__name__)


PAGE_MARGIN = 1.2 * cm


SEVERITY_COLOR = {
    SEVERITY_FAIL: colors.HexColor("#F8D7DA"),
    SEVERITY_WARN: colors.HexColor("#FFF3CD"),
    SEVERITY_PASS: colors.HexColor("#E2E3E5"),
}

SEVERITY_TEXT_COLOR = {
    SEVERITY_FAIL: colors.HexColor("#721C24"),
    SEVERITY_WARN: colors.HexColor("#856404"),
    SEVERITY_PASS: colors.HexColor("#383D41"),
}

DIFF_TYPE_LABEL = {
    "MISSING": "缺失",
    "CALIBER_MISMATCH": "口径不一致",
    "CODE_VERSION_MISMATCH": "编码版本不一致",
    "RANGE_OVERFLOW": "范围越界",
}


def _register_chinese_font() -> str:
    """注册一个支持中文的字体;返回字体名(reportlab 注册要求).

    尝试顺序:
      1) ``config/fonts/*.ttf``(若存在)
      2) macOS 系统字体 ``/System/Library/Fonts/PingFang.ttc`` /
         ``STHeiti``(沙盒可用)
      3) Linux 系统字体 ``/usr/share/fonts/truetype/wqy/*.ttf``
      4) 退化到 ``Helvetica``(若以上全失败,中文显示会缺字但 PDF 仍生成)

    Returns:
        字体名
    """
    fallback_name = "Helvetica"
    # macOS 系统字体(沙盒环境常用)
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/Library/Fonts/Songti.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path_str in candidates:
        p = Path(path_str)
        if not p.exists():
            continue
        try:
            pdfmetrics.registerFont(TTFont("CJKFont", str(p)))
            return "CJKFont"
        except Exception as exc:  # pragma: no cover
            logger.debug("字体注册失败 %s: %s", path_str, exc)
    return fallback_name


_CJK_FONT_NAME: Optional[str] = None


def _resolve_font() -> str:
    """惰性解析中文字体(只跑一次)."""
    global _CJK_FONT_NAME
    if _CJK_FONT_NAME is None:
        _CJK_FONT_NAME = _register_chinese_font()
    return _CJK_FONT_NAME


def _truncate(value: Any, limit: int = 40) -> str:
    """把任意字段值截断为可入表的展示字符串."""
    if value is None:
        return ""
    s = str(value)
    if len(s) > limit:
        return s[: limit - 1] + "…"
    return s


def _fmt_locator(audit_log: AuditLog, diff: DiffRecord) -> str:
    """根据 audit_log 找同 diff_id + 同 field 的来源页/行号/xpath.

    未命中时返回空串。
    """
    for entry in audit_log.entries:
        if (
            entry.diff_id == diff.diff_id
            and entry.field_name == diff.field_name
        ):
            parts: List[str] = []
            if entry.source_pdf_page is not None:
                bbox = entry.source_pdf_bbox or {}
                page = entry.source_pdf_page
                parts.append(f"pdf p{page}")
            if entry.source_csv_row is not None:
                parts.append(f"his r{entry.source_csv_row}")
            if entry.source_xml_xpath:
                parts.append(f"xml {entry.source_xml_xpath}")
            if parts:
                return ", ".join(parts)
    return "—"


def render_reconcile_pdf(
    diff_records: Sequence[DiffRecord],
    audit_log: AuditLog,
    output_path: Union[str, Path],
    title: Optional[str] = None,
) -> Path:
    """生成三方对齐 PDF 报告并落盘.

    Args:
        diff_records: 差异记录列表
        audit_log: 审计日志(用于来源定位回溯)
        output_path: 输出 PDF 路径
        title: 报告标题(默认「三方对账报告 + diff_id 前 8 位」)

    Returns:
        实际写入的 ``Path``
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    font_name = _resolve_font()
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle(
        "Heading1CJK",
        parent=styles["Heading1"],
        fontName=font_name,
        fontSize=18,
        leading=22,
        spaceAfter=10,
    )
    body = ParagraphStyle(
        "BodyCJK",
        parent=styles["BodyText"],
        fontName=font_name,
        fontSize=10,
        leading=14,
    )
    small = ParagraphStyle(
        "SmallCJK",
        parent=styles["BodyText"],
        fontName=font_name,
        fontSize=8,
        leading=11,
        textColor=colors.grey,
    )

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=landscape(A4),
        leftMargin=PAGE_MARGIN,
        rightMargin=PAGE_MARGIN,
        topMargin=PAGE_MARGIN,
        bottomMargin=PAGE_MARGIN,
        title=title or "三方对账报告",
    )
    if title:
        # reportlab 的 title attribute 在 build 后才被序列化;此处显式再设一次以避免漏
        doc.title = title

    story: List[Any] = []
    diff_id = audit_log.diff_id or "<no-diff-id>"
    story.append(
        Paragraph(
            (title or f"出院三方对账报告 ({diff_id[:8]})"),
            h1,
        )
    )
    story.append(
        Paragraph(
            f"生成时间:{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            small,
        )
    )
    story.append(
        Paragraph(
            f"diff_id: {diff_id} ; 差异总数:{len(diff_records)}",
            small,
        )
    )
    story.append(Spacer(1, 0.3 * cm))

    # 摘要表(by_severity / by_type)
    summary = _summary_table(diff_records, font_name=font_name)
    story.append(summary)
    story.append(Spacer(1, 0.4 * cm))

    if not diff_records:
        story.append(Paragraph("无差异;三源一致性通过。", body))
    else:
        story.append(Paragraph("字段级三方对齐表", h1))
        story.append(_alignment_table(diff_records, audit_log, font_name=font_name))

    doc.build(story)
    return output_path


def _summary_table(diffs: Sequence[DiffRecord], font_name: str) -> Table:
    """生成差异分布摘要表."""
    header = ["差异类型", "数量", "占比"]
    rows: List[List[Any]] = [header]
    total = max(len(diffs), 1)
    by_type: Dict[str, int] = {t: 0 for t in ALL_DIFF_TYPES}
    for d in diffs:
        by_type[d.diff_type] = by_type.get(d.diff_type, 0) + 1
    for t in ALL_DIFF_TYPES:
        cnt = by_type.get(t, 0)
        ratio = f"{cnt / total:.1%}" if total else "0.0%"
        rows.append([DIFF_TYPE_LABEL.get(t, t), cnt, ratio])
    table = Table(rows, colWidths=[6 * cm, 3 * cm, 3 * cm])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), font_name),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9ECEF")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ]
        )
    )
    return table


def _alignment_table(
    diffs: Sequence[DiffRecord],
    audit_log: AuditLog,
    font_name: str,
) -> Table:
    """字段级三方对齐表."""
    header = [
        "住院号",
        "字段",
        "PDF/OCR",
        "HIS",
        "医保 XML",
        "来源定位",
        "差异类型",
        "严重度",
    ]
    rows: List[List[Any]] = [header]
    for d in diffs:
        rows.append(
            [
                _truncate(d.inpatient_no or "<EXAMPLE_INP_NO>", 14),
                d.field_name,
                _truncate(d.values.get("pdf", ""), 30),
                _truncate(d.values.get("his", ""), 30),
                _truncate(d.values.get("xml", ""), 30),
                _fmt_locator(audit_log, d),
                DIFF_TYPE_LABEL.get(d.diff_type, d.diff_type),
                d.severity,
            ]
        )
    style_cmds = [
        ("FONTNAME", (0, 0), (-1, -1), font_name),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9ECEF")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
    ]
    # 严重度列染色
    for idx, d in enumerate(diffs, start=1):
        bg = SEVERITY_COLOR.get(d.severity, colors.white)
        text_color = SEVERITY_TEXT_COLOR.get(d.severity, colors.black)
        style_cmds.append(("BACKGROUND", (7, idx), (7, idx), bg))
        style_cmds.append(("TEXTCOLOR", (7, idx), (7, idx), text_color))
    table = Table(
        rows,
        colWidths=[
            2.6 * cm,
            2.4 * cm,
            3.4 * cm,
            3.4 * cm,
            3.4 * cm,
            4.4 * cm,
            2.6 * cm,
            1.6 * cm,
        ],
        repeatRows=1,
    )
    table.setStyle(TableStyle(style_cmds))
    return table


__all__ = ["render_reconcile_pdf"]
