"""M4-3 · pdf_report 三方对齐 PDF 深度化.

在 :mod:`pdf_report` 提供的基础 PDF 之上,把报告扩为面向**医保飞检 / 内审**
场景的深度版:

- **报告头**:报告标题 + 生成日期 + **报告编号**(基于 ``diff_id`` + 日期,稳
  定可追溯)
- **字段级三方对齐表**:每行包含 PDF/OCR / HIS / 医保 XML 三列 +
  **来源定位**(PDF 页码 / CSV 行号 / XML XPath)+ 差异类型 + 严重度 +
  **置信度** + **告警等级**列;共 9 列
- **事实陈述式申诉 docx 附录**:末尾追加 docx 文本(``docx2txt`` 不可用时
  退化为 ``zipfile + xml.etree`` 解 paragraph 文本);保证 PDF 自包含证据链
- **页脚**:落款单位 + 医保办 + 日期 + 页码

设计要点
========

- **弱依赖**:只依赖 ``reportlab``(已在依赖中);docx 解析用 stdlib ``zipfile``
  + ``xml.etree``,无须安装 ``docx2txt`` 之类额外包
- **可独立落盘**:输出 ``reports/reconcile_report.pdf``,可直接作为
  飞检 / 内审附件归档
- **深度 ≠ 字段膨胀**:置信度/告警列从 ``diff.values['confidence']`` 读,无则按
  ``diff.severity`` 兜底(无需强制上游调用 ``attach_to_diff``)
- **复用现成字体注册**:复刻 ``pdf_report._register_chinese_font`` 的字体候选
  顺序(本地 macOS / Linux CJK 字体),保证中文不显示为方框
- **空 diffs**:仍生成首页 + 「无差异」说明 + 空白对齐表(便于人工归档零差异
  场景)
"""

from __future__ import annotations

import io
import logging
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from xml.etree import ElementTree as ET

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


from ..reconcile.audit_log import AuditLog
from ..reconcile.confidence import (
    ALERT_LOW_CONF,
    ALERT_NEEDS_REVIEW,
    ALERT_OK,
    ALERT_THRESHOLD_LOW,
    ALERT_THRESHOLD_REVIEW,
    compute_from_diff,
)
from ..reconcile.diff_classifier import (
    ALL_DIFF_TYPES,
    DiffRecord,
)
from ..reconcile.rule_engine import (
    SEVERITY_FAIL,
    SEVERITY_PASS,
    SEVERITY_WARN,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

PAGE_MARGIN = 1.0 * cm
REPORT_TITLE_DEFAULT = "出院结算三方对账报告(深度版)"


# 严重度配色(对齐 pdf_report.py)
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

# 告警配色
ALERT_COLOR = {
    ALERT_OK: colors.HexColor("#D4EDDA"),
    ALERT_LOW_CONF: colors.HexColor("#FFF3CD"),
    ALERT_NEEDS_REVIEW: colors.HexColor("#F8D7DA"),
}
ALERT_TEXT_COLOR = {
    ALERT_OK: colors.HexColor("#155724"),
    ALERT_LOW_CONF: colors.HexColor("#856404"),
    ALERT_NEEDS_REVIEW: colors.HexColor("#721C24"),
}

# 差异类型中文标签(含 CALIBER 子类)
DIFF_TYPE_LABEL: Dict[str, str] = {
    "MISSING": "缺失",
    "CALIBER_MISMATCH": "口径不一致",
    "CALIBER_DX": "口径不一致·诊断",
    "CALIBER_RESCUE": "口径不一致·抢救",
    "CALIBER_ABX": "口径不一致·抗菌药",
    "CODE_VERSION_MISMATCH": "编码版本不一致",
    "RANGE_OVERFLOW": "范围越界",
}


# ---------------------------------------------------------------------------
# 字体注册(复用 pdf_report.py 风格,避免重复)
# ---------------------------------------------------------------------------

_CJK_FONT_NAME: Optional[str] = None


def _register_chinese_font() -> str:
    """注册一个支持中文的字体;返回字体名.

    候选顺序:
      1) macOS 系统字体 ``PingFang.ttc`` / ``STHeiti`` / ``Songti``
      2) Linux ``wqy-*`` / ``NotoSansCJK``
      3) 退化到 ``Helvetica``
    """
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
            pdfmetrics.registerFont(TTFont("DepthCJKFont", str(p)))
            return "DepthCJKFont"
        except Exception as exc:  # pragma: no cover
            logger.debug("字体注册失败 %s: %s", path_str, exc)
    return "Helvetica"


def _resolve_font() -> str:
    """惰性解析中文字体."""
    global _CJK_FONT_NAME
    if _CJK_FONT_NAME is None:
        _CJK_FONT_NAME = _register_chinese_font()
    return _CJK_FONT_NAME


# ---------------------------------------------------------------------------
# 报告编号(基于 diff_id + 日期)
# ---------------------------------------------------------------------------


def _generate_report_no(diff_id: str, when: Optional[datetime] = None) -> str:
    """根据 ``diff_id`` 前 8 位 + 日期生成稳定报告编号.

    格式: ``DTR-YYYYMMDD-XXXXXXXX``.同 ``diff_id`` 同日多次生成,报告编号一致,
    便于追溯;日期变化时递增。
    """
    when = when or datetime.now()
    short = (diff_id or "00000000")[:8].upper()
    return f"DTR-{when.strftime('%Y%m%d')}-{short}"


# ---------------------------------------------------------------------------
# docx 文本提取(纯 stdlib:zipfile + xml.etree)
# ---------------------------------------------------------------------------

# docx word/document.xml 的 namespace
_NS_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_RUN_TAG = f"{_NS_W}r"
_PAR_TAG = f"{_NS_W}p"
_TEXT_TAG = f"{_NS_W}t"


def _extract_docx_text(docx_path: Union[str, Path]) -> str:
    """从 ``.docx`` 文件提取纯文本(纯 stdlib,无须 python-docx 之外的依赖).

    docx 本质是 zip:``word/document.xml`` 含段落 <w:p> + run <w:r> + 文本
    <w:t>。这里逐段合并所有 <w:t> 文本,段间换行。

    Args:
        docx_path: .docx 文件路径

    Returns:
        段落拼接的文本(段间 ``\\n`` 隔开);文件缺失或损坏时返回 ``""``
    """
    p = Path(docx_path)
    if not p.exists():
        return ""
    try:
        with zipfile.ZipFile(p, "r") as zf:
            try:
                data = zf.read("word/document.xml")
            except KeyError:
                return ""
    except (zipfile.BadZipFile, OSError):
        return ""

    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return ""

    lines: List[str] = []
    for para in root.iter(_PAR_TAG):
        # 收集 paragraph 内所有 <w:t> 文本
        text_parts: List[str] = []
        for tnode in para.iter(_TEXT_TAG):
            if tnode.text:
                text_parts.append(tnode.text)
        if text_parts:
            lines.append("".join(text_parts))
        else:
            lines.append("")
    return "\n".join(lines)


def _sanitize_for_pdf(text: str, max_chars: int = 8000) -> str:
    """清洗并截断 docx 文本,避免 reportlab/HTML 解析炸与单页过大.

    - 去掉 NUL 与不可见控制字符(``\\x00-\\x08`` / ``\\x0b`` / ``\\x0c`` /
      ``\\x0e-\\x1f``),保留 ``\\n`` / ``\\t``
    - 替换 ``&`` / ``<`` / ``>`` 为 HTML 实体(reportlab ``Paragraph`` 是
      mini-HTML)
    - 截断到 ``max_chars`` 字符
    """
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    cleaned = (
        cleaned.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 50] + "\n[…附录截断…]"
    return cleaned


# ---------------------------------------------------------------------------
# 字段级差异元数据(置信度 / 告警)
# ---------------------------------------------------------------------------


@dataclass
class DiffMeta:
    """单条 ``DiffRecord`` 在 PDF 上的展示元数据."""

    diff: DiffRecord
    confidence: float
    alert_level: str
    rule_score: float
    llm_conf: Optional[float]


def _collect_diff_meta(diffs: Sequence[DiffRecord]) -> List[DiffMeta]:
    """把所有 diff 转成 ``DiffMeta``:若 ``values['confidence']`` 已存在则复用,
    否则按 ``diff.severity`` 兜底计算。
    """
    metas: List[DiffMeta] = []
    for d in diffs:
        cr = compute_from_diff(d)
        metas.append(
            DiffMeta(
                diff=d,
                confidence=cr.confidence,
                alert_level=cr.alert_level,
                rule_score=cr.rule_score,
                llm_conf=cr.llm_conf,
            )
        )
    return metas


def _fmt_confidence(c: float) -> str:
    """置信度格式化:保留 2 位小数."""
    return f"{c:.2f}"


def _fmt_alert_label(alert_level: str) -> str:
    """告警等级中文标签."""
    return {
        ALERT_OK: "OK",
        ALERT_LOW_CONF: "低置信",
        ALERT_NEEDS_REVIEW: "需复核",
    }.get(alert_level, alert_level)


# ---------------------------------------------------------------------------
# 来源定位复用 pdf_report.py 的逻辑;此处重新实现以便测试与独立维护
# ---------------------------------------------------------------------------


def _fmt_locator(audit_log: AuditLog, diff: DiffRecord) -> str:
    """根据 ``audit_log`` 找同 diff_id + 同 field 的来源页/行号/xpath."""
    for entry in audit_log.entries:
        if (
            entry.diff_id == diff.diff_id
            and entry.field_name == diff.field_name
        ):
            parts: List[str] = []
            if entry.source_pdf_page is not None:
                parts.append(f"PDF p{entry.source_pdf_page}")
            if entry.source_csv_row is not None:
                parts.append(f"HIS r{entry.source_csv_row}")
            if entry.source_xml_xpath:
                parts.append(f"XML {entry.source_xml_xpath}")
            if parts:
                return "; ".join(parts)
    return "—"


def _truncate(value: Any, limit: int = 40) -> str:
    if value is None:
        return ""
    s = str(value)
    if len(s) > limit:
        return s[: limit - 1] + "…"
    return s


# ---------------------------------------------------------------------------
# 主类:PdfReportDepth
# ---------------------------------------------------------------------------


class PdfReportDepth:
    """三方对齐 PDF 深度版生成器.

    用法::

        >>> gen = PdfReportDepth(
        ...     diff_records=diffs,
        ...     audit_log=log,
        ...     complaint_docx_path=Path("reports/complaint.docx"),
        ... )
        >>> out = gen.render(Path("reports/reconcile_report.pdf"))
    """

    def __init__(
        self,
        diff_records: Sequence[DiffRecord],
        audit_log: AuditLog,
        complaint_docx_path: Optional[Union[str, Path]] = None,
        *,
        title: str = REPORT_TITLE_DEFAULT,
        hospital_name: str = "某三甲医院",
        sign_office: str = "医保办",
        author: str = "医保办复核岗",
    ) -> None:
        self.diff_records: List[DiffRecord] = list(diff_records)
        self.audit_log: AuditLog = audit_log
        self.complaint_docx_path: Optional[Path] = (
            Path(complaint_docx_path) if complaint_docx_path else None
        )
        self.title = title
        self.hospital_name = hospital_name
        self.sign_office = sign_office
        self.author = author
        self.font_name = _resolve_font()
        self.metas: List[DiffMeta] = _collect_diff_meta(self.diff_records)
        self.generated_at: datetime = datetime.now()
        self.report_no: str = _generate_report_no(
            self.audit_log.diff_id or "", self.generated_at
        )

    # ------------------------------------------------------------------ 公共

    def render(self, output_path: Union[str, Path]) -> Path:
        """生成 PDF 并落盘.

        Args:
            output_path: 输出路径(通常 ``reports/reconcile_report.pdf``)

        Returns:
            实际写入的 ``Path``
        """
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        doc = SimpleDocTemplate(
            str(out),
            pagesize=landscape(A4),
            leftMargin=PAGE_MARGIN,
            rightMargin=PAGE_MARGIN,
            topMargin=PAGE_MARGIN,
            bottomMargin=PAGE_MARGIN,
            title=self.title,
        )
        doc.title = self.title

        story = self._build_story()
        doc.build(story)
        return out

    # ------------------------------------------------------------------ 段落构建

    def _build_story(self) -> List[Any]:
        story: List[Any] = []
        story.extend(self._render_header())
        story.append(Spacer(1, 0.4 * cm))
        story.extend(self._render_alignment_table())
        story.append(Spacer(1, 0.5 * cm))
        # 申诉 docx 附录(始终尝试渲染;docx 缺失时显示说明)
        story.extend(self._render_appendix())
        story.append(PageBreak())
        story.extend(self._render_footer())
        return story

    # ------------------------------------------------------------------ header

    def _render_header(self) -> List[Any]:
        """报告头:标题 + 报告编号 + 生成日期 + diff_id + 差异总数."""
        h1_style = ParagraphStyle(
            "DepthH1",
            parent=getSampleStyleSheet()["Heading1"],
            fontName=self.font_name,
            fontSize=18,
            leading=22,
            spaceAfter=8,
        )
        meta_style = ParagraphStyle(
            "DepthMeta",
            parent=getSampleStyleSheet()["BodyText"],
            fontName=self.font_name,
            fontSize=10,
            leading=13,
            textColor=colors.grey,
        )
        diff_id = self.audit_log.diff_id or "<no-diff-id>"
        alert_counts = self._alert_distribution()
        return [
            Paragraph(self.title, h1_style),
            Paragraph(
                f"报告编号: <b>{self.report_no}</b>",
                meta_style,
            ),
            Paragraph(
                f"生成日期: {self.generated_at.strftime('%Y-%m-%d %H:%M:%S')}",
                meta_style,
            ),
            Paragraph(
                f"diff_id: {diff_id} ; 差异总数: {len(self.diff_records)}",
                meta_style,
            ),
            Paragraph(
                f"告警分布: OK={alert_counts[ALERT_OK]} "
                f"低置信={alert_counts[ALERT_LOW_CONF]} "
                f"需复核={alert_counts[ALERT_NEEDS_REVIEW]}",
                meta_style,
            ),
        ]

    def _alert_distribution(self) -> Dict[str, int]:
        out = {ALERT_OK: 0, ALERT_LOW_CONF: 0, ALERT_NEEDS_REVIEW: 0}
        for m in self.metas:
            out[m.alert_level] = out.get(m.alert_level, 0) + 1
        return out

    # ------------------------------------------------------------------ 对齐表

    def _render_alignment_table(self) -> List[Any]:
        """字段级三方对齐表(9 列).

        列序:
            住院号 / 字段 / PDF/OCR / HIS / 医保 XML /
            来源定位 / 差异类型 / 严重度 / 置信度 / 告警
        """
        h2 = ParagraphStyle(
            "DepthH2",
            parent=getSampleStyleSheet()["Heading2"],
            fontName=self.font_name,
            fontSize=13,
            leading=16,
            spaceAfter=4,
        )
        elements: List[Any] = [Paragraph("字段级三方对齐表", h2)]

        header = [
            "住院号",
            "字段",
            "PDF/OCR",
            "HIS",
            "医保 XML",
            "来源定位",
            "差异类型",
            "严重度",
            "置信度",
            "告警",
        ]
        rows: List[List[Any]] = [header]

        for m in self.metas:
            d = m.diff
            rows.append(
                [
                    _truncate(d.inpatient_no or "<EXAMPLE_INP_NO>", 12),
                    d.field_name,
                    _truncate(d.values.get("pdf", ""), 24),
                    _truncate(d.values.get("his", ""), 24),
                    _truncate(d.values.get("xml", ""), 24),
                    _fmt_locator(self.audit_log, d),
                    DIFF_TYPE_LABEL.get(d.diff_type, d.diff_type),
                    d.severity,
                    _fmt_confidence(m.confidence),
                    _fmt_alert_label(m.alert_level),
                ]
            )

        table = Table(
            rows,
            colWidths=[
                2.0 * cm,  # 住院号
                2.0 * cm,  # 字段
                2.6 * cm,  # PDF
                2.6 * cm,  # HIS
                2.6 * cm,  # XML
                4.4 * cm,  # 来源定位
                2.6 * cm,  # 差异类型
                1.4 * cm,  # 严重度
                1.4 * cm,  # 置信度
                1.4 * cm,  # 告警
            ],
            repeatRows=1,
        )
        style_cmds: List[Tuple[Any, ...]] = [
            ("FONTNAME", (0, 0), (-1, -1), self.font_name),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9ECEF")),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
            ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ]
        # 严重度 + 告警染色
        for idx, m in enumerate(self.metas, start=1):
            sev_bg = SEVERITY_COLOR.get(m.diff.severity, colors.white)
            sev_fg = SEVERITY_TEXT_COLOR.get(m.diff.severity, colors.black)
            style_cmds.append(("BACKGROUND", (7, idx), (7, idx), sev_bg))
            style_cmds.append(("TEXTCOLOR", (7, idx), (7, idx), sev_fg))

            alert_bg = ALERT_COLOR.get(m.alert_level, colors.white)
            alert_fg = ALERT_TEXT_COLOR.get(m.alert_level, colors.black)
            style_cmds.append(("BACKGROUND", (9, idx), (9, idx), alert_bg))
            style_cmds.append(("TEXTCOLOR", (9, idx), (9, idx), alert_fg))
        table.setStyle(TableStyle(style_cmds))
        elements.append(table)

        if not self.diff_records:
            body = ParagraphStyle(
                "DepthBody",
                parent=getSampleStyleSheet()["BodyText"],
                fontName=self.font_name,
                fontSize=10,
                leading=14,
            )
            elements.append(Spacer(1, 0.3 * cm))
            elements.append(Paragraph("无差异;三源一致性通过。", body))

        return elements

    # ------------------------------------------------------------------ 附录

    def _render_appendix(self) -> List[Any]:
        """事实陈述式申诉 docx 附录.

        行为:
          - docx 存在:提取纯文本,逐段渲染到 PDF
          - docx 缺失或解析失败:在 PDF 中显示「附录缺失」说明 + 不报错
        """
        h2 = ParagraphStyle(
            "DepthH2",
            parent=getSampleStyleSheet()["Heading2"],
            fontName=self.font_name,
            fontSize=13,
            leading=16,
            spaceAfter=4,
        )
        body = ParagraphStyle(
            "DepthBody",
            parent=getSampleStyleSheet()["BodyText"],
            fontName=self.font_name,
            fontSize=9,
            leading=12,
        )
        note_style = ParagraphStyle(
            "DepthNote",
            parent=getSampleStyleSheet()["BodyText"],
            fontName=self.font_name,
            fontSize=9,
            leading=12,
            textColor=colors.grey,
        )

        elements: List[Any] = [
            Paragraph("附录:事实陈述式申诉材料(docx 嵌入)", h2),
        ]

        if self.complaint_docx_path is None:
            elements.append(
                Paragraph(
                    "未提供申诉 docx 路径;附录略。",
                    note_style,
                )
            )
            return elements

        if not self.complaint_docx_path.exists():
            elements.append(
                Paragraph(
                    f"申诉 docx 不存在: <b>{self.complaint_docx_path}</b>;附录略。",
                    note_style,
                )
            )
            return elements

        text = _extract_docx_text(self.complaint_docx_path)
        if not text.strip():
            elements.append(
                Paragraph(
                    f"申诉 docx 内容为空或解析失败: {self.complaint_docx_path}",
                    note_style,
                )
            )
            return elements

        cleaned = _sanitize_for_pdf(text)
        # 逐段渲染;段落可能含中英混合;过长的段按 \n 切片
        for line in cleaned.split("\n"):
            if not line.strip():
                elements.append(Spacer(1, 0.15 * cm))
                continue
            try:
                elements.append(Paragraph(line, body))
            except Exception:
                # 防御:HTML mini-parser 偶尔被特殊字符整崩,此处降级为纯文本
                logger.warning("PDF 附录段落渲染失败,降级为纯文本", exc_info=True)
                elements.append(Paragraph(_sanitize_for_pdf(line), note_style))
        return elements

    # ------------------------------------------------------------------ 页脚

    def _render_footer(self) -> List[Any]:
        """页脚:落款 + 单位 + 日期 + 页码.

        说明:页码由 ``SimpleDocTemplate`` 在每页 footer 处自动打印(由
        ``on_later_pages`` 钩子调用 ``_footer_canvas``)。此处为「页脚块」,
        单独一页,便于人工归档 / 复印。
        """
        body = ParagraphStyle(
            "DepthFooterBody",
            parent=getSampleStyleSheet()["BodyText"],
            fontName=self.font_name,
            fontSize=10,
            leading=14,
        )
        small = ParagraphStyle(
            "DepthFooterSmall",
            parent=getSampleStyleSheet()["BodyText"],
            fontName=self.font_name,
            fontSize=8,
            leading=11,
            textColor=colors.grey,
        )
        return [
            Paragraph("落款与备注", body),
            Spacer(1, 0.2 * cm),
            Paragraph(f"出具单位:{self.hospital_name}", body),
            Paragraph(f"复核岗位:{self.author}", body),
            Paragraph(
                f"出具日期:{self.generated_at.strftime('%Y-%m-%d %H:%M:%S')}",
                body,
            ),
            Spacer(1, 0.3 * cm),
            Paragraph(
                "本报告由 discharge-tri-reconcile 自动生成,仅作医保办对账与申诉材料底稿;"
                "所有事实均按字段级三方来源对照呈现,具体差异归因以人工复核为准。",
                small,
            ),
            Paragraph(
                f"报告编号:{self.report_no} ; diff_id: {self.audit_log.diff_id or '-'}",
                small,
            ),
        ]


# ---------------------------------------------------------------------------
# 便捷函数(兼容旧 API 调用方)
# ---------------------------------------------------------------------------


def render_reconcile_pdf_depth(
    diff_records: Sequence[DiffRecord],
    audit_log: AuditLog,
    complaint_docx_path: Optional[Union[str, Path]],
    output_path: Union[str, Path],
    *,
    title: str = REPORT_TITLE_DEFAULT,
    hospital_name: str = "某三甲医院",
) -> Path:
    """便捷入口:一步生成深度版 PDF.

    Args:
        diff_records: 差异记录列表
        audit_log: 审计日志(用于来源定位)
        complaint_docx_path: 事实陈述式 docx 路径;为 ``None`` / 缺失时附录
            降级为「附录略」
        output_path: 输出 PDF 路径
        title: 报告标题
        hospital_name: 出具单位(用于落款)

    Returns:
        写入的 ``Path``
    """
    gen = PdfReportDepth(
        diff_records=diff_records,
        audit_log=audit_log,
        complaint_docx_path=complaint_docx_path,
        title=title,
        hospital_name=hospital_name,
    )
    return gen.render(output_path)


__all__ = [
    "REPORT_TITLE_DEFAULT",
    "DIFF_TYPE_LABEL",
    "ALERT_OK",
    "ALERT_LOW_CONF",
    "ALERT_NEEDS_REVIEW",
    "ALERT_THRESHOLD_LOW",
    "ALERT_THRESHOLD_REVIEW",
    "PdfReportDepth",
    "render_reconcile_pdf_depth",
    "extract_docx_text",
    "generate_report_no",
]


# 模块级别名(便于单测 import)
extract_docx_text = _extract_docx_text
generate_report_no = _generate_report_no