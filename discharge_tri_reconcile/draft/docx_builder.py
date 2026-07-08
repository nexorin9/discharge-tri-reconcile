"""M3 · docx 申诉材料生成器（python-docx）.

设计原则
========

- **事实陈述**：docx 内只写"字段 X 在三方来源的取值 / 差异类型 / 触发规则 /
  事实陈述 / 建议"，绝不引入评价/扣分/违规等。
- **强制审计**：写 docx 前对全文做 ``KeywordAudit``；命中数 > 0 抛
  ``ForbiddenWordError``，由调用方决定是阻断出签还是强制覆盖（默认阻断）。
- **落款规范**：末尾"本材料由医保办复核岗出具..."+"落款单位 + 医保办 + 落款日期"。

公开 API
========

- ``DocxBuilder(title, hospital_name, report_no, ...)``
- ``build(diffs, output_path, keyword_audit=None, llm_polisher=None)``
- ``ForbiddenWordError``
"""

from __future__ import annotations

import datetime as _dt
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

try:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "缺少 python-docx 依赖，请运行 `pip install python-docx`"
    ) from exc

from .keyword_audit import (
    AuditResult,
    KeywordAudit,
)
from .llm_polisher import LlmPolisher, PolishResult
from .template import (
    FACTS_TEMPLATE,
    FOOTER_TEMPLATE,
    HEADER_TEMPLATE,
    render_facts,
    render_footer,
    render_header,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class ForbiddenWordError(Exception):
    """docx 出签前关键词审计未通过。"""

    def __init__(self, audit: AuditResult) -> None:
        self.audit = audit
        words = ",".join(audit.forbidden_words) or "(无)"
        super().__init__(
            f"关键词审计命中 {audit.forbidden_count} 类敏感词：{words}；"
            f"共 {len(audit.hits)} 处命中，禁止出签"
        )


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


@dataclass
class DocxBuilderConfig:
    """docx 生成器配置。"""

    title: str = "医保结算差异申诉材料"
    hospital_name: str = "某三甲医院"
    report_no: str = "RPT-0000-0000"
    sign_office: str = "医保办"
    contact: str = "内线 0000"
    author: str = "医保办复核岗"
    font_name_cjk: str = "宋体"
    font_name_latin: str = "Times New Roman"
    font_size_pt: int = 11
    # 出签前是否强制做关键词审计（默认 True；命中即抛 ForbiddenWordError）
    enforce_keyword_audit: bool = True


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


@dataclass
class BuildResult:
    """docx 生成结果。"""

    output_path: Path
    diff_count: int
    sections: List[str] = field(default_factory=list)
    audit: Optional[AuditResult] = None
    polish_results: List[PolishResult] = field(default_factory=list)
    used_llm: bool = False

    def to_dict(self) -> dict:
        return {
            "output_path": str(self.output_path),
            "diff_count": self.diff_count,
            "section_count": len(self.sections),
            "used_llm": self.used_llm,
            "audit_clean": (self.audit.clean if self.audit else None),
            "audit_hit_count": (len(self.audit.hits) if self.audit else None),
        }


class DocxBuilder:
    """docx 申诉材料生成器。"""

    def __init__(self, config: Optional[DocxBuilderConfig] = None) -> None:
        self.config = config or DocxBuilderConfig()

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def build(
        self,
        diffs: Sequence,
        output_path: str | Path,
        keyword_audit: Optional[KeywordAudit] = None,
        llm_polisher: Optional[LlmPolisher] = None,
        hospital_name: Optional[str] = None,
        report_no: Optional[str] = None,
        inpatient_no: Optional[str] = None,
    ) -> BuildResult:
        """生成申诉 docx。

        Args:
            diffs: ``DiffRecord`` 列表
            output_path: 输出 docx 路径（自动创建父目录）
            keyword_audit: 自定义审计器；None 时用默认
            llm_polisher: 自定义润色器；None 时用 ``LlmPolisher``（默认离线）
            hospital_name: 覆盖医院名
            report_no: 覆盖报告编号
            inpatient_no: 涉及住院号（默认取 ``diffs[0].inpatient_no``）

        Returns:
            ``BuildResult``

        Raises:
            ForbiddenWordError: 关键词审计未通过
        """
        audit = keyword_audit or KeywordAudit()
        polisher = llm_polisher or LlmPolisher()
        hospital = hospital_name or self.config.hospital_name
        report_no = report_no or self.config.report_no
        inpatient_no = inpatient_no or (
            str(getattr(diffs[0], "inpatient_no", "") or "") if diffs else ""
        )

        today = _dt.date.today().isoformat()
        sections: List[str] = []
        polish_results: List[PolishResult] = []

        # 1) 渲染每条 diff 为事实陈述（可选 LLM 润色）
        for diff in diffs:
            raw = render_facts(diff)
            # 关键字段：保证润色前后不漂移
            key_fields = {
                "inpatient_no": str(getattr(diff, "inpatient_no", "") or ""),
                "field_name": str(getattr(diff, "field_name", "") or ""),
                "rule_id": str(getattr(diff, "rule_id", "") or ""),
                "diff_type": str(getattr(diff, "diff_type", "") or ""),
            }
            polish_result = polisher.polish(raw, key_fields=key_fields)
            polish_results.append(polish_result)
            if polish_result.consistency_ok:
                sections.append(polish_result.polished_text)
            else:
                logger.warning(
                    "润色一致性校验失败，回退原文：drift=%s",
                    polish_result.drift_fields,
                )
                sections.append(raw)

        # 2) 抬头 + 落款
        header_text = render_header(
            {
                "hospital_name": hospital,
                "report_no": report_no,
                "report_date": today,
                "inpatient_no": inpatient_no,
            }
        )
        footer_text = render_footer(
            {
                "hospital_name": hospital,
                "contact": self.config.contact,
                "sign_date": today,
            }
        )

        # 3) 拼装全文
        full_text = "\n\n".join([header_text, *sections, footer_text])

        # 4) 关键词审计
        audit_result = audit.audit(full_text)
        if self.config.enforce_keyword_audit and not audit_result.clean:
            raise ForbiddenWordError(audit_result)

        # 5) 写 docx
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        doc = Document()
        # 默认字体（CJK + Latin）
        style = doc.styles["Normal"]
        style.font.name = self.config.font_name_latin
        style.font.size = Pt(self.config.font_size_pt)

        # 标题
        title_p = doc.add_heading(self.config.title, level=1)
        title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # 抬头
        doc.add_paragraph(header_text)

        # 每条差异
        for idx, sec in enumerate(sections, start=1):
            doc.add_heading(f"差异 {idx}", level=2)
            doc.add_paragraph(sec)

        # 落款
        doc.add_paragraph("")
        doc.add_paragraph(footer_text)

        doc.save(str(output_path))

        used_llm = any(r.used_llm for r in polish_results)
        return BuildResult(
            output_path=output_path,
            diff_count=len(diffs),
            sections=sections,
            audit=audit_result,
            polish_results=polish_results,
            used_llm=used_llm,
        )

    # ------------------------------------------------------------------
    # 便捷入口
    # ------------------------------------------------------------------

    def build_to_string(
        self,
        diffs: Sequence,
        keyword_audit: Optional[KeywordAudit] = None,
        llm_polisher: Optional[LlmPolisher] = None,
        hospital_name: Optional[str] = None,
        report_no: Optional[str] = None,
        inpatient_no: Optional[str] = None,
    ) -> tuple[str, AuditResult]:
        """仅拼装 docx 全文（不落盘），用于单元测试。"""
        audit = keyword_audit or KeywordAudit()
        polisher = llm_polisher or LlmPolisher()
        hospital = hospital_name or self.config.hospital_name
        report_no = report_no or self.config.report_no
        inpatient_no = inpatient_no or (
            str(getattr(diffs[0], "inpatient_no", "") or "") if diffs else ""
        )
        today = _dt.date.today().isoformat()
        sections: List[str] = []
        for diff in diffs:
            raw = render_facts(diff)
            polish_result = polisher.polish(
                raw,
                key_fields={
                    "inpatient_no": str(getattr(diff, "inpatient_no", "") or ""),
                    "field_name": str(getattr(diff, "field_name", "") or ""),
                    "rule_id": str(getattr(diff, "rule_id", "") or ""),
                    "diff_type": str(getattr(diff, "diff_type", "") or ""),
                },
            )
            sections.append(polish_result.polished_text)
        header_text = render_header(
            {
                "hospital_name": hospital,
                "report_no": report_no,
                "report_date": today,
                "inpatient_no": inpatient_no,
            }
        )
        footer_text = render_footer(
            {
                "hospital_name": hospital,
                "contact": self.config.contact,
                "sign_date": today,
            }
        )
        full_text = "\n\n".join([header_text, *sections, footer_text])
        return full_text, audit.audit(full_text)


# ---------------------------------------------------------------------------
# 顶层 generate 便捷函数
# ---------------------------------------------------------------------------


def generate(
    diffs: Sequence,
    template_vars: dict,
    keyword_audit: Optional[KeywordAudit] = None,
    llm_polisher: Optional[LlmPolisher] = None,
    output_path: Optional[str | Path] = None,
    config: Optional[DocxBuilderConfig] = None,
) -> BuildResult | tuple[str, AuditResult]:
    """顶层便捷函数：渲染 + 审计 + 写 docx。

    Args:
        diffs: ``DiffRecord`` 列表
        template_vars: 模板变量（含 hospital_name / report_no / inpatient_no 等）
        keyword_audit: 自定义审计器
        llm_polisher: 自定义润色器
        output_path: 输出路径；None 时仅返回 (text, audit)
        config: docx 配置

    Returns:
        - 有 output_path: ``BuildResult``
        - 无 output_path: ``(full_text, audit_result)``
    """
    builder = DocxBuilder(config=config)
    if output_path is None:
        return builder.build_to_string(
            diffs=diffs,
            keyword_audit=keyword_audit,
            llm_polisher=llm_polisher,
            hospital_name=template_vars.get("hospital_name"),
            report_no=template_vars.get("report_no"),
            inpatient_no=template_vars.get("inpatient_no"),
        )
    return builder.build(
        diffs=diffs,
        output_path=output_path,
        keyword_audit=keyword_audit,
        llm_polisher=llm_polisher,
        hospital_name=template_vars.get("hospital_name"),
        report_no=template_vars.get("report_no"),
        inpatient_no=template_vars.get("inpatient_no"),
    )