"""M3 · 事实陈述式 jinja2 模板.

设计原则（强制）
=================

- **事实陈述**：只描述"字段 X 在三方来源 Y1/Y2/Y3 分别为多少、差异类型为 Z"，
  不出现评价、扣分、违规、判定、有罪、检察官、法官、定罪等词汇。
- **不引入推断**：模板不含"应当""显然""涉嫌"等主观判断；建议语气用
  "建议复核""请核实"等中性表述。
- **可追源**：每条差异的``source``字段保留 PDF 页码/CSV 行号/XML XPath，
  便于申诉材料引用。

公开 API
========

- ``FACTS_TEMPLATE``：单条差异事实陈述 jinja2 ``Template``
- ``HEADER_TEMPLATE``：docx 抬头 jinja2 ``Template``
- ``FOOTER_TEMPLATE``：docx 落款 jinja2 ``Template``
- ``render_facts(diff) -> str``：单条 ``DiffRecord`` 渲染（事实陈述句）
- ``render_header(vars) -> str``：抬头（医院 + 报告编号 + 日期）
- ``render_footer(vars) -> str``：落款（医保办 + 日期）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

try:  # jinja2 是核心依赖；pyproject 中已声明
    from jinja2 import Environment, StrictUndefined, Template
except ImportError as exc:  # pragma: no cover - 部署时一定会装
    raise ImportError(
        "缺少 jinja2 依赖，请运行 `pip install jinja2`"
    ) from exc


# ---------------------------------------------------------------------------
# jinja2 环境（strict 模式：缺字段立即报错，便于单元测试）
# ---------------------------------------------------------------------------

_JINJA_ENV = Environment(
    autoescape=False,  # 纯中文文本不需 HTML 转义；docx 写入时再处理
    keep_trailing_newline=True,
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


# ---------------------------------------------------------------------------
# 单条差异事实陈述模板
# ---------------------------------------------------------------------------

# 字段值呈现（按 source 顺序：PDF / HIS / XML）
# 严禁出现：扣分 / 违规 / 判定 / 有罪 / 检察官 / 法官 / 定罪 / 责令 / 追究
FACTS_TEMPLATE_SRC = """住院号 {{ diff.inpatient_no }}：字段「{{ diff.field_name }}」在三方来源中的取值分别为：\
出院小结（PDF，来源定位：{{ diff.source.pdf | default('未提供') }}）\
{{ diff.values.pdf | default('（未提供）') }}；\
HIS 结算（CSV，来源定位：{{ diff.source.csv | default('未提供') }}）\
{{ diff.values.his | default('（未提供）') }}；\
医保平台回传（XML，来源定位：{{ diff.source.xml | default('未提供') }}）\
{{ diff.values.xml | default('（未提供）') }}。\
差异类型：{{ diff.diff_type | default('UNKNOWN') }}；\
触发规则：{{ diff.rule_id | default('-') }}（{{ diff.rule_name | default('-') }}）。\
事实陈述：{{ diff.reason | default('-') }}。\
建议：请医保办复核该字段三源取值，必要时联系信息科核对原始数据。"""


HEADER_TEMPLATE_SRC = """{{ hospital_name | default('某三甲医院') }}
医保结算差异申诉材料
报告编号：{{ report_no | default('RPT-0000-0000') }}
生成日期：{{ report_date | default('1970-01-01') }}
涉及住院号：{{ inpatient_no | default('（未提供）') }}"""

FOOTER_TEMPLATE_SRC = """—— 完 ——

本材料由医保办复核岗出具，仅供内部申诉及与医保经办机构沟通使用。
如有疑问请联系：医保办（{{ contact | default('内线 0000') }}）。
落款单位：{{ hospital_name | default('某三甲医院') }} 医保办
落款日期：{{ sign_date | default('1970-01-01') }}"""


FACTS_TEMPLATE: Template = _JINJA_ENV.from_string(FACTS_TEMPLATE_SRC)
HEADER_TEMPLATE: Template = _JINJA_ENV.from_string(HEADER_TEMPLATE_SRC)
FOOTER_TEMPLATE: Template = _JINJA_ENV.from_string(FOOTER_TEMPLATE_SRC)


# ---------------------------------------------------------------------------
# 输入 dataclass（仅用于模板层；与 DiffRecord 解耦）
# ---------------------------------------------------------------------------

@dataclass
class SourceLocator:
    """三源定位（页码 / 行号 / XPath）。"""

    pdf: str = ""
    csv: str = ""
    xml: str = ""


@dataclass
class TemplateInput:
    """单条 ``DiffRecord`` 转模板输入。"""

    inpatient_no: str
    field_name: str
    diff_type: str
    rule_id: str
    rule_name: str
    reason: str
    values: Dict[str, Any]
    source: SourceLocator


# ---------------------------------------------------------------------------
# 渲染函数
# ---------------------------------------------------------------------------


def _extract_source(diff: Any) -> SourceLocator:
    """从 DiffRecord.values 抽取 source_* 字段；缺省空串。"""
    if not hasattr(diff, "values") or not isinstance(diff.values, dict):
        return SourceLocator()

    raw = diff.values or {}
    # DiffRecord.values 通常存三源值（pdf/his/xml），可能混入 source_* 子键
    pdf_src = (
        raw.get("source_pdf_page")
        or raw.get("source_pdf_bbox")
        or raw.get("source_pdf", "")
    )
    csv_src = raw.get("source_csv_row") or raw.get("source_csv", "")
    xml_src = raw.get("source_xml_xpath") or raw.get("source_xml", "")
    return SourceLocator(pdf=str(pdf_src or ""), csv=str(csv_src or ""), xml=str(xml_src or ""))


def _extract_values(diff: Any) -> Dict[str, Any]:
    """从 DiffRecord.values 抽 pdf/his/xml 三源值；缺省空。"""
    if not hasattr(diff, "values") or not isinstance(diff.values, dict):
        return {"pdf": "", "his": "", "xml": ""}
    raw = diff.values or {}
    return {
        "pdf": raw.get("pdf", ""),
        "his": raw.get("his", ""),
        "xml": raw.get("xml", ""),
    }


def to_template_input(diff: Any) -> TemplateInput:
    """把 ``DiffRecord``（或具有同名字段的 dataclass）转换为 ``TemplateInput``。"""
    return TemplateInput(
        inpatient_no=str(getattr(diff, "inpatient_no", "") or ""),
        field_name=str(getattr(diff, "field_name", "") or ""),
        diff_type=str(getattr(diff, "diff_type", "") or "UNKNOWN"),
        rule_id=str(getattr(diff, "rule_id", "") or "-"),
        rule_name=str(getattr(diff, "rule_name", "") or "-"),
        reason=str(getattr(diff, "reason", "") or "-"),
        values=_extract_values(diff),
        source=_extract_source(diff),
    )


def render_facts(diff: Any) -> str:
    """渲染单条 ``DiffRecord`` 为事实陈述句。"""
    return FACTS_TEMPLATE.render(diff=to_template_input(diff)).strip()


def render_header(vars: Mapping[str, Any]) -> str:
    return HEADER_TEMPLATE.render(**vars).strip()


def render_footer(vars: Mapping[str, Any]) -> str:
    return FOOTER_TEMPLATE.render(**vars).strip()