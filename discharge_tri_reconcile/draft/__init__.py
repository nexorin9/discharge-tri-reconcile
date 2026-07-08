"""M3 · 事实陈述式 docx 申诉材料生成管线.

子模块
======

- ``template``: jinja2 事实陈述模板（抬头/正文/落款）
- ``llm_polisher``: LLM 润色（严格事实陈述 + 离线正则兜底）
- ``llm_polisher_depth``: LLM 润色深度化（M3-3：暴露 strict prompt +
  漂移取证 + 敏感词兜底审计）
- ``template_depth``: 事实陈述模板深度化（M3-2：多场景 + 多医院适配）
- ``keyword_audit``: 敏感词审计（≥15 词族 + 上下文定位）
- ``keyword_audit_depth``: 敏感词审计深度化（M3-4：模糊变体族 + 句号级位置）
- ``docx_builder``: python-docx 写文件（强制审计 + 一致性校验）

公开 API
========

- ``DEFAULT_FORBIDDEN_WORDS`` / ``KeywordAudit`` / ``AuditResult`` /
  ``AuditHit`` / ``audit_text`` / ``contains_forbidden``
- ``DEFAULT_FORBIDDEN_FAMILIES`` / ``DEFAULT_FORBIDDEN_VARIANTS`` /
  ``WordFamily`` / ``FamilyHit`` / ``DepthAuditResult`` /
  ``KeywordAuditDepth`` / ``audit_depth`` / ``contains_forbidden_depth`` /
  ``load_word_families``
- ``LlmPolisher`` / ``PolishResult`` / ``LlmPolisherDepth`` /
  ``PolishDepthResult`` / ``StrictPromptConfig`` / ``FactDrift``
- ``FACTS_TEMPLATE`` / ``HEADER_TEMPLATE`` / ``FOOTER_TEMPLATE`` /
  ``render_facts`` / ``render_header`` / ``render_footer``
- ``TemplateRenderer`` / ``HospitalTemplate`` / ``FactualSentenceError``
- ``DocxBuilder`` / ``DocxBuilderConfig`` / ``BuildResult`` /
  ``ForbiddenWordError`` / ``generate``
"""

from __future__ import annotations

from .docx_builder import (
    BuildResult,
    DocxBuilder,
    DocxBuilderConfig,
    ForbiddenWordError,
    generate,
)
from .keyword_audit import (
    DEFAULT_FORBIDDEN_WORDS,
    AuditHit,
    AuditResult,
    KeywordAudit,
    audit_text,
    contains_forbidden,
)
from .keyword_audit_depth import (
    DEFAULT_FORBIDDEN_FAMILIES,
    DEFAULT_FORBIDDEN_VARIANTS,
    DepthAuditResult,
    FamilyHit,
    KeywordAuditDepth,
    WordFamily,
    audit_depth,
    contains_forbidden_depth,
    load_word_families,
)
from .llm_polisher import (
    LlmPolisher,
    PolishResult,
    create_default_polisher,
)
from .llm_polisher_depth import (
    FactDrift,
    LlmCallFn,
    LlmPolisherDepth,
    PolishDepthResult,
    StrictPromptConfig,
    create_default_depth_polisher,
)
from .template import (
    FACTS_TEMPLATE,
    FOOTER_TEMPLATE,
    HEADER_TEMPLATE,
    SourceLocator,
    TemplateInput,
    render_facts,
    render_footer,
    render_header,
    to_template_input,
)
from .template_depth import (
    DEFAULT_HOSPITAL_ID,
    SCENARIO_RENDER_ORDER,
    SCENARIO_TEMPLATE_FILES,
    FactualSentenceError,
    HospitalTemplate,
    TemplateRenderer,
    default_hospital_template,
    get_default_renderer,
    reset_default_renderer,
)

__all__ = [
    # keyword_audit
    "DEFAULT_FORBIDDEN_WORDS",
    "AuditHit",
    "AuditResult",
    "KeywordAudit",
    "audit_text",
    "contains_forbidden",
    # keyword_audit_depth（M3-4）
    "DEFAULT_FORBIDDEN_FAMILIES",
    "DEFAULT_FORBIDDEN_VARIANTS",
    "DepthAuditResult",
    "FamilyHit",
    "KeywordAuditDepth",
    "WordFamily",
    "audit_depth",
    "contains_forbidden_depth",
    "load_word_families",
    # llm_polisher
    "LlmPolisher",
    "PolishResult",
    "create_default_polisher",
    # llm_polisher_depth（M3-3）
    "FactDrift",
    "LlmCallFn",
    "LlmPolisherDepth",
    "PolishDepthResult",
    "StrictPromptConfig",
    "create_default_depth_polisher",
    # template
    "FACTS_TEMPLATE",
    "FOOTER_TEMPLATE",
    "HEADER_TEMPLATE",
    "SourceLocator",
    "TemplateInput",
    "render_facts",
    "render_footer",
    "render_header",
    "to_template_input",
    # template_depth（M3-2）
    "DEFAULT_HOSPITAL_ID",
    "SCENARIO_RENDER_ORDER",
    "SCENARIO_TEMPLATE_FILES",
    "FactualSentenceError",
    "HospitalTemplate",
    "TemplateRenderer",
    "default_hospital_template",
    "get_default_renderer",
    "reset_default_renderer",
    # docx_builder
    "BuildResult",
    "DocxBuilder",
    "DocxBuilderConfig",
    "ForbiddenWordError",
    "generate",
]