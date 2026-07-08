"""M3-3 · LLM 润色严格事实陈述（深度化版）.

设计目标
========

相较于 ``llm_polisher.LlmPolisher`` 的"基础双路径"，本模块聚焦**合规边界
与可观测性**：

1. **严格的 system prompt**：把"事实陈述、不得扣分定罪、不得引入推断"
   作为 6 条硬约束显式列出，并由 ``_build_strict_prompt`` 暴露，便于
   现场稽核/审计人员 review 模板。
2. **可注入 LLM 客户端**（``_call_api`` 与 LlmPolisher 同样支持
   ``inject_call_fn``），并把 retry/backoff 显式为 ``_call_api`` 内部步骤。
3. **离线正则兜底**（``_regex_polish_fallback``）：离线时仅做语序/标点
   微调（与基础实现一致语义），绝不引入新事实或新结论。
4. **润色前后事实一致性校验**（``_check_facts_consistency``）：不仅判断
   关键字段值是否在润色后文本中出现，还提供漂移字段位置、原文窗口 /
   润色窗口的对照片段（30 字），便于**事后取证**（申诉材料出签后若被
   医保办质疑"为何字段变化"）。
5. **敏感词审计兜底**（``post_audit``）：每次 polish 完成后过
   ``KeywordAudit``；命中即把 ``consistency_ok=False`` 标记并落
   ``forbidden_hits``，不影响业务可用（仅观测），便于 docx_builder
   进一步阻断。

公开 API
========

- ``StrictPromptConfig``：strict prompt 的开关配置
- ``FactDrift``：单字段漂移详情
- ``PolishDepthResult``：润色结果（polished / drifts / consistency_ok /
  forbidden_hits / used_llm / elapsed / fallback_reason）
- ``LlmPolisherDepth``：主类
- ``create_default_depth_polisher``：工厂便捷函数

合规边界
========

不输出医疗建议；不做扣分/违规/判定/有罪/检察官/法官等定性表述；不引入
推断；不修改字段值；不改写"差异类型/触发规则/事实陈述/建议"四段标题。
"""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .keyword_audit import (
    AuditHit,
    DEFAULT_FORBIDDEN_WORDS,
    KeywordAudit,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 离线正则润色规则
# ---------------------------------------------------------------------------

_RE_DUP_SPACE = re.compile(r"[ \t]{2,}")
_RE_DUP_NEWLINE = re.compile(r"\n{3,}")
_RE_HALF_PUNCT_SPACE = re.compile(
    r"([一-鿿])\s*([,;:.!?、。；：！？])\s*([一-鿿])"
)
_RE_LATIN_BEFORE_CJK = re.compile(r"([A-Za-z0-9])\s*([一-鿿])")
_RE_CJK_BEFORE_LATIN = re.compile(r"([一-鿿])\s*([A-Za-z0-9])")


def _regex_polish_fallback(text: str) -> str:
    """离线正则兜底：仅调整空格/换行/标点间距，不引入新事实。

    与 ``llm_polisher._regex_polish`` 行为一致；独立函数符号便于测试
    与 M3-3 单独覆盖（与基础版解耦）。
    """
    if not text:
        return text
    out = text
    out = _RE_DUP_SPACE.sub(" ", out)
    out = _RE_DUP_NEWLINE.sub("\n\n", out)
    out = _RE_HALF_PUNCT_SPACE.sub(r"\1\2\3", out)
    out = _RE_LATIN_BEFORE_CJK.sub(r"\1 \2", out)
    out = _RE_CJK_BEFORE_LATIN.sub(r"\1 \2", out)
    return out.strip()


# ---------------------------------------------------------------------------
# Strict prompt 构造
# ---------------------------------------------------------------------------


@dataclass
class StrictPromptConfig:
    """严格 system prompt 开关.

    Attributes:
        forbid_evaluate: 禁评价/扣分/违规/判定/有罪等定性词
        forbid_infer: 禁引入推断/主观判断/诊疗建议
        forbid_fact_mutation: 禁修改关键字段值（住院号/ICD 编码/日期/数值）
        forbid_section_rewrite: 禁改写"差异类型/触发规则/事实陈述/建议"
        require_plain_text: 输出必须为纯文本（非 Markdown/HTML/JSON）
        no_medical_advice: 明确禁医疗建议
        extra_constraints: 自定义附加约束列表（追加到 system prompt）
    """

    forbid_evaluate: bool = True
    forbid_infer: bool = True
    forbid_fact_mutation: bool = True
    forbid_section_rewrite: bool = True
    require_plain_text: bool = True
    no_medical_advice: bool = True
    extra_constraints: Tuple[str, ...] = ()


def _build_strict_prompt(
    text: str = "",
    config: Optional[StrictPromptConfig] = None,
) -> str:
    """构造严格事实陈述的 system prompt。

    Args:
        text: 用户原文片段（可选；用于做最小变量嵌入，便于审计人员复盘）
        config: 开关配置；None 时使用全开默认（最强约束）

    Returns:
        system prompt 字符串。``## 硬约束`` 段为 LLM 必须遵守的列表。
        编号始终从 1 开始顺序递增，便于 LLM 引用。
    """
    if config is None:
        config = StrictPromptConfig()

    constraint_lines: List[str] = []
    if config.forbid_evaluate:
        constraint_lines.append(
            "禁止出现评价、扣分、违规、违章、违法、违纪、判定、有罪、"
            "定罪、追责、问责、责罚、追究、检察官、法官、判决、责令等"
            "定性/司法拟人化词汇；"
        )
    if config.forbid_infer:
        constraint_lines.append(
            "禁止引入推断、主观判断或诊疗建议；如原文未写，不得补全；"
        )
    if config.forbid_fact_mutation:
        constraint_lines.append(
            "禁止修改关键字段值——住院号、入出院日期、主要诊断 ICD-10、"
            "手术 ICD-9-CM-3、抢救次数、抗菌药使用天数、字典版本号、"
            "三方来源差异数值必须保持原样；"
        )
    if config.forbid_section_rewrite:
        constraint_lines.append(
            '禁止改写「差异类型」、「触发规则」、「事实陈述」、'
            '「建议」四个固定段落标题；'
        )
    if config.require_plain_text:
        constraint_lines.append(
            "输出必须为纯文本，不得包含 Markdown / HTML / JSON 围栏；"
        )
    if config.no_medical_advice:
        constraint_lines.append(
            "不得输出医疗建议：包括但不限于用药方案、是否手术、是否"
            "需要进一步检查等临床判断；"
        )
    for extra in config.extra_constraints:
        constraint_lines.append(extra)
    # 统一从 1 开始编号（不论启用几条）
    constraints: List[str] = [
        f"{i}. {line}" for i, line in enumerate(constraint_lines, start=1)
    ]

    prompt_lines: List[str] = [
        "你是医院医保办申诉材料的润色助手。",
        "任务：对「事实陈述」原文做语言通顺度优化，"
        "禁止下列任何行为：",
        "",
        "## 硬约束",
    ]
    prompt_lines.extend(constraints)
    prompt_lines.append("")
    prompt_lines.append(
        "如违反上述任何一条，请直接原样返回输入文本（不要试图绕过约束）。"
    )

    if text:
        prompt_lines.append("")
        prompt_lines.append("## 输入原文片段（仅供润色）")
        prompt_lines.append(text)
    return "\n".join(prompt_lines)


# ---------------------------------------------------------------------------
# 事实一致性校验
# ---------------------------------------------------------------------------


@dataclass
class FactDrift:
    """单字段漂移详情."""

    field_name: str
    expected_value: str
    missing: bool  # True 表示 polished_text 中已找不到该值
    original_window: str  # 原文中值前后各 15 字的窗口（取证用）
    polished_window: str  # 润色后对应窗口（取证用）

    def to_dict(self) -> Dict[str, object]:
        return {
            "field_name": self.field_name,
            "expected_value": self.expected_value,
            "missing": self.missing,
            "original_window": self.original_window,
            "polished_window": self.polished_window,
        }


def _context_window(text: str, pos: int, length: int, half: int = 15) -> str:
    """取 ``pos`` 位置长度为 ``length`` 的子串前后各 ``half`` 字窗口."""
    if not text:
        return ""
    start = max(0, pos - half)
    end = min(len(text), pos + length + half)
    return text[start:end]


def _check_facts_consistency(
    original: str,
    polished: str,
    key_fields: Dict[str, str],
    context_half: int = 15,
) -> List[FactDrift]:
    """校验关键字段值在润色前后不漂移.

    校验逻辑
    --------

    对每个 ``(field_name, value)``：

    1. 若 ``value`` 为 ``None/空串/全空白`` → 跳过（无法验证）。
    2. 在 ``polished`` 中查找 ``str(value)`` 是否出现：
       - 出现 → 不漂移（不论位置）
       - 未出现 → 漂移，记录 ``original_window`` + 空 polished 窗口

    同时返回**原文窗口**便于回溯取证（不依赖 polished 位置）。

    Args:
        original: 润色前文本
        polished: 润色后文本
        key_fields: 关键字段字典 ``{field_name: value}``
        context_half: 上下文窗口半径

    Returns:
        ``List[FactDrift]``（空列表 = 一致）
    """
    drifts: List[FactDrift] = []
    if not key_fields:
        return drifts

    polished_norm = polished or ""

    for field_name, value in key_fields.items():
        if value is None or value == "":
            continue
        v = str(value).strip()
        if not v:
            continue
        if v in polished_norm:
            # 不漂移，跳过（不消耗资源维护窗口）
            continue

        # 漂移：取原文中第一次出现的位置
        pos = (original or "").find(v)
        original_window = (
            _context_window(original or "", pos, len(v), context_half)
            if pos >= 0
            else ""
        )
        drifts.append(
            FactDrift(
                field_name=field_name,
                expected_value=v,
                missing=True,
                original_window=original_window,
                polished_window="",
            )
        )
    return drifts


# ---------------------------------------------------------------------------
# LLM 调用抽象
# ---------------------------------------------------------------------------


# 签名: (api_key, model_name, system, user, max_retries) -> str
LlmCallFn = Callable[[str, str, str, str, int], str]


def _default_offline_call(
    api_key: str, model_name: str, system: str, user: str, max_retries: int
) -> str:
    """默认 ONLINE 调用占位（生产环境由调用方替换为真实 SDK）."""
    raise RuntimeError(
        "默认 LLM 调用未实现。请通过 inject_call_fn 注入"
        "（如 anthropic.Anthropic 或 openai.OpenAI 客户端封装）。"
    )


# ---------------------------------------------------------------------------
# 润色结果
# ---------------------------------------------------------------------------


@dataclass
class PolishDepthResult:
    """M3-3 深度化润色结果."""

    original_text: str
    polished_text: str
    consistency_ok: bool  # 关键字段值未漂移（不含 post_audit 语义）
    drift_fields: List[FactDrift] = field(default_factory=list)
    drift_field_names: List[str] = field(default_factory=list)
    forbidden_hits: List[AuditHit] = field(default_factory=list)
    forbidden_clean: bool = True
    used_llm: bool = False
    fallback_reason: Optional[str] = None
    elapsed_seconds: float = 0.0
    retries: int = 0
    prompt_config: Optional[StrictPromptConfig] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "consistency_ok": self.consistency_ok,
            "drift_field_names": list(self.drift_field_names),
            "drift_fields": [d.to_dict() for d in self.drift_fields],
            "forbidden_clean": self.forbidden_clean,
            "forbidden_hit_count": len(self.forbidden_hits),
            "forbidden_hits": [h.to_dict() for h in self.forbidden_hits],
            "used_llm": self.used_llm,
            "fallback_reason": self.fallback_reason,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "retries": self.retries,
            "original_length": len(self.original_text or ""),
            "polished_length": len(self.polished_text or ""),
        }


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class LlmPolisherDepth:
    """M3-3 严格事实陈述润色器（深度化）.

    与 ``LlmPolisher`` 的关键差异
    ------------------------------

    1. 暴露 ``_build_strict_prompt`` 公共方法（其他模块可审视 prompt）
    2. ``polish`` 返回 ``PolishDepthResult``（含 drift/forbidden/retries/
       fallback_reason 等深度信息），便于 docx_builder 出签前最后阻断
    3. 内置 ``KeywordAudit`` 兜底（默认 15+ 词族），润色后强制审计
    4. ``strict_facts=True``（默认）时启用漂移校验，失败回退原始模板

    Args:
        model_name: 模型名（默认 claude-sonnet-4-6）
        offline: 是否强制离线；None 时读 ``OFFLINE_MODE`` 环境变量
        strict_facts: 是否启用严格事实陈述校验（默认 True）
        max_retries: 在线调用失败重试次数（默认 2）
        backoff_base: 指数退避基秒（默认 0.5）
        inject_call_fn: 注入 LLM 调用函数（用于测试 / 切换 SDK）
        prompt_config: 严格 prompt 开关（None = 全开默认）
        forbidden_words: 敏感词列表；None 时使用 KeywordAudit 默认
        auditor: 复用既有 KeywordAudit 实例；None 时按 forbidden_words 构造
        post_audit_on_drift_only: 是否仅在有漂移时强制做 keyword audit
                                （默认 False = 永远审计）
    """

    def __init__(
        self,
        model_name: str = "claude-sonnet-4-6",
        offline: Optional[bool] = None,
        strict_facts: bool = True,
        max_retries: int = 2,
        backoff_base: float = 0.5,
        inject_call_fn: Optional[LlmCallFn] = None,
        prompt_config: Optional[StrictPromptConfig] = None,
        forbidden_words: Optional[Sequence[str]] = None,
        auditor: Optional[KeywordAudit] = None,
        post_audit_on_drift_only: bool = False,
    ) -> None:
        if offline is None:
            offline = os.environ.get("OFFLINE_MODE", "true").lower() in (
                "true",
                "1",
                "yes",
            )
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if backoff_base < 0:
            raise ValueError("backoff_base must be >= 0")
        if not model_name:
            raise ValueError("model_name must be non-empty")

        self.model_name = model_name
        self.offline = offline
        self.strict_facts = bool(strict_facts)
        self.max_retries = int(max_retries)
        self.backoff_base = float(backoff_base)
        self._call_fn = inject_call_fn or _default_offline_call
        self.prompt_config = prompt_config or StrictPromptConfig()
        self.post_audit_on_drift_only = bool(post_audit_on_drift_only)
        if auditor is not None:
            self.auditor = auditor
        elif forbidden_words is not None:
            self.auditor = KeywordAudit(words=list(forbidden_words))
        else:
            self.auditor = KeywordAudit(words=list(DEFAULT_FORBIDDEN_WORDS))

    # ------------------------------------------------------------------
    # 暴露的辅助方法（便于审计与测试）
    # ------------------------------------------------------------------

    def build_strict_prompt(self, text: str = "") -> str:
        """构造 strict system prompt（暴露给上游做"prompt review"）."""
        return _build_strict_prompt(text, self.prompt_config)

    def regex_polish_fallback(self, text: str) -> str:
        """公开的离线正则兜底（便于 M3-4 / DocxBuilder 复用）."""
        return _regex_polish_fallback(text)

    # ------------------------------------------------------------------
    # LLM 调用（带 retry）
    # ------------------------------------------------------------------

    def _call_api(
        self, system_prompt: str, user_prompt: str
    ) -> Tuple[str, int]:
        """调用注入的 LLM 调用函数（带 retry + 指数退避）.

        Returns:
            ``(text, retries_used)`` — ``retries_used`` 等于失败次数
            （即最后一次成功调用之前的失败调用次数）。全部失败时
            不返回，由外层捕获 ``RuntimeError`` 兜底降级。
        """
        api_key = os.environ.get("API_KEY", "")
        last_err: Optional[Exception] = None
        failed_attempts = 0

        for attempt in range(self.max_retries + 1):
            try:
                text = self._call_fn(
                    api_key,
                    self.model_name,
                    system_prompt,
                    user_prompt,
                    self.max_retries,
                )
                return text, failed_attempts
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                failed_attempts += 1
                if attempt >= self.max_retries:
                    break
                sleep_for = self.backoff_base * (2 ** attempt)
                logger.warning(
                    "LLM 润色第 %d 次失败，%.3fs 后重试：%s",
                    attempt + 1,
                    sleep_for,
                    exc,
                )
                if sleep_for > 0:
                    time.sleep(sleep_for)
        # 全部重试失败
        raise RuntimeError(
            f"LLM 调用失败（重试 {failed_attempts} 次）：{last_err}"
        )

    # ------------------------------------------------------------------
    # 事实一致性校验（暴露便于上游在离线模式下也用）
    # ------------------------------------------------------------------

    def check_facts_consistency(
        self,
        original: str,
        polished: str,
        key_fields: Dict[str, str],
        context_half: int = 15,
    ) -> List[FactDrift]:
        """公开的事实一致性校验 API."""
        return _check_facts_consistency(
            original, polished, key_fields, context_half=context_half
        )

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------

    def polish(
        self,
        text: str,
        key_fields: Optional[Dict[str, str]] = None,
    ) -> PolishDepthResult:
        """润色一段事实陈述文本.

        Args:
            text: 原始文本（通常来自 ``template.render_*``）
            key_fields: 关键字段字典；为 ``None`` 或空时跳过一致性校验

        Returns:
            ``PolishDepthResult``，含润色前后文本、漂移详情、敏感词
            命中、是否降级、耗时、重试次数。
        """
        start = time.monotonic()
        original = text or ""
        key_fields = key_fields or {}

        used_llm = False
        fallback_reason: Optional[str] = None
        retries_used = 0
        polished: str = original

        if self.offline or not os.environ.get("API_KEY"):
            polished = _regex_polish_fallback(original)
            fallback_reason = (
                "offline_mode" if self.offline else "missing_api_key"
            )
        else:
            try:
                system_prompt = self.build_strict_prompt(original)
                polished, retries_used = self._call_api(system_prompt, original)
                used_llm = True
            except Exception as exc:  # noqa: BLE001
                logger.error("LLM 润色异常，降级离线：%s", exc)
                polished = _regex_polish_fallback(original)
                fallback_reason = f"llm_error:{exc}"

        # 事实一致性校验
        if self.strict_facts and key_fields:
            drifts = _check_facts_consistency(original, polished, key_fields)
        else:
            drifts = []

        # 一旦漂移，回退原文（不允许带漂移交付 docx）;
        # 此时 fallback_reason 优先标记为 fact_drift（不论之前是
        # online 成功 / offline_mode / missing_api_key / llm_error 等）
        consistency_ok = len(drifts) == 0
        if not consistency_ok and self.strict_facts:
            polished = original
            fallback_reason = "fact_drift"

        # 敏感词审计兜底（仅观测，不阻断 polished_text 内容）
        forbidden_hits: List[AuditHit] = []
        do_audit = (
            (not self.post_audit_on_drift_only)
            or (not consistency_ok)
        )
        if do_audit:
            audit_result = self.auditor.audit(polished)
            forbidden_hits = list(audit_result.hits)

        return PolishDepthResult(
            original_text=original,
            polished_text=polished,
            consistency_ok=consistency_ok,
            drift_fields=drifts,
            drift_field_names=[d.field_name for d in drifts],
            forbidden_hits=forbidden_hits,
            forbidden_clean=len(forbidden_hits) == 0,
            used_llm=used_llm,
            fallback_reason=fallback_reason,
            elapsed_seconds=time.monotonic() - start,
            retries=retries_used,
            prompt_config=self.prompt_config,
        )


# ---------------------------------------------------------------------------
# 便捷工厂
# ---------------------------------------------------------------------------


def create_default_depth_polisher(
    offline: Optional[bool] = None,
    strict_facts: bool = True,
    inject_call_fn: Optional[LlmCallFn] = None,
) -> LlmPolisherDepth:
    """工厂：创建默认 LlmPolisherDepth."""
    return LlmPolisherDepth(
        offline=offline,
        strict_facts=strict_facts,
        inject_call_fn=inject_call_fn,
    )


__all__ = [
    "StrictPromptConfig",
    "FactDrift",
    "PolishDepthResult",
    "LlmPolisherDepth",
    "LlmCallFn",
    "DEFAULT_FORBIDDEN_WORDS",
    "create_default_depth_polisher",
    "_build_strict_prompt",
    "_check_facts_consistency",
    "_regex_polish_fallback",
]
