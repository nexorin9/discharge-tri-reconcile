"""M3 · LLM 润色（严格事实陈述约束 + 离线正则兜底）.

设计原则
========

- **OFFLINE_MODE=true** 或 API key 缺失/调用失败 → 退回 ``_regex_polish``
  （仅调整中文标点 + 句间空行，不改事实）。
- **ONLINE 模式**：调 Claude/OpenAI（任意 OpenAI 兼容 SDK），system prompt
  严格限定"事实陈述，不评价、不扣分、不定罪、不引入推断"。
- **不做诊疗建议**：润色仅对差异描述做语言通顺度优化；不改字段值、不增加
  主观判断、不输出医疗建议。
"""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 离线润色规则（仅语序/标点微调，不改事实）
# ---------------------------------------------------------------------------

# 中文全角标点 → 半角间距规范化
_RE_DUP_SPACE = re.compile(r"[ \t]{2,}")
_RE_DUP_NEWLINE = re.compile(r"\n{3,}")
_RE_HALF_PUNCT_SPACE = re.compile(r"([一-鿿])\s*([,;:.!?、。；：！？])\s*([一-鿿])")
_RE_LATIN_BEFORE_CJK = re.compile(r"([A-Za-z0-9])\s*([一-鿿])")
_RE_CJK_BEFORE_LATIN = re.compile(r"([一-鿿])\s*([A-Za-z0-9])")


def _regex_polish(text: str) -> str:
    """离线正则润色：仅调整空格/换行/标点间距，不改事实。"""
    if not text:
        return text

    out = text
    # 多空格 → 单空格
    out = _RE_DUP_SPACE.sub(" ", out)
    # 多空行 → 双空行（段落分隔）
    out = _RE_DUP_NEWLINE.sub("\n\n", out)
    # 中文字符与半角标点之间的多余空格去掉
    out = _RE_HALF_PUNCT_SPACE.sub(r"\1\2\3", out)
    # 中英文混排间距
    out = _RE_LATIN_BEFORE_CJK.sub(r"\1 \2", out)
    out = _RE_CJK_BEFORE_LATIN.sub(r"\1 \2", out)
    return out.strip()


# ---------------------------------------------------------------------------
# 严格事实陈述 system prompt
# ---------------------------------------------------------------------------

_STRICT_SYSTEM_PROMPT = """你是医院医保办申诉材料的润色助手。
任务：对"事实陈述"原文做语言通顺度优化，禁止下列行为：
1. 禁止出现评价、扣分、违规、判定、有罪、检察官、法官、定罪、责令、追究等词汇；
2. 禁止引入推断、主观判断、诊疗建议；
3. 禁止修改字段值（住院号、ICD 编码、日期、数值必须保持原样）；
4. 禁止改写"差异类型"、"触发规则"、"事实陈述"、"建议"四个固定段落标题；
5. 输出必须为纯文本，不得包含 Markdown / HTML / JSON。

如违反上述任何一条，请直接返回原文。"""


# ---------------------------------------------------------------------------
# 严格事实陈述一致性校验
# ---------------------------------------------------------------------------


def _check_facts_consistency(
    original: str, polished: str, key_fields: Dict[str, str]
) -> List[str]:
    """校验关键字段值在润色前后不漂移。

    Args:
        original: 润色前文本
        polished: 润色后文本
        key_fields: 关键字段字典 {field_name: value}；value 必须出现在 polished 中

    Returns:
        漂移字段名列表（空列表表示无漂移）
    """
    drifted: List[str] = []
    for field_name, value in key_fields.items():
        if value is None or value == "":
            continue
        if str(value) not in polished:
            drifted.append(field_name)
    return drifted


# ---------------------------------------------------------------------------
# LLM 调用抽象（便于测试 monkeypatch 注入）
# ---------------------------------------------------------------------------


@dataclass
class PolishResult:
    """润色结果。"""

    original_text: str
    polished_text: str
    consistency_ok: bool
    drift_fields: List[str] = field(default_factory=list)
    used_llm: bool = False
    elapsed_seconds: float = 0.0


# LLM 调用函数签名（api_key, model_name, system, user, max_retries）→ text
LlmCallFn = Callable[[str, str, str, str, int], str]


def _default_offline_call(
    api_key: str, model_name: str, system: str, user: str, max_retries: int
) -> str:
    """默认 ONLINE 调用占位（生产环境由调用方替换为真实 SDK）。"""
    raise RuntimeError(
        "默认 LLM 调用未实现。请在 production 通过 inject_call_fn 注入"
        "（如 anthropic.Anthropic 或 openai.OpenAI 客户端封装）。"
    )


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class LlmPolisher:
    """事实陈述文本润色器（在线 LLM / 离线正则双路径）。

    Args:
        model_name: 模型名（默认 claude-sonnet-4-6）
        offline: 是否强制离线（None 时读 ``OFFLINE_MODE`` 环境变量，默认离线）
        strict_facts: 是否启用严格事实陈述校验（默认 True）
        max_retries: 在线调用失败重试次数（默认 2）
        inject_call_fn: 注入 LLM 调用函数（用于测试 / 切换 Anthropic↔OpenAI）
    """

    def __init__(
        self,
        model_name: str = "claude-sonnet-4-6",
        offline: Optional[bool] = None,
        strict_facts: bool = True,
        max_retries: int = 2,
        inject_call_fn: Optional[LlmCallFn] = None,
    ) -> None:
        if offline is None:
            offline = os.environ.get("OFFLINE_MODE", "true").lower() in (
                "true",
                "1",
                "yes",
            )
        self.model_name = model_name
        self.offline = offline
        self.strict_facts = strict_facts
        self.max_retries = max_retries
        self._call_fn = inject_call_fn or _default_offline_call

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def polish(
        self, text: str, key_fields: Optional[Dict[str, str]] = None
    ) -> PolishResult:
        """润色单段事实陈述文本。

        Args:
            text: 待润色文本（通常来自 ``template.render_facts(diff)``）
            key_fields: 关键字段字典；为 None 时跳过一致性校验

        Returns:
            ``PolishResult``
        """
        start = time.monotonic()
        original = text or ""
        key_fields = key_fields or {}

        used_llm = False
        polished = original

        if self.offline or not os.environ.get("API_KEY"):
            polished = _regex_polish(original)
        else:
            try:
                api_key = os.environ["API_KEY"]
                last_err: Optional[Exception] = None
                for attempt in range(self.max_retries + 1):
                    try:
                        polished = self._call_fn(
                            api_key,
                            self.model_name,
                            _STRICT_SYSTEM_PROMPT,
                            original,
                            self.max_retries,
                        )
                        used_llm = True
                        break
                    except Exception as exc:  # noqa: BLE001
                        last_err = exc
                        logger.warning(
                            "LLM 润色第 %d 次重试失败：%s",
                            attempt + 1,
                            exc,
                        )
                else:
                    # 重试全部失败 → 降级离线
                    logger.error(
                        "LLM 润色全部重试失败，降级离线：%s", last_err
                    )
                    polished = _regex_polish(original)
            except Exception as exc:  # noqa: BLE001
                logger.exception("LLM 润色异常，降级离线：%s", exc)
                polished = _regex_polish(original)

        drift = (
            _check_facts_consistency(original, polished, key_fields)
            if self.strict_facts
            else []
        )
        return PolishResult(
            original_text=original,
            polished_text=polished,
            consistency_ok=not drift,
            drift_fields=drift,
            used_llm=used_llm,
            elapsed_seconds=time.monotonic() - start,
        )

    @property
    def strict_prompt(self) -> str:
        return _STRICT_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 便捷工厂
# ---------------------------------------------------------------------------


def create_default_polisher(
    offline: Optional[bool] = None,
) -> LlmPolisher:
    """工厂：创建默认 polisher（注入常用默认值）。"""
    return LlmPolisher(offline=offline, strict_facts=True)