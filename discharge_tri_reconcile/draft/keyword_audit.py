"""M3 · 关键词审计（拦截敏感词出签前最终审计）.

设计原则
========

- **单族**：把同义/近义词归为同一族（如「扣分/扣罚/扣款」算一族），审计命中
  该族任意词即报告。
- **位置定位**：命中位置（字符 offset）+ 上下文窗口（前后各 15 字）。
- **强制审计**：每个申诉 docx 出签前必须过 ``KeywordAudit``；命中数 == 0
  才允许出签（由 CLI / 调用方断言）。

公开 API
========

- ``DEFAULT_FORBIDDEN_WORDS``：≥15 个敏感词的内置默认列表（与
  ``config/forbidden_words.yaml`` 同源；此处为代码兜底）
- ``KeywordAudit(words=None)``：审计器
- ``AuditHit`` / ``AuditResult``：命中记录与汇总
- ``audit_text(text) -> AuditResult``
- ``contains_forbidden(text) -> bool``
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence


# ---------------------------------------------------------------------------
# 默认敏感词列表（≥15 个）
# ---------------------------------------------------------------------------

DEFAULT_FORBIDDEN_WORDS: tuple[str, ...] = (
    # 扣分族
    "扣分",
    "扣罚",
    "扣款",
    # 违规族
    "违规",
    "违章",
    "违法",
    "违纪",
    # 判定 / 定罪族
    "判定",
    "定罪",
    "有罪",
    # 追责族
    "追责",
    "问责",
    "责罚",
    "追究",
    # 司法拟人化族
    "检察官",
    "法官",
    "判决",
    # 责令族
    "责令",
)


# ---------------------------------------------------------------------------
# 命中记录
# ---------------------------------------------------------------------------


@dataclass
class AuditHit:
    """单条敏感词命中。"""

    word: str
    position: int  # 字符 offset（0-based）
    context: str  # 前后各 15 字的窗口

    def to_dict(self) -> Dict[str, object]:
        return {
            "word": self.word,
            "position": self.position,
            "context": self.context,
        }


@dataclass
class AuditResult:
    """审计结果汇总。"""

    hits: List[AuditHit] = field(default_factory=list)
    scanned_chars: int = 0
    forbidden_count: int = 0  # 不同敏感词种数（去重）

    @property
    def clean(self) -> bool:
        """是否完全无命中（出签条件）。"""
        return len(self.hits) == 0

    @property
    def forbidden_words(self) -> List[str]:
        """命中的不同敏感词（去重，按字典序）。"""
        return sorted({h.word for h in self.hits})

    def to_dict(self) -> Dict[str, object]:
        return {
            "clean": self.clean,
            "hit_count": len(self.hits),
            "forbidden_count": len(self.forbidden_words),
            "scanned_chars": self.scanned_chars,
            "forbidden_words": self.forbidden_words,
            "hits": [h.to_dict() for h in self.hits],
        }


# ---------------------------------------------------------------------------
# 审计器
# ---------------------------------------------------------------------------


class KeywordAudit:
    """敏感词审计器。

    Args:
        words: 敏感词列表；None 时用 ``DEFAULT_FORBIDDEN_WORDS``
        context_window: 上下文窗口半径（前后各 N 字符，默认 15）
    """

    def __init__(
        self,
        words: Optional[Sequence[str]] = None,
        context_window: int = 15,
    ) -> None:
        if words is None:
            words = DEFAULT_FORBIDDEN_WORDS
        # 去空白 + 过滤空串 + 去重（保序）
        seen: set[str] = set()
        ordered: List[str] = []
        for w in words:
            if not w:
                continue
            s = str(w).strip()
            if s and s not in seen:
                seen.add(s)
                ordered.append(s)
        if len(ordered) < 15:
            # 强制 ≥15 词：若调用方传不够，自动补齐默认列表
            for default_w in DEFAULT_FORBIDDEN_WORDS:
                if default_w not in seen:
                    ordered.append(default_w)
                    seen.add(default_w)
                if len(ordered) >= 15:
                    break
        self.words: List[str] = ordered
        self.context_window = max(0, int(context_window))

        # 预编译正则（按词长倒序，避免短词优先匹配切碎长词）
        sorted_words = sorted(self.words, key=len, reverse=True)
        pattern = "|".join(re.escape(w) for w in sorted_words)
        self._pattern = re.compile(pattern) if pattern else None

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def audit(self, text: str) -> AuditResult:
        """对 ``text`` 做敏感词审计。

        Args:
            text: 待审计文本（通常为 docx 解析后的纯文本或模板渲染后文本）

        Returns:
            ``AuditResult``（含每条命中 + 上下文窗口 + 汇总）
        """
        result = AuditResult(scanned_chars=len(text or ""))
        if not text or not self._pattern:
            return result

        for m in self._pattern.finditer(text):
            word = m.group(0)
            pos = m.start()
            context = self._context(text, pos, len(word))
            result.hits.append(AuditHit(word=word, position=pos, context=context))
        result.forbidden_count = len(result.forbidden_words)
        return result

    def contains(self, text: str) -> bool:
        """仅判定是否包含敏感词（不返回细节；性能更优）。"""
        if not text or not self._pattern:
            return False
        return self._pattern.search(text) is not None

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _context(self, text: str, pos: int, length: int) -> str:
        """取命中位置的上下文窗口。"""
        w = self.context_window
        start = max(0, pos - w)
        end = min(len(text), pos + length + w)
        return text[start:end]


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------


def audit_text(
    text: str, words: Optional[Iterable[str]] = None
) -> AuditResult:
    """便捷函数：单次审计。"""
    return KeywordAudit(words=words).audit(text)


def contains_forbidden(
    text: str, words: Optional[Iterable[str]] = None
) -> bool:
    """便捷函数：单次包含判定。"""
    return KeywordAudit(words=words).contains(text)