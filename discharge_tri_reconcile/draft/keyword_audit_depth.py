"""M3-4 · 关键词审计算法深度化（≥15 敏感词 + 模糊变体族 + 命中位置）.

设计原则
========

相对于 ``keyword_audit.py`` 的基础版,本模块提供**深度化**:

1. **模糊变体族**:把同义/近义词归为同一族(如「扣分|扣罚|扣款」算一族),
   审计命中该族任意词时,会同时报告**命中族名 + 命中变体 + 族内全部变体**
   便于事后医保办回头质疑时定位"近似词但意图不同"的诉求。
2. **句号级命中位置**:每条命中额外返回 ``sentence_index`` (第几句,从 1
   开始) + ``sentence_position`` (句内偏移,0-based) + ``context`` 扩到
   前后各 30 字(默认;可调),便于人工复核"是哪一段表述疑似定罪"。
3. **CLI 子命令**: ``audit-keywords-depth`` 经由 ``cli.reconcile_cmd`` 暴露,
   命中数 == 0 才放行(退出码同基础版)。
4. **可加载 YAML**:``config/forbidden_words.yaml`` 与代码内
   ``DEFAULT_FORBIDDEN_FAMILIES`` 同源;YAML 优先,内置兜底。

公开 API
========

- ``DEFAULT_FORBIDDEN_FAMILIES``: 内置模糊变体族列表(每个族含
  ``family`` + ``variants`` ≥1)
- ``DEFAULT_FORBIDDEN_VARIANTS``: 从 ``DEFAULT_FORBIDDEN_FAMILIES`` 派生
  的扁平敏感词列表(≥15 个,保留族序)
- ``WordFamily`` / ``FamilyHit``
- ``KeywordAuditDepth`` / ``audit_depth`` / ``contains_forbidden_depth``
- ``load_word_families(path)``: 从 YAML 加载自定义族定义
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .keyword_audit import (
    AuditHit as _BaseAuditHit,
)


# ---------------------------------------------------------------------------
# 内置默认敏感词族(模糊变体族)
# ---------------------------------------------------------------------------
#
# 命名规则:``family`` 是中性的"业务解释",便于事后审计取证;``variants``
# 是触发该族审计的具体词,任一命中即报告。
#
# 族来源:
#   - 扣分族:医保对账常用扣分表述(扣分 / 扣罚 / 扣款)
#   - 违规族:医院侧违规表述(违规 / 违章 / 违法 / 违纪)
#   - 判定族:法律拟人化判定表述(判定 / 定罪 / 有罪)
#   - 追责族:责任追究表述(追责 / 问责 / 责罚 / 追究)
#   - 司法拟人化族:借用司法角色(检察官 / 法官 / 判决 / 责令)
#   - 处罚族:其它处罚表述(处罚 / 处分 / 罚款 / 开除) - 多 1 族是为了扩到 ≥15

DEFAULT_FORBIDDEN_FAMILIES: Tuple[Dict[str, Sequence[str]], ...] = (
    {
        "family": "扣分族",
        "description": "医保对账扣款类表述,与'事实陈述'基调冲突",
        "variants": ("扣分", "扣罚", "扣款"),
    },
    {
        "family": "违规族",
        "description": "违规/违章/违法/违纪 处罚性表述",
        "variants": ("违规", "违章", "违法", "违纪"),
    },
    {
        "family": "判定族",
        "description": "判定/定罪/有罪 法律拟人化表述",
        "variants": ("判定", "定罪", "有罪"),
    },
    {
        "family": "追责族",
        "description": "追责/问责/责罚/追究 责任类表述",
        "variants": ("追责", "问责", "责罚", "追究"),
    },
    {
        "family": "司法拟人化族",
        "description": "检察官/法官/判决/责令 借用司法角色",
        "variants": ("检察官", "法官", "判决", "责令"),
    },
    {
        "family": "处罚族",
        "description": "处罚/处分/罚款/开除 等处罚性表述",
        "variants": ("处罚", "处分", "罚款", "开除"),
    },
)


# 派生:扁平敏感词列表(族序优先,族内按词长降序避免短词优先切碎长词)
def _flatten_variants(
    families: Sequence[Dict[str, Sequence[str]]],
) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for fam in families:
        for v in fam["variants"]:
            s = str(v).strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
    return out


DEFAULT_FORBIDDEN_VARIANTS: List[str] = _flatten_variants(DEFAULT_FORBIDDEN_FAMILIES)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WordFamily:
    """单个敏感词族定义(不可变,便于 YAML 缓存)."""

    family: str
    description: str
    variants: Tuple[str, ...]

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "WordFamily":
        if not isinstance(data, dict):
            raise ValueError(f"WordFamily entry must be dict, got {type(data).__name__}")
        fam = data.get("family")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("WordFamily.entry.family must be non-empty str")
        variants_raw = data.get("variants") or []
        if isinstance(variants_raw, str):
            variants_iter: Iterable[str] = [variants_raw]
        elif isinstance(variants_raw, (list, tuple)):
            variants_iter = [str(v) for v in variants_raw]
        else:
            raise ValueError(
                f"WordFamily.entry.variants must be list or str, got {type(variants_raw).__name__}"
            )
        variants = tuple(v.strip() for v in variants_iter if v and v.strip())
        if not variants:
            raise ValueError(f"WordFamily '{fam}' 必须至少 1 个 variant")
        desc = data.get("description") or ""
        return cls(family=fam.strip(), description=str(desc), variants=variants)

    def to_dict(self) -> Dict[str, object]:
        return {
            "family": self.family,
            "description": self.description,
            "variants": list(self.variants),
        }


@dataclass
class FamilyHit:
    """单条族命中记录."""

    word: str  # 命中的具体变体
    family: str  # 所属族名
    family_variants: Tuple[str, ...]  # 该族全部变体
    description: str  # 族描述
    position: int  # 字符 offset (0-based)
    sentence_index: int  # 第几句 (1-based;0 表示无句号)
    sentence_position: int  # 句内偏移 (0-based;相对句首)
    context: str  # 前后各 context_window 字符的窗口

    def to_dict(self) -> Dict[str, object]:
        return {
            "word": self.word,
            "family": self.family,
            "family_variants": list(self.family_variants),
            "description": self.description,
            "position": self.position,
            "sentence_index": self.sentence_index,
            "sentence_position": self.sentence_position,
            "context": self.context,
        }


@dataclass
class DepthAuditResult:
    """深度审计结果汇总."""

    hits: List[FamilyHit] = field(default_factory=list)
    scanned_chars: int = 0
    sentence_count: int = 0  # 检测到的句号分隔条数
    forbidden_count: int = 0  # 命中族数(去重)
    hit_variant_count: int = 0  # 命中具体变体数(去重)

    @property
    def clean(self) -> bool:
        return len(self.hits) == 0

    @property
    def forbidden_families(self) -> List[str]:
        return sorted({h.family for h in self.hits})

    @property
    def forbidden_words(self) -> List[str]:
        """兼容基础 AuditResult.forbidden_words 接口(返回所有命中变体去重)."""
        return sorted({h.word for h in self.hits})

    def to_dict(self) -> Dict[str, object]:
        forbidden_families = self.forbidden_families
        forbidden_words = self.forbidden_words
        return {
            "clean": len(self.hits) == 0,
            "hit_count": len(self.hits),
            "forbidden_count": len(forbidden_families),
            "hit_variant_count": len(forbidden_words),
            "scanned_chars": self.scanned_chars,
            "sentence_count": self.sentence_count,
            "forbidden_families": forbidden_families,
            "forbidden_words": forbidden_words,
            "hits": [h.to_dict() for h in self.hits],
        }


# ---------------------------------------------------------------------------
# YAML 加载
# ---------------------------------------------------------------------------


def load_word_families(path: Union[str, Path]) -> List[WordFamily]:
    """从 YAML 加载自定义族定义.

    支持两种 YAML 结构:

    1. ``families`` 顶层键::

         families:
           - family: 扣分族
             description: ...
             variants: [扣分, 扣罚]

    2. 顶层就是 list(每个元素一项族)::

         - family: 扣分族
           variants: [扣分, 扣罚]
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"forbidden_words.yaml 不存在: {p}")
    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - 依赖缺失
        raise ImportError("PyYAML 不可用,无法加载 YAML 敏感词族") from exc
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if data is None:
        return []
    if isinstance(data, dict) and "families" in data:
        entries = data["families"]
    elif isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        entries = [data]
    else:
        raise ValueError(f"YAML 结构不支持: {type(data).__name__}")
    families: List[WordFamily] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        families.append(WordFamily.from_dict(entry))
    return families


# ---------------------------------------------------------------------------
# 审计器(深度化)
# ---------------------------------------------------------------------------


# 句号分隔符:中英文 + 全角半角
#   .  — ASCII 句号
#   !  — ASCII 感叹号
#   ?  — ASCII 问号
#   ;  — ASCII 分号
#   。 — 全角句号
#   ！ — 全角感叹号
#   ？ — 全角问号
#   ； — 全角分号
#   \n — 换行
_SENTENCE_DELIMITERS = re.compile(r"[.!?;。！？；\n]")


class KeywordAuditDepth:
    """深度敏感词审计器.

    Args:
        families: 自定义族列表;None 时用 ``DEFAULT_FORBIDDEN_FAMILIES``
        context_window: 上下文窗口半径(默认 30 字符,符合 spec)
        sentence_delimiters: 自定义句号正则;None 用内置
    """

    def __init__(
        self,
        families: Optional[Sequence[Union[WordFamily, Dict[str, object]]]] = None,
        context_window: int = 30,
        sentence_delimiters: Optional[re.Pattern] = None,
    ) -> None:
        if families is None:
            families = list(DEFAULT_FORBIDDEN_FAMILIES)
        # 归一化输入(允许 WordFamily 或 dict)
        norm: List[WordFamily] = []
        seen_fam: set[str] = set()
        for f in families:
            wf = f if isinstance(f, WordFamily) else WordFamily.from_dict(f)
            if wf.family in seen_fam:
                # 族名重复时合并 variants(后入者覆盖前者)
                for i, ex in enumerate(norm):
                    if ex.family == wf.family:
                        merged_variants = tuple(
                            dict.fromkeys(list(ex.variants) + list(wf.variants))
                        )
                        norm[i] = WordFamily(
                            family=ex.family,
                            description=wf.description or ex.description,
                            variants=merged_variants,
                        )
                        break
            else:
                seen_fam.add(wf.family)
                norm.append(wf)
        if not norm:
            raise ValueError("families 不能为空")
        # 合并扁平变体列表 + 变体 → 族名 映射
        all_variants: List[str] = []
        variant_to_family: Dict[str, str] = {}
        variant_to_meta: Dict[str, WordFamily] = {}
        seen_var: set[str] = set()
        for fam in norm:
            for v in fam.variants:
                s = str(v).strip()
                if s and s not in seen_var:
                    seen_var.add(s)
                    all_variants.append(s)
                    variant_to_family[s] = fam.family
                    variant_to_meta[s] = fam
        if len(all_variants) < 15:
            # 自动补齐默认族以满足 ≥15(后追加、不重复)
            for default_fam in DEFAULT_FORBIDDEN_FAMILIES:
                for v in default_fam["variants"]:
                    s = str(v).strip()
                    if s and s not in seen_var:
                        seen_var.add(s)
                        all_variants.append(s)
                        variant_to_family[s] = default_fam["family"]
                        variant_to_meta[s] = WordFamily.from_dict(default_fam)
        # 词长倒序:长词优先匹配,避免短词切碎
        sorted_variants = sorted(all_variants, key=len, reverse=True)
        pattern = "|".join(re.escape(w) for w in sorted_variants)
        self.families: Tuple[WordFamily, ...] = tuple(norm)
        self.variants: List[str] = sorted_variants
        self.variant_to_family: Dict[str, str] = variant_to_family
        self.variant_to_meta: Dict[str, WordFamily] = variant_to_meta
        self.context_window = max(0, int(context_window))
        self._pattern = re.compile(pattern) if pattern else None
        self._sentence_delim = sentence_delimiters or _SENTENCE_DELIMITERS

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def audit(self, text: str) -> DepthAuditResult:
        """深度审计 ``text``.

        Returns:
            ``DepthAuditResult`` 含 ``hits`` (带句号级位置 + 上下文 30 字) +
            ``sentence_count`` (检测到的句数) + ``forbidden_families``
        """
        result = DepthAuditResult(scanned_chars=len(text or ""))
        if not text or not self._pattern:
            return result
        sentence_spans = self._sentence_spans(text)
        result.sentence_count = len(sentence_spans)
        for m in self._pattern.finditer(text):
            word = m.group(0)
            pos = m.start()
            family_name = self.variant_to_family.get(word, "")
            meta = self.variant_to_meta.get(word)
            family_variants = meta.variants if meta else (word,)
            description = meta.description if meta else ""
            sent_idx, sent_pos = self._locate_sentence(sentence_spans, pos)
            context = self._context(text, pos, len(word))
            result.hits.append(
                FamilyHit(
                    word=word,
                    family=family_name,
                    family_variants=family_variants,
                    description=description,
                    position=pos,
                    sentence_index=sent_idx,
                    sentence_position=sent_pos,
                    context=context,
                )
            )
        result.forbidden_count = len(result.forbidden_families)
        result.hit_variant_count = len(result.forbidden_words)
        return result

    def contains(self, text: str) -> bool:
        """仅判定是否包含敏感词(任意族)."""
        if not text or not self._pattern:
            return False
        return self._pattern.search(text) is not None

    def audit_families(self, text: str) -> List[str]:
        """返回命中的族名列表(去重,按字母序)."""
        r = self.audit(text)
        return r.forbidden_families

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _sentence_spans(self, text: str) -> List[Tuple[int, int]]:
        """返回每句的 (start, end) 字符 offset 列表(不含句号本身).

        跳过相邻分隔符产生的空 span(例如「。\\n」连续时,中间 span
        start == end 会使人工复核误以为命中"空句");仅保留 start < end 的
        有内容 span。
        """
        spans: List[Tuple[int, int]] = []
        start = 0
        for m in self._sentence_delim.finditer(text):
            end = m.start()
            if end > start:  # 严格 > 跳过空段
                spans.append((start, end))
            start = m.end()
        # 末段(无尾句号)
        if start < len(text):
            spans.append((start, len(text)))
        return spans

    def _locate_sentence(
        self, spans: List[Tuple[int, int]], pos: int
    ) -> Tuple[int, int]:
        """根据 ``pos`` 定位属于第几句(1-based) + 句内偏移(0-based)."""
        for i, (s, e) in enumerate(spans):
            if s <= pos < e:
                return i + 1, pos - s
        # 跨边界(无命中句):返回 -1, -1
        return -1, -1

    def _context(self, text: str, pos: int, length: int) -> str:
        """取命中位置的上下文窗口."""
        w = self.context_window
        start = max(0, pos - w)
        end = min(len(text), pos + length + w)
        return text[start:end]


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------


def audit_depth(
    text: str,
    families: Optional[Sequence[Union[WordFamily, Dict[str, object]]]] = None,
    context_window: int = 30,
) -> DepthAuditResult:
    """便捷函数:深度审计一次."""
    return KeywordAuditDepth(
        families=families, context_window=context_window
    ).audit(text)


def contains_forbidden_depth(
    text: str,
    families: Optional[Sequence[Union[WordFamily, Dict[str, object]]]] = None,
) -> bool:
    """便捷函数:深度审计 - 仅判定包含."""
    return KeywordAuditDepth(families=families).contains(text)


__all__ = [
    "DEFAULT_FORBIDDEN_FAMILIES",
    "DEFAULT_FORBIDDEN_VARIANTS",
    "WordFamily",
    "FamilyHit",
    "DepthAuditResult",
    "KeywordAuditDepth",
    "audit_depth",
    "contains_forbidden_depth",
    "load_word_families",
]
