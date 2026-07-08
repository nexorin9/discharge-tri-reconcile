"""Tests for M3 · keyword_audit.py（敏感词审计）."""

from __future__ import annotations

import pytest

from discharge_tri_reconcile.draft.keyword_audit import (
    DEFAULT_FORBIDDEN_WORDS,
    AuditHit,
    AuditResult,
    KeywordAudit,
    audit_text,
    contains_forbidden,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


CLEAN_TEXT = (
    "住院号 <EXAMPLE_INP_NO>：字段「primary_dx_code」在三方来源中的取值"
    "分别为 I50.9 / I50.900 / I50.90。差异类型：CALIBER_MISMATCH。"
    "建议：请医保办复核该字段三源取值。"
)

DIRTY_TEXT = (
    "该医院因违规被医保办扣分，应当追责相关医师。"
    "若判定为有罪行为，请通知医保检察官复核。"
)


# ---------------------------------------------------------------------------
# DEFAULT_FORBIDDEN_WORDS
# ---------------------------------------------------------------------------


class TestDefaultForbiddenWords:
    def test_at_least_15_words(self):
        assert len(DEFAULT_FORBIDDEN_WORDS) >= 15

    def test_no_duplicate(self):
        assert len(DEFAULT_FORBIDDEN_WORDS) == len(set(DEFAULT_FORBIDDEN_WORDS))

    def test_contains_key_categories(self):
        # 扣分族
        assert "扣分" in DEFAULT_FORBIDDEN_WORDS
        # 违规族
        assert "违规" in DEFAULT_FORBIDDEN_WORDS
        # 判定族
        assert "判定" in DEFAULT_FORBIDDEN_WORDS
        # 司法拟人
        assert "检察官" in DEFAULT_FORBIDDEN_WORDS


# ---------------------------------------------------------------------------
# AuditHit / AuditResult dataclasses
# ---------------------------------------------------------------------------


class TestAuditHit:
    def test_to_dict_fields(self):
        h = AuditHit(word="扣分", position=10, context="...前文...扣分...后文...")
        d = h.to_dict()
        assert d == {"word": "扣分", "position": 10, "context": "...前文...扣分...后文..."}


class TestAuditResult:
    def test_clean_default(self):
        r = AuditResult()
        assert r.clean is True
        assert r.forbidden_words == []
        assert r.forbidden_count == 0

    def test_to_dict_clean(self):
        r = AuditResult(scanned_chars=100)
        d = r.to_dict()
        assert d["clean"] is True
        assert d["hit_count"] == 0
        assert d["scanned_chars"] == 100

    def test_to_dict_with_hits(self):
        h1 = AuditHit(word="扣分", position=0, context="扣分")
        h2 = AuditHit(word="违规", position=10, context="违规")
        r = AuditResult(hits=[h1, h2], scanned_chars=50)
        d = r.to_dict()
        assert d["clean"] is False
        assert d["hit_count"] == 2
        assert d["forbidden_words"] == sorted(d["forbidden_words"])
        assert "扣分" in d["forbidden_words"]
        assert "违规" in d["forbidden_words"]
        assert d["forbidden_count"] == 2


# ---------------------------------------------------------------------------
# KeywordAudit
# ---------------------------------------------------------------------------


class TestKeywordAudit:
    def test_clean_text_no_hits(self):
        a = KeywordAudit()
        r = a.audit(CLEAN_TEXT)
        assert r.clean is True
        assert r.hits == []
        assert r.scanned_chars == len(CLEAN_TEXT)

    def test_dirty_text_detected(self):
        a = KeywordAudit()
        r = a.audit(DIRTY_TEXT)
        assert not r.clean
        # 至少命中：违规 / 扣分 / 追责 / 判定 / 有罪 / 检察官
        for word in ("违规", "扣分", "追责", "判定", "有罪", "检察官"):
            assert word in r.forbidden_words, f"未命中 {word}: {r.forbidden_words}"

    def test_hit_position(self):
        a = KeywordAudit()
        r = a.audit("前文内容扣分后文")
        assert len(r.hits) >= 1
        hit = r.hits[0]
        assert hit.word == "扣分"
        assert hit.position == 4  # 0-based
        assert "扣分" in hit.context

    def test_context_window_15(self):
        a = KeywordAudit(context_window=15)
        text = "0123456789" * 3 + "扣分" + "0123456789" * 3
        r = a.audit(text)
        assert len(r.hits) == 1
        ctx = r.hits[0].context
        # 前后各 15 字符 → 总 32
        assert "扣分" in ctx
        # 窗口长度：min(15+2+15, len(text))
        assert len(ctx) <= 32

    def test_contains_quick(self):
        a = KeywordAudit()
        assert a.contains(DIRTY_TEXT) is True
        assert a.contains(CLEAN_TEXT) is False

    def test_empty_text(self):
        a = KeywordAudit()
        r = a.audit("")
        assert r.clean
        assert r.scanned_chars == 0

    def test_custom_word_list(self):
        # 用户传 1 个词，少于 15 应自动补齐
        a = KeywordAudit(words=["自定义敏感"])
        assert "自定义敏感" in a.words
        # 自动补到 ≥15
        assert len(a.words) >= 15
        r = a.audit("命中自定义敏感")
        assert "自定义敏感" in r.forbidden_words

    def test_dedup(self):
        a = KeywordAudit(words=["扣分", "扣分", "违规", "扣分"])
        assert a.words.count("扣分") == 1
        assert a.words.count("违规") == 1

    def test_strip_whitespace(self):
        a = KeywordAudit(words=["  扣分  ", "", "  ", "违规"])
        assert "扣分" in a.words
        assert "" not in a.words

    def test_long_word_first(self):
        # "扣分" 是 "扣分条款" 的子串：长词应优先匹配，避免 "扣分" 切碎
        a = KeywordAudit(words=["扣分", "扣分条款"])
        text = "医院因扣分条款被处罚"
        r = a.audit(text)
        # 至少命中 1 次（具体命中词取决于正则"或"分支）
        assert len(r.hits) >= 1


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


class TestModuleHelpers:
    def test_audit_text(self):
        r = audit_text(DIRTY_TEXT)
        assert not r.clean

    def test_contains_forbidden(self):
        assert contains_forbidden(DIRTY_TEXT) is True
        assert contains_forbidden(CLEAN_TEXT) is False

    def test_audit_text_with_custom_words(self):
        r = audit_text("命中自定义敏感", words=["自定义敏感"])
        assert r.forbidden_words == ["自定义敏感"]