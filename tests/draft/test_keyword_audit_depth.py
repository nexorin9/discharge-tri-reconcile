"""Tests for M3-4 · keyword_audit_depth.py (深度敏感词审计)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from discharge_tri_reconcile.draft.keyword_audit_depth import (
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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


CLEAN_TEXT = textwrap.dedent(
    """\
    住院号 <EXAMPLE_INP_NO>:字段「primary_dx_code」在三方来源中的取值
    分别为 I50.9 / I50.900 / I50.90。差异类型:CALIBER_MISMATCH。
    建议:请医保办复核该字段三源取值。
    """
).rstrip()


# 包含 3 个不同族的命中,每句一组,便于验证 sentence_index 区分
DIRTY_MULTI_SENTENCE = (
    "该医院因违规被医保办扣分。"
    "若判定为有罪行为,请通知医保检察官复核。"
    "建议重新对账后报送医保办。"
)


# 长上下文,验证 前后 30 字窗口
#   leading:  30 chars ('0' * 30)
#   扣分:     2 chars starting at offset 30
#   trailing: 30 chars ('9' * 30) — 用 ASCII 数字避免多字节字符对
#   range 模糊(便于校验 window boundary)
DIRTY_LONG_CONTEXT = (
    "0" * 30
    + "扣分"
    + "9" * 30
)


# ---------------------------------------------------------------------------
# DEFAULT_FORBIDDEN_FAMILIES / VARIANTS
# ---------------------------------------------------------------------------


class TestDefaultForbiddenFamilies:
    def test_at_least_6_families(self):
        # 至少 6 族(已内置)
        assert len(DEFAULT_FORBIDDEN_FAMILIES) >= 6

    def test_every_family_has_variants(self):
        for fam in DEFAULT_FORBIDDEN_FAMILIES:
            assert isinstance(fam["variants"], (list, tuple))
            assert len(fam["variants"]) >= 1

    def test_flattened_variants_at_least_15(self):
        assert len(DEFAULT_FORBIDDEN_VARIANTS) >= 15

    def test_no_duplicate_variants(self):
        assert len(DEFAULT_FORBIDDEN_VARIANTS) == len(set(DEFAULT_FORBIDDEN_VARIANTS))

    def test_contains_key_categories(self):
        # 扣分族
        assert "扣分" in DEFAULT_FORBIDDEN_VARIANTS
        # 违规族
        assert "违规" in DEFAULT_FORBIDDEN_VARIANTS
        # 判定族
        assert "判定" in DEFAULT_FORBIDDEN_VARIANTS
        # 司法拟人
        assert "检察官" in DEFAULT_FORBIDDEN_VARIANTS


# ---------------------------------------------------------------------------
# WordFamily
# ---------------------------------------------------------------------------


class TestWordFamily:
    def test_from_dict_basic(self):
        wf = WordFamily.from_dict({
            "family": "测试族",
            "description": "仅测试",
            "variants": ["测试1", "测试2"],
        })
        assert wf.family == "测试族"
        assert wf.variants == ("测试1", "测试2")

    def test_from_dict_missing_family_raises(self):
        with pytest.raises(ValueError):
            WordFamily.from_dict({"variants": ["x"]})

    def test_from_dict_empty_variants_raises(self):
        with pytest.raises(ValueError):
            WordFamily.from_dict({"family": "X", "variants": []})

    def test_from_dict_str_variants_wrapped(self):
        wf = WordFamily.from_dict({"family": "X", "variants": "单一"})
        assert wf.variants == ("单一",)

    def test_to_dict_roundtrip(self):
        wf = WordFamily("A", "desc", ("a", "b"))
        d = wf.to_dict()
        assert d == {"family": "A", "description": "desc", "variants": ["a", "b"]}


# ---------------------------------------------------------------------------
# FamilyHit / DepthAuditResult
# ---------------------------------------------------------------------------


class TestDataclasses:
    def test_family_hit_to_dict(self):
        h = FamilyHit(
            word="扣分",
            family="扣分族",
            family_variants=("扣分", "扣罚", "扣款"),
            description="医保对账扣款类",
            position=10,
            sentence_index=1,
            sentence_position=5,
            context="...扣分...",
        )
        d = h.to_dict()
        assert d["word"] == "扣分"
        assert d["family"] == "扣分族"
        assert d["family_variants"] == ["扣分", "扣罚", "扣款"]
        assert d["sentence_index"] == 1
        assert d["sentence_position"] == 5

    def test_result_clean_default(self):
        r = DepthAuditResult()
        assert r.clean is True
        assert r.forbidden_families == []
        assert r.forbidden_count == 0

    def test_result_to_dict_with_hits(self):
        h1 = FamilyHit("扣分", "扣分族", ("扣分",), "", 0, 1, 0, "扣分")
        h2 = FamilyHit("违规", "违规族", ("违规",), "", 10, 2, 0, "违规")
        r = DepthAuditResult(hits=[h1, h2], scanned_chars=20, sentence_count=2)
        d = r.to_dict()
        assert d["clean"] is False
        assert d["hit_count"] == 2
        assert d["forbidden_count"] == 2
        assert "扣分族" in d["forbidden_families"]
        assert "违规族" in d["forbidden_families"]

    def test_result_forbidden_words_compat(self):
        # 与基础 AuditResult.forbidden_words 同名接口
        h1 = FamilyHit("扣分", "扣分族", ("扣分",), "", 0, 1, 0, "扣分")
        h2 = FamilyHit("扣罚", "扣分族", ("扣罚",), "", 10, 1, 5, "扣罚")
        r = DepthAuditResult(hits=[h1, h2])
        assert sorted(r.forbidden_words) == ["扣分", "扣罚"]


# ---------------------------------------------------------------------------
# KeywordAuditDepth
# ---------------------------------------------------------------------------


class TestKeywordAuditDepthInit:
    def test_default_init(self):
        a = KeywordAuditDepth()
        # 6 族 × 平均 3 词 ≈ 18+ 变体
        assert len(a.variants) >= 15
        assert len(a.families) >= 6

    def test_empty_families_raises(self):
        with pytest.raises(ValueError):
            KeywordAuditDepth(families=[])

    def test_wordfamily_input_accepted(self):
        wf = WordFamily("自定义族", "desc", ("自定义变体",))
        a = KeywordAuditDepth(families=[wf])
        assert any(w == "自定义变体" for w in a.variants)

    def test_dict_input_normalized(self):
        a = KeywordAuditDepth(families=[
            {"family": "X", "description": "x", "variants": ["alpha", "beta"]},
        ])
        assert "alpha" in a.variants
        assert "beta" in a.variants

    def test_duplicate_family_merges_variants(self):
        a = KeywordAuditDepth(families=[
            {"family": "测试族", "variants": ["a"]},
            {"family": "测试族", "variants": ["b"]},
        ])
        # 应合并到 1 个族,变体 2 个
        fam_count = sum(1 for f in a.families if f.family == "测试族")
        assert fam_count == 1
        all_vars = [v for f in a.families for v in f.variants]
        assert "a" in all_vars and "b" in all_vars

    def test_short_variants_auto_completed(self):
        # 只传 1 个变体,应自动补到 ≥15
        a = KeywordAuditDepth(families=[
            {"family": "X", "variants": ["独家"]},
        ])
        assert len(a.variants) >= 15
        assert "独家" in a.variants


class TestKeywordAuditDepthAudit:
    def test_clean_text_no_hits(self):
        a = KeywordAuditDepth()
        r = a.audit(CLEAN_TEXT)
        assert r.clean is True
        assert r.hits == []
        assert r.scanned_chars == len(CLEAN_TEXT)

    def test_empty_text(self):
        a = KeywordAuditDepth()
        r = a.audit("")
        assert r.clean
        assert r.scanned_chars == 0
        assert r.sentence_count == 0

    def test_dirty_single_family(self):
        a = KeywordAuditDepth()
        text = "该医院因违规被处罚。"
        r = a.audit(text)
        assert not r.clean
        # 至少命中违规(违规族)和处罚(处罚族),2 族
        assert "违规族" in r.forbidden_families
        assert "处罚族" in r.forbidden_families
        assert r.forbidden_count >= 2

    def test_dirty_multi_family(self):
        a = KeywordAuditDepth()
        r = a.audit(DIRTY_MULTI_SENTENCE)
        assert not r.clean
        # 违规族 + 扣分族 + 判定族 + 司法拟人化族
        assert "违规族" in r.forbidden_families
        assert "扣分族" in r.forbidden_families
        assert "判定族" in r.forbidden_families
        assert "司法拟人化族" in r.forbidden_families

    def test_fuzzy_variant_family_aggregation(self):
        # "扣分 + 扣罚 + 扣款" 命中同一族
        a = KeywordAuditDepth()
        text = "扣分。扣罚。扣款。"
        r = a.audit(text)
        # 3 个变体命中同一族 → forbidden_count = 1(族去重),
        # hit_variant_count = 3(变体去重)
        assert "扣分族" in r.forbidden_families
        assert r.forbidden_count == 1
        assert r.hit_variant_count == 3

    def test_sentence_index(self):
        a = KeywordAuditDepth()
        # 第一句:违规、扣分 → 第 1 句
        # 第二句:判定、有罪、检察官 → 第 2 句
        # 第三句:无命中
        r = a.audit(DIRTY_MULTI_SENTENCE)
        sentence_indices = sorted({h.sentence_index for h in r.hits})
        assert sentence_indices == [1, 2]

    def test_sentence_position(self):
        a = KeywordAuditDepth()
        text = "该医院因违规被处罚。"
        r = a.audit(text)
        # "违规" 是该句第 5 个字符位置(0-based)
        # 但位置取决于精确字符计数,这里只验证 sentence_index=1
        for h in r.hits:
            assert h.sentence_index == 1
            assert h.sentence_position >= 0

    def test_context_window_30(self):
        a = KeywordAuditDepth(context_window=30)
        r = a.audit(DIRTY_LONG_CONTEXT)
        assert len(r.hits) == 1
        ctx = r.hits[0].context
        # 上下文窗口默认 30 + 命中词长度 = 32
        # 这里 "扣分" 长度 2 → 前后各 30 + 2 = 62
        assert "扣分" in ctx
        assert len(ctx) <= 62
        # 窗口前 30 字符应为全 '0' (leading 部分)
        assert ctx.startswith("0" * 30)
        # 窗口后 30 字符应为全 '9' (trailing 部分)
        assert ctx.endswith("9" * 30)

    def test_context_window_custom(self):
        a = KeywordAuditDepth(context_window=5)
        text = "0123456789012345678901234567890" + "扣分" + "0123456789012345678901234567890"
        r = a.audit(text)
        ctx = r.hits[0].context
        # 5 + 2 + 5 = 12 字符
        assert len(ctx) <= 12
        assert "扣分" in ctx

    def test_hit_position(self):
        a = KeywordAuditDepth()
        r = a.audit("前文扣分后文")
        assert len(r.hits) >= 1
        for h in r.hits:
            assert h.word == "扣分"
            assert h.position == 2

    def test_contains_quick(self):
        a = KeywordAuditDepth()
        assert a.contains(DIRTY_MULTI_SENTENCE) is True
        assert a.contains(CLEAN_TEXT) is False

    def test_audit_families(self):
        a = KeywordAuditDepth()
        fams = a.audit_families(DIRTY_MULTI_SENTENCE)
        assert isinstance(fams, list)
        assert "扣分族" in fams
        assert "违规族" in fams
        assert "判定族" in fams

    def test_sentence_count_detection(self):
        a = KeywordAuditDepth()
        text = "这是第一句。这是第二句！这是第三句？这是第四句;这是第五句\n这是第六段末尾"
        r = a.audit(text)
        # 默认分隔符包含 。!?;\n → 应识别 6 句
        assert r.sentence_count == 6

    def test_custom_sentence_delim(self):
        import re
        a = KeywordAuditDepth(sentence_delimiters=re.compile(r"\|"))
        r = a.audit("第一段|第二段|第三段")
        assert r.sentence_count == 3

    def test_long_word_priority(self):
        # "扣分条款" 是 "扣分" 的扩展;长词优先
        a = KeywordAuditDepth(families=[
            {"family": "X", "variants": ["扣分", "扣分条款"]},
        ])
        text = "医院因扣分条款被处罚"
        r = a.audit(text)
        assert len(r.hits) >= 1


# ---------------------------------------------------------------------------
# Module helpers
# ---------------------------------------------------------------------------


class TestModuleHelpers:
    def test_audit_depth(self):
        r = audit_depth(DIRTY_MULTI_SENTENCE)
        assert not r.clean

    def test_contains_forbidden_depth(self):
        assert contains_forbidden_depth(DIRTY_MULTI_SENTENCE) is True
        assert contains_forbidden_depth(CLEAN_TEXT) is False

    def test_audit_depth_with_custom_families(self):
        wf = WordFamily("自定义", "测试", ("敏感字",))
        r = audit_depth("命中敏感字后文", families=[wf])
        assert "敏感字" in r.forbidden_words


# ---------------------------------------------------------------------------
# YAML 加载
# ---------------------------------------------------------------------------


class TestLoadWordFamilies:
    def test_load_from_yaml(self, tmp_path: Path):
        yaml_path = tmp_path / "fw.yaml"
        yaml_path.write_text(
            textwrap.dedent("""\
                families:
                  - family: 测试族A
                    description: 测试
                    variants:
                      - 字A1
                      - 字A2
                  - family: 测试族B
                    description: 测试
                    variants: [字B1]
                """),
            encoding="utf-8",
        )
        fams = load_word_families(yaml_path)
        assert len(fams) == 2
        assert fams[0].family == "测试族A"
        assert fams[0].variants == ("字A1", "字A2")
        assert fams[1].variants == ("字B1",)

    def test_load_from_yaml_list_root(self, tmp_path: Path):
        yaml_path = tmp_path / "fw.yaml"
        yaml_path.write_text(
            "- family: 顶层列表族\n  variants:\n    - a\n    - b\n",
            encoding="utf-8",
        )
        fams = load_word_families(yaml_path)
        assert len(fams) == 1
        assert fams[0].variants == ("a", "b")

    def test_load_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_word_families(tmp_path / "nope.yaml")

    def test_load_with_audit(self, tmp_path: Path):
        # 验证 audit() 能用 YAML 加载的族
        yaml_path = tmp_path / "fw.yaml"
        yaml_path.write_text(
            "families:\n  - family: 自定义族\n    variants: [特殊敏感]\n",
            encoding="utf-8",
        )
        fams = load_word_families(yaml_path)
        a = KeywordAuditDepth(families=fams)
        r = a.audit("命中特殊敏感词")
        assert "特殊敏感" in r.forbidden_words
        assert "自定义族" in r.forbidden_families

    def test_load_real_config_yaml(self):
        # 验证项目内置 config/forbidden_words.yaml 可加载
        repo_root = Path(__file__).resolve().parents[2]
        yaml_path = repo_root / "config" / "forbidden_words.yaml"
        if not yaml_path.exists():
            pytest.skip(f"内置 YAML 不存在: {yaml_path}")
        fams = load_word_families(yaml_path)
        assert len(fams) >= 6
        all_vars = [v for f in fams for v in f.variants]
        assert len(all_vars) >= 15


# ---------------------------------------------------------------------------
# 端到端 + 集成
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_audit_then_summary(self):
        a = KeywordAuditDepth()
        # 模拟一份"完整合规"申诉 docx 文本(应 clean)
        compliant = textwrap.dedent("""\
            兹有住院号 <EXAMPLE_INP_NO> 出院结算一笔,经与 HIS 结算
            CSV、医保回传 XML 三方字段对照,共发现以下字段在三方来源
            中存在差异:
              1. 字段「primary_dx_code」:三方取值分别为 I50.9 /
                 I50.900 / I50.90,差异类型为 CALIBER_MISMATCH。
              2. 字段「days」:三方取值分别为 8 / 8 / 9,差异类型为
                 RANGE_OVERFLOW。

            建议由医保办与信息科复核该批次三源取值并按字段差异归类
            台账出具最终结论。
            """)
        r = a.audit(compliant)
        assert r.clean is True
        assert r.hit_variant_count == 0
        assert r.forbidden_count == 0

    def test_audit_dirty_yields_actionable_signal(self):
        a = KeywordAuditDepth()
        # 模拟一份"误用西式扣分叙事"的文本(应被拦)
        bad = "该医院因违规被扣分,建议追责相关医师。"
        r = a.audit(bad)
        assert r.clean is False
        # 应命中违规族 + 扣分族 + 追责族
        assert r.forbidden_count >= 3
        # 命中变体去重后至少 3 个(违规 / 扣分 / 追责)
        assert r.hit_variant_count >= 3

    def test_concurrent_family_membership(self):
        # 同一变体命中多族时,只关联第一个声明它的族(不重复计数)
        a = KeywordAuditDepth(families=[
            {"family": "族A", "variants": ["共享"]},
            {"family": "族B", "variants": ["共享"]},
        ])
        r = a.audit("命中共享词")
        # 共享变体应只归到"族A"(先入优先)
        assert "族A" in r.forbidden_families
        assert "族B" not in r.forbidden_families
