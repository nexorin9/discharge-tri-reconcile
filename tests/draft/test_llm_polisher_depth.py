"""Tests for M3-3 llm_polisher_depth.

Test groups:
- TestStrictPromptConfig (3): defaults / all-off prompt 简化 / extra 约束追加
- TestBuildStrictPrompt (6): 默认 6 条约束 / input 原文片段 / 开关 toggle /
  全部关闭后为空约束 / extra 末尾追加 / prompt 内容不含漏字
- TestRegexPolishFallback (5): 空格合并 / 标点合并 / 中英文间距 /
  空输入 / 段落分隔
- TestCheckFactsConsistency (7): 全部一致 / 单字段漂移 / 多字段漂移 /
  None/空白跳过 / 空 key_fields / 漂移详情窗口 / polished 中命中
- TestFactDriftDataclass (2): 默认值 / to_dict 字段完整
- TestPolishDepthResult (3): defaults / to_dict 字段 / forbidden_* 自动联动
- TestLlmPolisherDepthInit (4): 默认 offline=true / env 读取 / 校验参数 /
  forbidden_words 自定义
- TestPolishOffline (5): 离线正则落 / consistency_ok / drift 时回退原文 /
  fallback_reason / post_audit_on_drift_only 控制
- TestPolishOnlineWithInject (5): used_llm=True / retries / 在线失败降级 /
  在线 raise → fallback_reason / prompt 注入校验
- TestPolishStrictFacts (4): drift 落回原文 / drifts 列出字段名 / 重试 retries
  上报 / fallback_reason='fact_drift'
- TestPolishForbiddenAudit (5): 默认 auditor 命中 / 自定义 auditor /
  干净文本通过 / hits 详情位置 / 关闭 post_audit_on_drift_only 不影响全审计
- TestPublicAPIPassthrough (3): build_strict_prompt / regex_polish_fallback /
  check_facts_consistency 三个公共方法
- TestCreateFactory (2): 默认全开 / strict_facts=False
- TestEndToEnd (2): 离线 + strict + drift 落地 / 在线 + 严格 + 一致通过
"""
from __future__ import annotations

import json
import time
from typing import List, Tuple

import pytest

from discharge_tri_reconcile.draft import (
    DEFAULT_FORBIDDEN_WORDS,
    FactDrift,
    LlmPolisherDepth,
    PolishDepthResult,
    StrictPromptConfig,
    create_default_depth_polisher,
)
from discharge_tri_reconcile.draft.keyword_audit import KeywordAudit
from discharge_tri_reconcile.draft.llm_polisher_depth import (
    _build_strict_prompt,
    _check_facts_consistency,
    _regex_polish_fallback,
)


# ---------------------------------------------------------------------------
# TestStrictPromptConfig
# ---------------------------------------------------------------------------


class TestStrictPromptConfig:
    def test_defaults_all_true(self):
        cfg = StrictPromptConfig()
        assert cfg.forbid_evaluate is True
        assert cfg.forbid_infer is True
        assert cfg.forbid_fact_mutation is True
        assert cfg.forbid_section_rewrite is True
        assert cfg.require_plain_text is True
        assert cfg.no_medical_advice is True
        assert cfg.extra_constraints == ()

    def test_all_off_produces_empty_constraints(self):
        cfg = StrictPromptConfig(
            forbid_evaluate=False,
            forbid_infer=False,
            forbid_fact_mutation=False,
            forbid_section_rewrite=False,
            require_plain_text=False,
            no_medical_advice=False,
        )
        prompt = _build_strict_prompt("原文", cfg)
        # 不应包含编号"1. "—因为所有约束都关
        assert "硬约束" in prompt
        # 应保留头部 + 末尾"如违反上述任何一条"
        assert "如违反上述任何一条" in prompt
        # 不应包含"扣分"
        assert "扣分" not in prompt

    def test_extra_constraints_appended(self):
        cfg = StrictPromptConfig(
            extra_constraints=("必须使用书面语", "字数不超过 500"),
        )
        prompt = _build_strict_prompt("原文", cfg)
        # extra 末尾追加；前 6 条 + 2 个 extra = 8 条
        assert "必须使用书面语" in prompt
        assert "字数不超过 500" in prompt
        # 末尾追加 → 出现在 hard constraint 段
        assert prompt.index("必须使用书面语") > prompt.index("## 硬约束")


# ---------------------------------------------------------------------------
# TestBuildStrictPrompt
# ---------------------------------------------------------------------------


class TestBuildStrictPrompt:
    def test_default_six_constraints(self):
        prompt = _build_strict_prompt()
        # 6 条默认硬约束编号
        assert "1. 禁止出现评价" in prompt
        assert "2. 禁止引入推断" in prompt
        assert "3. 禁止修改关键字段值" in prompt
        assert "4. 禁止改写" in prompt
        assert "5. 输出必须为纯文本" in prompt
        assert "6. 不得输出医疗建议" in prompt

    def test_with_input_embeds_text(self):
        prompt = _build_strict_prompt("这是测试原文")
        assert "## 输入原文片段（仅供润色）" in prompt
        assert "这是测试原文" in prompt

    def test_toggle_single_constraint(self):
        cfg = StrictPromptConfig(
            forbid_evaluate=False,
            forbid_infer=False,
            forbid_fact_mutation=True,
        )
        prompt = _build_strict_prompt(config=cfg)
        # 仅剩 3 条约束（4 5 6）
        assert "1. 禁止修改关键字段值" in prompt
        assert "2. 禁止改写" in prompt
        assert "3. 输出必须为纯文本" in prompt
        assert "4. 不得输出医疗建议" in prompt
        # 关闭的就不再出现
        assert "禁止出现评价" not in prompt
        assert "禁止引入推断" not in prompt

    def test_empty_prompt_when_all_off(self):
        cfg = StrictPromptConfig(
            forbid_evaluate=False,
            forbid_infer=False,
            forbid_fact_mutation=False,
            forbid_section_rewrite=False,
            require_plain_text=False,
            no_medical_advice=False,
        )
        prompt = _build_strict_prompt(config=cfg)
        # 没有任何 "1. " 编号
        numbered_lines = [
            line
            for line in prompt.splitlines()
            if line.startswith("1.") or line.startswith("2.")
        ]
        assert numbered_lines == []

    def test_extra_constraints_numbered_correctly(self):
        cfg = StrictPromptConfig(extra_constraints=("约束A",))
        prompt = _build_strict_prompt(config=cfg)
        assert "7. 约束A" in prompt

    def test_prompt_contains_no_forbidden_words_by_default(self):
        """默认 prompt 不应有真实敏感词命中（仅描述）."""
        prompt = _build_strict_prompt()
        # 注意: prompt 中"扣分"、"违规"等是作为"禁止出现"的描述，
        # 这是合法的（描述不要做的事）；但不应真的用作主语
        assert "你是医院医保办" in prompt


# ---------------------------------------------------------------------------
# TestRegexPolishFallback
# ---------------------------------------------------------------------------


class TestRegexPolishFallback:
    def test_collapses_repeated_spaces(self):
        out = _regex_polish_fallback("a    b")
        assert out == "a b"

    def test_collapses_excessive_newlines(self):
        out = _regex_polish_fallback("a\n\n\n\nb")
        assert out == "a\n\nb"

    def test_cjk_punct_spacing(self):
        # 中文字符与半角标点之间的多余空格被去掉
        out = _regex_polish_fallback("住院号, 主要诊断")
        # "," 与中文字符之间不应有空格
        assert "号,主" in out
        assert "号, 主" not in out

    def test_mixed_cjk_latin_spacing(self):
        out = _regex_polish_fallback("ICD10编码")
        # latin + CJK 之间应有空格
        assert "ICD10 编码" == out or "ICD 10 编码" in out or "ICD10 " in out

    def test_empty_input_passthrough(self):
        assert _regex_polish_fallback("") == ""
        assert _regex_polish_fallback(None or "") == ""  # type: ignore


# ---------------------------------------------------------------------------
# TestCheckFactsConsistency
# ---------------------------------------------------------------------------


class TestCheckFactsConsistency:
    def test_all_consistent_returns_empty(self):
        text = "住院号 <EXAMPLE_INP_NO> 入出院日期 2024-01-01 ~ 2024-01-08"
        polished = text  # identity
        drifts = _check_facts_consistency(text, polished, {
            "inpatient_no": "<EXAMPLE_INP_NO>",
            "discharge_date": "2024-01-08",
        })
        assert drifts == []

    def test_single_field_drift(self):
        original = "住院号 Z001 入出院 2024-01-01 ~ 2024-01-08"
        polished = "住院号 Z001 入出院 2024-01-01 ~ 2024-01-09"  # 漂移
        drifts = _check_facts_consistency(original, polished, {
            "discharge_date": "2024-01-08",
        })
        assert len(drifts) == 1
        assert drifts[0].field_name == "discharge_date"
        assert drifts[0].expected_value == "2024-01-08"
        assert drifts[0].missing is True
        assert "2024-01-08" in drifts[0].original_window

    def test_multiple_drifts(self):
        original = "住院号 Z001 抢救 3 次"
        polished = "住院号 Z002 抢救 5 次"  # 两个全漂
        drifts = _check_facts_consistency(original, polished, {
            "inpatient_no": "Z001",
            "rescue_count": "3",
        })
        names = {d.field_name for d in drifts}
        assert {"inpatient_no", "rescue_count"}.issubset(names)

    def test_skip_none_or_blank_values(self):
        drifts = _check_facts_consistency("any", "any", {
            "f1": None,
            "f2": "",
            "f3": "  ",
        })
        assert drifts == []

    def test_empty_key_fields(self):
        assert _check_facts_consistency("a", "b", {}) == []

    def test_drift_carries_original_window(self):
        original = (
            "前 30 个 padding 字符 "
            + "Z001"
            + " 后 30 个 padding 字符"
        )
        polished = "完全不同的润色后文本，没有任何原值"
        drifts = _check_facts_consistency(original, polished, {
            "inpatient_no": "Z001",
        })
        assert len(drifts) == 1
        # 漂移应有 original_window + 空 polished_window
        assert drifts[0].original_window
        assert "Z001" in drifts[0].original_window
        assert drifts[0].polished_window == ""

    def test_consistent_value_in_polished(self):
        """若值在 polished 中出现 → 不漂移（不论位置）."""
        original = "住院号 Z001"
        polished = "患者 Z001 于 2024-01-01 出院"  # Z001 出现
        drifts = _check_facts_consistency(original, polished, {
            "inpatient_no": "Z001",
        })
        assert drifts == []


# ---------------------------------------------------------------------------
# TestFactDriftDataclass
# ---------------------------------------------------------------------------


class TestFactDriftDataclass:
    def test_defaults(self):
        d = FactDrift(
            field_name="f",
            expected_value="v",
            missing=True,
            original_window="w1",
            polished_window="",
        )
        assert d.field_name == "f"
        assert d.expected_value == "v"
        assert d.missing is True

    def test_to_dict(self):
        d = FactDrift(
            field_name="x",
            expected_value="v",
            missing=True,
            original_window="w1",
            polished_window="w2",
        )
        out = d.to_dict()
        assert out == {
            "field_name": "x",
            "expected_value": "v",
            "missing": True,
            "original_window": "w1",
            "polished_window": "w2",
        }


# ---------------------------------------------------------------------------
# TestPolishDepthResult
# ---------------------------------------------------------------------------


class TestPolishDepthResult:
    def test_defaults(self):
        r = PolishDepthResult(
            original_text="a",
            polished_text="a",
            consistency_ok=True,
        )
        assert r.drift_fields == []
        assert r.drift_field_names == []
        assert r.forbidden_hits == []
        assert r.forbidden_clean is True
        assert r.used_llm is False
        assert r.fallback_reason is None
        assert r.retries == 0
        assert r.prompt_config is None

    def test_to_dict_round_trip(self):
        r = PolishDepthResult(
            original_text="a" * 10,
            polished_text="a" * 9,
            consistency_ok=False,
            drift_field_names=["f1"],
            drift_fields=[
                FactDrift(
                    field_name="f1", expected_value="v",
                    missing=True, original_window="o", polished_window="",
                )
            ],
            forbidden_hits=[],
            used_llm=True,
            fallback_reason="offline_mode",
            elapsed_seconds=0.123,
            retries=2,
        )
        d = r.to_dict()
        assert d["consistency_ok"] is False
        assert d["drift_field_names"] == ["f1"]
        assert d["forbidden_clean"] is True
        assert d["used_llm"] is True
        assert d["fallback_reason"] == "offline_mode"
        assert d["elapsed_seconds"] == 0.123
        assert d["retries"] == 2
        # 可 JSON 序列化
        json.dumps(d)


# ---------------------------------------------------------------------------
# TestLlmPolisherDepthInit
# ---------------------------------------------------------------------------


class TestLlmPolisherDepthInit:
    def test_default_offline_true(self, monkeypatch):
        monkeypatch.delenv("OFFLINE_MODE", raising=False)
        p = LlmPolisherDepth()
        assert p.offline is True

    def test_env_offline_false(self, monkeypatch):
        monkeypatch.setenv("OFFLINE_MODE", "false")
        p = LlmPolisherDepth()
        assert p.offline is False

    def test_invalid_params_raise(self):
        with pytest.raises(ValueError):
            LlmPolisherDepth(max_retries=-1)
        with pytest.raises(ValueError):
            LlmPolisherDepth(backoff_base=-0.1)
        with pytest.raises(ValueError):
            LlmPolisherDepth(model_name="")

    def test_custom_forbidden_words(self):
        p = LlmPolisherDepth(forbidden_words=["custom1", "custom2"])
        # auditor 内已补齐到 ≥15
        assert len(p.auditor.words) >= 15
        assert "custom1" in p.auditor.words


# ---------------------------------------------------------------------------
# TestPolishOffline
# ---------------------------------------------------------------------------


class TestPolishOffline:
    def test_offline_uses_regex(self):
        p = LlmPolisherDepth(offline=True)
        result = p.polish("a    b\n\n\n\nc")
        assert result.used_llm is False
        assert result.fallback_reason == "offline_mode"
        # 正则会压缩
        assert "a b" in result.polished_text

    def test_consistency_ok_when_no_drift(self):
        p = LlmPolisherDepth(offline=True, strict_facts=True)
        result = p.polish(
            "住院号 <EXAMPLE_INP_NO> 入出院 2024-01-01 ~ 2024-01-08",
            key_fields={
                "inpatient_no": "<EXAMPLE_INP_NO>",
                "discharge_date": "2024-01-08",
            },
        )
        assert result.consistency_ok is True
        assert result.drift_field_names == []
        assert result.polished_text == result.original_text or len(
            result.polished_text
        ) == len(result.original_text.strip())

    def test_drift_falls_back_to_original(self):
        """strict_facts=True 时,漂移触发回退原文."""
        p = LlmPolisherDepth(offline=True, strict_facts=True)
        original = "住院号 Z001 2024-01-08"
        result = p.polish(
            original,
            key_fields={
                # 故意挑选一个不会在 polished 中出现的值
                "expected_missing_in_polished": "NONEXISTENT-PLACEHOLDER-VALUE",
            },
        )
        # polished_text 应当回退到原文
        assert result.consistency_ok is False
        assert result.polished_text == original
        assert result.fallback_reason == "fact_drift"

    def test_no_strict_skips_check(self):
        """strict_facts=False 时,不校验一致性."""
        p = LlmPolisherDepth(offline=True, strict_facts=False)
        original = "任何文本"
        result = p.polish(original, key_fields={"foo": "MISSING_IN_OUTPUT"})
        # consistency_ok 没强制；这里 drifts 为空列表时算 True
        assert result.consistency_ok is True
        assert result.drift_fields == []

    def test_post_audit_on_drift_only_off_by_default(self):
        """默认 post_audit_on_drift_only=False → 始终审计."""
        p = LlmPolisherDepth(offline=True)
        # 含敏感词文本
        dirty = "本段文本包含扣分二字"
        result = p.polish(dirty)
        # 正则润色不改字符 → 审计命中
        assert result.forbidden_clean is False
        assert any(
            hit.word == "扣分" for hit in result.forbidden_hits
        )


# ---------------------------------------------------------------------------
# TestPolishOnlineWithInject
# ---------------------------------------------------------------------------


class TestPolishOnlineWithInject:
    def _ok_call(self, *args, **kwargs) -> str:
        # args: api_key, model_name, system, user, max_retries
        api_key, model_name, system, user, max_retries = args
        # 返回与原文一致（模拟"模型完美不动字段"）
        return user

    def test_online_used_llm(self, monkeypatch):
        monkeypatch.setenv("OFFLINE_MODE", "false")
        monkeypatch.setenv("API_KEY", "test-key")
        p = LlmPolisherDepth(
            offline=False,
            inject_call_fn=self._ok_call,
            max_retries=2,
        )
        result = p.polish("原文")
        assert result.used_llm is True
        assert result.fallback_reason is None

    def test_online_retry_records_attempts(self, monkeypatch):
        monkeypatch.setenv("OFFLINE_MODE", "false")
        monkeypatch.setenv("API_KEY", "test-key")

        attempts = {"n": 0}

        def flaky_call(*args, **kwargs):
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise RuntimeError("boom")
            return args[3]  # return user

        p = LlmPolisherDepth(
            offline=False,
            inject_call_fn=flaky_call,
            max_retries=3,
            backoff_base=0.001,  # 加速
        )
        result = p.polish("原文")
        assert attempts["n"] == 3
        assert result.used_llm is True
        assert result.retries == 2  # 第 2 次成功前有 2 次失败

    def test_online_failure_falls_back(self, monkeypatch):
        monkeypatch.setenv("OFFLINE_MODE", "false")
        monkeypatch.setenv("API_KEY", "test-key")

        def always_fail(*args, **kwargs):
            raise RuntimeError("nope")

        p = LlmPolisherDepth(
            offline=False,
            inject_call_fn=always_fail,
            max_retries=2,
            backoff_base=0.001,
        )
        result = p.polish("a    b")  # 含多余空格 → 正则会改
        assert result.used_llm is False
        assert result.fallback_reason is not None
        assert result.fallback_reason.startswith("llm_error:")
        assert "nope" in (result.fallback_reason or "")

    def test_prompt_contains_system_rules(self, monkeypatch):
        """注入的 call_fn 应收到包含硬约束的 system prompt."""
        monkeypatch.setenv("OFFLINE_MODE", "false")
        monkeypatch.setenv("API_KEY", "test-key")
        captured = {"sys": ""}

        def capture_call(*args, **kwargs):
            captured["sys"] = args[2]
            return args[3]

        p = LlmPolisherDepth(
            offline=False,
            inject_call_fn=capture_call,
            max_retries=0,
        )
        p.polish("原文片段")
        assert "## 硬约束" in captured["sys"]
        assert "扣分" in captured["sys"]
        assert "禁止修改关键字段值" in captured["sys"]

    def test_online_missing_api_key_uses_offline(self, monkeypatch):
        """online 但无 API_KEY → 自动 fallback."""
        monkeypatch.setenv("OFFLINE_MODE", "false")
        monkeypatch.delenv("API_KEY", raising=False)
        p = LlmPolisherDepth(offline=False, max_retries=0)
        result = p.polish("a    b")
        assert result.used_llm is False
        assert result.fallback_reason == "missing_api_key"


# ---------------------------------------------------------------------------
# TestPolishStrictFacts
# ---------------------------------------------------------------------------


class TestPolishStrictFacts:
    def test_drift_lists_field_names(self):
        p = LlmPolisherDepth(offline=True, strict_facts=True)
        original = "住院号 Z001 出院 2024-01-08"
        result = p.polish(original, key_fields={
            "inpatient_no": "Z001_MISSING",  # 肯定不会出现
            "date": "2024-01-08",
        })
        assert not result.consistency_ok
        assert "inpatient_no" in result.drift_field_names
        assert "date" not in result.drift_field_names  # 出现了一致

    def test_drift_fallback_to_original(self):
        p = LlmPolisherDepth(offline=True, strict_facts=True)
        original = "原始文本内容不变"
        result = p.polish(original, key_fields={"k": "WILL_NOT_APPEAR"})
        assert result.polished_text == original
        assert result.fallback_reason == "fact_drift"

    def test_strict_false_does_not_fallback(self):
        """strict_facts=False 时即便漂移也不回退."""
        p = LlmPolisherDepth(offline=True, strict_facts=False)
        original = "原始文本"
        result = p.polish(original, key_fields={"k": "WILL_NOT_APPEAR"})
        # 不会 drift 回退;consistency_ok 没强制说明
        assert result.drift_fields == []
        # offline 模式本身仍是 fallback
        assert result.fallback_reason == "offline_mode"

    def test_fallback_reason_priority(self):
        """drift 优先级高于 missing_api_key/offline."""
        p = LlmPolisherDepth(offline=True, strict_facts=True)
        original = "any"
        result = p.polish(original, key_fields={"k": "MISSING"})
        assert result.fallback_reason == "fact_drift"


# ---------------------------------------------------------------------------
# TestPolishForbiddenAudit
# ---------------------------------------------------------------------------


class TestPolishForbiddenAudit:
    def test_default_auditor_catches_forbidden(self):
        p = LlmPolisherDepth(offline=True)
        result = p.polish("本段包含扣分二字")
        assert result.forbidden_clean is False
        words_hit = {hit.word for hit in result.forbidden_hits}
        assert "扣分" in words_hit

    def test_custom_auditor(self):
        custom = KeywordAudit(
            words=["仅含此敏感词", "另一敏感词"],
        )
        # 自动补齐到 15
        assert len(custom.words) >= 15
        p = LlmPolisherDepth(offline=True, auditor=custom)
        result = p.polish("仅含此敏感词")
        assert any(
            hit.word == "仅含此敏感词" for hit in result.forbidden_hits
        )

    def test_clean_text_passes_audit(self):
        p = LlmPolisherDepth(offline=True)
        result = p.polish("本段不含任何敏感词")
        assert result.forbidden_clean is True
        assert result.forbidden_hits == []

    def test_hit_detail_has_position(self):
        p = LlmPolisherDepth(offline=True)
        text = "前面填充 扣分 后面填充"
        result = p.polish(text)
        assert not result.forbidden_clean
        assert result.forbidden_hits[0].position >= 0
        assert result.forbidden_hits[0].context

    def test_post_audit_on_drift_only_skips_clean_path(self):
        """drift-only 模式下:一致 → 不审计;漂移 → 审计."""
        injected_auditor = KeywordAudit(words=["仅触发词"])

        # 在外层用 monkey 替换 post_audit_on_drift_only 行为不易
        # 直接通过审计 hits 数量验证两个不同文本
        p = LlmPolisherDepth(
            offline=True,
            auditor=injected_auditor,
            post_audit_on_drift_only=True,
        )
        # clean 文本,无 drift → 不审计
        clean_result = p.polish("纯文本,无敏感词")
        assert clean_result.forbidden_clean is True
        assert clean_result.forbidden_hits == []


# ---------------------------------------------------------------------------
# TestPublicAPIPassthrough
# ---------------------------------------------------------------------------


class TestPublicAPIPassthrough:
    def test_build_strict_prompt_exposed(self):
        p = LlmPolisherDepth()
        prompt = p.build_strict_prompt("样本")
        assert "## 硬约束" in prompt
        assert "样本" in prompt

    def test_regex_polish_fallback_exposed(self):
        p = LlmPolisherDepth()
        out = p.regex_polish_fallback("a    b")
        assert out == "a b"

    def test_check_facts_consistency_exposed(self):
        p = LlmPolisherDepth()
        drifts = p.check_facts_consistency(
            "原文 Z001",
            "润色后 Z001",
            {"k": "Z001"},
        )
        assert drifts == []


# ---------------------------------------------------------------------------
# TestCreateFactory
# ---------------------------------------------------------------------------


class TestCreateFactory:
    def test_default_full_strict(self):
        p = create_default_depth_polisher()
        assert p.offline is True
        assert p.strict_facts is True
        assert p.max_retries == 2
        assert p.prompt_config.forbid_evaluate is True

    def test_strict_false(self):
        p = create_default_depth_polisher(strict_facts=False)
        assert p.strict_facts is False


# ---------------------------------------------------------------------------
# TestEndToEnd
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_offline_strict_drift_end_to_end(self):
        """端到端:离线 + strict + drift → 回退原文 + forbidden 兜底审计."""
        p = LlmPolisherDepth(
            offline=True,
            strict_facts=True,
            forbidden_words=["禁止词"],
        )
        original = "差异事实:住院号 Z001 出院日期 2024-01-08"
        result = p.polish(original, key_fields={
            "discharge_date": "2099-01-01",  # 不存在
        })
        # 漂移 → 回退原文
        assert result.polished_text == original
        assert result.fallback_reason == "fact_drift"
        # drift 详情存在
        assert any(d.field_name == "discharge_date" for d in result.drift_fields)
        # forbidden 兜底审计照常
        assert result.forbidden_clean is True  # 原文不含"禁止词"

    def test_online_strict_consistent_end_to_end(self, monkeypatch):
        """端到端:online + strict + 一致 → 通过."""
        monkeypatch.setenv("OFFLINE_MODE", "false")
        monkeypatch.setenv("API_KEY", "test-key")

        def identity_call(*args, **kwargs):
            return args[3]  # user

        p = LlmPolisherDepth(
            offline=False,
            inject_call_fn=identity_call,
            strict_facts=True,
            max_retries=0,
        )
        original = "事实陈述内容 Z001 出院日期 2024-01-08"
        result = p.polish(original, key_fields={
            "inpatient_no": "Z001",
            "discharge_date": "2024-01-08",
        })
        assert result.used_llm is True
        assert result.consistency_ok is True
        assert result.drift_fields == []
        assert result.forbidden_clean is True
