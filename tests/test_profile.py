"""乘客需求档案解析测试:规则解析 / LLM JSON 解析 / 合并 / 规划参数翻译。"""

from __future__ import annotations

import json

import pytest

from zhishuxing.llm.profile import (
    PassengerProfile,
    parse_preferences,
    profile_from_api_prefs,
    rule_parse_preferences,
)


class _FakeRealAdapter:
    """伪装成真实适配器(mock=False),返回固定 JSON,用于测 LLM 解析分支。"""

    mock = False

    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.calls = []

    def chat(self, messages, *, json_mode=False, temperature=None, max_tokens=None):
        self.calls.append({"messages": messages, "json_mode": json_mode})
        return self.payload


def test_rule_parse_full_needs():
    profile = rule_parse_preferences("带老人行李多,优先直梯,去地铁前先上趟卫生间")
    assert "need_restroom" in profile.hard
    assert "prefer_elevator" in profile.soft
    assert "elderly" in profile.persona and "luggage" in profile.persona
    # 画像隐含派生:老人/行李 → 优先直梯
    assert profile.summary().startswith("无") is False
    assert "优先直梯" in profile.summary()
    assert "途经卫生间" in profile.summary()


def test_rule_parse_rushed_sets_time_priority():
    profile = rule_parse_preferences("我赶时间,从A口到地铁")
    assert "rushed" in profile.persona
    assert profile.has_priority_hint
    assert profile.priorities["time"] >= 0.5


def test_rule_parse_wheelchair_implies_hard_no_stairs():
    profile = rule_parse_preferences("轮椅乘客怎么走")
    assert "avoid_stairs" in profile.hard  # mobility 隐含硬约束
    assert "prefer_elevator" in profile.soft


def test_rule_parse_empty_returns_empty_profile():
    profile = rule_parse_preferences("从深圳北站到宝安机场")
    assert profile.is_empty()


def test_parse_preferences_rules_win_without_llm_call():
    adapter = _FakeRealAdapter("not even called")
    profile = parse_preferences("优先直梯,途经卫生间", adapter)
    assert adapter.calls == []  # 规则命中即返回,不消耗 LLM 调用
    assert "prefer_elevator" in profile.soft


def test_llm_parse_fallback_for_colloquial_text():
    payload = json.dumps(
        {
            "priorities": {"time": 0.7},
            "hard": ["need_restroom"],
            "soft": ["prefer_elevator"],
            "persona": ["mobility"],
        },
        ensure_ascii=False,
    )
    adapter = _FakeRealAdapter(f"```json\n{payload}\n```")
    # 全口语表达:不含任何规则关键词,规则未命中才触发 LLM 解析
    profile = parse_preferences("我腿脚不太方便,想找个地方解决一下内急,麻烦照顾下", adapter)
    assert len(adapter.calls) == 1
    assert adapter.calls[0]["json_mode"] is True
    assert "need_restroom" in profile.hard
    assert "mobility" in profile.persona
    assert profile.source == "llm"
    assert profile.priorities["time"] >= 0.5


def test_llm_parse_failure_falls_back_to_rule():
    class _BrokenAdapter:
        mock = False

        def chat(self, *args, **kwargs):
            raise RuntimeError("网络错误")

    profile = parse_preferences("帮我看看怎么走", _BrokenAdapter())
    assert profile.is_empty()


def test_merge_profiles_accumulates_across_turns():
    first = rule_parse_preferences("优先直梯,从A口出发")
    second = rule_parse_preferences("我现在有点赶时间")
    merged = first.merge(second)
    assert "prefer_elevator" in merged.soft
    assert "rushed" in merged.persona
    assert merged.has_priority_hint
    assert merged.source == "merged"


def test_to_cost_spec_neutral_for_empty_profile():
    spec = PassengerProfile().to_cost_spec()
    assert spec.tag_penalties == {}
    assert spec.forbidden_tags == []
    assert spec.soft_via_landmarks == []


def test_to_cost_spec_translates_preferences():
    spec = rule_parse_preferences("行李多优先直梯").to_cost_spec()
    assert spec.tag_penalties["stairs"] >= 6.0
    assert spec.tag_penalties["escalator"] >= 1.5
    assert spec.forbidden_tags == []

    spec_hard = rule_parse_preferences("轮椅出行,不走楼梯").to_cost_spec()
    assert "stairs" in spec_hard.forbidden_tags


def test_to_cost_spec_restroom_soft_via_and_rushed_tolerance():
    spec = rule_parse_preferences("去趟卫生间").to_cost_spec()
    assert spec.soft_via_landmarks == ["restroom"]
    assert spec.soft_via_tolerance > 1.2

    spec_rushed = rule_parse_preferences("要上卫生间,赶时间").to_cost_spec()
    assert spec_rushed.soft_via_tolerance < spec.soft_via_tolerance


def test_profile_from_api_prefs_back_compat():
    profile = profile_from_api_prefs(
        {"strategy": "fast", "walk": "short", "crowd": "avoid", "note": "优先直梯"}
    )
    assert "prefer_elevator" in profile.soft
    assert "least_walk" in profile.soft
    assert "avoid_crowd" in profile.soft
    assert profile.priorities["time"] >= 0.5

    # 旧版 PWA 只发结构化键,note 缺省也能解析
    legacy = profile_from_api_prefs({"strategy": "balanced", "walk": "normal", "crowd": "normal"})
    assert legacy.is_empty()


# ---------------- 档案持久化:显式 to_dict/from_dict ----------------


def test_profile_to_dict_from_dict_roundtrip_preserves_all_fields():
    profile = rule_parse_preferences("轮椅老人出行,赶时间,去卫生间")
    assert profile.has_priority_hint is True
    data = profile.to_dict()
    assert set(data) == {
        "priorities", "hard", "soft", "persona", "raw_text", "source", "has_priority_hint"
    }
    assert json.loads(json.dumps(data, ensure_ascii=False)) == data  # 可被 JSON 直接存储

    restored = PassengerProfile.from_dict(data)
    assert restored.hard == profile.hard
    assert restored.soft == profile.soft
    assert restored.persona == profile.persona
    assert restored.raw_text == profile.raw_text
    assert restored.source == profile.source
    assert restored.has_priority_hint is True
    assert restored.priorities == pytest.approx(profile.priorities)


def test_profile_from_dict_normalizes_priorities_and_applies_persona_implications():
    profile = PassengerProfile.from_dict(
        {
            "priorities": {"time": 1.0, "distance": 0.0, "comfort": 1.0, "crowd": 0.0},
            "hard": ["need_restroom", "unknown_key"],
            "soft": [],
            "persona": ["mobility"],
            "source": "llm",
            "has_priority_hint": True,
        }
    )
    assert "unknown_key" not in profile.hard  # 未知键被过滤
    assert profile.hard == ["need_restroom", "avoid_stairs"]  # 画像隐含约束重新应用
    assert "prefer_elevator" in profile.soft
    assert set(profile.priorities) == {"time", "distance", "comfort", "crowd"}
    assert sum(profile.priorities.values()) == pytest.approx(1.0)
    assert profile.priorities["time"] == pytest.approx(0.5)
    assert profile.priorities["comfort"] == pytest.approx(0.5)
    assert profile.source == "llm"
    assert profile.has_priority_hint is True


@pytest.mark.parametrize(
    "payload",
    [
        "PassengerProfile(priorities={'time': 0.55})",  # 历史 default=str 落库的 repr 字符串
        {"priorities": {"time": 2.0}},                  # 超出 0..1
        {"priorities": {"time": "0.5"}},                # 非数值
        {"priorities": {"time": True}},                 # bool 不是合法权重
        {"priorities": []},                              # 类型错误
        {"hard": "need_restroom"},                       # 应为数组
        {"soft": [{"bad": 1}]},                          # 元素应字符串
        {"raw_text": 123},                               # 应为字符串
        {"source": 123},
    ],
    ids=["repr-string", "range", "string", "bool", "prio-type", "hard-type", "soft-item", "raw-text", "source"],
)
def test_profile_from_dict_rejects_malformed_payloads(payload):
    with pytest.raises(ValueError):
        PassengerProfile.from_dict(payload)
