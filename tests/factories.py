"""测试用的档案工厂。"""

from __future__ import annotations

from matchmaker.profile import Fact, Preference, Profile, Rule, Texts

DEFAULT_FACTS = {
    "nickname": "小林",
    "gender": "female",
    "birth_year": 1996,
    "height_cm": 165,
    "education": "bachelor",
    "occupation": "产品经理",
    "industry": "internet_tech",
    "district": "xuhui",
    "marital_status": "never_married",
    "has_children": False,
    "relationship_goal": "long_term",
}

DEFAULT_TEXTS = {
    "self_description": "做产品的，平时爱看展，周末喜欢去郊外走走。",
    "ideal_partner": "希望对方情绪稳定、有责任心，能一起分享生活里的小事。",
}


def _fact(v) -> Fact:
    return Fact(**v) if isinstance(v, dict) else Fact(value=v)


def make_profile(user_id="u1", facts: dict | None = None, preferences: list[dict] | None = None,
                 rules: list[dict] | None = None, **overrides) -> Profile:
    """一个通过校验且满足入池门槛的用户；传入的 facts 覆盖默认事实，偏好和规则默认已确认。"""
    merged = {**DEFAULT_FACTS, **(facts or {})}
    data = {
        "user_id": user_id,
        "facts": {k: _fact(v) for k, v in merged.items()},
        "preferences": [Preference(**{"confirmed": True, **p}) for p in (preferences or [])],
        "rules": [Rule(**{"confirmed": True, **r}) for r in (rules or [])],
        "texts": Texts(**DEFAULT_TEXTS),
    }
    data.update(overrides)
    return Profile(**data)
