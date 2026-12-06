"""阶段 2a（匹配算法）测试用的工具。基于 tests.factories.make_profile，不修改它。"""

from __future__ import annotations

from datetime import date

from matchmaker.dictionary import load_dictionary
from matchmaker.synth import POOLS_DIR
from tests.factories import make_profile

D = load_dictionary()
AS_OF = date(2026, 12, 6)
__all__ = ["AS_OF", "D", "POOLS_DIR", "hard", "man", "soft", "woman"]

MAN_FACTS = {"nickname": "小王", "gender": "male", "birth_year": 1993, "height_cm": 178}


def woman(user_id: str = "w1", facts: dict | None = None, preferences: list[dict] | None = None,
          rules: list[dict] | None = None, **overrides):
    """已入池的女性用户（默认事实见 tests.factories.DEFAULT_FACTS）。"""
    overrides.setdefault("status", "in_pool")
    return make_profile(user_id, facts={"gender": "female", **(facts or {})}, preferences=preferences,
                        rules=rules, **overrides)


def man(user_id: str = "m1", facts: dict | None = None, preferences: list[dict] | None = None,
        rules: list[dict] | None = None, **overrides):
    """已入池的男性用户：在默认事实上改为男性、昵称小王、1993 年出生、身高 178。"""
    overrides.setdefault("status", "in_pool")
    return make_profile(user_id, facts={**MAN_FACTS, **(facts or {})}, preferences=preferences,
                        rules=rules, **overrides)


def soft(pref_id: str, field: str, op: str, value, weight: int) -> dict:
    return {"id": pref_id, "field": field, "op": op, "value": value, "strength": "soft", "weight": weight}


def hard(pref_id: str, field: str, op: str, value, weight: int | None = None) -> dict:
    return {"id": pref_id, "field": field, "op": op, "value": value, "strength": "hard", "weight": weight}
