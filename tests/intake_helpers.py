"""阶段 2b（个人 agent）测试共用的小工具。"""

from __future__ import annotations

import json
from datetime import date
from typing import Any, Sequence

from matchmaker.dictionary import load_dictionary
from matchmaker.intake.params import IntakeParams
from matchmaker.intake.patch import PatchResult, UpsertPreference, UpsertRule, apply_patch
from matchmaker.profile import Profile

D = load_dictionary()
AS_OF = date(2026, 12, 6)
PARAMS = IntakeParams()

SAID = ["我希望对方30岁以下", "如果对方有1000万，年龄不是问题", "我163，不抽烟"]

# 入池必填事实的一组合法取值（按字段字典顺序）
REQUIRED_VALUES: dict[str, Any] = {
    "nickname": "小林",
    "gender": "female",
    "birth_year": 1996,
    "height_cm": 163,
    "education": "bachelor",
    "occupation": "产品经理",
    "industry": "internet_tech",
    "district": "xuhui",
    "marital_status": "never_married",
    "has_children": False,
    "relationship_goal": "long_term",
}


def base(user_id: str = "u1") -> Profile:
    return Profile(user_id=user_id)


def pref(id, field, op, value, strength, quote, weight=None) -> UpsertPreference:
    return UpsertPreference(id=id, field=field, op=op, value=value, strength=strength, weight=weight, quote=quote)


def rule(id, when, target, action, quote, value=None) -> UpsertRule:
    return UpsertRule(id=id, when=when, then={"target": target, "action": action, "value": value}, quote=quote)


def apply(profile: Profile, ops: Sequence, said: Sequence[str] = SAID) -> PatchResult:
    return apply_patch(profile, ops, said, D, AS_OF, PARAMS)


def ops_json(*ops: dict) -> str:
    """提取模型的一次输出。"""
    return json.dumps({"ops": list(ops)}, ensure_ascii=False)
