"""取舍题（PRD 8.2 第 3 步）：在已确认的软偏好之间出二选一，用来校准权重。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal, Sequence

from matchmaker.describe import describe_condition
from matchmaker.dictionary import FieldDictionary
from matchmaker.intake.params import IntakeParams
from matchmaker.profile import Profile

MIN_WEIGHT, MAX_WEIGHT = 1, 5


@dataclass(frozen=True)
class TradeoffQuestion:
    first_id: str        # A 满足 first、不满足 second；B 相反
    second_id: str
    text: str


def next_tradeoff(profile: Profile, done: Sequence[Sequence[str]], dictionary: FieldDictionary,
                  params: IntakeParams) -> TradeoffQuestion | None:
    """权重最接近的一对优先（按 (权重差, first_id, second_id) 升序），跳过问过的；问够 max_tradeoff_questions 道后返回 None。"""
    if len(done) >= params.max_tradeoff_questions:
        return None
    soft = [p for p in profile.preferences if p.strength == "soft" and p.confirmed]
    asked = {frozenset(pair) for pair in done}
    # 同一字段的两条不出题："满足身高≥180 但不满足身高≥175"的人不存在
    pairs = [(a, b) for a, b in combinations(soft, 2)
             if a.field != b.field and frozenset((a.id, b.id)) not in asked]
    if not pairs:
        return None
    a, b = min(pairs, key=lambda ab: (abs((ab[0].weight or 0) - (ab[1].weight or 0)), ab[0].id, ab[1].id))
    text = (f"A 满足「{describe_condition(a, dictionary)}」，但不满足「{describe_condition(b, dictionary)}」；"
            f"B 相反。其他都差不多，你更想认识谁？")
    return TradeoffQuestion(first_id=a.id, second_id=b.id, text=text)


def apply_tradeoff(profile: Profile, question_ids: Sequence[str], choice: Literal["a", "b", "unsure"]) -> Profile:
    """选 a：first 权重加 1（上限 5），second 减 1（下限 1）；选 b 相反；unsure 不变。不改 confirmed，不修改原档案。"""
    if choice == "unsure" or len(question_ids) != 2:
        return profile
    by_id = {p.id: p for p in profile.preferences}
    first, second = question_ids
    if first not in by_id or second not in by_id:
        return profile
    up, down = (first, second) if choice == "a" else (second, first)
    out = profile.model_copy(deep=True)
    for p in out.preferences:
        if p.weight is None:
            continue
        if p.id == up:
            p.weight = min(MAX_WEIGHT, p.weight + 1)
        elif p.id == down:
            p.weight = max(MIN_WEIGHT, p.weight - 1)
    return out
