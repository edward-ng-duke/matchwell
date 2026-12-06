"""Matcher 协议和基线实现（PRD 9.2 第 0、1、7 步的最简版本）。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date
from typing import Protocol, Sequence

from matchmaker.dictionary import FieldDictionary
from matchmaker.evaluate import hard_filter
from matchmaker.params import Params
from matchmaker.profile import Profile, validate_profile


@dataclass(frozen=True)
class ScoredPair:
    a_id: str          # a_id < b_id
    b_id: str
    mutual: float
    a_to_b: float
    b_to_a: float


class Matcher(Protocol):
    name: str

    def score_pairs(self, pool: Sequence[Profile], as_of: date) -> list[ScoredPair]:
        """只含符合资格且通过硬条件的配对。"""
        ...

    def assign(self, pool: Sequence[Profile], as_of: date) -> list[ScoredPair]:
        """按名额分配之后的配对。"""
        ...


def _gender(p: Profile) -> str | None:
    fact = p.facts.get("gender")
    if fact is None or fact.status != "known" or not fact.confirmed:
        return None
    return fact.value


def eligible(a: Profile, b: Profile) -> bool:
    """都是 in_pool，且一男一女（第一版）。"""
    if a.status != "in_pool" or b.status != "in_pool":
        return False
    return {_gender(a), _gender(b)} == {"male", "female"}


def ordered_pair(x: str, y: str) -> tuple[str, str]:
    return (x, y) if x < y else (y, x)


def split_valid(pool: Sequence[Profile], dictionary: FieldDictionary, as_of: date) -> tuple[list[Profile], list[str]]:
    """PRD 9.5：参与匹配的档案必须先通过格式校验。返回 (通过校验的档案, 不通过的用户 id，已排序)。"""
    valid: list[Profile] = []
    invalid: list[str] = []
    for p in pool:
        if validate_profile(p, dictionary, as_of):
            invalid.append(p.user_id)
        else:
            valid.append(p)
    return valid, sorted(invalid)


def assign_by_capacity(pairs: Sequence[ScoredPair], capacity: int) -> list[ScoredPair]:
    """按 (mutual 降序, a_id, b_id) 依次处理，双方已分配数都小于 capacity 才成立。"""
    used: Counter[str] = Counter()
    assigned: list[ScoredPair] = []
    for p in sorted(pairs, key=lambda p: (-p.mutual, p.a_id, p.b_id)):
        if used[p.a_id] < capacity and used[p.b_id] < capacity:
            assigned.append(p)
            used[p.a_id] += 1
            used[p.b_id] += 1
    return assigned


class HardFilterOnlyMatcher:
    """基线：通过硬条件的配对分数都是 1.0；分配时同分按用户编号。格式校验不通过的档案不参与配对。"""
    name = "hard_filter_only"

    def __init__(self, dictionary: FieldDictionary, params: Params):
        self.dictionary = dictionary
        self.params = params

    def score_pairs(self, pool: Sequence[Profile], as_of: date) -> list[ScoredPair]:
        valid, _ = split_valid(pool, self.dictionary, as_of)
        people = sorted(valid, key=lambda p: p.user_id)
        pairs: list[ScoredPair] = []
        for i, a in enumerate(people):
            for b in people[i + 1:]:
                if eligible(a, b) and hard_filter(a, b, self.dictionary, as_of).passed:
                    x, y = ordered_pair(a.user_id, b.user_id)
                    pairs.append(ScoredPair(x, y, 1.0, 1.0, 1.0))
        return pairs

    def assign(self, pool: Sequence[Profile], as_of: date) -> list[ScoredPair]:
        return assign_by_capacity(self.score_pairs(pool, as_of), self.params.max_active_matches)
