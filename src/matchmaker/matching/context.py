"""匹配上下文、排除规则和开始匹配的门槛（PRD 9.1、9.2 第 0 步、9.3）。

将来由数据库提供的状态（进行中的配对、拉黑、历史、可靠度、等待天数）通过 MatchContext 传入。
上下文里出现池子里没有的用户（例如已删除账号的历史记录）时直接忽略。本模块不调用任何模型。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from types import MappingProxyType
from typing import Literal, Mapping, Sequence

from matchmaker.bench.matching.matchers import ordered_pair
from matchmaker.dictionary import FieldDictionary
from matchmaker.params import Params
from matchmaker.profile import Profile, validate_profile


@dataclass(frozen=True)
class PairHistory:
    times_paired: int
    last_ended: date | None


@dataclass(frozen=True)
class MatchContext:
    active_counts: Mapping[str, int] = field(default_factory=dict)        # 每人进行中的配对数
    active_pairs: frozenset[tuple[str, str]] = frozenset()                 # 进行中的配对（构造时统一成 id 小的在前）
    blocked: frozenset[tuple[str, str]] = frozenset()                      # 任一方拉黑或举报过（同上）
    history: Mapping[tuple[str, str], PairHistory] = field(default_factory=dict)
    reliability: Mapping[str, float] = field(default_factory=dict)         # 缺省为 params.reliability_initial
    waiting_days: Mapping[str, int] = field(default_factory=dict)          # 缺省为 0

    def __post_init__(self) -> None:
        """把 active_pairs、blocked、history 的键统一成 id 小的在前，调用方不必保证顺序。
        同一对在 history 里以两种顺序出现时取更严格的：次数取大，结束日期取晚。"""
        object.__setattr__(self, "active_pairs", frozenset(ordered_pair(*k) for k in self.active_pairs))
        object.__setattr__(self, "blocked", frozenset(ordered_pair(*k) for k in self.blocked))
        history: dict[tuple[str, str], PairHistory] = {}
        for k, h in self.history.items():
            key = ordered_pair(*k)
            prev = history.get(key)
            if prev is not None:
                ends = [d for d in (prev.last_ended, h.last_ended) if d is not None]
                h = PairHistory(max(prev.times_paired, h.times_paired), max(ends) if ends else None)
            history[key] = h
        object.__setattr__(self, "history", history)

    def snapshot(self) -> "MatchContext":
        result = replace(self)
        for key in ("active_counts", "history", "reliability", "waiting_days"):
            object.__setattr__(result, key, MappingProxyType(dict(getattr(result, key))))
        return result


ExclusionReason = Literal["not_in_pool", "same_gender", "no_capacity", "already_active",
                          "blocked", "cooldown", "max_pairings"]


def gender_of(p: Profile) -> str | None:
    """已确认且已知的性别；否则为 None（与 bench.matching.matchers.eligible 的口径一致）。"""
    fact = p.facts.get("gender")
    if fact is None or fact.status != "known" or not fact.confirmed:
        return None
    return fact.value


def free_slots(user_id: str, ctx: MatchContext, params: Params) -> int:
    return params.max_active_matches - ctx.active_counts.get(user_id, 0)


def reliability_of(user_id: str, ctx: MatchContext, params: Params) -> float:
    value = ctx.reliability.get(user_id, params.reliability_initial)
    return min(1.0, max(params.reliability_min, value))


def wait_bonus(user_id: str, ctx: MatchContext, params: Params) -> float:
    days = max(0, ctx.waiting_days.get(user_id, 0))
    return min(params.wait_bonus_cap, days * params.wait_bonus_per_day)


def exclusion_reason(a: Profile, b: Profile, ctx: MatchContext, params: Params,
                     as_of: date) -> ExclusionReason | None:
    """这两个人不能配对的原因（PRD 9.2 第 0 步）；可以配对时为 None。多个原因同时成立时按固定顺序取第一个。"""
    if a.status != "in_pool" or b.status != "in_pool":
        return "not_in_pool"
    if {gender_of(a), gender_of(b)} != {"male", "female"}:
        return "same_gender"
    key = ordered_pair(a.user_id, b.user_id)
    if key in ctx.active_pairs:
        return "already_active"
    if key in ctx.blocked:
        return "blocked"
    hist = ctx.history.get(key)
    if hist is not None:
        if hist.times_paired >= params.max_pairings_per_pair:
            return "max_pairings"
        if hist.last_ended is not None and (as_of - hist.last_ended).days < params.rematch_cooldown_days:
            return "cooldown"
    if free_slots(a.user_id, ctx, params) <= 0 or free_slots(b.user_id, ctx, params) <= 0:
        return "no_capacity"
    return None


def pool_ready(pool: Sequence[Profile], params: Params, dictionary: FieldDictionary, as_of: date) -> bool:
    """in_pool、格式合法且性别已知的男性、女性人数都不少于 params.min_pool_per_gender（PRD 9.1）。
    格式不合法的档案不参与匹配（PRD 9.5），所以也不计入人数。"""
    men = women = 0
    for p in pool:
        if p.status != "in_pool" or validate_profile(p, dictionary, as_of):
            continue
        g = gender_of(p)
        men += g == "male"
        women += g == "female"
    return men >= params.min_pool_per_gender and women >= params.min_pool_per_gender
