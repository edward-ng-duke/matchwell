from datetime import timedelta

import pytest

from matchmaker.matching.context import (
    MatchContext,
    PairHistory,
    exclusion_reason,
    free_slots,
    pool_ready,
    reliability_of,
    wait_bonus,
)
from matchmaker.matching.engine import MatchEngine
from matchmaker.params import Params
from matchmaker.profile import validate_profile
from tests.matching_helpers import AS_OF, D, man, woman

PAIR = ("m1", "w1")      # id 小的在前


def _setup(name):
    a, b, ctx = woman("w1"), man("m1"), MatchContext()
    if name == "b_paused":
        b = man("m1", status="paused")
    elif name == "both_female":
        b = woman("w2")
    elif name == "pair_active":
        ctx = MatchContext(active_pairs=frozenset({PAIR}), active_counts={"w1": 1, "m1": 1})
    elif name == "pair_blocked":
        ctx = MatchContext(blocked=frozenset({PAIR}))
    elif name == "paired_twice":
        ctx = MatchContext(history={PAIR: PairHistory(times_paired=2, last_ended=AS_OF - timedelta(days=200))})
    elif name == "ended_29_days_ago":
        ctx = MatchContext(history={PAIR: PairHistory(times_paired=1, last_ended=AS_OF - timedelta(days=29))})
    elif name == "ended_30_days_ago":
        ctx = MatchContext(history={PAIR: PairHistory(times_paired=1, last_ended=AS_OF - timedelta(days=30))})
    elif name == "a_has_3_active":
        ctx = MatchContext(active_counts={"w1": 3})
    elif name == "paused_and_blocked":
        b = man("m1", status="paused")
        ctx = MatchContext(blocked=frozenset({PAIR}), active_counts={"w1": 3})
    elif name == "unknown_gender":
        b = man("m1", facts={"gender": {"status": "declined"}})
    elif name == "blocked_and_no_capacity":
        ctx = MatchContext(blocked=frozenset({PAIR}), active_counts={"m1": 5})
    return a, b, ctx


@pytest.mark.parametrize("setup, expected", [
    ("default", None),
    ("b_paused", "not_in_pool"),
    ("both_female", "same_gender"),
    ("unknown_gender", "same_gender"),
    ("pair_active", "already_active"),
    ("pair_blocked", "blocked"),
    ("paired_twice", "max_pairings"),
    ("ended_29_days_ago", "cooldown"),
    ("ended_30_days_ago", None),
    ("a_has_3_active", "no_capacity"),
    ("paused_and_blocked", "not_in_pool"),          # 多个原因同时成立时取表中靠前的
    ("blocked_and_no_capacity", "blocked"),
])
def test_exclusion_reason(setup, expected):
    a, b, ctx = _setup(setup)
    assert exclusion_reason(a, b, ctx, Params(), AS_OF) == expected
    assert exclusion_reason(b, a, ctx, Params(), AS_OF) == expected      # 与参数顺序无关


def test_context_with_unknown_users_is_ignored():
    ctx = MatchContext(
        active_counts={"ghost": 3},
        active_pairs=frozenset({("ghost", "w1")}),
        blocked=frozenset({("ghost", "m1")}),
        history={("ghost", "w1"): PairHistory(times_paired=5, last_ended=AS_OF)},
        reliability={"ghost": 0.1},
        waiting_days={"ghost": 50},
    )
    assert exclusion_reason(woman("w1"), man("m1"), ctx, Params(), AS_OF) is None
    assert free_slots("w1", ctx, Params()) == 3


def test_free_slots():
    ctx = MatchContext(active_counts={"a": 2, "b": 4})
    p = Params()
    assert (free_slots("a", ctx, p), free_slots("b", ctx, p), free_slots("z", ctx, p)) == (1, -1, 3)


def test_wait_bonus_and_reliability_clamped():
    p = Params(); ctx = MatchContext(waiting_days={"a": 20, "b": 3, "c": -4}, reliability={"a": 0.2, "b": 1.7})
    assert (wait_bonus("a", ctx, p), wait_bonus("b", ctx, p), wait_bonus("c", ctx, p)) == (0.1, pytest.approx(0.03), 0.0)
    assert (reliability_of("a", ctx, p), reliability_of("b", ctx, p), reliability_of("z", ctx, p)) == (0.5, 1.0, 1.0)
    assert wait_bonus("z", ctx, p) == 0.0
    assert reliability_of("z", ctx, Params(reliability_initial=0.8)) == 0.8


def test_pool_ready():
    p = Params()
    men = [man(f"m{i:03d}") for i in range(100)]
    women = [woman(f"w{i:03d}") for i in range(100)]
    assert not pool_ready(men + women[:99], p, D, AS_OF)
    assert pool_ready(men + women, p, D, AS_OF)
    paused = women[:99] + [woman("w999", status="paused")]
    assert not pool_ready(men + paused, p, D, AS_OF)                                    # 已暂停的不计
    no_gender = women[:99] + [woman("w998", facts={"gender": {"status": "declined"}})]
    assert not pool_ready(men + no_gender, p, D, AS_OF)                                 # 性别未知的不计
    assert pool_ready([man("m1"), woman("w1")], Params(min_pool_per_gender=1), D, AS_OF)


def test_pool_ready_counts_only_valid_profiles():
    # PRD 9.5：格式不合法的档案不参与匹配，所以也不计入开始匹配的人数
    p = Params()
    men = [man(f"m{i:03d}") for i in range(100)]
    women = [woman(f"w{i:03d}") for i in range(99)]
    bad = woman("w999", preferences=[{"id": "p", "field": "height_cm", "op": ">=", "value": 170,
                                      "strength": "soft"}])                  # 软偏好缺权重
    assert validate_profile(bad, D, AS_OF)
    assert not pool_ready(men + women + [bad], p, D, AS_OF)
    assert pool_ready(men + women + [woman("w998")], p, D, AS_OF)
    e = MatchEngine(D, p)
    assert e.assign(men + women + [bad], AS_OF) == []


def test_context_normalizes_pair_order():
    # 调用方把 id 大的写在前面也要生效
    rev = ("w1", "m1")
    ctx = MatchContext(active_pairs=frozenset({rev}), blocked=frozenset({rev}),
                       history={rev: PairHistory(times_paired=1, last_ended=AS_OF)})
    assert ctx.active_pairs == frozenset({PAIR}) and ctx.blocked == frozenset({PAIR})
    assert dict(ctx.history) == {PAIR: PairHistory(times_paired=1, last_ended=AS_OF)}
    assert exclusion_reason(woman("w1"), man("m1"), MatchContext(blocked=frozenset({rev})), Params(), AS_OF) == "blocked"
    hist = MatchContext(history={rev: PairHistory(times_paired=2, last_ended=None)})
    assert exclusion_reason(woman("w1"), man("m1"), hist, Params(), AS_OF) == "max_pairings"


def test_context_merges_history_written_in_both_orders_conservatively():
    # 同一对的两种写法同时出现时取更严格的：次数取大，结束日期取晚
    early, late = AS_OF - timedelta(days=100), AS_OF - timedelta(days=5)
    ctx = MatchContext(history={("m1", "w1"): PairHistory(1, late), ("w1", "m1"): PairHistory(0, early)})
    assert dict(ctx.history) == {PAIR: PairHistory(1, late)}
    ctx = MatchContext(history={("m1", "w1"): PairHistory(0, None), ("w1", "m1"): PairHistory(1, early)})
    assert dict(ctx.history) == {PAIR: PairHistory(1, early)}
