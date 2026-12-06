import math
from datetime import timedelta
from functools import lru_cache

import pytest

from matchmaker.bench.matching import hard_violations, run
from matchmaker.llm import FakeEmbeddingModel
from matchmaker.matching.context import MatchContext, PairHistory
from matchmaker.matching.embed import embed_pool
from matchmaker.matching.engine import MatchCandidate, MatchEngine
from matchmaker.matching.semantic import UserVectors
from matchmaker.params import Params
from matchmaker.profile import Preference
from matchmaker.synth import load_pool
from tests.matching_helpers import AS_OF, D, POOLS_DIR, hard, man, soft, woman

SMALL = Params(min_pool_per_gender=1)


@lru_cache(maxsize=None)
def _pool(name):
    return tuple(load_pool(POOLS_DIR / f"{name}.json"))


@lru_cache(maxsize=None)
def _fake_vectors():
    return embed_pool(_pool("launch"), FakeEmbeddingModel())


def uv(self_vec, want_vec):
    return UserVectors(tuple(map(float, self_vec)), tuple(map(float, want_vec)))


def picky_woman(wid, **kw):
    """想要身高 ≥ 175 的女性（软偏好，权重 3）；默认身高 165。"""
    return woman(wid, preferences=[soft("p", "height_cm", ">=", 175, 3)], **kw)


def man_with_mutual(mid, s, **kw):
    """与 picky_woman 配对时两个方向的结构分都是 s（于是没有向量时双向分也是 s）。"""
    short = 5 * (1 - s)
    return man(mid, facts={"height_cm": 175 - short},
               preferences=[soft("q", "height_cm", "<=", 165 - short, 3)], **kw)


def by_pair(cands):
    return {(c.a_id, c.b_id): c for c in cands}


def test_engine_never_violates_hard_conditions_on_all_pools():
    for name in ("loose", "tight", "launch"):
        pool = list(_pool(name)); e = MatchEngine(D, Params())
        scored = e.score_pairs(pool, AS_OF)
        assert scored
        assert hard_violations(scored, pool, D, AS_OF) == 0
        assert hard_violations(e.assign(pool, AS_OF), pool, D, AS_OF) == 0


def test_candidate_scores_match_hand_calculation():
    m = man("m1", facts={"height_cm": 173}, preferences=[soft("q", "education", ">=", "master", 2)])
    w = woman("w1", preferences=[soft("p", "height_cm", ">=", 175, 3), hard("h", "accepts_pets", "==", True)])
    vectors = {"m1": uv([1, 0, 0], [0.8, 0.6, 0]), "w1": uv([1, 0, 0], [0.6, 0, 0.8])}
    [c] = MatchEngine(D, SMALL, vectors=vectors).candidates([w, m], AS_OF)
    assert (c.a_id, c.b_id) == ("m1", "w1")
    # 参考分布只有两个值：cos(m.want, w.self) = 0.8，cos(w.want, m.self) = 0.6
    assert c.semantic == pytest.approx((0.75, 0.25))
    assert c.structural == pytest.approx((0.5, 0.6))           # 男方：本科对硕士差一级；女方：173 对 175
    assert c.a_to_b == pytest.approx(0.7 * 0.5 + 0.3 * 0.75)
    assert c.b_to_a == pytest.approx((0.7 * 0.6 + 0.3 * 0.25) * 0.9)     # 一个未知硬条件
    assert c.mutual == pytest.approx(math.sqrt(0.575 * 0.4455))
    assert c.filter.a_to_b.results[0].pref_id == "q" and c.filter.b_to_a.results[0].pref_id == "p"
    assert (c.llm_score, c.ranking) == (None, None)
    sp = c.as_scored_pair()
    assert (sp.a_id, sp.b_id, sp.mutual, sp.a_to_b, sp.b_to_a) == (c.a_id, c.b_id, c.mutual, c.a_to_b, c.b_to_a)


def test_pending_lists_who_must_be_asked():
    w = woman("w1", preferences=[hard("h", "accepts_pets", "==", True)])
    [c] = MatchEngine(D, SMALL).candidates([w, man("m1")], AS_OF)
    assert dict(c.pending) == {"m1": ("accepts_pets",), "w1": ()}


def test_without_vectors_semantic_is_none_and_name_is_A():
    e = MatchEngine(D, SMALL)
    assert e.name == "engine-A"
    [c] = e.candidates([picky_woman("w1"), man_with_mutual("m1", 0.8)], AS_OF)
    assert c.semantic == (None, None)
    assert c.mutual == pytest.approx(0.8)
    assert MatchEngine(D, SMALL, vectors={}).name == "engine-B"


def test_user_without_vector_is_still_matched():
    pool = [picky_woman("w1"), man_with_mutual("m1", 0.8), man_with_mutual("m2", 0.7)]
    vectors = {"m1": uv([1, 0], [0, 1]), "m2": uv([0, 1], [1, 0])}       # w1 还没有向量
    cands = by_pair(MatchEngine(D, SMALL, vectors=vectors).candidates(pool, AS_OF))
    assert set(cands) == {("m1", "w1"), ("m2", "w1")}
    c = cands[("m1", "w1")]
    assert c.semantic == (None, None)
    assert (c.a_to_b, c.b_to_a, c.mutual) == pytest.approx((0.8, 0.8, 0.8))


def test_invalid_profile_is_excluded():
    bad = woman("w2", preferences=[{"id": "p", "field": "height_cm", "op": ">=", "value": 170, "strength": "soft"}])
    pool = [picky_woman("w1"), bad, man_with_mutual("m1", 0.9)]
    e = MatchEngine(D, SMALL)
    assert [(c.a_id, c.b_id) for c in e.candidates(pool, AS_OF)] == [("m1", "w1")]
    assert all("w2" not in (p.a_id, p.b_id) for p in e.assign(pool, AS_OF))


def test_excluded_pairs_do_not_appear():
    pool = [picky_woman("w1")] + [man_with_mutual(f"m{i}", 0.9) for i in range(1, 5)]
    ctx = MatchContext(
        active_pairs=frozenset({("m1", "w1")}), active_counts={"m1": 1, "w1": 1},
        blocked=frozenset({("m2", "w1")}),
        history={("m3", "w1"): PairHistory(times_paired=1, last_ended=AS_OF - timedelta(days=10))},
    )
    e = MatchEngine(D, SMALL, context=ctx)
    assert [(c.a_id, c.b_id) for c in e.candidates(pool, AS_OF)] == [("m4", "w1")]
    assert [(p.a_id, p.b_id) for p in e.assign(pool, AS_OF)] == [("m4", "w1")]


def test_hard_filter_failure_is_excluded():
    w = woman("w1", preferences=[hard("h", "height_cm", ">=", 180)])
    assert MatchEngine(D, SMALL).candidates([w, man("m1")], AS_OF) == []


def test_threshold_applies_to_unadjusted_mutual():
    # mutual 0.65、可靠度 0.5：仍被分配（ranking 0.325）；mutual 0.55、可靠度 1.0：不分配
    pool = [picky_woman("w1"), man_with_mutual("m1", 0.65)]
    e = MatchEngine(D, SMALL, context=MatchContext(reliability={"m1": 0.5}))
    [c] = e.assign_candidates(pool, AS_OF)
    assert c.mutual == pytest.approx(0.65) and c.ranking == pytest.approx(0.325)
    pool = [picky_woman("w1"), man_with_mutual("m1", 0.55)]
    assert MatchEngine(D, SMALL).assign_candidates(pool, AS_OF) == []
    assert MatchEngine(D, SMALL.model_copy(update={"min_mutual_score": 0.5})).assign_candidates(pool, AS_OF)


def test_ranking_orders_assignment():
    # 名额只剩 1 的用户有两个候选：mutual 0.8 但对方可靠度 0.5（ranking 0.4），mutual 0.7 可靠度 1.0（ranking 0.7）→ 选后者
    pool = [picky_woman("w1"), man_with_mutual("m1", 0.8), man_with_mutual("m2", 0.7)]
    ctx = MatchContext(active_counts={"w1": 2}, reliability={"m1": 0.5})
    [c] = MatchEngine(D, SMALL, context=ctx).assign_candidates(pool, AS_OF)
    assert (c.a_id, c.b_id) == ("m2", "w1")
    assert c.ranking == pytest.approx(0.7)
    # 没有可靠度的差别时，mutual 高的先成立
    [c] = MatchEngine(D, SMALL, context=MatchContext(active_counts={"w1": 2})).assign_candidates(pool, AS_OF)
    assert (c.a_id, c.b_id) == ("m1", "w1")


def test_assignment_is_sorted_by_ranking_with_id_tiebreak():
    pool = [picky_woman("w1"), man_with_mutual("m2", 0.8), man_with_mutual("m1", 0.8), man_with_mutual("m3", 0.9)]
    got = MatchEngine(D, SMALL).assign_candidates(pool, AS_OF)
    assert [(c.a_id, c.b_id) for c in got] == [("m3", "w1"), ("m1", "w1"), ("m2", "w1")]


def test_wait_bonus_uses_max_of_both():
    pool = [picky_woman("w1"), man_with_mutual("m1", 0.8)]
    ctx = MatchContext(waiting_days={"w1": 0, "m1": 20})
    [c] = MatchEngine(D, SMALL, context=ctx).assign_candidates(pool, AS_OF)
    assert c.ranking == pytest.approx(0.9)


def test_capacity_counts_existing_active_matches():
    men = [man_with_mutual(f"m{i}", 0.9) for i in range(1, 5)]
    pool = [picky_woman("w1"), picky_woman("w2")] + men
    ctx = MatchContext(active_counts={"w1": 2})
    got = MatchEngine(D, SMALL, context=ctx).assign(pool, AS_OF)
    counts = {u: sum(u in (p.a_id, p.b_id) for p in got) for u in ("w1", "w2")}
    assert counts == {"w1": 1, "w2": 3}
    assert all(sum(m.user_id in (p.a_id, p.b_id) for p in got) <= 3 for m in men)


def test_assign_empty_when_pool_not_ready():
    pool = [picky_woman("w1"), man_with_mutual("m1", 0.9)]
    e = MatchEngine(D, Params())          # min_pool_per_gender 默认 100
    assert e.assign_candidates(pool, AS_OF) == [] and e.assign(pool, AS_OF) == []
    assert len(e.candidates(pool, AS_OF)) == 1


def test_deterministic_and_order_independent():
    pool = list(_pool("launch")); e = MatchEngine(D, Params(), vectors=_fake_vectors())
    first = e.assign_candidates(pool, AS_OF)
    assert first and all(isinstance(c, MatchCandidate) and c.ranking is not None for c in first)
    # 同一个引擎再调用会命中缓存，测不出计算是否与顺序有关，所以用新引擎跑倒序的池子
    assert first == MatchEngine(D, Params(), vectors=_fake_vectors()).assign_candidates(list(reversed(pool)), AS_OF)
    assert first == MatchEngine(D, Params(), vectors=_fake_vectors()).assign_candidates(pool, AS_OF)
    cands = e.candidates(pool, AS_OF)
    assert [(c.a_id, c.b_id) for c in cands] == sorted((c.a_id, c.b_id) for c in cands)


def test_with_params_shares_work_but_uses_new_params():
    pool = list(_pool("launch"))
    base = MatchEngine(D, Params(), vectors=_fake_vectors())
    other = base.with_params(Params(alpha=0.5, min_mutual_score=0.4))
    fresh = MatchEngine(D, Params(alpha=0.5, min_mutual_score=0.4), vectors=_fake_vectors())
    base.candidates(pool, AS_OF)
    assert other.candidates(pool, AS_OF) == fresh.candidates(pool, AS_OF)
    assert other.assign_candidates(pool, AS_OF) == fresh.assign_candidates(pool, AS_OF)
    assert other.candidates(pool, AS_OF) != base.candidates(pool, AS_OF)


def test_cache_sees_profile_changes():
    w = picky_woman("w1"); m = man_with_mutual("m1", 0.9)
    e = MatchEngine(D, SMALL)
    assert len(e.candidates([w, m], AS_OF)) == 1
    w.preferences.append(Preference(**hard("h", "height_cm", ">=", 180), confirmed=True))   # 原地修改档案
    assert e.candidates([w, m], AS_OF) == []


def test_implements_matcher_protocol_with_bench_run():
    pool = list(_pool("launch"))
    report = run(pool, MatchEngine(D, Params()), {}, D, AS_OF)
    assert report.matcher == "engine-A"
    assert report.metrics["hard_violations"] == 0
    assert report.metrics["assigned_pairs"] > 0 and report.metrics["coverage"] > 0
