"""审查补充的对照测试：缓存、with_params、顺序无关、原地修改档案，以及按 PRD 9.2 独立重写的参照实现。

这些测试不复用引擎内部的计算函数（scoring、semantic、context），只复用阶段一已验收的
hard_filter、fact_state、validate_profile，用来发现引擎实现与 PRD 的偏差。
"""

import copy
import math
import random
from datetime import timedelta
from functools import lru_cache

import pytest

from matchmaker.dictionary import FieldType
from matchmaker.evaluate import fact_state, hard_filter
from matchmaker.matching.context import MatchContext, PairHistory
from matchmaker.matching.engine import MatchEngine
from matchmaker.matching.semantic import UserVectors
from matchmaker.params import Params
from matchmaker.profile import Preference, validate_profile
from matchmaker.synth import load_pool
from tests.matching_helpers import AS_OF, D, POOLS_DIR, hard, man, soft, woman


@lru_cache(maxsize=None)
def _launch():
    return tuple(load_pool(POOLS_DIR / "launch.json"))


def _random_inputs(seed: int, pool, dim: int = 4, vector_share: float = 0.9):
    """随机向量（约 10% 的用户没有向量）和随机上下文；只取决于 seed。"""
    rng = random.Random(seed)
    ids = sorted(p.user_id for p in pool)
    vectors = {u: UserVectors(tuple(rng.gauss(0, 1) for _ in range(dim)), tuple(rng.gauss(0, 1) for _ in range(dim)))
               for u in ids if rng.random() < vector_share}

    def pick():
        return tuple(sorted(rng.sample(ids, 2)))

    ctx = MatchContext(
        active_counts={u: rng.randint(0, 3) for u in rng.sample(ids, 40)},
        active_pairs=frozenset(pick() for _ in range(50)),
        blocked=frozenset(pick() for _ in range(50)),
        history={pick(): PairHistory(rng.randint(0, 3), AS_OF - timedelta(days=rng.randint(0, 60)))
                 for _ in range(200)},
        reliability={u: rng.uniform(0.2, 1.2) for u in rng.sample(ids, 60)},
        waiting_days={u: rng.randint(-3, 20) for u in rng.sample(ids, 60)},
    )
    return vectors, ctx


def _snapshot(engine, pool):
    cands = [(c.a_id, c.b_id, c.mutual, c.a_to_b, c.b_to_a, c.structural, c.semantic, dict(c.pending))
             for c in engine.candidates(pool, AS_OF)]
    assigned = [(c.a_id, c.b_id, c.ranking) for c in engine.assign_candidates(pool, AS_OF)]
    return cands, assigned


BASE = Params(min_pool_per_gender=50)


# ---------------------------------------------------------------- 顺序无关、a_id < b_id

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_shuffled_pool_gives_identical_scores_and_assignment_in_a_fresh_engine(seed):
    # 同一个引擎第二次调用会命中缓存，测不出计算本身是否与顺序有关，所以每次都新建引擎
    pool = list(_launch())
    vectors, ctx = _random_inputs(seed, pool)
    expected = _snapshot(MatchEngine(D, BASE, vectors=vectors, context=ctx), pool)
    assert expected[1]
    shuffled = list(pool)
    random.Random(seed).shuffle(shuffled)
    assert _snapshot(MatchEngine(D, BASE, vectors=vectors, context=ctx), shuffled) == expected
    assert _snapshot(MatchEngine(D, BASE, vectors=vectors, context=ctx), list(reversed(pool))) == expected


@pytest.mark.parametrize("name", ["loose", "tight", "launch"])
def test_scored_and_assigned_pairs_always_have_a_id_before_b_id(name):
    pool = load_pool(POOLS_DIR / f"{name}.json")
    e = MatchEngine(D, Params())
    for pairs in (e.score_pairs(pool, AS_OF), e.assign(pool, AS_OF)):
        assert all(p.a_id < p.b_id for p in pairs)


# ---------------------------------------------------------------- 缓存

PARAM_CHANGES = {
    "alpha": 0.5, "min_mutual_score": 0.4, "unknown_hard_penalty": 0.3, "unknown_hard_penalty_floor": 0.8,
    "wait_bonus_per_day": 0.05, "wait_bonus_cap": 0.3, "reliability_min": 0.2, "reliability_initial": 0.7,
    "max_active_matches": 1, "rematch_cooldown_days": 3, "max_pairings_per_pair": 1,
    "declined_soft_satisfaction": 0.9, "unknown_soft_satisfaction": 0.1, "ordered_enum_near_satisfaction": 0.9,
    "semantic_reference_max_samples": 500, "min_pool_per_gender": 200,
}


@pytest.mark.parametrize("field, value", sorted(PARAM_CHANGES.items()))
def test_with_params_equals_a_fresh_engine_for_every_parameter(field, value):
    pool = list(_launch())
    vectors, ctx = _random_inputs(7, pool)
    base = MatchEngine(D, BASE, vectors=vectors, context=ctx)
    before = _snapshot(base, pool)                          # 先填满共享的缓存
    changed = BASE.model_copy(update={field: value})
    assert _snapshot(base.with_params(changed), pool) == _snapshot(
        MatchEngine(D, changed, vectors=vectors, context=ctx), pool)
    assert _snapshot(base, pool) == before                  # 派生引擎不会改动原引擎的结果


def _small_pool():
    w = woman("w1", preferences=[soft("p", "height_cm", ">=", 175, 3)])
    men = [man(f"m{i}", facts={"height_cm": 170 + i}) for i in range(1, 5)]
    return [w, *men]


@pytest.mark.parametrize("change", ["pause", "fact", "preference", "make_invalid", "unconfirm_gender"])
def test_cache_recomputes_after_in_place_profile_change(change):
    params = Params(min_pool_per_gender=1)
    pool = _small_pool()
    e = MatchEngine(D, params)
    before = _snapshot(e, pool)
    m = pool[2]
    if change == "pause":
        m.status = "paused"
    elif change == "fact":
        m.facts["height_cm"].value = 190
    elif change == "preference":
        pool[0].preferences.append(Preference(**hard("h", "height_cm", ">=", 173), confirmed=True))
    elif change == "make_invalid":
        m.preferences.append(Preference(id="bad", field="height_cm", op=">=", value=170, strength="soft",
                                        confirmed=True))             # 软偏好缺权重 → 格式校验不通过
    else:
        m.facts["gender"].confirmed = False
    after = _snapshot(e, pool)
    assert after != before
    assert after == _snapshot(MatchEngine(D, params), copy.deepcopy(pool))


def test_engine_ignores_context_entries_for_users_not_in_pool():
    pool = _small_pool()
    params = Params(min_pool_per_gender=1)
    ghost = MatchContext(
        active_counts={"ghost": 3}, active_pairs=frozenset({("ghost", "w1")}), blocked=frozenset({("ghost", "m1")}),
        history={("ghost", "w1"): PairHistory(times_paired=5, last_ended=AS_OF)},
        reliability={"ghost": 0.1}, waiting_days={"ghost": 50},
    )
    assert _snapshot(MatchEngine(D, params, context=ghost), pool) == _snapshot(MatchEngine(D, params), pool)


# ---------------------------------------------------------------- 按 PRD 9.2 独立重写的参照实现

def _ref_satisfaction(result, other, p):
    if result.strength != "soft":
        return None
    c = result.condition
    fd = D.fields[c.field]
    st = fact_state(other, c.field, D, AS_OF)
    if st.kind == "declined":
        return p.declined_soft_satisfaction
    if st.kind == "unknown":
        return p.unknown_soft_satisfaction
    v, t, op = st.value, c.value, c.op
    if fd.type is FieldType.TAGS:
        return len(set(t) & set(v)) / len(set(t))
    if fd.type is FieldType.NUMBER:
        if op == "!=":
            return float(v != t)
        lo, hi = tuple(t) if op == "between" else {"<=": (-math.inf, t), ">=": (t, math.inf), "==": (t, t)}[op]
        if lo <= v <= hi:
            return 1.0
        bound = lo if v < lo else hi
        if fd.tolerance is not None:
            tol = fd.tolerance
        elif fd.tolerance_ratio is not None:
            tol = fd.tolerance_ratio * abs(bound)
        else:
            tol = 0
        return max(0.0, 1 - abs(v - bound) / tol) if tol else 0.0
    if fd.type is FieldType.ORDERED_ENUM and op in ("<=", ">="):
        gap = D.option_rank(c.field, t) - D.option_rank(c.field, v)
        gap = gap if op == ">=" else -gap
        return 1.0 if gap <= 0 else (p.ordered_enum_near_satisfaction if gap == 1 else 0.0)
    ok = {"==": lambda: v == t, "!=": lambda: v != t, "in": lambda: v in t, "not_in": lambda: v not in t}[op]()
    return float(ok)


def _ref_gender(profile):
    f = profile.facts.get("gender")
    return f.value if f is not None and f.status == "known" and f.confirmed else None


def _reference(pool, vectors, ctx, p):
    """PRD 9.2 第 0 到 7 步的直白实现（没有缓存、没有优化）。返回 ({(a, b): 双向分}, [分配的 (a, b)])。"""
    valid = sorted((x for x in pool if not validate_profile(x, D, AS_OF)), key=lambda x: x.user_id)

    def opposite(a, b):
        return a.status == b.status == "in_pool" and {_ref_gender(a), _ref_gender(b)} == {"male", "female"}

    def cos(u, v):
        nu, nv = math.sqrt(sum(x * x for x in u)), math.sqrt(sum(x * x for x in v))
        return 0.0 if nu == 0 or nv == 0 else sum(x * y for x, y in zip(u, v)) / (nu * nv)

    ref = sorted(round(cos(vectors[o.user_id].want_vec, vectors[t.user_id].self_vec), 9)
                 for o in valid for t in valid
                 if o.user_id != t.user_id and o.user_id in vectors and t.user_id in vectors and opposite(o, t))

    def semantic(o, t):
        if o not in vectors or t not in vectors:
            return None
        r = round(cos(vectors[o].want_vec, vectors[t].self_vec), 9)
        return (sum(x < r for x in ref) + 0.5 * sum(x == r for x in ref)) / len(ref) if ref else 0.5

    def slots(u):
        return p.max_active_matches - ctx.active_counts.get(u, 0)

    mutual = {}
    for i, a in enumerate(valid):
        for b in valid[i + 1:]:
            key = (a.user_id, b.user_id)
            h = ctx.history.get(key)
            if (not opposite(a, b) or key in ctx.active_pairs or key in ctx.blocked
                    or (h and (h.times_paired >= p.max_pairings_per_pair
                               or (h.last_ended and (AS_OF - h.last_ended).days < p.rematch_cooldown_days)))
                    or slots(a.user_id) <= 0 or slots(b.user_id) <= 0):
                continue
            f = hard_filter(a, b, D, AS_OF)
            if not f.passed:
                continue
            scores = []
            for d, owner, other in ((f.a_to_b, a, b), (f.b_to_a, b, a)):
                pairs = [(r.weight, _ref_satisfaction(r, other, p)) for r in d.results]
                pairs = [(w, s) for w, s in pairs if s is not None]
                structural = sum(w * s for w, s in pairs) / sum(w for w, _ in pairs) if pairs else 1.0
                sem = semantic(owner.user_id, other.user_id)
                base = structural if sem is None else p.alpha * structural + (1 - p.alpha) * sem
                scores.append(base * max(p.unknown_hard_penalty_floor, 1 - p.unknown_hard_penalty * d.unknown_hard_count))
            mutual[key] = math.sqrt(scores[0] * scores[1])

    in_pool = [x for x in valid if x.status == "in_pool"]
    if min(sum(_ref_gender(x) == g for x in in_pool) for g in ("male", "female")) < p.min_pool_per_gender:
        return mutual, []

    def rel(u):
        return min(1.0, max(p.reliability_min, ctx.reliability.get(u, p.reliability_initial)))

    def bonus(u):
        return min(p.wait_bonus_cap, max(0, ctx.waiting_days.get(u, 0)) * p.wait_bonus_per_day)

    ranked = sorted(((m * min(rel(a), rel(b)) + max(bonus(a), bonus(b)), a, b)
                     for (a, b), m in mutual.items() if round(m, 9) >= round(p.min_mutual_score, 9)),
                    key=lambda x: (-round(x[0], 9), x[1], x[2]))
    used: dict[str, int] = {}
    assigned = []
    for _, a, b in ranked:
        if slots(a) - used.get(a, 0) > 0 and slots(b) - used.get(b, 0) > 0:
            assigned.append((a, b))
            used[a] = used.get(a, 0) + 1
            used[b] = used.get(b, 0) + 1
    return mutual, assigned


@pytest.mark.parametrize("seed, alpha, threshold, with_vectors", [
    (11, 0.7, 0.6, False), (12, 0.5, 0.5, True), (13, 1.0, 0.4, True),
])
def test_engine_matches_independent_reference_implementation(seed, alpha, threshold, with_vectors):
    pool = list(_launch())
    vectors, ctx = _random_inputs(seed, pool)
    p = Params(alpha=alpha, min_mutual_score=threshold, min_pool_per_gender=50)
    e = MatchEngine(D, p, vectors=vectors if with_vectors else None, context=ctx)
    mutual, assigned = _reference(pool, vectors if with_vectors else {}, ctx, p)
    got = {(c.a_id, c.b_id): c.mutual for c in e.candidates(pool, AS_OF)}
    assert set(got) == set(mutual)
    assert all(got[k] == pytest.approx(mutual[k], abs=1e-12) for k in got)
    assert [(c.a_id, c.b_id) for c in e.assign_candidates(pool, AS_OF)] == assigned
    assert assigned


# ---------------------------------------------------------------- 审查后负责人要求修的疑点

def test_caller_cannot_modify_pending_in_cached_candidates():
    pool = [woman("w1", preferences=[hard("h", "accepts_pets", "==", True)]), man("m1")]
    e = MatchEngine(D, Params(min_pool_per_gender=1))
    [c] = e.candidates(pool, AS_OF)
    with pytest.raises(TypeError):
        c.pending["m1"] = ("被调用方改掉",)
    [assigned] = e.assign_candidates(pool, AS_OF)
    with pytest.raises(TypeError):
        assigned.pending["w1"] = ("被调用方改掉",)
    [again] = e.candidates(pool, AS_OF)
    assert dict(again.pending) == {"m1": ("accepts_pets",), "w1": ()}


def test_params_cannot_be_modified_in_place_after_engine_caches_results():
    # 原地改参数会让引擎命中按旧参数算出的缓存；参数不可变，换参数只能 model_copy 或 with_params
    p = Params(min_pool_per_gender=1)
    e = MatchEngine(D, p)
    e.candidates(_small_pool(), AS_OF)
    with pytest.raises(ValueError):          # pydantic ValidationError 是 ValueError 的子类
        e.params.alpha = 0.1
    assert e.params.alpha == 0.7
    assert p.model_copy(update={"alpha": 0.1}).alpha == 0.1
