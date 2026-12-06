import json
import math
import statistics
import subprocess
import sys
from datetime import date
from collections import Counter
from functools import lru_cache

from matchmaker.dictionary import load_dictionary
from matchmaker.evaluate import hard_filter
from matchmaker.profile import pool_entry_gaps, validate_profile
from matchmaker.synth import generate_pool, load_pool, save_pool

AS_OF = date(2026, 12, 6)
D = load_dictionary()


@lru_cache(maxsize=None)
def _pool(n, seed):
    return tuple(generate_pool(n, seed, D, AS_OF))


def test_deterministic():
    assert generate_pool(50, 1, D, AS_OF) == generate_pool(50, 1, D, AS_OF)
    assert generate_pool(50, 1, D, AS_OF) != generate_pool(50, 2, D, AS_OF)


def test_every_profile_is_valid_and_pool_ready():
    for p in _pool(400, 7):
        assert validate_profile(p, D, AS_OF) == []
        assert pool_entry_gaps(p, D, photo_count=1) == []
        assert p.status == "in_pool"


def test_user_ids_are_sequential():
    assert [p.user_id for p in _pool(400, 7)[:3]] == ["s0001", "s0002", "s0003"]
    assert len({p.user_id for p in _pool(400, 7)}) == 400


def test_population_shape():
    pool = _pool(400, 7)
    males = sum(p.facts["gender"].value == "male" for p in pool)
    assert 160 <= males <= 240
    assert all(22 <= AS_OF.year - p.facts["birth_year"].value <= 45 for p in pool)
    assert sum(bool(p.rules) for p in pool) >= 40
    assert sum(any(f.status == "declined" for f in p.facts.values()) for p in pool) >= 20
    assert sum("accepts_pets" not in p.facts for p in pool) >= 100
    assert all(1 <= sum(x.strength == "hard" for x in p.preferences) <= 4 for p in pool)


def test_distribution_details():
    pool = _pool(400, 7)
    n = len(pool)
    ages = [AS_OF.year - p.facts["birth_year"].value for p in pool]
    assert sum(26 <= a <= 34 for a in ages) / n >= 0.55          # 集中在 26 到 34
    edu = [p.facts["education"].value for p in pool]
    assert 0.40 <= edu.count("bachelor") / n <= 0.60 and 0.20 <= edu.count("master") / n <= 0.40
    incomes = [p.facts["income_wan"].value for p in pool if p.facts["income_wan"].status == "known"]
    assert 18 <= statistics.median(incomes) <= 35
    assets = [p.facts["assets_wan"].value for p in pool if p.facts["assets_wan"].status == "known"]
    assert 0.01 <= sum(a >= 1000 for a in assets) / len(assets) <= 0.07
    for key in ("weight_kg", "income_wan", "assets_wan"):
        declined = sum(p.facts[key].status == "declined" for p in pool) / n
        assert 0.05 <= declined <= 0.16, key
    optional = [k for k, f in D.fields.items()
                if not f.required_for_pool and not f.ask_at_intake and not f.derived_from]
    for key in optional:
        missing = sum(key not in p.facts for p in pool) / n
        assert 0.22 <= missing <= 0.68, (key, missing)
    assert all(sum(x.strength == "soft" for x in p.preferences) <= 5 for p in pool)
    assert 0.10 <= sum(bool(p.rules) for p in pool) / n <= 0.22
    assert all(p.texts.self_description and p.texts.ideal_partner for p in pool)


def test_income_rises_with_age_and_education():
    pool = _pool(400, 7)
    known = [p for p in pool if p.facts["income_wan"].status == "known"]

    def med(ps): return statistics.median(p.facts["income_wan"].value for p in ps)
    young = [p for p in known if AS_OF.year - p.facts["birth_year"].value <= 27]
    older = [p for p in known if AS_OF.year - p.facts["birth_year"].value >= 35]
    low_edu = [p for p in known if p.facts["education"].value in ("high_school_or_below", "associate", "bachelor")]
    high_edu = [p for p in known if p.facts["education"].value in ("master", "doctorate")]
    assert med(older) > med(young) and med(high_edu) > med(low_edu)


def test_women_height_floor_not_below_own_height():
    for p in _pool(400, 7):
        if p.facts["gender"].value != "female":
            continue
        for pref in p.preferences:
            if pref.field == "height_cm" and pref.op.value == ">=":
                assert pref.value >= p.facts["height_cm"].value


def test_age_preferences_are_around_own_age():
    for p in _pool(400, 7):
        age = AS_OF.year - p.facts["birth_year"].value
        for pref in p.preferences:
            if pref.field == "age" and pref.op.value == "between":
                lo, hi = pref.value
                assert lo <= age + 3 and hi >= age - 3, (p.user_id, age, pref.value)


def test_pool_is_matchable():
    pool = _pool(400, 7)
    # 至少 70% 的用户存在至少一个双向通过 hard_filter 的异性
    males = [p for p in pool if p.facts["gender"].value == "male"]
    females = [p for p in pool if p.facts["gender"].value == "female"]
    has_match: set[str] = set()
    for f in females:
        for m in males:
            if f.user_id in has_match and m.user_id in has_match:
                continue
            if hard_filter(f, m, D, AS_OF).passed:
                has_match.update((f.user_id, m.user_id))
    assert len(has_match) / len(pool) >= 0.70


def test_save_and_load_roundtrip(tmp_path):
    pool = generate_pool(30, 5, D, AS_OF)
    path = tmp_path / "sub" / "pool.json"
    save_pool(pool, path)
    assert load_pool(path) == pool
    assert isinstance(json.loads(path.read_text(encoding="utf-8")), list)


def test_cli_writes_pool(tmp_path):
    out = tmp_path / "pool.json"
    subprocess.run([sys.executable, "-m", "matchmaker.synth", "--n", "20", "--seed", "3",
                    "--as-of", "2026-12-06", "--out", str(out)], check=True, capture_output=True)
    assert load_pool(out) == generate_pool(20, 3, D, AS_OF)


# ---------------------------------------------------------------- 三种池子与隐藏特征（PRD 13.2）

import random
import re
from pathlib import Path

import pytest

from matchmaker.bench.matching import candidate_stats
from matchmaker.profile import Profile
from matchmaker.synth import (
    POOLS_DIR,
    SYNTH_CONFIG_DIR,
    TRAIT_DIMS,
    describe_traits,
    generate_pool_with_traits,
    load_text_bank,
    load_traits,
    save_traits,
    trait_level,
    traits_path_for,
)

SEED = 20261206
POOLS = {                      # 池名 → (人数, 分布配置)
    "loose": (400, "loose.yaml"),
    "tight": (400, "tight.yaml"),
    "launch": (200, "tight.yaml"),
}
BANK = load_text_bank(SYNTH_CONFIG_DIR / "texts.yaml")
REPO = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=None)
def _named(name):
    n, config = POOLS[name]
    pool, traits = generate_pool_with_traits(n, SEED, D, AS_OF, config_path=SYNTH_CONFIG_DIR / config)
    return tuple(pool), traits


def test_old_pool_file_removed():
    assert not (REPO / "benchmarks" / "matching" / "pool.json").exists()


@pytest.mark.parametrize("name", list(POOLS))
def test_committed_pool_equals_regeneration(name):
    pool, traits = _named(name)
    path = POOLS_DIR / f"{name}.json"
    assert load_pool(path) == list(pool)
    assert traits_path_for(path) == POOLS_DIR / f"{name}.traits.json"
    assert load_traits(traits_path_for(path)) == traits


@pytest.mark.parametrize("name", list(POOLS))
def test_named_pool_is_valid(name):
    pool, traits = _named(name)
    n = POOLS[name][0]
    assert len(pool) == n
    assert [p.user_id for p in pool] == [f"s{i:04d}" for i in range(1, n + 1)]
    for p in pool:
        assert validate_profile(p, D, AS_OF) == []
        assert pool_entry_gaps(p, D, photo_count=1) == []
        assert p.status == "in_pool"
        assert 1 <= sum(x.strength == "hard" for x in p.preferences) <= 4
        assert p.texts.self_description and p.texts.ideal_partner
    males = [p for p in pool if p.facts["gender"].value == "male"]
    females = [p for p in pool if p.facts["gender"].value == "female"]
    has_match: set[str] = set()
    for f in females:
        for m in males:
            if f.user_id in has_match and m.user_id in has_match:
                continue
            if hard_filter(f, m, D, AS_OF).passed:
                has_match.update((f.user_id, m.user_id))
    assert len(has_match) / len(pool) >= 0.70


def test_launch_pool_is_100_each():
    pool, _ = _named("launch")
    genders = [p.facts["gender"].value for p in pool]
    assert genders.count("male") == 100 and genders.count("female") == 100


def test_tight_pool_targets():
    pool, _ = _named("tight")
    assert all(2 <= sum(x.strength == "hard" for x in p.preferences) <= 4 for p in pool)
    stats = candidate_stats(list(pool), D, AS_OF)
    assert 15 <= stats["candidates_median"] <= 25, stats
    assert stats["unknown_hard_pair_share"] >= 0.30, stats


def test_loose_pool_is_looser_than_tight():
    loose = candidate_stats(list(_named("loose")[0]), D, AS_OF)
    tight = candidate_stats(list(_named("tight")[0]), D, AS_OF)
    assert loose["candidates_median"] > 2 * tight["candidates_median"]


# ---------------------------------------------------------------- 隐藏特征

@pytest.mark.parametrize("name", list(POOLS))
def test_traits_shape(name):
    pool, traits = _named(name)
    assert set(traits) == {p.user_id for p in pool}
    for t in traits.values():
        assert set(t) == {"self", "wanted"}
        for part in t.values():
            assert set(part) == set(TRAIT_DIMS)
            assert all(-1.0 <= v <= 1.0 for v in part.values())


def test_traits_not_in_profile():
    pool, _ = _named("tight")
    dumped = json.dumps([p.model_dump(mode="json") for p in pool], ensure_ascii=False)
    assert "traits" not in dumped and "wanted" not in dumped
    assert not any(k in Profile.model_fields for k in ("traits", "hidden_traits"))


def test_traits_have_similar_and_complementary_dimensions():
    _, traits = _named("loose")
    own = {d: [t["self"][d] for t in traits.values()] for d in TRAIT_DIMS}
    wanted = {d: [t["wanted"][d] for t in traits.values()] for d in TRAIT_DIMS}
    corr = {d: statistics.correlation(own[d], wanted[d]) for d in TRAIT_DIMS}
    assert any(c > 0.3 for c in corr.values()) and any(c < -0.15 for c in corr.values()), corr
    assert all(abs(c) < 0.95 for c in corr.values()), corr          # 有个体差异，不是确定的函数
    for d in TRAIT_DIMS:
        assert statistics.pstdev(own[d]) > 0.3


def test_trait_levels():
    assert trait_level(-0.9) == "very_low" and trait_level(-0.3) == "low"
    assert trait_level(0.0) is None and trait_level(0.14) is None
    assert trait_level(0.3) == "high" and trait_level(0.5) == "very_high"


def test_text_bank_phrasings_are_distinct():
    for part in ("self", "wanted"):
        assert set(BANK[part]) == set(TRAIT_DIMS)
        phrases = [(d, lv, s) for d, levels in BANK[part].items() for lv, items in levels.items() for s in items]
        for d, levels in BANK[part].items():
            assert set(levels) == {"very_low", "low", "high", "very_high"}
            assert all(len(items) >= 3 for items in levels.values())
        for d1, l1, s1 in phrases:
            for d2, l2, s2 in phrases:
                if (d1, l1, s1) != (d2, l2, s2):
                    assert s1 not in s2, (s1, s2)
        for _, _, s in phrases:
            assert not any(label in s for label in TRAIT_DIMS.values()), s


def _found(text, part):
    """文字里出现的短语 → [(维度, 档)]。"""
    return [(d, lv) for d, levels in BANK[part].items() for lv, items in levels.items() for s in items if s in text]


@pytest.mark.parametrize("name", list(POOLS))
def test_texts_match_own_traits(name):
    pool, traits = _named(name)
    for p in pool:
        t = traits[p.user_id]
        for part, text in (("self", p.texts.self_description), ("wanted", p.texts.ideal_partner)):
            found = _found(text, part)
            strong = [d for d in TRAIT_DIMS if trait_level(t[part][d]) is not None]
            assert len(found) >= min(2, len(strong)), (p.user_id, part, text)
            for d, lv in found:
                assert trait_level(t[part][d]) == lv, (p.user_id, part, d, t[part][d], lv)
            assert len({d for d, _ in found}) == len(found)        # 每个维度最多写一次


def test_describe_traits_is_repeatable_and_tracks_traits():
    high = {d: 0.9 for d in TRAIT_DIMS}
    low = {d: -0.9 for d in TRAIT_DIMS}
    for part in ("self", "wanted"):
        a = describe_traits(high, BANK[part], random.Random(1), 4)
        assert a == describe_traits(high, BANK[part], random.Random(1), 4)
        b = describe_traits(low, BANK[part], random.Random(1), 4)
        assert len(a) == len(b) == 4 and not set(a) & set(b)
        assert all(lv == "very_high" for _, lv in _found("".join(a), part))
        assert all(lv == "very_low" for _, lv in _found("".join(b), part))
    # 取 |取值| 最大的几个维度，|取值| < 0.15 的不写
    mixed = {d: 0.0 for d in TRAIT_DIMS} | {"planning": 0.8, "family": -0.6, "adventure": 0.2}
    picked = _found("".join(describe_traits(mixed, BANK["self"], random.Random(2), 4)), "self")
    assert sorted(picked) == sorted([("planning", "very_high"), ("family", "very_low"), ("adventure", "high")])
    two = _found("".join(describe_traits(mixed, BANK["self"], random.Random(2), 2)), "self")
    assert sorted(two) == sorted([("planning", "very_high"), ("family", "very_low")])


@pytest.mark.parametrize("name", ["loose", "tight"])
def test_texts_vary_across_pool(name):
    pool, _ = _named(name)
    n = len(pool)
    assert len({p.texts.self_description for p in pool}) >= 0.98 * n
    assert len({p.texts.ideal_partner for p in pool}) >= 0.90 * n
    # 去掉职业、住址、兴趣和关系目标之后，只看性格部分也几乎不重复
    personality = Counter(tuple(sorted(_found(p.texts.self_description, "self"))) for p in pool)
    assert personality.most_common(1)[0][1] <= 0.03 * n
    phrase_use = Counter(s for p in pool for levels in BANK["self"].values() for items in levels.values()
                         for s in items if s in p.texts.self_description)
    assert phrase_use.most_common(1)[0][1] <= 0.12 * n


def test_generate_pool_still_returns_profiles_only():
    pool = generate_pool(20, 3, D, AS_OF)
    assert all(isinstance(p, Profile) for p in pool)
    assert pool == generate_pool_with_traits(20, 3, D, AS_OF)[0]
    assert generate_pool_with_traits(20, 3, D, AS_OF) == generate_pool_with_traits(20, 3, D, AS_OF)


def test_save_and_load_traits(tmp_path):
    _, traits = generate_pool_with_traits(10, 2, D, AS_OF)
    path = tmp_path / "x.traits.json"
    save_traits(traits, path)
    assert load_traits(path) == traits
    assert traits_path_for(tmp_path / "x.json") == path


def test_cli_writes_traits_next_to_pool(tmp_path):
    out = tmp_path / "tight.json"
    subprocess.run([sys.executable, "-m", "matchmaker.synth", "--n", "20", "--seed", "3", "--as-of", "2026-12-06",
                    "--config", str(SYNTH_CONFIG_DIR / "tight.yaml"), "--out", str(out)], check=True, capture_output=True)
    pool, traits = generate_pool_with_traits(20, 3, D, AS_OF, config_path=SYNTH_CONFIG_DIR / "tight.yaml")
    assert load_pool(out) == pool
    assert load_traits(tmp_path / "tight.traits.json") == traits


def test_only_synth_and_bench_read_traits():
    src = REPO / "src" / "matchmaker"
    pattern = re.compile(r"traits\.json|load_traits|traits_path_for|generate_pool_with_traits")
    offenders = []
    for path in src.rglob("*.py"):
        rel = path.relative_to(src).parts
        if rel[0] in ("synth", "bench"):
            continue
        if pattern.search(path.read_text(encoding="utf-8")):
            offenders.append(str(path))
    assert offenders == []
