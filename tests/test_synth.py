import json
import math
import statistics
import subprocess
import sys
from datetime import date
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
