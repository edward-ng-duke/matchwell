import csv
import json
import math
import re
from collections import Counter
from datetime import date
from functools import lru_cache

import pytest

from matchmaker.bench.matching import (
    HardFilterOnlyMatcher,
    candidate_stats,
    LabelError,
    ScoredPair,
    concentration,
    coverage,
    eligible,
    export_label_sheet,
    gini,
    hard_violations,
    load_labels,
    ndcg_at_5,
    precision_at_3,
    run,
)
from matchmaker.bench.matching.__main__ import main as cli_main
from matchmaker.dictionary import load_dictionary
from matchmaker.evaluate import hard_filter
from matchmaker.params import Params
from matchmaker.synth import generate_pool, save_pool
from tests.factories import make_profile

D = load_dictionary()
AS_OF = date(2026, 12, 6)


def pair(x, y, score):
    a, b = sorted((x, y))
    return ScoredPair(a, b, score, score, score)


@lru_cache(maxsize=None)
def _pool(n, seed):
    return tuple(generate_pool(n, seed, D, AS_OF))


def in_pool(user_id, **kw):
    return make_profile(user_id, status="in_pool", **kw)


ALL_FEMALE_POOL = [in_pool("f1"), in_pool("f2"), in_pool("f3")]
NOBODY_PASSES_POOL = [
    in_pool("f1", preferences=[{"id": "p1", "field": "height_cm", "op": ">=", "value": 190, "strength": "hard"}]),
    in_pool("m1", facts={"gender": "male", "height_cm": 178}),
]


# ---------------------------------------------------------------- 指标

def test_gini():
    assert gini([1, 1, 1, 1]) == 0.0 and gini([]) == 0.0 and gini([0, 0]) == 0.0
    assert gini([0, 0, 0, 4]) == pytest.approx(0.75)
    assert gini([1, 3]) == pytest.approx(0.25)


def test_precision_and_ndcg():
    labels = {"f1": {"c1": 2, "c2": 0, "c3": 2, "c4": 1}}
    scored = [pair("f1", "c1", 0.9), pair("f1", "c2", 0.8), pair("f1", "c3", 0.7), pair("f1", "c4", 0.6)]
    assert precision_at_3(scored, labels) == pytest.approx(2 / 3)
    assert ndcg_at_5(scored, labels) == pytest.approx(0.9143, abs=1e-3)


def test_perfect_ranking_and_missing_candidates():
    labels = {"f1": {"c1": 2, "c2": 1, "c3": 0}}
    perfect = [pair("f1", "c1", 0.9), pair("f1", "c2", 0.5)]          # c3 没出现在 scored 里，分数记为 0
    assert ndcg_at_5(perfect, labels) == pytest.approx(1.0)
    assert precision_at_3(perfect, labels) == pytest.approx(1 / 3)
    # 都没打分时按 id 升序：c1(2), c2(1), c3(0) 恰好是理想顺序
    assert ndcg_at_5([], labels) == pytest.approx(1.0)


def test_ties_are_broken_by_candidate_id():
    labels = {"f1": {"c2": 2, "c1": 0, "c3": 0, "c4": 0}}
    scored = [pair("f1", c, 0.5) for c in ("c1", "c2", "c3", "c4")]
    assert precision_at_3(scored, labels) == pytest.approx(1 / 3)
    dcg = 3 / math.log2(3)
    assert ndcg_at_5(scored, labels) == pytest.approx(dcg / 3)


def test_metrics_average_over_focus_users_and_pairs_work_in_either_order():
    labels = {"f1": {"c1": 2}, "m9": {"a1": 0, "a2": 2}}
    scored = [pair("f1", "c1", 0.9), pair("a1", "m9", 0.8), pair("a2", "m9", 0.1)]
    assert precision_at_3(scored, labels) == pytest.approx((1.0 + 0.5) / 2)


def test_unlabeled_metrics_are_none():
    assert precision_at_3([], {}) is None and ndcg_at_5([], {}) is None


def test_all_zero_labels_do_not_divide_by_zero():
    labels = {"f1": {"c1": 0, "c2": 0}}
    assert precision_at_3([], labels) == 0.0
    assert ndcg_at_5([], labels) is None


def test_coverage_and_concentration():
    pool = [in_pool("f1"), in_pool("f2"), in_pool("m1", facts={"gender": "male"}),
            in_pool("m2", facts={"gender": "male"})]
    assigned = [pair("f1", "m1", 1.0), pair("f2", "m1", 1.0)]
    assert coverage(assigned, pool) == pytest.approx(3 / 4)
    assert concentration(assigned, pool) == pytest.approx(gini([1, 1, 2, 0]))
    assert coverage([], []) == 0.0 and concentration([], []) == 0.0


def _stats_pool():
    # w1 与 m1、m2 都通过；w2 只与 m1 通过，且 m1 是否接受宠物未知（含未知硬条件）；w2 拒绝 m2（身高）
    w1 = in_pool("w1")
    w2 = in_pool("w2", preferences=[{"id": "p1", "field": "accepts_pets", "op": "==", "value": True, "strength": "hard"},
                                    {"id": "p2", "field": "height_cm", "op": ">=", "value": 175, "strength": "hard"}])
    m1 = in_pool("m1", facts={"gender": "male", "height_cm": 180})
    m2 = in_pool("m2", facts={"gender": "male", "height_cm": 170, "accepts_pets": True})
    return [w1, w2, m1, m2]


def test_candidate_stats():
    st = candidate_stats(_stats_pool(), D, AS_OF)            # 每人可配人数：w1=2, w2=1, m1=2, m2=1
    assert (st["candidates_min"], st["candidates_median"], st["candidates_max"]) == (1, 1.5, 2)
    assert (st["candidates_p10"], st["candidates_p90"]) == (1, 2)
    assert st["unknown_hard_pair_share"] == pytest.approx(1 / 3)


def test_candidate_stats_degenerate_pools():
    assert all(v is None for v in candidate_stats([], D, AS_OF).values())
    st = candidate_stats(ALL_FEMALE_POOL, D, AS_OF)
    assert st["candidates_max"] == 0 and st["candidates_median"] == 0 and st["unknown_hard_pair_share"] is None
    st = candidate_stats(NOBODY_PASSES_POOL, D, AS_OF)
    assert st["candidates_max"] == 0 and st["unknown_hard_pair_share"] is None


def test_candidate_stats_ignore_invalid_profiles_and_appear_in_report():
    pool = _stats_pool() + [in_pool("w_bad", preferences=[{"id": "p1", "field": "height_cm", "op": ">=",
                                                           "value": "190", "strength": "hard"}])]
    st = candidate_stats(pool, D, AS_OF)
    assert st["candidates_max"] == 2 and st["candidates_min"] == 1
    r = run(pool, HardFilterOnlyMatcher(D, Params()), {}, D, AS_OF)
    assert {k: r.metrics[k] for k in st} == st


# ---------------------------------------------------------------- 基线匹配器

def test_eligible_excludes_same_gender_and_paused():
    w, m = in_pool("w"), in_pool("m", facts={"gender": "male"})
    assert eligible(w, m) and eligible(m, w)
    assert not eligible(w, in_pool("w2"))
    assert not eligible(w, m.model_copy(update={"status": "paused"}))
    assert not eligible(make_profile("w3"), m)                      # onboarding 不在池子里
    unknown_gender = in_pool("x"); del unknown_gender.facts["gender"]
    assert not eligible(unknown_gender, m)


def test_baseline_has_no_hard_violations_and_respects_capacity():
    pool = list(_pool(200, 3)); m = HardFilterOnlyMatcher(D, Params())
    assigned = m.assign(pool, AS_OF)
    assert hard_violations(assigned, pool, D, AS_OF) == 0
    assert max(Counter(i for p in assigned for i in (p.a_id, p.b_id)).values()) <= 3
    assert m.assign(pool, AS_OF) == assigned                      # 可重复


def test_baseline_scored_pairs_are_exactly_the_passing_eligible_pairs():
    pool = list(_pool(60, 11)); m = HardFilterOnlyMatcher(D, Params())
    scored = m.score_pairs(pool, AS_OF)
    expected = {tuple(sorted((a.user_id, b.user_id))) for i, a in enumerate(pool) for b in pool[i + 1:]
                if eligible(a, b) and hard_filter(a, b, D, AS_OF).passed}
    assert {(p.a_id, p.b_id) for p in scored} == expected
    assert all(p.a_id < p.b_id and p.mutual == p.a_to_b == p.b_to_a == 1.0 for p in scored)


def test_capacity_comes_from_params():
    pool = list(_pool(60, 11))
    assigned = HardFilterOnlyMatcher(D, Params(max_active_matches=1)).assign(pool, AS_OF)
    assert max(Counter(i for p in assigned for i in (p.a_id, p.b_id)).values()) == 1


def test_assign_order_is_by_score_then_ids():
    class Scored(HardFilterOnlyMatcher):
        def score_pairs(self, pool, as_of):
            return [pair("a", "x", 0.5), pair("b", "x", 0.9), pair("a", "y", 0.9), pair("b", "y", 0.1)]
    assigned = Scored(D, Params(max_active_matches=1)).assign([], AS_OF)
    assert [(p.a_id, p.b_id) for p in assigned] == [("a", "y"), ("b", "x")]


def _bad_profile_pool():
    # 女方的硬条件值类型不对（字符串当数字）：判断时是 UNKNOWN，会被放行，等于硬条件失效
    bad = in_pool("w_bad", preferences=[{"id": "p1", "field": "height_cm", "op": ">=", "value": "190",
                                         "strength": "hard"}])
    good = in_pool("w_ok")
    man = in_pool("m", facts={"gender": "male", "height_cm": 170})
    return [bad, good, man]


def test_invalid_profiles_do_not_take_part_in_matching():
    pool = _bad_profile_pool()
    m = HardFilterOnlyMatcher(D, Params())
    assert [(p.a_id, p.b_id) for p in m.score_pairs(pool, AS_OF)] == [("m", "w_ok")]
    assert [(p.a_id, p.b_id) for p in m.assign(pool, AS_OF)] == [("m", "w_ok")]


def test_report_lists_excluded_invalid_profiles():
    r = run(_bad_profile_pool(), HardFilterOnlyMatcher(D, Params()), {}, D, AS_OF)
    assert r.metrics["invalid_profiles"] == 1 and r.invalid_profiles == ["w_bad"]
    r = run(list(_pool(60, 11)), HardFilterOnlyMatcher(D, Params()), {}, D, AS_OF)
    assert r.metrics["invalid_profiles"] == 0 and r.invalid_profiles == []


def test_hard_violations_detects_a_bad_pair():
    w = in_pool("w", preferences=[{"id": "p1", "field": "height_cm", "op": ">=", "value": 180, "strength": "hard"}])
    m = in_pool("m", facts={"gender": "male", "height_cm": 170})
    ok = in_pool("m2", facts={"gender": "male", "height_cm": 185})
    assert hard_violations([pair("w", "m", 1.0), pair("w", "m2", 1.0)], [w, m, ok], D, AS_OF) == 1


def test_hard_violations_counts_ineligible_pairs():
    w, w2 = in_pool("w"), in_pool("w2")
    m = in_pool("m", facts={"gender": "male"})
    paused = make_profile("m2", status="paused", facts={"gender": "male"})
    pool = [w, w2, m, paused]
    assert hard_violations([pair("w", "m", 1.0)], pool, D, AS_OF) == 0
    assert hard_violations([pair("w", "w2", 1.0)], pool, D, AS_OF) == 1          # 同性
    assert hard_violations([pair("w", "m2", 1.0)], pool, D, AS_OF) == 1          # 对方不在池中（paused）
    assert hard_violations([pair("w", "w2", 1.0), pair("w", "m2", 1.0), pair("w", "m", 1.0)], pool, D, AS_OF) == 2


@pytest.mark.parametrize("pool", [[], ALL_FEMALE_POOL, NOBODY_PASSES_POOL])
def test_degenerate_pools(pool):
    r = run(pool, HardFilterOnlyMatcher(D, Params()), {}, D, AS_OF)
    assert r.metrics["coverage"] == 0.0 and r.metrics["concentration"] == 0.0 and r.metrics["hard_violations"] == 0
    assert r.metrics["precision_at_3"] is None and r.metrics["ndcg_at_5"] is None and r.labeled_pairs == 0


def test_run_reports_labels():
    pool = list(_pool(60, 11)); matcher = HardFilterOnlyMatcher(D, Params())
    scored = matcher.score_pairs(pool, AS_OF)
    f = scored[0].a_id
    labels = {f: {scored[0].b_id: 2}}
    r = run(pool, matcher, labels, D, AS_OF)
    assert r.labeled_pairs == 1 and r.metrics["precision_at_3"] == 1.0 and r.metrics["ndcg_at_5"] == 1.0
    assert r.matcher == "hard_filter_only"


# ---------------------------------------------------------------- 标注表

def test_label_sheet(tmp_path):
    pool = list(_pool(200, 3))
    csv_path, cards_path = tmp_path / "label_sheet.csv", tmp_path / "label_cards.md"
    export_label_sheet(pool, D, AS_OF, n_focus=10, per_focus=20, seed=1, csv_path=csv_path, cards_path=cards_path)
    with open(csv_path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == ["focus_id", "candidate_id", "label"]
    assert len({r["focus_id"] for r in rows}) == 10 and all(r["label"] == "" for r in rows)
    assert max(Counter(r["focus_id"] for r in rows).values()) <= 20
    by_id = {p.user_id: p for p in pool}
    focus_genders = Counter(by_id[f].facts["gender"].value for f in {r["focus_id"] for r in rows})
    assert focus_genders == {"male": 5, "female": 5}
    # 每一行的两个人都双向通过 hard_filter，且是一男一女
    for r in rows:
        a, b = by_id[r["focus_id"]], by_id[r["candidate_id"]]
        assert eligible(a, b) and hard_filter(a, b, D, AS_OF).passed
    assert len({(r["focus_id"], r["candidate_id"]) for r in rows}) == len(rows)
    # 相同参数导出两次，文件内容相同
    first = (csv_path.read_bytes(), cards_path.read_bytes())
    export_label_sheet(pool, D, AS_OF, n_focus=10, per_focus=20, seed=1, csv_path=csv_path, cards_path=cards_path)
    assert (csv_path.read_bytes(), cards_path.read_bytes()) == first
    assert load_labels(csv_path, pool) == {}                      # 全空 → 没有标注
    cards = cards_path.read_text(encoding="utf-8")
    assert "2 = 适合" in cards and "如果我是红娘" in cards
    assert "身高（厘米）" in cards and "我是什么样的人" in cards
    assert cards.count("## 重点用户") == 10


def test_label_sheet_different_seed_differs(tmp_path):
    pool = list(_pool(200, 3))
    outs = []
    for seed in (1, 2):
        p = tmp_path / f"s{seed}.csv"
        export_label_sheet(pool, D, AS_OF, n_focus=10, per_focus=20, seed=seed, csv_path=p,
                           cards_path=tmp_path / f"s{seed}.md")
        outs.append(p.read_text(encoding="utf-8"))
    assert outs[0] != outs[1]


def _write_labels(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["focus_id", "candidate_id", "label"])
        w.writerows(rows)


def test_load_labels_reads_filled_rows(tmp_path):
    pool = list(_pool(60, 11))
    a, b, c = (p.user_id for p in pool[:3])
    path = tmp_path / "l.csv"
    _write_labels(path, [(a, b, "2"), (a, c, ""), (b, c, " 0 ")])
    assert load_labels(path, pool) == {a: {b: 2}, b: {c: 0}}


@pytest.mark.parametrize("row", [("s0001", "s0002", "3"), ("s0001", "nobody", "1"), ("nobody", "s0002", "1"),
                                 ("s0001", "s0002", "适合")])
def test_load_labels_validates(tmp_path, row):
    pool = list(_pool(60, 11))
    path = tmp_path / "l.csv"
    _write_labels(path, [row])
    with pytest.raises(LabelError):
        load_labels(path, pool)


def test_load_labels_rejects_wrong_header(tmp_path):
    path = tmp_path / "l.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(LabelError):
        load_labels(path, list(_pool(60, 11)))


# ---------------------------------------------------------------- 命令行

def test_cli_export_and_run(tmp_path, capsys):
    pool_path = tmp_path / "pool.json"
    save_pool(list(_pool(60, 11)), pool_path)
    args = ["--export-labels", "--pool", str(pool_path), "--as-of", "2026-12-06", "--seed", "5",
            "--n-focus", "4", "--per-focus", "5"]
    assert cli_main(args) == 0
    sheet = tmp_path / "label_sheet.csv"
    assert sheet.exists() and (tmp_path / "label_cards.md").exists()
    out = tmp_path / "reports" / "matching.json"
    assert cli_main(["--matcher", "baseline", "--pool", str(pool_path), "--labels", str(sheet),
                     "--as-of", "2026-12-06", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "未标注" in printed and "硬条件违反数" in printed
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["metrics"]["hard_violations"] == 0 and report["metrics"]["precision_at_3"] is None
    # 填了一个标注之后，再导出会拒绝覆盖
    with open(sheet, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    rows[1][2] = "2"
    with open(sheet, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)
    before = sheet.read_bytes()
    assert cli_main(args) == 1
    assert sheet.read_bytes() == before
    assert cli_main(["--matcher", "baseline", "--pool", str(pool_path), "--labels", str(sheet),
                     "--as-of", "2026-12-06", "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["labeled_pairs"] == 1


# ---------------------------------------------------------------- 三种池子与标注表（PRD 13.2）

from matchmaker.synth import POOLS_DIR, TRAIT_DIMS, load_pool, load_traits, traits_path_for  # noqa: E402

MATCHING_DIR = POOLS_DIR.parent


def _committed_sheet():
    with open(MATCHING_DIR / "label_sheet.csv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_committed_label_sheet_comes_from_tight_pool():
    tight = {p.user_id: p for p in load_pool(POOLS_DIR / "tight.json")}
    rows = _committed_sheet()
    per_focus = Counter(r["focus_id"] for r in rows)
    assert len(per_focus) == 30 and max(per_focus.values()) <= 20
    for r in rows:
        a, b = tight[r["focus_id"]], tight[r["candidate_id"]]
        assert eligible(a, b) and hard_filter(a, b, D, AS_OF).passed


def test_committed_label_files_equal_reexport(tmp_path):
    if any((r["label"] or "").strip() for r in _committed_sheet()):
        pytest.skip("标注表里已有人工标注")
    csv_path, cards_path = tmp_path / "label_sheet.csv", tmp_path / "label_cards.md"
    export_label_sheet(load_pool(POOLS_DIR / "tight.json"), D, AS_OF, n_focus=30, per_focus=20, seed=20261206,
                       csv_path=csv_path, cards_path=cards_path)
    assert csv_path.read_bytes() == (MATCHING_DIR / "label_sheet.csv").read_bytes()
    assert cards_path.read_bytes() == (MATCHING_DIR / "label_cards.md").read_bytes()


def test_label_cards_have_no_hidden_traits():
    cards = (MATCHING_DIR / "label_cards.md").read_text(encoding="utf-8")
    for word in [*TRAIT_DIMS, *TRAIT_DIMS.values(), "traits", "wanted", "隐藏"]:
        assert word not in cards, word
    traits = load_traits(traits_path_for(POOLS_DIR / "tight.json"))
    values = {f"{v}" for t in traits.values() for part in t.values() for v in part.values() if abs(v) not in (0, 1)}
    numbers = set(re.findall(r"-?\d+\.\d+", cards))
    assert not values & numbers


@pytest.mark.parametrize("name", ["loose", "tight", "launch"])
def test_cli_runs_on_each_pool_without_labels(tmp_path, capsys, name):
    out = tmp_path / f"{name}.json"
    assert cli_main(["--matcher", "baseline", "--pool", str(POOLS_DIR / f"{name}.json"),
                     "--as-of", "2026-12-06", "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["metrics"]["hard_violations"] == 0
    assert report["metrics"]["precision_at_3"] is None and report["labeled_pairs"] == 0
    assert report["metrics"]["candidates_median"] is not None
    assert report["metrics"]["unknown_hard_pair_share"] is not None
    assert "未标注" in capsys.readouterr().out


def test_cli_export_to_label_dir(tmp_path):
    pool_path = tmp_path / "pools" / "p.json"
    save_pool(list(_pool(60, 11)), pool_path)
    label_dir = tmp_path / "labels"
    assert cli_main(["--export-labels", "--pool", str(pool_path), "--label-dir", str(label_dir), "--as-of",
                     "2026-12-06", "--seed", "5", "--n-focus", "4", "--per-focus", "5"]) == 0
    assert (label_dir / "label_sheet.csv").exists() and (label_dir / "label_cards.md").exists()
    assert not (pool_path.parent / "label_sheet.csv").exists()


# ---------------------------------------------------------------- 标注表与池子的对应关系

from matchmaker.bench.matching import label_meta_path, labels_match_pool, pool_hash  # noqa: E402


def _export(pool_path, seed=5):
    assert cli_main(["--export-labels", "--pool", str(pool_path), "--as-of", "2026-12-06", "--seed", str(seed),
                     "--n-focus", "4", "--per-focus", "5"]) == 0
    sheet = pool_path.parent / "label_sheet.csv"
    with open(sheet, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    rows[1][2] = "2"
    with open(sheet, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)
    return sheet


def _evaluate(pool_path, sheet, out):
    code = cli_main(["--matcher", "baseline", "--pool", str(pool_path), "--labels", str(sheet),
                     "--as-of", "2026-12-06", "--out", str(out)])
    return code, json.loads(out.read_text(encoding="utf-8"))


def test_export_writes_label_meta(tmp_path):
    pool = list(_pool(60, 11))
    pool_path = tmp_path / "p.json"
    save_pool(pool, pool_path)
    sheet = _export(pool_path)
    meta = json.loads(label_meta_path(sheet).read_text(encoding="utf-8"))
    assert label_meta_path(sheet) == tmp_path / "label_sheet.meta.json"
    assert meta["pool_file"] == "p.json" and meta["pool_sha256"] == pool_hash(pool)
    assert labels_match_pool(sheet, pool) and not labels_match_pool(sheet, list(_pool(60, 12)))


def test_labels_matching_pool_are_scored(tmp_path, capsys):
    pool_path = tmp_path / "p.json"
    save_pool(list(_pool(60, 11)), pool_path)
    sheet = _export(pool_path)
    code, report = _evaluate(pool_path, sheet, tmp_path / "r.json")
    assert code == 0 and report["label_status"] == "matched"
    assert report["labeled_pairs"] == 1 and report["metrics"]["precision_at_3"] is not None
    assert "不匹配" not in capsys.readouterr().out


@pytest.mark.parametrize("break_it", ["other_pool", "edited_pool", "no_meta"])
def test_labels_not_matching_pool_are_ignored(tmp_path, capsys, break_it):
    pool_path = tmp_path / "p.json"
    save_pool(list(_pool(60, 11)), pool_path)
    sheet = _export(pool_path)
    if break_it == "other_pool":
        pool_path = tmp_path / "other" / "q.json"
        save_pool(list(_pool(80, 13)), pool_path)
    elif break_it == "edited_pool":
        pool = list(_pool(60, 11))
        save_pool([pool[0].model_copy(update={"status": "paused"}), *pool[1:]], pool_path)
    else:
        label_meta_path(sheet).unlink()
    code, report = _evaluate(pool_path, sheet, tmp_path / "r.json")
    assert code == 0 and report["label_status"] == "mismatched"
    assert report["labeled_pairs"] == 0
    assert report["metrics"]["precision_at_3"] is None and report["metrics"]["ndcg_at_5"] is None
    assert report["metrics"]["hard_violations"] == 0 and report["metrics"]["coverage"] is not None
    printed = capsys.readouterr().out
    assert printed.count("标注表与池子不匹配") >= 2 and "覆盖率" in printed


def test_cli_without_labels_reports_none_status(tmp_path):
    pool_path = tmp_path / "p.json"
    save_pool(list(_pool(60, 11)), pool_path)
    assert cli_main(["--matcher", "baseline", "--pool", str(pool_path), "--as-of", "2026-12-06",
                     "--out", str(tmp_path / "r.json")]) == 0
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["label_status"] == "none"


def test_committed_label_meta_matches_tight_pool():
    meta = json.loads((MATCHING_DIR / "label_sheet.meta.json").read_text(encoding="utf-8"))
    assert meta["pool_file"] == "tight.json"
    assert labels_match_pool(MATCHING_DIR / "label_sheet.csv", load_pool(POOLS_DIR / "tight.json"))
    assert not labels_match_pool(MATCHING_DIR / "label_sheet.csv", load_pool(POOLS_DIR / "loose.json"))
