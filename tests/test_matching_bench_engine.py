import json
import math
from functools import lru_cache

import pytest
import yaml

from matchmaker.bench.matching import HardFilterOnlyMatcher, run
from matchmaker.bench.matching.__main__ import main as cli_main
from matchmaker.bench.matching.diagnostics import pearson, trait_agreement, trait_compatibility, trait_vectors
from matchmaker.bench.matching.tune import TuningRow, grid, main as tune_main
from matchmaker.llm import FakeEmbeddingModel
from matchmaker.matching.embed import embed_pool, main as embed_main
from matchmaker.matching.engine import MatchEngine
from matchmaker.params import Params
from matchmaker.synth import generate_pool_with_traits, load_pool, load_traits, save_pool, save_traits
from tests.matching_helpers import AS_OF, D, POOLS_DIR

SMALL = Params(min_pool_per_gender=1)


@lru_cache(maxsize=None)
def _small(n, seed):
    pool, traits = generate_pool_with_traits(n, seed, D, AS_OF)
    return tuple(pool), traits


def test_pearson():
    assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert pearson([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert pearson([1, 2], [1, 2]) is None and pearson([1, 1, 1], [1, 2, 3]) is None
    assert pearson([1, 2, 3], [5, 5, 5]) is None
    assert pearson([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)


def test_trait_vectors_use_sorted_dimensions():
    traits = {"u": {"self": {"b": 0.2, "a": 0.1}, "wanted": {"b": -0.5, "a": 0.4}}}
    v = trait_vectors(traits)["u"]
    assert (v.self_vec, v.want_vec) == ((0.1, 0.2), (0.4, -0.5))


def test_trait_compatibility_is_symmetric_and_bounded():
    _, traits = _small(40, 3)
    ids = sorted(traits)
    for a in ids[:8]:
        for b in ids[-8:]:
            x = trait_compatibility(a, b, traits)
            assert 0.0 <= x <= 1.0
            assert x == pytest.approx(trait_compatibility(b, a, traits))
    t = {"a": {"self": {"x": 1.0, "y": 0.0}, "wanted": {"x": 0.0, "y": 1.0}},
         "b": {"self": {"x": 0.0, "y": 1.0}, "wanted": {"x": 1.0, "y": 0.0}},
         "c": {"self": {"x": -1.0, "y": 0.0}, "wanted": {"x": 0.0, "y": 1.0}}}
    assert trait_compatibility("a", "b", t) == pytest.approx(1.0)
    assert trait_compatibility("b", "c", t) == 0.0            # 一方的 cos 为负 → 截到 0


def test_trait_vectors_beat_fake_vectors_on_agreement():
    pool = load_pool(POOLS_DIR / "tight.json"); traits = load_traits(POOLS_DIR / "tight.traits.json")
    only_semantic = Params(alpha=0.0, unknown_hard_penalty=0.0)     # 只看语义分，排除结构分和未知惩罚的干扰
    oracle = MatchEngine(D, only_semantic, vectors=trait_vectors(traits))
    fake = MatchEngine(D, only_semantic, vectors=embed_pool(pool, FakeEmbeddingModel()))
    a = trait_agreement(oracle.score_pairs(pool, AS_OF), traits)
    b = trait_agreement(fake.score_pairs(pool, AS_OF), traits)
    assert a > 0.5 and a > b + 0.3


def test_report_has_new_metrics_for_engine_and_baseline():
    pool, traits = _small(60, 5)
    pool = list(pool)
    base = run(pool, HardFilterOnlyMatcher(D, SMALL), {}, D, AS_OF, traits=traits)
    assert base.metrics["trait_agreement"] is None                 # 基线所有分数都是 1，相关系数没有定义
    assert base.metrics["mean_mutual"] == 1.0
    assert base.metrics["pairs_above_threshold"] == base.metrics["scored_pairs"]
    engine = MatchEngine(D, SMALL, vectors=trait_vectors(traits))
    r = run(pool, engine, {}, D, AS_OF, traits=traits)
    scored = engine.score_pairs(pool, AS_OF)
    assert r.metrics["trait_agreement"] == pytest.approx(trait_agreement(scored, traits))
    assert r.metrics["mean_mutual"] == pytest.approx(sum(p.mutual for p in scored) / len(scored))
    assert r.metrics["pairs_above_threshold"] == sum(p.mutual >= SMALL.min_mutual_score for p in scored)
    no_traits = run(pool, engine, {}, D, AS_OF)
    assert no_traits.metrics["trait_agreement"] is None
    empty = run([], engine, {}, D, AS_OF)
    assert empty.metrics["mean_mutual"] is None and empty.metrics["pairs_above_threshold"] == 0


def _report(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_cli_engine_with_each_vectors_option(tmp_path, capsys):
    pool_path = POOLS_DIR / "launch.json"
    vec_path = tmp_path / "launch.vectors.json"
    assert embed_main(["--pool", str(pool_path), "--model", "fake", "--out", str(vec_path)]) == 0
    expected = {"none": "engine-A", "fake": "engine-B", "traits": "engine-B", str(vec_path): "engine-B"}
    reports = {}
    for option, name in expected.items():
        out = tmp_path / f"r-{len(reports)}.json"
        assert cli_main(["--matcher", "engine", "--vectors", option, "--pool", str(pool_path),
                         "--as-of", "2026-12-06", "--out", str(out)]) == 0
        report = _report(out)
        assert report["matcher"] == name
        assert report["metrics"]["hard_violations"] == 0
        assert report["metrics"]["trait_agreement"] is not None          # launch 旁边有特征文件
        reports[option] = report
        printed = capsys.readouterr().out
        assert "分数与性格契合度的相关性" in printed and "平均双向分" in printed and "达到最低阈值的配对数" in printed
    # 向量文件就是 fake 模型算的，结果与 --vectors fake 相同
    assert reports["fake"]["metrics"] == reports[str(vec_path)]["metrics"]
    assert reports["traits"]["metrics"]["trait_agreement"] > reports["fake"]["metrics"]["trait_agreement"]


def test_cli_vectors_only_for_engine(tmp_path):
    with pytest.raises(SystemExit):
        cli_main(["--matcher", "baseline", "--vectors", "fake", "--pool", str(POOLS_DIR / "launch.json"),
                  "--as-of", "2026-12-06", "--out", str(tmp_path / "r.json")])


def test_cli_traits_vectors_need_traits_file(tmp_path):
    pool, _ = _small(20, 1)
    save_pool(list(pool), tmp_path / "p.json")
    with pytest.raises(SystemExit):
        cli_main(["--matcher", "engine", "--vectors", "traits", "--pool", str(tmp_path / "p.json"),
                  "--as-of", "2026-12-06", "--out", str(tmp_path / "r.json")])


@pytest.fixture
def approved_fake_config(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text("chat:\n  fake: {provider: fake, allow_profile_data: true}\n", encoding="utf-8")
    return path


def test_cli_rerank_model_all_fallbacks_uses_engine_b(tmp_path, approved_fake_config):
    out = tmp_path / "r.json"
    # 这个已显式授权的 fake 没有预设回复，所以所有尝试都回退。
    assert cli_main(["--matcher", "engine", "--vectors", "fake", "--rerank-model", "fake",
                     "--models", str(approved_fake_config),
                     "--pool", str(POOLS_DIR / "launch.json"), "--as-of", "2026-12-06", "--out", str(out)]) == 0
    report = _report(out)
    assert report["matcher"] == "engine-B"
    metrics = report["metrics"]
    assert metrics["hard_violations"] == 0
    assert metrics["rerank_attempts"] == metrics["rerank_fallbacks"] > 0
    assert metrics["rerank_successes"] == 0


def _grid_inputs():
    pa, ta = _small(60, 11)
    pb, tb = _small(60, 12)
    pools = {"a": list(pa), "b": list(pb)}
    traits = {"a": ta, "b": tb}
    vectors = {k: trait_vectors(v) for k, v in traits.items()}
    return pools, vectors, traits


def test_grid_shape_and_determinism():
    pools, vectors, traits = _grid_inputs()
    kw = dict(alphas=[0.6, 1.0], thresholds=[0.5, 0.7], traits=traits)
    rows = grid(pools, vectors, {}, D, SMALL, AS_OF, **kw)
    assert len(rows) == 8 and all(isinstance(r, TuningRow) for r in rows)
    assert [(r.pool, r.alpha, r.min_mutual_score) for r in rows] == [
        (p, a, t) for p in ("a", "b") for a in (0.6, 1.0) for t in (0.5, 0.7)]
    assert rows == grid(pools, vectors, {}, D, SMALL, AS_OF, **kw)
    for r in rows:
        assert {"hard_violations", "coverage", "concentration", "trait_agreement", "mean_mutual",
                "pairs_above_threshold", "precision_at_3", "ndcg_at_5"} <= set(r.metrics)
        assert r.metrics["hard_violations"] == 0
    # 同一池子同一 α：阈值越高，达标的配对越少
    a06 = [r for r in rows if r.pool == "a" and r.alpha == 0.6]
    assert a06[0].metrics["pairs_above_threshold"] >= a06[1].metrics["pairs_above_threshold"]
    # 每行的指标与单独跑一次 run 相同
    r = rows[1]
    e = MatchEngine(D, SMALL.model_copy(update={"alpha": r.alpha, "min_mutual_score": r.min_mutual_score}),
                    vectors=vectors[r.pool])
    assert run(pools[r.pool], e, {}, D, AS_OF, traits=traits[r.pool]).metrics == r.metrics


def test_grid_labels_only_apply_to_matching_pool():
    pools, vectors, traits = _grid_inputs()
    scored = MatchEngine(D, SMALL).score_pairs(pools["a"], AS_OF)
    focus = scored[0].a_id
    cands = [p.b_id for p in scored if p.a_id == focus][:4]
    labels = {focus: {c: i % 3 for i, c in enumerate(cands)}}
    rows = grid(pools, vectors, {"a": labels}, D, SMALL, AS_OF, alphas=[0.7], thresholds=[0.6])
    by_pool = {r.pool: r for r in rows}
    assert by_pool["a"].metrics["precision_at_3"] is not None and by_pool["a"].metrics["ndcg_at_5"] is not None
    assert by_pool["b"].metrics["precision_at_3"] is None and by_pool["b"].metrics["ndcg_at_5"] is None


def test_tune_cli_writes_json_and_prints_table(tmp_path, capsys):
    pools_dir = tmp_path / "pools"
    for name, seed in (("p1", 21), ("p2", 22)):
        pool, traits = _small(40, seed)
        save_pool(list(pool), pools_dir / f"{name}.json")
        save_traits(traits, pools_dir / f"{name}.traits.json")
    params = tmp_path / "params.yaml"
    params.write_text(yaml.safe_dump({"min_pool_per_gender": 1}), encoding="utf-8")
    out = tmp_path / "reports" / "tuning.json"
    assert tune_main(["--pools-dir", str(pools_dir), "--vectors", "traits", "--as-of", "2026-12-06",
                      "--params", str(params), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["rows"]) == 2 * 6 * 9
    assert {r["pool"] for r in data["rows"]} == {"p1", "p2"}
    assert sorted({r["alpha"] for r in data["rows"]}) == [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    assert sorted({r["min_mutual_score"] for r in data["rows"]}) == [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
    printed = capsys.readouterr().out
    table_rows = [line for line in printed.splitlines() if line.startswith(("p1 ", "p2 "))]
    assert len(table_rows) == 108
    assert "覆盖率" in printed and "集中度" in printed and "未标注" in printed
    # 向量目录：<目录>/<池名>.vectors.json；fake 也能跑
    vec_dir = tmp_path / "vecs"
    for name in ("p1", "p2"):
        assert embed_main(["--pool", str(pools_dir / f"{name}.json"), "--model", "fake",
                           "--out", str(vec_dir / f"{name}.vectors.json")]) == 0
    out2, out3 = tmp_path / "t2.json", tmp_path / "t3.json"
    for option, path in ((str(vec_dir), out2), ("fake", out3)):
        assert tune_main(["--pools-dir", str(pools_dir), "--vectors", option, "--as-of", "2026-12-06",
                          "--params", str(params), "--alphas", "0.7", "--thresholds", "0.6", "--out", str(path)]) == 0
    assert json.loads(out2.read_text(encoding="utf-8"))["rows"] == json.loads(out3.read_text(encoding="utf-8"))["rows"]


def test_cli_rerank_without_vectors_is_not_variant_c(tmp_path, approved_fake_config):
    out = tmp_path / "r.json"
    assert cli_main(["--matcher", "engine", "--rerank-model", "fake", "--models", str(approved_fake_config),
                     "--pool", str(POOLS_DIR / "launch.json"), "--as-of", "2026-12-06", "--out", str(out)]) == 0
    assert _report(out)["matcher"] == "engine-A"
