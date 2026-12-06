import json

import pytest

from matchmaker.llm import FakeEmbeddingModel
from matchmaker.matching.embed import embed_pool, load_vectors, main as embed_main, save_vectors
from matchmaker.matching.semantic import (
    SemanticReference,
    UserVectors,
    VectorError,
    cosine,
    semantic_score,
)
from matchmaker.params import Params
from matchmaker.profile import Texts
from matchmaker.synth import save_pool
from tests.matching_helpers import man, woman


def uv(self_vec, want_vec):
    return UserVectors(tuple(float(x) for x in self_vec), tuple(float(x) for x in want_vec))


def test_cosine():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([0, 0], [1, 0]) == 0.0
    assert cosine([1, 0], [0, 0]) == 0.0
    assert cosine([1, 1], [-1, -1]) == pytest.approx(-1.0)
    with pytest.raises(VectorError):
        cosine([1, 0], [1, 0, 0])


def test_percentile():
    ref = SemanticReference([0.1, 0.2, 0.3, 0.4])
    assert ref.percentile(0.25) == 0.5
    assert ref.percentile(0.4) == pytest.approx(0.875)
    assert ref.percentile(0.05) == 0.0
    assert ref.percentile(0.9) == 1.0
    assert SemanticReference([]).percentile(0.3) == 0.5
    assert (ref.size, SemanticReference([]).size) == (4, 0)


def test_reference_uses_want_against_self_in_both_directions():
    m, w = man("m1"), woman("w1")
    vectors = {"m1": uv([1, 0, 0], [0.6, 0.8, 0]), "w1": uv([0, 1, 0], [0.6, 0, 0.8])}
    ref = SemanticReference.build([m, w], vectors, Params())
    # cos(m.want, w.self) = 0.8，cos(w.want, m.self) = 0.6；
    # 自我描述对自我描述（0）、想要对想要（0.36）都不应出现
    assert list(ref.values) == pytest.approx([0.6, 0.8])


def test_reference_skips_ineligible_and_missing():
    pool = [man("m1"), woman("w1"), woman("w2", status="paused"), man("m2"), woman("w3")]
    vectors = {
        "m1": uv([1, 0], [0, 1]),
        "w1": uv([0.6, 0.8], [1, 0]),
        "w2": uv([1, 0], [1, 0]),        # 已暂停
        "w3": uv([0.8, 0.6], [0.6, 0.8]),
        # m2 没有向量
    }
    ref = SemanticReference.build(pool, vectors, Params())
    # 只剩 m1↔w1、m1↔w3 两对，各两个方向；w1↔w3 同性不算
    expected = sorted([0.8, 1.0, 0.6, 0.6])
    assert list(ref.values) == pytest.approx(expected)


def test_reference_sampling_is_deterministic():
    pool = [man(f"m{i}") for i in range(4)] + [woman(f"w{i}") for i in range(4)]
    model = FakeEmbeddingModel(dim=8)
    vectors = embed_pool(pool, model)
    vectors = {k: uv(v.self_vec, model.embed([k])[0]) for k, v in vectors.items()}   # 让每人的 want 各不相同
    full = SemanticReference.build(pool, vectors, Params())
    assert full.size == 32
    p = Params(semantic_reference_max_samples=10)
    a = SemanticReference.build(pool, vectors, p, seed=3)
    b = SemanticReference.build(list(reversed(pool)), vectors, p, seed=3)
    c = SemanticReference.build(pool, vectors, p, seed=4)
    assert a.size == 10
    assert a.values == b.values
    assert set(a.values) <= set(full.values)
    assert a.values != c.values


def test_semantic_score():
    pool = [man("m1"), woman("w1"), woman("w2")]
    vectors = {"m1": uv([1, 0], [1, 0]), "w1": uv([1, 0], [0, 1]), "w2": uv([0, 1], [1, 0])}
    ref = SemanticReference.build(pool, vectors, Params())
    # 参考值：m1→w1 1.0、w1→m1 0.0、m1→w2 0.0、w2→m1 1.0
    assert semantic_score("m1", "w1", vectors, ref) == pytest.approx(0.75)
    assert semantic_score("w1", "m1", vectors, ref) == pytest.approx(0.25)


def test_semantic_score_none_when_vector_missing():
    vectors = {"m1": uv([1, 0], [1, 0])}
    ref = SemanticReference([0.1, 0.5])
    assert semantic_score("m1", "w1", vectors, ref) is None
    assert semantic_score("w1", "m1", vectors, ref) is None


def test_zero_vector_counts_as_zero_similarity():
    vectors = {"m1": uv([0, 0], [0, 0]), "w1": uv([1, 0], [1, 0])}
    ref = SemanticReference.build([man("m1"), woman("w1")], vectors, Params())
    assert list(ref.values) == [0.0, 0.0]
    assert semantic_score("m1", "w1", vectors, ref) == pytest.approx(0.5)


class CountingModel(FakeEmbeddingModel):
    def __init__(self):
        super().__init__(dim=6)
        self.batches = []

    def embed(self, texts):
        self.batches.append(len(texts))
        return super().embed(texts)


def test_embed_pool_with_fake_model_and_roundtrip(tmp_path):
    pool = [man(f"m{i:02d}") for i in range(40)] + [woman("w1"), woman("w2", texts=Texts()),
                                                    woman("w3", texts=Texts(self_description="我", ideal_partner=" "))]
    model = CountingModel()
    vectors = embed_pool(pool, model)
    assert set(vectors) == {f"m{i:02d}" for i in range(40)} | {"w1"}      # 文字为空的用户被跳过
    assert all(n <= 64 for n in model.batches) and sum(model.batches) == 82
    expected = model.embed([pool[0].texts.self_description, pool[0].texts.ideal_partner])
    assert vectors["m00"] == uv(*expected)
    path = tmp_path / "v.json"
    save_vectors(vectors, path, model_name="fake")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert (data["model"], data["dim"]) == ("fake", 6)
    assert set(data["vectors"]["w1"]) == {"self", "want", "self_sha256", "want_sha256"}
    assert load_vectors(path, pool) == vectors


def test_load_vectors_rejects_mixed_dimensions(tmp_path):
    path = tmp_path / "v.json"
    pool = [man("a"), woman("b")]
    save_vectors(embed_pool(pool, FakeEmbeddingModel(dim=2)), path, model_name="fake")
    data = json.loads(path.read_text(encoding="utf-8"))

    data["vectors"]["b"]["self"].append(0)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(VectorError, match="b"):
        load_vectors(path, pool)
    data["vectors"]["b"]["self"].pop()
    data["vectors"]["a"]["want"].append(0)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(VectorError, match="a"):
        load_vectors(path, pool)
    del data["vectors"]["a"]["want"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(VectorError):
        load_vectors(path, pool)


def test_embed_cli_writes_file(tmp_path, capsys):
    pool_path, out = tmp_path / "pool.json", tmp_path / "out" / "vectors.json"
    pool = [man("m1"), woman("w1")]
    save_pool(pool, pool_path)
    assert embed_main(["--pool", str(pool_path), "--model", "fake", "--out", str(out)]) == 0
    vectors = load_vectors(out, pool)
    assert set(vectors) == {"m1", "w1"}
    assert json.loads(out.read_text(encoding="utf-8"))["model"] == "fake"
    assert str(out) in capsys.readouterr().out
