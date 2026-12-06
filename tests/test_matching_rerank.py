import json
from functools import lru_cache

import pytest

from matchmaker.bench.matching import hard_violations
from matchmaker.evaluate import DirectionResult, PairResult
from matchmaker.llm import FakeChatModel, FakeEmbeddingModel
from matchmaker.matching.embed import embed_pool
from matchmaker.matching.engine import MatchCandidate, MatchEngine
from matchmaker.matching.rerank import LLMReranker, apply_rerank, select_for_rerank
from matchmaker.params import Params
from matchmaker.synth import load_pool
from tests.matching_helpers import AS_OF, D, POOLS_DIR, man, woman

_EMPTY = DirectionResult(passed=True, results=(), pending_fields=(), unknown_hard_count=0)


def cand(a, b, mutual):
    return MatchCandidate(a_id=a, b_id=b, mutual=mutual, a_to_b=mutual, b_to_a=mutual, structural=(1.0, 1.0),
                          semantic=(None, None), filter=PairResult(True, _EMPTY, _EMPTY), pending={a: (), b: ()})


class ScriptedReranker:
    """按调用顺序返回预先给定的结果；结果是异常类时抛出它。"""

    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def score(self, a, b):
        self.calls.append((a.user_id, b.user_id))
        r = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(r, type) and issubclass(r, Exception):
            raise r("精排失败")
        return r


def profiles_for(cands):
    ids = {i for c in cands for i in (c.a_id, c.b_id)}
    return {i: (man(i) if i.startswith("m") else woman(i)) for i in ids}


def test_select_takes_union_of_each_users_top_k():
    mutual = {("m1", "w1"): .9, ("m1", "w2"): .5, ("m1", "w3"): .4,
              ("m2", "w1"): .8, ("m2", "w2"): .7, ("m2", "w3"): .3,
              ("m3", "w1"): .6, ("m3", "w2"): .2, ("m3", "w3"): .1}
    cands = [cand(a, b, s) for (a, b), s in mutual.items()]
    # 男方各自最好的都是 w1；w1 选 m1，w2 选 m2，w3 选 m1
    assert select_for_rerank(cands, 1) == {("m1", "w1"), ("m2", "w1"), ("m3", "w1"), ("m2", "w2"), ("m1", "w3")}
    assert select_for_rerank(cands, 3) == set(mutual)
    assert select_for_rerank(cands, 0) == set()


def test_select_breaks_ties_by_other_id():
    cands = [cand("m1", "w1", .5), cand("m2", "w1", .5), cand("m2", "w2", .9)]
    assert select_for_rerank(cands, 1) == {("m1", "w1"), ("m2", "w2")}


def test_apply_blends_selected_pairs():
    # 原 mutual 0.6，reranker 返回 1.0，beta 0.5 → 0.8，llm_score == 1.0；未选中的不变
    cands = [cand("m1", "w1", .6), cand("m1", "w2", .3), cand("m2", "w2", .9)]
    out = apply_rerank(cands, profiles_for(cands), ScriptedReranker([1.0]), Params(llm_rerank_top_k=1))
    assert [(c.a_id, c.b_id) for c in out] == [("m1", "w1"), ("m1", "w2"), ("m2", "w2")]
    assert (out[0].mutual, out[0].llm_score) == (pytest.approx(0.8), 1.0)
    assert out[1] == cands[1]
    assert (out[2].mutual, out[2].llm_score) == (pytest.approx(0.95), 1.0)
    assert (out[0].a_to_b, out[0].b_to_a) == (0.6, 0.6)                    # 方向分不变


def test_beta_comes_from_params():
    cands = [cand("m1", "w1", .6)]
    out = apply_rerank(cands, profiles_for(cands), ScriptedReranker([0.0]), Params(llm_rerank_beta=0.25))
    assert out[0].mutual == pytest.approx(0.45)


def test_failures_keep_original_and_set_is_unchanged():
    # reranker 依次返回 None、1.7、抛异常、0.4：前三对不变，第四对混合；输出的 (a_id, b_id) 序列与输入相同
    cands = [cand("m1", "w1", .6), cand("m1", "w2", .6), cand("m2", "w1", .6), cand("m2", "w2", .6)]
    reranker = ScriptedReranker([None, 1.7, RuntimeError, 0.4])
    out = apply_rerank(cands, profiles_for(cands), reranker, Params())
    assert reranker.calls == [(c.a_id, c.b_id) for c in cands]
    assert [(c.a_id, c.b_id) for c in out] == [(c.a_id, c.b_id) for c in cands]
    assert out[:3] == cands[:3]
    assert (out[3].mutual, out[3].llm_score) == (pytest.approx(0.5), 0.4)


@pytest.mark.parametrize("bad", [-0.1, float("nan"), True, "0.5"])
def test_other_invalid_scores_keep_original(bad):
    cands = [cand("m1", "w1", .6)]
    assert apply_rerank(cands, profiles_for(cands), ScriptedReranker([bad]), Params()) == cands


def test_llm_reranker_parses_score():
    model = FakeChatModel([json.dumps({"score": 0.7, "reason": "两人生活节奏接近"}, ensure_ascii=False)],
                          allow_profile_data=True)
    assert LLMReranker(model, D, AS_OF).score(man("m1"), woman("w1")) == 0.7
    assert model.calls[0]["json_mode"] is True


def test_llm_reranker_returns_none_on_garbage():
    model = FakeChatModel(["不是 JSON", "还是不是", "{坏的"], allow_profile_data=True)
    assert LLMReranker(model, D, AS_OF).score(man("m1"), woman("w1")) is None
    assert len(model.calls) == 3


@pytest.mark.parametrize("reply", ['{"score": 1.5, "reason": "x"}', '{"reason": "x"}', '{"score": "高", "reason": "x"}'])
def test_llm_reranker_returns_none_on_bad_score(reply):
    assert LLMReranker(FakeChatModel([reply], allow_profile_data=True), D, AS_OF).score(man("m1"), woman("w1")) is None


def test_prompt_contains_both_cards_and_no_traits():
    model = FakeChatModel(['{"score": 0.5, "reason": "x"}'], allow_profile_data=True)
    LLMReranker(model, D, AS_OF).score(man("m1"), woman("w1"))
    content = "\n".join(m["content"] for m in model.calls[0]["messages"])
    assert "小王" not in content and "小林" not in content
    assert man("m1").texts.self_description in content
    assert "隐藏" not in content and "trait" not in content.lower()
    assert "m1" not in content and "w1" not in content          # 不把用户 id 交给模型


@lru_cache(maxsize=None)
def _launch():
    pool = load_pool(POOLS_DIR / "launch.json")
    return pool, embed_pool(pool, FakeEmbeddingModel())


class HashReranker:
    def __init__(self):
        self.calls = 0

    def score(self, a, b, as_of):
        self.calls += 1
        return (sum(map(ord, a.user_id + b.user_id)) % 101) / 100


def test_engine_ignores_reranker_when_disabled():
    pool, vectors = _launch()
    reranker = HashReranker()
    e = MatchEngine(D, Params(), vectors=vectors, reranker=reranker)
    assert e.name == "engine-B"
    e.candidates(pool, AS_OF); e.assign(pool, AS_OF)
    assert reranker.calls == 0
    assert all(c.llm_score is None for c in e.candidates(pool, AS_OF))


def test_engine_c_keeps_hard_filter_and_candidate_set():
    pool, vectors = _launch()
    off = MatchEngine(D, Params(), vectors=vectors).candidates(pool, AS_OF)
    reranker = HashReranker()
    e = MatchEngine(D, Params(llm_rerank_enabled=True), vectors=vectors, reranker=reranker)
    assert e.name == "engine-B"
    on = e.candidates(pool, AS_OF)
    assert e.name == "engine-C"
    assert [(c.a_id, c.b_id) for c in on] == [(c.a_id, c.b_id) for c in off]
    assert any(c.llm_score is not None for c in on) and on != off
    assert hard_violations(e.score_pairs(pool, AS_OF), pool, D, AS_OF) == 0
    assert hard_violations(e.assign(pool, AS_OF), pool, D, AS_OF) == 0
    calls = reranker.calls
    assert calls == len(select_for_rerank(off, Params().llm_rerank_top_k))
    e.assign(pool, AS_OF)
    assert reranker.calls == calls                              # 同一个池子不重复调用模型
    # 负责人决定：没有向量只开精排时不叫 engine-C（计划：有向量且精排生效才是 C）
    no_vectors = MatchEngine(D, Params(llm_rerank_enabled=True), reranker=HashReranker())
    no_vectors.candidates([man(), woman()], AS_OF)
    assert no_vectors.name == "engine-A+rerank"
