"""匹配引擎（PRD 9.2 第 0 到 7 步）。实现阶段一的 Matcher 协议，可以直接被匹配 benchmark 评分。

全部是对内存中 Profile 的纯函数计算：不碰数据库，不联网。语义分只读取预先算好的向量。
精排（第 6 步）只在给了 reranker 且 params.llm_rerank_enabled 为真时调用。
"""

from __future__ import annotations

import json
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from datetime import date
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping, Sequence

from matchmaker.bench.matching.labels import pool_hash
from matchmaker.bench.matching.matchers import ScoredPair, split_valid
from matchmaker.dictionary import FieldDictionary
from matchmaker.evaluate import PairResult, hard_filter
from matchmaker.matching.context import (
    MatchContext,
    exclusion_reason,
    free_slots,
    pool_ready,
    reliability_of,
    wait_bonus,
)
from matchmaker.matching.scoring import direction_score, mutual_score, structural_score
from matchmaker.matching.semantic import SemanticReference, VectorStore, semantic_score
from matchmaker.params import Params
from matchmaker.profile import Profile

if TYPE_CHECKING:
    from matchmaker.matching.rerank import Reranker


@dataclass(frozen=True)
class MatchCandidate:
    a_id: str                                          # a_id < b_id
    b_id: str
    mutual: float
    a_to_b: float
    b_to_a: float
    structural: tuple[float, float]                    # (a→b, b→a)
    semantic: tuple[float | None, float | None]
    filter: PairResult                                 # 逐条偏好的判断明细（PRD 9.4），方向与 a、b 对应
    pending: Mapping[str, tuple[str, ...]]             # 用户 id → 需要去问这个用户的字段（只读，缓存里共享）
    llm_score: float | None = None
    ranking: float | None = None                       # 排序分，只在分配结果里有值

    def as_scored_pair(self) -> ScoredPair:
        return ScoredPair(self.a_id, self.b_id, self.mutual, self.a_to_b, self.b_to_a)


@dataclass(frozen=True)
class _PairBase:
    """一对候选中与 α、未知惩罚、阈值无关的部分，可以在参数网格的各行之间复用。"""
    a_id: str
    b_id: str
    filter: PairResult
    structural: tuple[float, float]
    semantic: tuple[float | None, float | None]


# 只在第 4 步之后才用到的参数：改变它们不需要重算硬条件、结构分和语义分
_POST_BASE_PARAMS = frozenset({
    "alpha", "unknown_hard_penalty", "unknown_hard_penalty_floor", "min_mutual_score",
    "llm_rerank_enabled", "llm_rerank_top_k", "llm_rerank_beta",
    "wait_bonus_per_day", "wait_bonus_cap", "reliability_initial", "reliability_min",
})
_CACHE_SIZE = 8


def _lru_get(cache: OrderedDict, key):
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    return None


def _lru_put(cache: OrderedDict, key, value) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > _CACHE_SIZE:
        cache.popitem(last=False)


class MatchEngine:
    """匹配引擎。name："engine-A" 没有向量；"engine-B" 有向量；"engine-C" 有向量且精排生效；
    "engine-A+rerank" 没有向量但精排生效。

    同样的输入（池子、向量、上下文、参数）得到同样的输出，与池子里档案的顺序无关。
    内部按池子内容的哈希缓存计算结果，档案被原地修改后会重新计算；向量和上下文在构造之后视为不变，
    换了向量或上下文请新建引擎。
    """

    def __init__(self, dictionary: FieldDictionary, params: Params, *, vectors: VectorStore | None = None,
                 context: MatchContext | None = None, reranker: "Reranker | None" = None,
                 reference_seed: int = 0):
        self.dictionary = dictionary
        self.params = params
        self.vectors = vectors
        self.context = context if context is not None else MatchContext()
        self.reranker = reranker
        self.reference_seed = reference_seed
        self._base_cache: OrderedDict = OrderedDict()       # 可以在 with_params 派生的引擎之间共享
        self._cand_cache: OrderedDict = OrderedDict()       # 只属于本引擎（含精排结果，避免重复调用模型）

    @property
    def rerank_active(self) -> bool:
        return self.reranker is not None and self.params.llm_rerank_enabled

    @property
    def name(self) -> str:
        if self.vectors is None:
            return "engine-A+rerank" if self.rerank_active else "engine-A"
        return "engine-C" if self.rerank_active else "engine-B"

    def with_params(self, params: Params) -> "MatchEngine":
        """同样的字典、向量、上下文和精排器，换一组参数。与 α、阈值无关的计算结果在两者之间共享。"""
        other = MatchEngine(self.dictionary, params, vectors=self.vectors, context=self.context,
                            reranker=self.reranker, reference_seed=self.reference_seed)
        other._base_cache = self._base_cache
        return other

    # ------------------------------------------------------------ 第 0 到 3 步

    def _bases(self, valid: list[Profile], digest: str, as_of: date) -> list[_PairBase]:
        relevant = self.params.model_dump(exclude=set(_POST_BASE_PARAMS))
        key = (digest, as_of, json.dumps(relevant, sort_keys=True))
        cached = _lru_get(self._base_cache, key)
        if cached is not None:
            return cached
        d, p, ctx, vectors = self.dictionary, self.params, self.context, self.vectors
        reference = (SemanticReference.build(valid, vectors, p, seed=self.reference_seed)
                     if vectors is not None else None)
        bases: list[_PairBase] = []
        for i, a in enumerate(valid):
            for b in valid[i + 1:]:
                if exclusion_reason(a, b, ctx, p, as_of) is not None:
                    continue
                result = hard_filter(a, b, d, as_of)
                if not result.passed:
                    continue
                structural = (structural_score(result.a_to_b, b, d, as_of, p),
                              structural_score(result.b_to_a, a, d, as_of, p))
                if reference is None:
                    semantic: tuple[float | None, float | None] = (None, None)
                else:
                    semantic = (semantic_score(a.user_id, b.user_id, vectors, reference),
                                semantic_score(b.user_id, a.user_id, vectors, reference))
                bases.append(_PairBase(a.user_id, b.user_id, result, structural, semantic))
        _lru_put(self._base_cache, key, bases)
        return bases

    def _candidate(self, base: _PairBase) -> MatchCandidate:
        p, f = self.params, base.filter
        a_to_b = direction_score(base.structural[0], base.semantic[0], f.a_to_b.unknown_hard_count, p)
        b_to_a = direction_score(base.structural[1], base.semantic[1], f.b_to_a.unknown_hard_count, p)
        return MatchCandidate(
            a_id=base.a_id, b_id=base.b_id, mutual=mutual_score(a_to_b, b_to_a), a_to_b=a_to_b, b_to_a=b_to_a,
            structural=base.structural, semantic=base.semantic, filter=f,
            pending=MappingProxyType({base.b_id: f.a_to_b.pending_fields, base.a_id: f.b_to_a.pending_fields}),
        )

    def candidates(self, pool: Sequence[Profile], as_of: date) -> list[MatchCandidate]:
        """第 0 到 6 步：所有可以配对且通过硬条件的配对，按 (a_id, b_id) 排序，不按阈值过滤。"""
        valid, _ = split_valid(pool, self.dictionary, as_of)
        valid.sort(key=lambda p: p.user_id)
        digest = pool_hash(valid)
        cached = _lru_get(self._cand_cache, (digest, as_of))
        if cached is not None:
            return list(cached)
        cands = [self._candidate(b) for b in self._bases(valid, digest, as_of)]
        if self.rerank_active:
            from matchmaker.matching.rerank import apply_rerank
            cands = apply_rerank(cands, {p.user_id: p for p in valid}, self.reranker, self.params)
        cands.sort(key=lambda c: (c.a_id, c.b_id))
        _lru_put(self._cand_cache, (digest, as_of), tuple(cands))
        return cands

    # ------------------------------------------------------------ 第 7 步

    def assign_candidates(self, pool: Sequence[Profile], as_of: date) -> list[MatchCandidate]:
        """按名额分配（PRD 9.2 第 7 步）。返回成立的配对（带排序分），按成立的先后排列。"""
        p, ctx = self.params, self.context
        if not pool_ready(pool, p, self.dictionary, as_of):
            return []
        ranked = []
        for c in self.candidates(pool, as_of):
            if c.mutual < p.min_mutual_score:
                continue
            ranking = (c.mutual * min(reliability_of(c.a_id, ctx, p), reliability_of(c.b_id, ctx, p))
                       + max(wait_bonus(c.a_id, ctx, p), wait_bonus(c.b_id, ctx, p)))
            ranked.append(replace(c, ranking=ranking))
        ranked.sort(key=lambda c: (-c.ranking, c.a_id, c.b_id))
        used: Counter[str] = Counter()
        assigned: list[MatchCandidate] = []
        for c in ranked:
            if free_slots(c.a_id, ctx, p) - used[c.a_id] > 0 and free_slots(c.b_id, ctx, p) - used[c.b_id] > 0:
                assigned.append(c)
                used[c.a_id] += 1
                used[c.b_id] += 1
        return assigned

    # ------------------------------------------------------------ Matcher 协议

    def score_pairs(self, pool: Sequence[Profile], as_of: date) -> list[ScoredPair]:
        return [c.as_scored_pair() for c in self.candidates(pool, as_of)]

    def assign(self, pool: Sequence[Profile], as_of: date) -> list[ScoredPair]:
        return [c.as_scored_pair() for c in self.assign_candidates(pool, as_of)]
