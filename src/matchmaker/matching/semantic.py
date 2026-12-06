"""文本向量、全池参考分布和语义分（PRD 9.2 第 3 步）。

本模块只读取预先算好的向量，不调用任何模型。
"""

from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass
from typing import Mapping, Sequence

from matchmaker.bench.matching.matchers import eligible
from matchmaker.params import Params
from matchmaker.profile import Profile


class VectorError(ValueError):
    """向量的形状不对（维度不一致、缺字段、不是数字）。"""


@dataclass(frozen=True)
class UserVectors:
    self_vec: tuple[float, ...]       # "我是什么样的人"
    want_vec: tuple[float, ...]       # "我想找什么样的人"


VectorStore = Mapping[str, UserVectors]


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def cosine(u: Sequence[float], v: Sequence[float]) -> float:
    """余弦相似度；任一为零向量时为 0.0。维度不同时抛 VectorError。"""
    if len(u) != len(v):
        raise VectorError(f"向量维度不一致：{len(u)} 与 {len(v)}")
    nu, nv = _norm(u), _norm(v)
    if nu == 0 or nv == 0:
        return 0.0
    return sum(a * b for a, b in zip(u, v)) / (nu * nv)


class SemanticReference:
    """全池参考分布：原始相似度 cos(want, self) 的有序样本，用来把原始相似度换算成百分位。"""

    def __init__(self, values: Sequence[float]):
        self.values: tuple[float, ...] = tuple(sorted(values))

    @property
    def size(self) -> int:
        return len(self.values)

    @classmethod
    def build(cls, pool: Sequence[Profile], vectors: VectorStore, params: Params, *,
              seed: int = 0) -> "SemanticReference":
        """池子里所有 eligible 的有序对（两个方向各一次）中，双方都有向量的那些的原始相似度。
        数量超过 params.semantic_reference_max_samples 时，用 seed 抽样到这个数量。结果与池子的顺序无关。"""
        people = sorted((p for p in pool if p.user_id in vectors), key=lambda p: p.user_id)
        pairs: list[tuple[str, str]] = []
        for i, a in enumerate(people):
            for b in people[i + 1:]:
                if eligible(a, b):
                    pairs.append((a.user_id, b.user_id))
                    pairs.append((b.user_id, a.user_id))
        limit = params.semantic_reference_max_samples
        if len(pairs) > limit:
            pairs = random.Random(seed).sample(pairs, limit)
        return cls(cosine(vectors[o].want_vec, vectors[t].self_vec) for o, t in pairs)

    def percentile(self, raw: float) -> float:
        """（小于 raw 的个数 + 0.5 × 等于 raw 的个数）÷ 总数；参考分布为空时为 0.5。"""
        n = len(self.values)
        if n == 0:
            return 0.5
        lo = bisect.bisect_left(self.values, raw)
        hi = bisect.bisect_right(self.values, raw)
        return (lo + 0.5 * (hi - lo)) / n


def raw_similarity(owner_id: str, other_id: str, vectors: VectorStore) -> float | None:
    """cos(owner 想要的, other 是什么样)；任一方没有向量时为 None。"""
    owner, other = vectors.get(owner_id), vectors.get(other_id)
    if owner is None or other is None:
        return None
    return cosine(owner.want_vec, other.self_vec)


def semantic_score(owner_id: str, other_id: str, vectors: VectorStore,
                   reference: SemanticReference) -> float | None:
    """语义分（owner → other）：原始相似度在全池参考分布中的百分位。任一方没有向量时为 None。"""
    raw = raw_similarity(owner_id, other_id, vectors)
    return None if raw is None else reference.percentile(raw)
