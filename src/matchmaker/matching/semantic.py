"""文本向量、全池参考分布和语义分（PRD 9.2 第 3 步）。

本模块只读取预先算好的向量，不调用任何模型。
"""

from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from matchmaker.matching.context import gender_of
from matchmaker.params import Params
from matchmaker.profile import Profile, is_number
from matchmaker.score_precision import quantize_score


class VectorError(ValueError):
    """向量的形状不对（维度不一致、缺字段、不是数字）。"""


@dataclass(frozen=True)
class UserVectors:
    self_vec: tuple[float, ...]       # "我是什么样的人"
    want_vec: tuple[float, ...]       # "我想找什么样的人"
    source_hashes: tuple[str, str] | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "self_vec", finite_vector(self.self_vec))
        object.__setattr__(self, "want_vec", finite_vector(self.want_vec))


VectorStore = Mapping[str, UserVectors]


def finite_vector(values: Sequence[float]) -> tuple[float, ...]:
    if not all(is_number(x) for x in values):
        raise VectorError("向量必须由有限数字组成")
    return tuple(float(x) for x in values)


def _unit(values: Sequence[float]) -> tuple[float, ...]:
    v = finite_vector(values)
    scale = max(map(abs, v), default=0.0)
    if scale == 0:
        return v
    scaled = tuple(x / scale for x in v)
    norm = math.hypot(*scaled)
    return tuple(x / norm for x in scaled)


def cosine(u: Sequence[float], v: Sequence[float]) -> float:
    """余弦相似度；任一为零向量时为 0.0。维度不同时抛 VectorError。"""
    if len(u) != len(v):
        raise VectorError(f"向量维度不一致：{len(u)} 与 {len(v)}")
    dot = math.fsum(a * b for a, b in zip(_unit(u), _unit(v)))
    return max(-1.0, min(1.0, dot))


def _similarity_key(value: float) -> float:
    if not is_number(value):
        raise VectorError("相似度必须是有限数字")
    return quantize_score(value)


class SemanticReference:
    """全池参考分布：原始相似度 cos(want, self) 的有序样本，用来把原始相似度换算成百分位。"""

    def __init__(self, values: Iterable[float]):
        self.values: tuple[float, ...] = tuple(sorted(map(_similarity_key, values)))

    @property
    def size(self) -> int:
        return len(self.values)

    @classmethod
    def build(cls, pool: Sequence[Profile], vectors: VectorStore, params: Params, *,
              seed: int = 0) -> "SemanticReference":
        """池子里所有 eligible 的有序对（两个方向各一次）中，双方都有向量的那些的原始相似度。
        数量超过 params.semantic_reference_max_samples 时，用 seed 抽样到这个数量。结果与池子的顺序无关。"""
        people = sorted((p for p in pool if p.status == "in_pool" and p.user_id in vectors),
                        key=lambda p: p.user_id)
        groups: dict[str, list[int]] = {"male": [], "female": []}
        genders = [gender_of(p) for p in people]
        for i, gender in enumerate(genders):
            if gender in ("male", "female"):
                groups[gender].append(i)

        # 每一行对应旧顺序中以 a 为首的所有异性配对，每对的两个方向仍相邻。
        rows: list[tuple[int, list[int], int]] = []
        ends: list[int] = []
        count = 0
        for i, gender in enumerate(genders):
            if gender not in ("male", "female"):
                continue
            others = groups["female" if gender == "male" else "male"]
            start = bisect.bisect_right(others, i)
            if start < len(others):
                count += 2 * (len(others) - start)
                rows.append((i, others, start))
                ends.append(count)

        def similarity_at(index: int) -> float:
            row = bisect.bisect_right(ends, index)
            i, others, start = rows[row]
            offset = index - (ends[row - 1] if row else 0)
            j = others[start + offset // 2]
            if offset % 2:
                i, j = j, i
            return cosine(vectors[people[i].user_id].want_vec, vectors[people[j].user_id].self_vec)

        limit = params.semantic_reference_max_samples
        indices = range(count)
        sampled = random.Random(seed).sample(indices, limit) if count > limit else indices
        return cls(similarity_at(index) for index in sampled)

    def percentile(self, raw: float) -> float:
        """（小于 raw 的个数 + 0.5 × 等于 raw 的个数）÷ 总数；参考分布为空时为 0.5。"""
        raw = _similarity_key(raw)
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
