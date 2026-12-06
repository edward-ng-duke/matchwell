"""诊断指标：算法分数与隐藏性格特征契合度的相关性（只用于 benchmark，不能用于真实匹配）。

隐藏特征只有虚拟用户才有。matchmaker.matching 不读取它们；这里把它们直接当作向量，
得到语义分的"上限参照"，用来衡量文字向量丢了多少信息。
"""

from __future__ import annotations

import math
from statistics import StatisticsError, correlation
from typing import Mapping, Sequence

from matchmaker.bench.matching.matchers import ScoredPair
from matchmaker.matching.semantic import UserVectors, cosine
from matchmaker.score_precision import quantize_score

Traits = Mapping[str, Mapping[str, float]]        # {"self": {维度: 取值}, "wanted": {维度: 取值}}


def _vec(values: Mapping[str, float]) -> tuple[float, ...]:
    return tuple(values[k] for k in sorted(values))


def trait_vectors(traits: Mapping[str, Traits]) -> dict[str, UserVectors]:
    """把隐藏特征直接当向量：self_vec 取 "self"，want_vec 取 "wanted"，维度按名称排序。只用于诊断。"""
    return {uid: UserVectors(_vec(t["self"]), _vec(t["wanted"])) for uid, t in traits.items()}


def trait_compatibility(a_id: str, b_id: str, traits: Mapping[str, Traits]) -> float:
    """sqrt(max(0, cos(a.wanted, b.self)) × max(0, cos(b.wanted, a.self)))，在 0 到 1 之间，对称。"""
    a, b = traits[a_id], traits[b_id]
    x = max(0.0, cosine(_vec(a["wanted"]), _vec(b["self"])))
    y = max(0.0, cosine(_vec(b["wanted"]), _vec(a["self"])))
    return math.sqrt(x * y)


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """皮尔逊相关系数；少于 3 个点或任一方方差为 0 时为 None。"""
    if len(xs) != len(ys):
        raise ValueError("两组数的个数不同")
    n = len(xs)
    if n < 3 or all(x == xs[0] for x in xs) or all(y == ys[0] for y in ys):
        return None
    try:
        return correlation(xs, ys)
    except StatisticsError:
        return None


def trait_agreement(scored: Sequence[ScoredPair], traits: Mapping[str, Traits]) -> float | None:
    """所有打分配对的 mutual 与 trait_compatibility 的相关系数。缺特征的配对跳过。"""
    xs: list[float] = []
    ys: list[float] = []
    for p in scored:
        if p.a_id in traits and p.b_id in traits and math.isfinite(p.mutual):
            xs.append(quantize_score(p.mutual))
            ys.append(trait_compatibility(p.a_id, p.b_id, traits))
    return pearson(xs, ys)


# ---------------------------------------------------------------- 评测时的向量来源

VECTOR_CHOICES_HELP = ("none：不用向量（方案 A）；fake：用假向量模型现算，语义分等于噪声，只检查流程；"
                       "traits：把池子旁边的隐藏特征当向量，是语义分的上限参照，只能用于诊断；"
                       "其他值：向量文件路径（python -m matchmaker.matching.embed 生成）")


def benchmark_vectors(option: str | None, pool, pool_path) -> dict[str, UserVectors] | None:
    """按评测命令行的 --vectors 取向量。none 或 None → None；traits 需要池子旁边有 <池名>.traits.json，
    否则抛 FileNotFoundError；其他值当作向量文件路径。"""
    from pathlib import Path

    from matchmaker.llm import FakeEmbeddingModel
    from matchmaker.matching.embed import embed_pool, load_vectors
    from matchmaker.synth import load_traits, traits_path_for

    if option is None or option == "none":
        return None
    if option == "fake":
        return embed_pool(pool, FakeEmbeddingModel())
    if option == "traits":
        path = traits_path_for(Path(pool_path))
        if not path.exists():
            raise FileNotFoundError(f"--vectors traits 需要池子旁边的特征文件 {path}，但它不存在")
        return trait_vectors(load_traits(path))
    return load_vectors(Path(option), pool)
