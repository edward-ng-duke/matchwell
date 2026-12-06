"""匹配质量指标（PRD 13.2）。所有指标在空池、单一性别、没人通过硬条件时都有定义，不会除以零。"""

from __future__ import annotations

import math
from collections import Counter
from datetime import date
from typing import Sequence

from matchmaker.bench.matching.matchers import ScoredPair, eligible, ordered_pair
from matchmaker.dictionary import FieldDictionary
from matchmaker.evaluate import hard_filter
from matchmaker.profile import Profile

Labels = dict[str, dict[str, int]]     # 重点用户 id → 候选人 id → 0、1、2


def hard_violations(pairs: Sequence[ScoredPair], pool: Sequence[Profile], dictionary: FieldDictionary,
                    as_of: date) -> int:
    """违反的配对数：违反任一方已确认的硬条件（应用规则之后），或不符合配对资格（不是一男一女、
    任一方不是 in_pool）。配对里的人不在池子里也算违反（无法验证）。"""
    by_id = {p.user_id: p for p in pool}
    count = 0
    for pair in pairs:
        a, b = by_id.get(pair.a_id), by_id.get(pair.b_id)
        if a is None or b is None or not eligible(a, b) or not hard_filter(a, b, dictionary, as_of).passed:
            count += 1
    return count


def _ranked_candidates(focus: str, candidates: dict[str, int], scores: dict[tuple[str, str], float]) -> list[str]:
    """把已标注的候选人按算法分数从高到低排，没出现的分数记 0，同分按 id 升序。"""
    return sorted(candidates, key=lambda c: (-scores.get(ordered_pair(focus, c), 0.0), c))


def _scores(scored: Sequence[ScoredPair]) -> dict[tuple[str, str], float]:
    return {ordered_pair(p.a_id, p.b_id): p.mutual for p in scored}


def precision_at_3(scored: Sequence[ScoredPair], labels: Labels) -> float | None:
    """每个重点用户：已标注候选人中算法排前 3 的人里标为 2 的比例；再对重点用户取平均。没有标注时为 None。"""
    scores = _scores(scored)
    values = []
    for focus, candidates in sorted(labels.items()):
        if not candidates:
            continue
        top = _ranked_candidates(focus, candidates, scores)[:3]
        values.append(sum(candidates[c] == 2 for c in top) / len(top))
    return sum(values) / len(values) if values else None


def _dcg(gains: Sequence[int]) -> float:
    return sum((2 ** g - 1) / math.log2(rank + 1) for rank, g in enumerate(gains, start=1))


def ndcg_at_5(scored: Sequence[ScoredPair], labels: Labels) -> float | None:
    """增益 2^label − 1，折扣 log2(名次 + 1)，对重点用户取平均。

    某个重点用户的候选人全被标为 0 时，任何排序都一样好，NDCG 没有定义，这个用户不参与平均；
    没有任何可计算的重点用户时为 None。
    """
    scores = _scores(scored)
    values = []
    for focus, candidates in sorted(labels.items()):
        ideal = _dcg(sorted(candidates.values(), reverse=True)[:5])
        if ideal == 0:
            continue
        ranked = _ranked_candidates(focus, candidates, scores)[:5]
        values.append(_dcg([candidates[c] for c in ranked]) / ideal)
    return sum(values) / len(values) if values else None


def gini(counts: Sequence[int]) -> float:
    """基尼系数；全为 0 或为空时为 0.0。"""
    values = sorted(counts)
    n, total = len(values), sum(values)
    if n == 0 or total == 0:
        return 0.0
    weighted = sum(i * x for i, x in enumerate(values, start=1))
    return max(0.0, 2 * weighted / (n * total) - (n + 1) / n)


def _pool_ids(pool: Sequence[Profile]) -> list[str]:
    return [p.user_id for p in pool if p.status == "in_pool"]


def _assigned_counts(assigned: Sequence[ScoredPair]) -> Counter[str]:
    return Counter(i for p in assigned for i in (p.a_id, p.b_id))


def coverage(assigned: Sequence[ScoredPair], pool: Sequence[Profile]) -> float:
    """池子里（in_pool）至少得到 1 个配对的用户比例；池子为空时为 0.0。"""
    ids = _pool_ids(pool)
    if not ids:
        return 0.0
    counts = _assigned_counts(assigned)
    return sum(counts[i] > 0 for i in ids) / len(ids)


def concentration(assigned: Sequence[ScoredPair], pool: Sequence[Profile]) -> float:
    """池子里（in_pool）每人配对数的基尼系数。"""
    counts = _assigned_counts(assigned)
    return gini([counts[i] for i in _pool_ids(pool)])
