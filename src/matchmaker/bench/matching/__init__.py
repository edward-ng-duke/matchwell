"""匹配质量 benchmark（PRD 13.2）。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Mapping, Sequence

from matchmaker.bench.matching.labels import (
    LabelError,
    export_label_sheet,
    has_any_label,
    label_meta_path,
    labels_match_pool,
    load_labels,
    pool_hash,
)
from matchmaker.bench.matching.matchers import HardFilterOnlyMatcher, Matcher, ScoredPair, eligible, split_valid
from matchmaker.bench.matching.metrics import (
    Labels,
    candidate_stats,
    concentration,
    coverage,
    gini,
    hard_violations,
    ndcg_at_5,
    precision_at_3,
)
from matchmaker.dictionary import FieldDictionary
from matchmaker.params import Params
from matchmaker.profile import Profile
from matchmaker.score_precision import quantize_score


@dataclass
class MatchingReport:
    matcher: str
    metrics: dict[str, float | None]
    labeled_pairs: int
    invalid_profiles: list[str] = field(default_factory=list)   # 格式校验不通过、不参与匹配的用户 id
    label_status: str = "none"     # none：没给标注表；matched：标注表与池子对应；mismatched：不对应，标注指标不计算


def run(pool: Sequence[Profile], matcher: Matcher, labels: Labels, dictionary: FieldDictionary,
        as_of: date, *, traits: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None,
        pool_stats: Mapping[str, float | None] | None = None) -> MatchingReport:
    """评测一个匹配算法。

    traits：池子的隐藏特征（池子旁边有 <池名>.traits.json 时传入），用于计算 trait_agreement；不传时为 None。
    pool_stats：candidate_stats(pool, ...) 的结果。它只取决于池子，调参网格对同一池子的每一行复用，省去重算；
    不传时在这里计算。
    """
    # 延迟导入：diagnostics 依赖 matchmaker.matching，而 matchmaker.matching 又依赖本包的子模块
    from matchmaker.bench.matching.diagnostics import trait_agreement
    from matchmaker.matching.engine import MatchEngine

    _, invalid = split_valid(pool, dictionary, as_of)
    rerank_metrics = {"rerank_attempts": 0, "rerank_successes": 0, "rerank_fallbacks": 0}
    if isinstance(matcher, MatchEngine):
        scored, assigned, matcher_name, rerank_metrics = matcher.score_and_assign(pool, as_of)
    else:
        scored = matcher.score_pairs(pool, as_of)
        assigned = matcher.assign(pool, as_of)
        matcher_name = getattr(matcher, "name", type(matcher).__name__)
    # 硬条件违反数同时检查打分的配对和分配后的配对
    checked = {(p.a_id, p.b_id): p for p in [*scored, *assigned]}
    params = getattr(matcher, "params", None)
    threshold = quantize_score((params if isinstance(params, Params) else Params()).min_mutual_score)
    mutual_scores = [quantize_score(p.mutual) for p in scored if math.isfinite(p.mutual)]
    metrics: dict[str, float | None] = {
        "hard_violations": hard_violations(list(checked.values()), pool, dictionary, as_of),
        "precision_at_3": precision_at_3(scored, labels),
        "ndcg_at_5": ndcg_at_5(scored, labels),
        "coverage": coverage(assigned, pool),
        "concentration": concentration(assigned, pool),
        "scored_pairs": len(scored),
        "assigned_pairs": len(assigned),
        "invalid_profiles": len(invalid),
        "trait_agreement": trait_agreement(scored, traits) if traits else None,
        "mean_mutual": sum(mutual_scores) / len(mutual_scores) if mutual_scores else None,
        "pairs_above_threshold": sum(score >= threshold for score in mutual_scores),
        **rerank_metrics,
        **(dict(pool_stats) if pool_stats is not None else candidate_stats(pool, dictionary, as_of)),
    }
    return MatchingReport(matcher=matcher_name, metrics=metrics,
                          labeled_pairs=sum(len(v) for v in labels.values()), invalid_profiles=invalid)


__all__ = [
    "LabelError", "export_label_sheet", "has_any_label", "label_meta_path", "labels_match_pool", "load_labels",
    "pool_hash",
    "HardFilterOnlyMatcher", "Matcher", "ScoredPair", "eligible", "split_valid",
    "Labels", "candidate_stats", "concentration", "coverage", "gini", "hard_violations", "ndcg_at_5", "precision_at_3",
    "MatchingReport", "run",
]
