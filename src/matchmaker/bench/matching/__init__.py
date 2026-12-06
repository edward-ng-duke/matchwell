"""匹配质量 benchmark（PRD 13.2）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Sequence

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
from matchmaker.profile import Profile


@dataclass
class MatchingReport:
    matcher: str
    metrics: dict[str, float | None]
    labeled_pairs: int
    invalid_profiles: list[str] = field(default_factory=list)   # 格式校验不通过、不参与匹配的用户 id
    label_status: str = "none"     # none：没给标注表；matched：标注表与池子对应；mismatched：不对应，标注指标不计算


def run(pool: Sequence[Profile], matcher: Matcher, labels: Labels, dictionary: FieldDictionary,
        as_of: date) -> MatchingReport:
    _, invalid = split_valid(pool, dictionary, as_of)
    scored = matcher.score_pairs(pool, as_of)
    assigned = matcher.assign(pool, as_of)
    # 硬条件违反数同时检查打分的配对和分配后的配对
    checked = {(p.a_id, p.b_id): p for p in [*scored, *assigned]}
    metrics: dict[str, float | None] = {
        "hard_violations": hard_violations(list(checked.values()), pool, dictionary, as_of),
        "precision_at_3": precision_at_3(scored, labels),
        "ndcg_at_5": ndcg_at_5(scored, labels),
        "coverage": coverage(assigned, pool),
        "concentration": concentration(assigned, pool),
        "scored_pairs": len(scored),
        "assigned_pairs": len(assigned),
        "invalid_profiles": len(invalid),
        **candidate_stats(pool, dictionary, as_of),
    }
    return MatchingReport(matcher=getattr(matcher, "name", type(matcher).__name__), metrics=metrics,
                          labeled_pairs=sum(len(v) for v in labels.values()), invalid_profiles=invalid)


__all__ = [
    "LabelError", "export_label_sheet", "has_any_label", "label_meta_path", "labels_match_pool", "load_labels",
    "pool_hash",
    "HardFilterOnlyMatcher", "Matcher", "ScoredPair", "eligible", "split_valid",
    "Labels", "candidate_stats", "concentration", "coverage", "gini", "hard_violations", "ndcg_at_5", "precision_at_3",
    "MatchingReport", "run",
]
