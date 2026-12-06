"""匹配算法（PRD 第 9 节）。除 rerank 和 embed 之外的模块不调用任何模型。

embed（算向量、读写向量文件）不在这里导入，以便 python -m matchmaker.matching.embed 直接运行；
需要时 from matchmaker.matching.embed import embed_pool, load_vectors, save_vectors。
"""

from matchmaker.matching.context import (
    ExclusionReason,
    MatchContext,
    PairHistory,
    exclusion_reason,
    free_slots,
    pool_ready,
    reliability_of,
    wait_bonus,
)
from matchmaker.matching.engine import MatchCandidate, MatchEngine
from matchmaker.matching.pool_feedback import compatible_count, pool_is_small
from matchmaker.matching.rerank import LLMReranker, Reranker, apply_rerank, select_for_rerank
from matchmaker.matching.revalidate import Action, Stage, revalidate
from matchmaker.matching.scoring import direction_score, mutual_score, satisfaction, structural_score, unknown_penalty
from matchmaker.matching.semantic import (
    SemanticReference,
    UserVectors,
    VectorError,
    VectorStore,
    cosine,
    semantic_score,
)

__all__ = [
    "compatible_count", "pool_is_small", "Action", "Stage", "revalidate",
    "LLMReranker", "Reranker", "apply_rerank", "select_for_rerank",
    "MatchCandidate", "MatchEngine",
    "ExclusionReason", "MatchContext", "PairHistory", "exclusion_reason", "free_slots", "pool_ready",
    "reliability_of", "wait_bonus",
    "direction_score", "mutual_score", "satisfaction", "structural_score", "unknown_penalty",
    "SemanticReference", "UserVectors", "VectorError", "VectorStore", "cosine", "semantic_score",
]
