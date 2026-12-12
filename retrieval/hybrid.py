"""Reciprocal Rank Fusion (RRF) hybrid retriever combining full BM25 and Vector rankings."""
from typing import Dict, List, Tuple
from .limits import validate_rrf_k, validate_top_k


def reciprocal_rank_fusion(
    bm25_ranking: List[Tuple[str, int, float]],
    vector_ranking: List[Tuple[str, int, float]],
    rrf_k: int = 60,
    w_bm25: float = 1.0,
    w_vector: float = 1.0,
    top_k: int | None = None,
) -> List[Tuple[str, int, float]]:
    """Fuse full 1-based page rankings using equal-weight RRF with deterministic tie-breaking."""
    validate_top_k(top_k)
    validate_rrf_k(rrf_k)
    fused: Dict[Tuple[str, int], float] = {}
    for rank, (sid, page_num, _) in enumerate(bm25_ranking, start=1):
        key = (sid, page_num)
        fused[key] = fused.get(key, 0.0) + w_bm25 / (rrf_k + rank)
    for rank, (sid, page_num, _) in enumerate(vector_ranking, start=1):
        key = (sid, page_num)
        fused[key] = fused.get(key, 0.0) + w_vector / (rrf_k + rank)

    ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    if top_k is not None:
        ranked = ranked[:top_k]
    return [(sid, pg, float(sc)) for (sid, pg), sc in ranked]


class HybridRetriever:
    """Combines full BM25 and Vector page rankings via RRF (k=60, equal weights) before top-k cutoff."""

    def __init__(self, bm25_retriever, vector_retriever, rrf_k: int = 60, w_bm25: float = 1.0, w_vector: float = 1.0):
        validate_rrf_k(rrf_k)
        self.bm25 = bm25_retriever
        self.vector = vector_retriever
        self.rrf_k = rrf_k
        self.w_bm25 = w_bm25
        self.w_vector = w_vector

    def retrieve(self, query: str, top_k: int | None = None) -> List[Tuple[str, int, float]]:
        validate_top_k(top_k)
        full_bm25 = self.bm25.retrieve(query, top_k=None)
        full_vector = self.vector.retrieve(query, top_k=None)
        return reciprocal_rank_fusion(
            full_bm25,
            full_vector,
            rrf_k=self.rrf_k,
            w_bm25=self.w_bm25,
            w_vector=self.w_vector,
            top_k=top_k,
        )
