"""Adaptive retrieval, preserving the candidate pool for second-stage reranking."""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

from config import CROSS_ENCODER_MODEL, RERANKER_CANDIDATE_K, RERANKER_FINAL_K, RERANKING_ENABLED
from embeddings.embedder import Embedder
from observability import get_current_trace, get_metrics_collector, trace_stage
from retrieval.adaptive import has_literal_evidence, plan_search
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.models import RetrievalResult
from retrieval.query_processor import QueryProcessor
from retrieval.reranker import Reranker
from retrieval.retriever import Retriever
from utils.logging_utils import setup_logging

logger = setup_logging("retrieval.log")


class RetrievalPipeline:
    """Retrieve via explicit dense/sparse/hybrid mode or deterministic adaptive routing."""

    def __init__(
        self,
        query_processor: Optional[QueryProcessor] = None,
        embedder: Optional[Embedder] = None,
        retriever: Optional[Retriever] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        hybrid_retriever: Optional[HybridRetriever] = None,
        reranker: Optional[Reranker] = None,
        retrieval_mode: str = "dense",
        *,
        reranking_enabled: bool = RERANKING_ENABLED,
        candidate_k: int = RERANKER_CANDIDATE_K,
    ) -> None:
        if retrieval_mode not in {"dense", "bm25", "hybrid", "adaptive"}:
            raise ValueError(f"Invalid retrieval_mode: {retrieval_mode}")
        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive")
        self.query_processor = query_processor or QueryProcessor()
        self.embedder = embedder or Embedder()
        self.retriever = retriever
        self.bm25_retriever = bm25_retriever
        self.hybrid_retriever = hybrid_retriever
        self.reranking_enabled = reranking_enabled
        self.candidate_k = candidate_k
        self.reranker = reranker or (Reranker(cross_encoder_model=CROSS_ENCODER_MODEL, candidate_k=candidate_k) if reranking_enabled else None)
        self.retrieval_mode = retrieval_mode

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievalResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        final_k = RERANKER_FINAL_K if top_k is None else top_k
        if final_k <= 0:
            raise ValueError("top_k must be positive.")
        with trace_stage("query_processing"):
            processed = self.query_processor.process(query)
        plan = plan_search(query) if self.retrieval_mode == "adaptive" else None
        mode = plan.mode if plan else self.retrieval_mode
        candidate_k = max(final_k, self.candidate_k) if self.reranking_enabled and self.reranker else final_k

        def search(selected: str) -> list[RetrievalResult]:
            if selected == "bm25":
                if self.bm25_retriever is None:
                    raise RuntimeError("BM25 retriever has not been configured.")
                # No dense model invocation for sparse-only searches.
                return self.bm25_retriever.search(processed, top_k=candidate_k)
            embedding = self.embedder.encode_single(processed)
            if selected == "dense":
                if self.retriever is None:
                    raise RuntimeError("Dense retriever has not been configured.")
                return self.retriever.search(embedding, top_k=candidate_k)
            if self.hybrid_retriever is None:
                raise RuntimeError("Hybrid retriever has not been configured.")
            return self.hybrid_retriever.search(processed, embedding, top_k=candidate_k)

        with trace_stage("retrieval"):
            results = search(mode)
            # Exact-query sparse retrieval can return unrelated zero-match passages.
            # Fall back to hybrid if no candidate contains the exact token/phrase.
            if plan and mode == "bm25":
                found = any(has_literal_evidence(query, result.chunk.text) for result in results)
                if not found:
                    mode = "hybrid"
                    results = search(mode)
        reason = plan.reason if plan else "explicit retrieval mode"
        if plan and mode != plan.mode:
            reason += "; no exact match, hybrid fallback"
        logger.info("Retrieval route: %s (%s), %d candidates", mode, reason, len(results))
        if self.reranking_enabled and self.reranker is not None and results:
            try:
                results = self.reranker.rerank(processed, results, top_k=final_k)
            except Exception as exc:
                logger.warning("Reranking failed; returning original ranking: %s", exc)
        results = [
            replace(result, rank=rank, metadata={**result.metadata, "retrieval_route": mode, "routing_reason": reason})
            for rank, result in enumerate(results[:final_k], start=1)
        ]
        trace = get_current_trace()
        if trace is not None:
            scores = [float(result.score) for result in results]
            get_metrics_collector().record(
                trace.trace_id, number_of_chunks=len(results),
                average_similarity_score=sum(scores) / len(scores) if scores else 0.0,
            )
        return results
