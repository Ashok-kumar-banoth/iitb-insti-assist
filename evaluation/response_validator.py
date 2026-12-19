"""Gate model output on citation integrity before presenting or storing it."""
from __future__ import annotations

from typing import Sequence

from generation.generator import GeneratedAnswer
from llm.base import FALLBACK_RESPONSE
from retrieval.models import RetrievalResult
from observability import get_current_trace, get_metrics_collector, trace_stage
from .groundedness import GroundednessChecker, cited_passage_indices, normalize_answer_format
from .models import EvaluationResult
from utils.logging_utils import setup_logging

logger = setup_logging("generation.log")


class ResponseValidator:
    """Accept only exact, source-attributed excerpts or the explicit abstention."""

    def __init__(self, groundedness_checker: GroundednessChecker | None = None, confidence_estimator=None) -> None:
        self.groundedness_checker = groundedness_checker or GroundednessChecker()
        # Legacy argument retained for compatibility; retrieval scores are not probabilities.

    def validate(self, generated_answer: GeneratedAnswer, retrieval_results: Sequence[RetrievalResult]) -> EvaluationResult:
        with trace_stage("evaluation"):
            # Normalize display wrappers only if the original answer failed.
            # The same exact citation check still gates every excerpt.
            accepted, errors = self.groundedness_checker.check(generated_answer.answer, retrieval_results)
            if not accepted and errors and isinstance(generated_answer.answer, str):
                candidate = normalize_answer_format(generated_answer.answer)
                if candidate != generated_answer.answer:
                    accepted, errors = self.groundedness_checker.check(candidate, retrieval_results)
                    if accepted:
                        generated_answer.answer = candidate
            if accepted is False:
                logger.info("Citation gate: %s", "; ".join(errors) if errors else "model abstained")
            # A binary integrity indicator, deliberately not calibrated confidence.
            integrity = float(accepted)
            generated_answer.grounded = accepted
            generated_answer.confidence_score = integrity
            generated_answer.unsupported_claims = errors
            if accepted:
                cited = [retrieval_results[i].chunk for i in cited_passage_indices(generated_answer.answer)]
                generated_answer.used_chunks = [chunk.chunk_id for chunk in cited]
                generated_answer.sources = list(dict.fromkeys(str(chunk.metadata.get("document_name") or chunk.metadata.get("filename") or chunk.source) for chunk in cited))
            else:
                generated_answer.answer = FALLBACK_RESPONSE
                generated_answer.used_chunks = []
                generated_answer.sources = []

        result = EvaluationResult(grounded=accepted, confidence_score=integrity,
            reason="All excerpts match their cited passages; relevance is not verified." if accepted else "No verified extractive answer.",
            retrieved_sources=generated_answer.sources, unsupported_claims=errors)
        trace = get_current_trace()
        if trace is not None:
            get_metrics_collector().record(trace.trace_id, confidence_score=integrity, groundedness=accepted)
        return result
