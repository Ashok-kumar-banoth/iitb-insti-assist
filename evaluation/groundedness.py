"""Deterministic citation-integrity checks for an extractive answer contract."""
from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from llm.base import FALLBACK_RESPONSE
from retrieval.models import RetrievalResult

# A local citation refers to the exact position in the prompt, never a model-made ID.
_LINE = re.compile(r'^\s*[-*•]\s+(.+?)\s+\[P([1-9]\d*)\]\s*$')


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def normalize_answer_format(answer: str) -> str:
    """Remove harmless model formatting only; never rewrite factual content."""
    lines = answer.strip().splitlines()
    if len(lines) >= 2 and lines[0].strip() in {"```", "```text", "```markdown"} and lines[-1].strip() == "```":
        lines = lines[1:-1]
    result = []
    for line in lines:
        match = _LINE.fullmatch(line)
        if not match:
            result.append(line)
            continue
        excerpt, ordinal = match.groups()
        # Unwrap one or more balanced display wrappers, subject to the exact
        # text check below. Do not alter punctuation inside the excerpt.
        for _ in range(2):
            for left, right in (("**", "**"), ('"', '"'), ("“", "”"), ("`", "`")):
                if excerpt.startswith(left) and excerpt.endswith(right) and len(excerpt) > len(left) + len(right):
                    excerpt = excerpt[len(left):-len(right)].strip()
                    break
            else:
                break
        result.append(f"- {excerpt} [P{ordinal}]")
    return "\n".join(result).strip()


def cited_passage_indices(answer: str) -> list[int]:
    """Zero-based positions in the retrieval context for structurally valid lines."""
    return list(dict.fromkeys(int(m.group(2)) - 1 for line in answer.splitlines()
                              if (m := _LINE.fullmatch(line))))


class GroundednessChecker:
    """Require each nonblank bullet to quote a contiguous span from its cited passage.

    This validates provenance, not relevance, entailment or completeness. Exact
    extraction deliberately trades free-form synthesis for auditable evidence.
    """

    def check(self, answer: str, retrieval_results: Sequence[RetrievalResult]) -> tuple[bool, list[str]]:
        if not isinstance(answer, str) or not answer.strip():
            return False, ["empty answer"]
        if answer.strip() == FALLBACK_RESPONSE:
            return False, []
        if not retrieval_results:
            return False, ["no retrieved context"]
        errors = []
        for index, line in enumerate((line for line in answer.splitlines() if line.strip()), 1):
            match = _LINE.fullmatch(line)
            if not match:
                errors.append(f"line {index}: missing or malformed passage citation")
                continue
            excerpt, ordinal = match.group(1), int(match.group(2))
            if ordinal > len(retrieval_results):
                errors.append(f"line {index}: passage P{ordinal} was not retrieved")
                continue
            passage = _normalize(retrieval_results[ordinal - 1].chunk.text)
            quote = _normalize(excerpt)
            # Reject degenerate matches and substring matches inside longer words.
            if not quote or not re.search(r'(?<!\w)' + re.escape(quote) + r'(?!\w)', passage):
                errors.append(f"line {index}: excerpt does not match cited passage P{ordinal}")
        return not errors, errors
