"""Deterministic query routing for adaptive search; no model/API call needed."""
from __future__ import annotations

import re
from dataclasses import dataclass

# Exact identifiers and quoted terms benefit from a lexical candidate pass.
_IDENTIFIER = re.compile(r'\b[A-Z]{2,5}\s*\d{2,5}[A-Z]?\b|\b[A-Z]{2,8}(?:/[A-Z]{2,8})?\b|\b\d{4}\s*[-–]\s*\d{2,4}\b|["“][^"”]+["”]')


@dataclass(frozen=True)
class SearchPlan:
    mode: str
    reason: str


def plan_search(query: str) -> SearchPlan:
    if not query.strip():
        raise ValueError("Query must not be empty.")
    if _IDENTIFIER.search(query):
        return SearchPlan("bm25", "exact identifier, date range or quoted phrase")
    return SearchPlan("hybrid", "general or semantic question")

def has_literal_evidence(query: str, text: str) -> bool:
    """Check explicit literals without substring false positives."""
    normalized = re.sub(r"\s+", " ", text.casefold())
    for match in _IDENTIFIER.finditer(query):
        literal = match.group().strip('"“”').casefold()
        parts = re.findall(r"[a-z0-9]+", literal)
        if parts and re.search(r"(?<![a-z0-9])" + r"[\s/–-]*".join(map(re.escape, parts)) + r"(?![a-z0-9])", normalized):
            return True
    return False
