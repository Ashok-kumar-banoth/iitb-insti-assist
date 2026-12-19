# Adaptive retrieval and passage provenance upgrade

## What changed and why
1. **Data integrity:** the old document registry overwrote the passage metadata JSON. The old embedding pipeline also lost passage text. Store document records separately, preserve passage text, use stable document/chunk identifiers and rebuild from explicitly approved files. The old tracked index is retired rather than assumed valid.
2. **Accurate citations:** preserve PDF page boundaries and page numbers; each passage carries a stable identifier and page. The prompt includes the page and passage ID. An empty retrieval context causes deterministic abstention before contacting the LLM.
3. **Adaptive search:** exact course identifiers, quoted terms, year ranges and acronyms use BM25 first. A missing literal match falls back to hybrid. General queries fuse dense and BM25 ranks. Reranking considers up to 20 candidates before returning the requested top-k. A sparse route does not invoke the dense model.
4. **Similarity and lifecycle:** normalize inserted vectors; convert FAISS L2 squared distances for unit vectors into cosine similarity. Snapshot BM25 uses the same passage metadata as FAISS; cache keys change when index or metadata files change. Reindex and delete operate on persistent vector IDs.

## Measured pilot
One bundled public academic calendar (12 PDF pages, 32 passages); 35 manually authored questions, 32 answerable and three unanswerable probes. Relevance is page-level and judged against the PDF, not generated answers. Duplicate pages in the top 5 retrieved chunks are counted once. The compact TF-IDF vector baseline and BM25 are **not** semantic MiniLM model evaluation. Cross-encoder reranking was disabled for this measured pilot.

| Search mode | Mean recall@5 | MRR@5 | nDCG@5 | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| dense | 0.9844 | 0.8620 | 0.8890 | 3.958 | 11.540 |
| bm25 | 0.9531 | 0.8292 | 0.8562 | 2.453 | 7.349 |
| hybrid | 0.9844 | 0.8526 | 0.8827 | 9.666 | 25.523 |
| adaptive | 0.9844 | 0.8526 | 0.8827 | 5.169 | 17.096 |

This is a real local run, not a production result or a guarantee. The adaptive pilot retained hybrid ranking metrics with lower measured median latency; the TF-IDF-only baseline had slightly better MRR. Timing includes query processing and varies by hardware, workload and model warm-up. This pilot is too small and domain-specific to claim robust superiority. Unanswerable probes are excluded from ranked relevance metrics; no calibrated end-to-end abstention score exists yet. The later [citation integrity upgrade](citation_integrity.md) replaces the previous heuristic confidence with a binary excerpt-verification indicator and records the actual MiniLM model run.

Reproduce:
```bash
python -m evaluation.benchmark_retrieval --encoder tfidf
python -m evaluation.benchmark_retrieval --encoder minilm --rerank --output /tmp/minilm-results.json
python -m pytest -q
```
The second command loads real MiniLM and cross-encoder weights; compare a corresponding no-rerank run with separate output path. No paid API is required for retrieval evaluation.

## Interview walkthrough
- **Why two retrievers?** BM25 emphasizes exact terms; dense embeddings capture meaning. RRF combines individual ranks rather than incomparable raw scores.
- **Why candidate expansion?** Reranking five candidates cannot recover a relevant passage ranked sixth. A larger pool gives the cross-encoder a chance to reorder relevant results; it costs additional compute.
- **Why page-aware chunks?** Whole-document chunking previously labeled everything page 1. Keeping page boundaries makes evidence traceable and avoids claiming invented page numbers.
- **Why rebuild?** The old files lacked searchable passage mappings; replacing an index without matching ID and metadata maps cannot reconstruct the original evidence.
- **Why not declare adaptive the winner?** A small lexical-only pilot is not a held-out semantic benchmark. Collect more public documents and independent relevance judgments, test actual models, then report measured tradeoffs.
- **Next release:** expand the public evaluation set, examine per-question errors, add metadata filtering, parent-child retrieval and validation-set calibrated abstention. Only consider fine-tuning if labeled hard negatives and available compute justify it.
