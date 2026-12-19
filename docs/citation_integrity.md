# Citation integrity and model-backed retrieval

## Answer contract

The model receives numbered passages (`[P1]`, `[P2]`, etc.) with document and PDF page metadata. It selects short, contiguous excerpts as one bullet per citation. Before the application displays or stores the answer, a deterministic gate checks every nonblank line against the exact cited passage, allowing Unicode and whitespace normalization. Balanced display wrappers (such as quotation marks, bold and enclosing code fences) can be stripped and rechecked; no factual words or citations are rewritten. A missing, malformed, out-of-range, wrong-page or modified excerpt causes the entire answer to abstain. The relevant source cards display the corresponding passage label and page. The stored `used_chunks` list contains the cited passages, not every candidate.

This is an **extractive evidence mode** rather than unrestricted generative synthesis. It deliberately prioritizes traceability over fluency. A correct quotation can still be irrelevant, incomplete, selectively quoted or outdated. The gate is not an entailment model, fact checker, calibrated confidence estimator, or proof that the correct answer was found. The legacy confidence field is now a binary integrity indicator (0 = no verified answer, 1 = all excerpts match), not a probability. Raw retrieval scores from different retrieval methods are not compared as confidence probabilities.

The chat generates a complete candidate and validates it before rendering, rather than streaming unchecked text. The lower-level streaming API remains available for experimentation, but raw output from it must not be treated as verified. The system prompt treats retrieved text and conversation context as data rather than commands. This is a defense-in-depth design, not a guarantee against prompt injection.

## Table-aware ingestion

Ruled PDF tables retain event/date row associations in the indexed text. Ambiguous table layouts fall back to ordinary page extraction. Merged cells, revision markings and non-ruled tables can still require human verification. Reindex already-uploaded PDFs after upgrading. The benchmarks below use the earlier plain-text extractor and have not been rerun for the new table representation.

## Production MiniLM retrieval pilot (CPU, reranking disabled)

The actual `sentence-transformers/all-MiniLM-L6-v2` model was run on the same public calendar, 32 passages and 35 questions (32 answerable, three unanswerable probes). These are page-level ranking metrics, not answer accuracy. Full per-question results are in [minilm_results.json](../evaluation/benchmarks/minilm_results.json).

| Mode | Recall@5 | MRR@5 | nDCG@5 | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| Dense | 0.7969 | 0.6807 | 0.6992 | 15.474 | 19.061 |
| BM25 | 0.9531 | 0.8292 | 0.8562 | 1.451 | 2.003 |
| Hybrid | 0.8906 | 0.7969 | 0.8127 | 18.489 | 29.458 |
| Adaptive | 0.8906 | 0.7969 | 0.8127 | 17.362 | 21.082 |

BM25 outperforms MiniLM and hybrid on this calendar, which contains specialized labels, short dates, schedules and institutional terminology. Adaptive routes 8 of 35 questions to BM25 and retains hybrid's page-ranking metrics with lower median and p95 latency in this run. It does not outperform standalone BM25 here. The hybrid failure examples include autumn end-semester examinations (q12), National Education Day (q30) and Teachers' Day (q32); BM25 retrieves the relevant pages for those cases. Spring exam queries and ambiguities across multiple calendar pages still need improved retrieval. The correct choice of retrieval mode depends on the corpus; test broader documents before choosing a production default. On this calendar, BM25 is the strongest measured no-rerank choice.

## Reproduction and interview defense

```bash
python -m app.rebuild_index
python -m evaluation.benchmark_retrieval --encoder minilm --output evaluation/benchmarks/minilm_results.json
python -m evaluation.benchmark_retrieval --encoder minilm --rerank --output evaluation/benchmarks/minilm_rerank_results.json
python -m pytest -q
```

A benchmark with requested reranking now fails if it silently falls back to an un-reranked retrieval method. Run model measurements separately with the same CPU settings; timing depends on hardware, background load and model warmup. The public dataset has not been independently labeled or split into held-out evaluation data. No claim is made about LLM answer accuracy or live API behavior until provider-backed evaluation is run.

**Interview question:** Why not use embeddings for every query? Dense embeddings are useful for semantic paraphrases but can underperform exact terminology and dates. A lexical baseline, ablation and measured failure cases identify whether added model complexity is useful. The extractive gate prevents a model from presenting a modified quote as a real source; it cannot determine whether the chosen excerpt is the correct answer.

The Gemini adapter uses the maintained Google GenAI SDK ([migration guide](https://ai.google.dev/gemini-api/docs/migrate)) and a configurable model. Local unit tests use a provider mock; a live Gemini request requires an API key.
