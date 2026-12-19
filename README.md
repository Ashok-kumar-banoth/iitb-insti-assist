# IITB Insti-Assist Pro

An evidence-grounded retrieval-augmented generation (RAG) assistant for approved IIT Bombay documents.

The assistant combines dense FAISS search, sparse BM25, reciprocal rank fusion (RRF), optional cross-encoder reranking, conversational context, source passages and request tracing. The adaptive router chooses a lexical-first path for exact identifiers and quoted terms; general questions use hybrid search.

## Architecture

```mermaid
flowchart TD
    A[Approved PDF] --> B[Page-aware passages]
    B --> C[MiniLM + FAISS]
    B --> D[BM25 snapshot]
    Q[Question] --> R[Adaptive query router]
    R --> C
    R --> D
    C --> F[Rank fusion / candidate pool]
    D --> F
    F --> S[Cross-encoder reranking]
    S --> G[LLM extracts and cites]
    G --> V[Citation integrity gate]
    V --> A2[Verified excerpts or abstention]
```

- **Indexing:** ruled PDF tables are serialized row by row so event/date associations stay together; each searchable passage retains text, document ID, chunk ID and the real PDF page number. Document-level registry and vector metadata are separate files.
- **Retrieval:** selectable dense, BM25, hybrid and adaptive modes. Sparse-only queries avoid the embedding call; reranking sees a larger candidate pool before top-k truncation.
- **Grounding:** prompts number passages and preserve real PDF pages. A deterministic extractive citation gate verifies each excerpt against its cited passage before chat display or storage, otherwise abstaining. Exact citation integrity does not prove relevance or factual correctness.
- **Evaluation:** the included public academic-calendar pilot has 32 answerable questions and three unanswerable probes. See [retrieval upgrade](docs/retrieval_upgrade.md) for measured results and limitations.

## Run locally

Use Python 3.11+ in a virtual environment.

```bash
pip install -r requirements.txt
python -m app.rebuild_index
streamlit run ui/app.py
```

Before launching the UI, copy `.env.example` to `.env` and configure a supported LLM provider and its key locally. Do not commit credentials. Building the production index and enabling cross-encoder reranking require the model files (download on first use). The first command for index construction builds the bundled, public academic calendar into new generated paths under `data/vectorstore/`. It does not scan the raw folder or include personal academic records. To rebuild explicitly, stop the UI and run `python -m app.rebuild_index --replace`.

`RETRIEVAL_MODE=adaptive` is the default; use `dense`, `bm25` or `hybrid` for a fixed mode. The sidebar Document Manager supports upload, reindex and deletion of approved documents. After upgrading an existing installation to table-aware extraction, use **Reindex** for each existing approved document; old indexes do not automatically change. Treat this tool as a local prototype; do not upload sensitive academic records to a public deployment.

Docker is also supported. Build the index on the host first (or run the index-building command in a container with the data volume mounted) and then start `docker compose up --build`. A configured LLM provider is required for chat generation. The Gemini provider uses `google-genai`; set `GEMINI_MODEL` explicitly if your account requires a different model.

## Test and benchmark

```bash
python -m pytest -q
python -m evaluation.benchmark_retrieval --encoder tfidf
# Optional: production encoder and reranker, when model weights are available
python -m evaluation.benchmark_retrieval --encoder minilm --rerank --output /tmp/minilm-results.json
```

The first benchmark uses TF-IDF vectors as a lightweight lexical baseline rather than MiniLM, and no LLM API. Results are page-level retrieval metrics, not answer-generation accuracy. The checked-in benchmark results predate table-aware ingestion; rerun them before making claims about the revised extraction pipeline. The actual MiniLM model has also been benchmarked; see [model-backed retrieval and citation integrity](docs/citation_integrity.md). BM25 performed best on this small calendar when reranking was disabled. See the [evaluation fixture](evaluation/benchmarks/calendar_questions.json), [pilot results](evaluation/benchmarks/pilot_results.json), and [document management](docs/document_management.md).

## Data and limitations

Generated indexes, local documents, logs and secrets are excluded from version control. Only the public demonstration calendar is bundled. A previously tracked personal PDF and broken generated index artifacts are removed from the updated tree; old Git history is not rewritten. Never ingest private documents without permission.

The academic-calendar question set is a small pilot, not a general campus QA benchmark. Use the dated source for exact schedules and check current institute notices before taking action. The project is educational and not an official IIT Bombay service.
