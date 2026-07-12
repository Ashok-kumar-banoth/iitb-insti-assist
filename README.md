# IITB Insti-Assist Pro

A production-oriented foundation for an AI-powered assistant tailored for IIT Bombay use cases.

## Project Overview

This repository provides the initial architecture and project structure for an AI application that will eventually support Retrieval-Augmented Generation (RAG) workflows. The current scope is intentionally limited to a clean, modular foundation without implementing business logic, retrieval, embeddings, or UI functionality.

## Features (Planned)

- Modular Python project structure for scalable AI application development
- Configuration-driven settings management
- Centralized logging setup
- Data and model artifact organization for future ingestion and retrieval workflows
- Extensible foundation for RAG, LLM orchestration, and document processing

## Architecture

The project follows a clean and modular architecture:

- Application entry points and orchestration live under the app layer.
- Configuration and environment handling are centralized in config and environment files.
- Data assets are separated into raw, processed, and vectorstore folders.
- Ingestion, preprocessing, embeddings, retrieval, and LLM responsibilities are isolated into dedicated modules.
- Shared utilities and tests are organized to support future expansion.

## Folder Structure

```text
app/
config/
data/
    raw/
    processed/
    vectorstore/
ingestion/
preprocessing/
embeddings/
retrieval/
llm/
rag/
utils/
tests/
docs/
```

## Installation

1. Clone the repository.
2. Create and activate a virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Running

The Streamlit application is now available in `ui/app.py`.

1. Create and activate a Python virtual environment:

```bash
python -m venv .venv
.venv\Scripts\Activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure environment variables by copying `.env.example` to `.env` and updating values:

```bash
copy .env.example .env
```

4. Set `GEMINI_API_KEY` in `.env`.

5. Run the Streamlit UI:

```bash
streamlit run ui/app.py
```

The app expects a FAISS vector store to exist under `data/vectorstore/` as `faiss.index` with corresponding metadata in `faiss.json`.

If the index is missing, the UI will show diagnostics and prompt you to build or load the vector store before using the assistant.

## Docker

Docker requires an `.env` file for the selected LLM provider. Create it from the example, add the appropriate API key, then start the application:

```bash
copy .env.example .env
docker compose up --build
```

Open [http://localhost:8501](http://localhost:8501). The compose configuration loads variables from `.env`, persists local `data/` into the container, and the image healthcheck polls Streamlit's `/_stcore/health` endpoint. To stop the service, run:

```bash
docker compose down
```

## Observability

Each chat request is assigned a trace ID, UTC timestamp, and session ID. The trace records the query-processing, memory-resolution, retrieval, reranking, prompt-building, generation, evaluation, and storage stages, including outcome, duration, and any error message. Structured JSONL events are written to `logs/observability.jsonl` without storing prompt contents.

The in-memory metrics collector powers the sidebar's **System Health** panel and captures retrieval/generation/first-token/total latency, retrieved chunk count and scores, provider and model, token usage, estimated cost, confidence, and groundedness. Provider prices are configurable through `LLM_PRICING_JSON` as USD per million tokens, for example:

```json
{"openai": {"input": 0.15, "output": 0.60}}
```

Tracing follows one request through connected components; logging records individual JSON events. Together they make hallucinations diagnosable: a low retrieval or reranker score, insufficient context, a weak groundedness result, and the generated response are all correlated by the same trace ID. This is the same general model used by LangSmith and OpenTelemetry: spans/stages nested under a request trace plus structured attributes and aggregate metrics, while remaining dependency-light and local to this application.

## Hybrid Retrieval

This project now supports three retrieval modes:

- `dense`: FAISS-based semantic retrieval using sentence-transformer embeddings.
- `bm25`: BM25 sparse retrieval using exact keyword matching over chunk text.
- `hybrid`: Reciprocal Rank Fusion of dense and BM25 results.

### Why the three approaches are needed

- Dense retrieval is strong for semantic matches, but it can miss exact keyword matches when the query contains terms that are not well represented in the embedding space.
- BM25 is strong for exact lexical overlap, but it misses semantic similarity when the query and documents use different phrasing.
- Hybrid retrieval combines both so the final ranking captures both semantic relevance and exact keyword coverage.

### Why Reciprocal Rank Fusion

Reciprocal Rank Fusion (RRF) aggregates ranked lists without depending on raw score scales from heterogeneous systems. It is preferred over simple average score fusion because it stabilizes contributions from each source and reduces bias from one retrieval model's scoring range.

## Tech Stack

- Python
- Streamlit
- Google Generative AI
- LangChain
- Sentence Transformers
- FAISS
- PyPDF / PDFPlumber
- NumPy / Pandas / scikit-learn
- Pytest

## Future Improvements

- Implement ingestion pipelines for documents and website content
- Add preprocessing and chunking workflows
- Introduce embeddings and vector search
- Build retrieval and LLM orchestration layers
- Add a user-facing interface and evaluation tests
 
## Document Management

The project includes a Document Management System for uploading, indexing, reindexing, and deleting documents from the UI. See [docs/document_management.md](docs/document_management.md) for full details.

## License

This project is intended for educational and prototyping purposes.
