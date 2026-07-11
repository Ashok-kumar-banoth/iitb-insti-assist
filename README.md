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

The project is currently in its foundational stage. No application runtime is implemented yet.

To run the project in a future stage, use:

```bash
python -m app
```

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

## License

This project is intended for educational and prototyping purposes.
