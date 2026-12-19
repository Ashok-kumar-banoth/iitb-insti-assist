"""Application configuration and project-level constants."""

import os
from pathlib import Path
from typing import Final

from dotenv import load_dotenv

PROJECT_NAME: Final[str] = "IITB Insti-Assist Pro"
BASE_DIR: Final[Path] = Path(__file__).resolve().parent
ENV_FILE: Final[Path] = BASE_DIR / ".env"
load_dotenv(ENV_FILE)

DATA_DIR: Final[Path] = BASE_DIR / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"
VECTORSTORE_DIR: Final[Path] = DATA_DIR / "vectorstore"
LOGS_DIR: Final[Path] = BASE_DIR / "logs"

CHUNK_SIZE: Final[int] = 1000
CHUNK_OVERLAP: Final[int] = 200
EMBEDDING_MODEL_NAME: Final[str] = "sentence-transformers/all-MiniLM-L6-v2"
LLM_PROVIDER: Final[str] = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
GEMINI_MODEL: Final[str] = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GROQ_MODEL: Final[str] = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OPENAI_MODEL: Final[str] = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
ANTHROPIC_MODEL: Final[str] = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
LLM_MODEL: Final[str] = os.getenv(
    "LLM_MODEL",
    {
        "gemini": GEMINI_MODEL,
        "groq": GROQ_MODEL,
        "openai": OPENAI_MODEL,
        "anthropic": ANTHROPIC_MODEL,
    }.get(LLM_PROVIDER, "unknown"),
)
TOP_K: Final[int] = 5
VECTORSTORE_INDEX_FILE: Final[Path] = VECTORSTORE_DIR / "passages.index"
VECTORSTORE_METADATA_FILE: Final[Path] = VECTORSTORE_DIR / "passages.json"
BM25_INDEX_FILE: Final[Path] = VECTORSTORE_DIR / "bm25.json"
DOCUMENT_METADATA_FILE: Final[Path] = VECTORSTORE_DIR / "documents.json"
RETRIEVAL_MODE: Final[str] = os.getenv("RETRIEVAL_MODE", "adaptive").strip().lower()  # dense, bm25, hybrid, adaptive
DENSE_TOP_K: Final[int] = 10
BM25_TOP_K: Final[int] = 10
FINAL_TOP_K: Final[int] = 5
RRF_K: Final[int] = 60

CROSS_ENCODER_MODEL: Final[str] = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_CANDIDATE_K: Final[int] = 20
RERANKER_FINAL_K: Final[int] = 5
RERANKING_ENABLED: Final[bool] = True

QUERY_EXPANSION_ENABLED: Final[bool] = True
CLASSIFICATION_ENABLED: Final[bool] = True
QUERY_REWRITING_ENABLED: Final[bool] = True

