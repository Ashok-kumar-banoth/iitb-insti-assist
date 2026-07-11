"""Application configuration and project-level constants."""

from pathlib import Path
from typing import Final

PROJECT_NAME: Final[str] = "IITB Insti-Assist Pro"
BASE_DIR: Final[Path] = Path(__file__).resolve().parent

DATA_DIR: Final[Path] = BASE_DIR / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"
VECTORSTORE_DIR: Final[Path] = DATA_DIR / "vectorstore"
LOGS_DIR: Final[Path] = BASE_DIR / "logs"

CHUNK_SIZE: Final[int] = 1000
CHUNK_OVERLAP: Final[int] = 200
EMBEDDING_MODEL_NAME: Final[str] = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL: Final[str] = "gemini-1.5-flash"
TOP_K: Final[int] = 5

ENV_FILE: Final[Path] = BASE_DIR / ".env"
