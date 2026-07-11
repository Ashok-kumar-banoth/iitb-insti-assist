"""FAISS-based vector store for storing embeddings and metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

from utils.logging_utils import setup_logging

logger = setup_logging("vectorstore.log")


class FAISSStore:
    """Manage a local FAISS index and synchronized metadata mapping."""

    def __init__(self, index_path: str | Path, metadata_path: Optional[str | Path] = None) -> None:
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path) if metadata_path is not None else self.index_path.with_suffix(".json")
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict[str, Any]] = []

    def create_index(self, embedding_dim: int) -> faiss.Index:
        """Create a new FAISS index for the provided embedding dimension."""
        self.index = faiss.IndexFlatL2(embedding_dim)
        logger.info("Created FAISS index with dimension %s.", embedding_dim)
        return self.index

    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        """Add embeddings and synchronized metadata to the index."""
        if self.index is None:
            self.create_index(embeddings.shape[1])
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")
        if embeddings.shape[0] != len(metadata):
            raise ValueError("Embedding count must match metadata count.")

        self.index.add(embeddings.astype(np.float32))
        self.metadata.extend(metadata)
        logger.info("Added %s vectors to FAISS index.", embeddings.shape[0])

    def save(self) -> None:
        """Save the FAISS index and metadata to disk."""
        if self.index is None:
            raise ValueError("No FAISS index available to save.")

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(self.metadata, handle, indent=2)
        logger.info("Saved FAISS index to %s", self.index_path)
        logger.info("Saved metadata to %s", self.metadata_path)

    def load(self) -> None:
        """Load the FAISS index and metadata from disk."""
        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {self.index_path}")
        self.index = faiss.read_index(str(self.index_path))
        if self.metadata_path.exists():
            with self.metadata_path.open("r", encoding="utf-8") as handle:
                self.metadata = json.load(handle)
        else:
            self.metadata = []
        logger.info("Loaded FAISS index from %s", self.index_path)

    def stats(self) -> Dict[str, Any]:
        """Return basic index statistics."""
        if self.index is None:
            raise ValueError("No FAISS index loaded or created.")
        return {
            "ntotal": int(self.index.ntotal),
            "dimension": int(self.index.d),
            "metadata_count": len(self.metadata),
        }
