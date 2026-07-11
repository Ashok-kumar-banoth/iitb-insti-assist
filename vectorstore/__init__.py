"""Vector store package for FAISS-backed indexing."""

from .faiss_store import FAISSStore
from .index_manager import IndexManager

__all__ = ["FAISSStore", "IndexManager"]
