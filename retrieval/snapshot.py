"""Build an in-memory lexical index from the same snapshot as dense retrieval."""
from __future__ import annotations
import faiss

from config import BM25_INDEX_FILE, DENSE_TOP_K, BM25_TOP_K, FINAL_TOP_K, RRF_K
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.retriever import Retriever


def build_retrievers(store):
    dense = Retriever(store, top_k=DENSE_TOP_K)
    metadata = store.metadata
    chunks = [dense._build_chunk_from_metadata(item) for item in metadata if item.get("text")]
    if store.index is None or not chunks or len(chunks) != store.index.ntotal:
        raise ValueError("FAISS index and searchable passage metadata do not match. Rebuild the index.")
    if hasattr(store.index, "id_map"):
        labels = set(map(int, faiss.vector_to_array(store.index.id_map)))
        if labels != set(store.vector_metadata.get_all()):
            raise ValueError("FAISS labels and passage metadata IDs differ. Rebuild the index.")
    sparse = BM25Retriever(BM25_INDEX_FILE, top_k=BM25_TOP_K)
    sparse.build(chunks, persist=False)
    hybrid = HybridRetriever(dense, sparse, dense_top_k=DENSE_TOP_K, bm25_top_k=BM25_TOP_K, final_top_k=FINAL_TOP_K, rrf_k=RRF_K)
    return dense, sparse, hybrid
