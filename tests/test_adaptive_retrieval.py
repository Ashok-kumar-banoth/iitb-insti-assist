"""Model-free regression tests for routing and candidate expansion."""
from pathlib import Path

import numpy as np

from ingestion.pdf_loader import PDFLoader
from preprocessing.chunk_pipeline import ChunkPipeline
from preprocessing.models import Chunk
from retrieval.adaptive import plan_search
from retrieval.models import RetrievalResult
from retrieval.retrieval_pipeline import RetrievalPipeline
from embeddings.embedding_pipeline import EmbeddingPipeline
from vectorstore.faiss_store import FAISSStore
from retrieval.snapshot import build_retrievers


class FakeEmbedder:
    calls = 0

    def encode_single(self, text):
        self.calls += 1
        return np.array([1., 0.], dtype=np.float32)

    def encode_many_with_progress(self, texts):
        return np.tile([1., 0.], (len(texts), 1)).astype(np.float32)


class FakeSearch:
    def __init__(self, text="CS101 course rules"):
        self.text = text
        self.calls = []

    def search(self, *args, top_k=None):
        self.calls.append(top_k)
        return [RetrievalResult(Chunk(str(i), self.text), 1., i + 1) for i in range(top_k)]


class FakeReranker:
    def rerank(self, query, results, top_k):
        self.candidates = len(results)
        return list(reversed(results))[:top_k]


def test_routes_exact_and_semantic():
    assert plan_search("When is CS101?").mode == "bm25"
    assert plan_search("What facilities are available?").mode == "hybrid"


def test_bm25_does_not_embed_and_keeps_candidate_pool():
    sparse, embedder, reranker = FakeSearch(), FakeEmbedder(), FakeReranker()
    pipeline = RetrievalPipeline(embedder=embedder, bm25_retriever=sparse, reranker=reranker,
                                 retrieval_mode="adaptive", candidate_k=12)
    result = pipeline.retrieve("CS101 rules", top_k=3)
    assert sparse.calls == [12]
    assert embedder.calls == 0
    assert reranker.candidates == 12
    assert len(result) == 3 and result[0].metadata["retrieval_route"] == "bm25"


def test_exact_search_falls_back_to_hybrid():
    sparse, hybrid, embedder = FakeSearch("unrelated text"), FakeSearch(), FakeEmbedder()
    pipeline = RetrievalPipeline(embedder=embedder, bm25_retriever=sparse, hybrid_retriever=hybrid,
                                 retrieval_mode="adaptive", reranking_enabled=False)
    result = pipeline.retrieve("CS101", top_k=2)
    assert embedder.calls == 1 and hybrid.calls == [2]
    assert result[0].metadata["retrieval_route"] == "hybrid"


def test_pdf_passage_provenance_and_snapshot(tmp_path: Path):
    pdf = Path(__file__).resolve().parents[1] / "data/raw/Academic_Calendar_2026-27_FINAL.pdf"
    document = PDFLoader(str(pdf)).load()
    document.metadata["document_id"] = "calendar"
    chunks = ChunkPipeline().process_documents([document])
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert {c.metadata["page_number"] for c in chunks} == set(range(1, 13))
    assert all(c.document_id == "calendar" and "page_texts" not in c.metadata for c in chunks)
    embeddings, records = EmbeddingPipeline(embedder=FakeEmbedder()).embed_chunks(chunks)
    assert all(r["text"] for r in records)
    store = FAISSStore(tmp_path / "passages.index", tmp_path / "passages.json")
    store.add_embeddings(embeddings, records)
    store.save()
    loaded = FAISSStore(tmp_path / "passages.index", tmp_path / "passages.json")
    loaded.load()
    dense, sparse, hybrid = build_retrievers(loaded)
    assert dense.search(np.array([1., 0.], dtype=np.float32), top_k=1)[0].score > 0.99
    assert sparse.search("winter vacation", top_k=1)[0].chunk.metadata["page_number"] == 5
