"""Reproducible page-level retrieval pilot on the public calendar only.

Offline TF-IDF vector search is an explicitly labelled lexical baseline;
--encoder minilm tests the production sentence-transformer instead.
No LLM key is needed. Report unanswerable probes separately, not as accuracy.
"""
from __future__ import annotations
import argparse
import json
import math
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from config import RAW_DATA_DIR
from embeddings.embedding_pipeline import EmbeddingPipeline
from embeddings.embedder import Embedder
from ingestion.pdf_loader import PDFLoader
from preprocessing.chunk_pipeline import ChunkPipeline
from retrieval.snapshot import build_retrievers
from retrieval.retrieval_pipeline import RetrievalPipeline
from vectorstore.faiss_store import FAISSStore


class LexicalVectorBaseline:
    """TF-IDF unigram/bigram vectors: small-corpus, CPU-only comparator."""

    def __init__(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(texts)
        self.embedding_dimension = len(self.vectorizer.vocabulary_)

    def encode_many_with_progress(self, texts):
        vectors = self.vectorizer.transform(texts).toarray().astype(np.float32)
        # Reserve an out-of-vocabulary dimension to avoid invalid zero-vector queries.
        zeros = (np.linalg.norm(vectors, axis=1) == 0).astype(np.float32)
        return np.column_stack((vectors, zeros))

    def encode_single(self, query):
        return self.encode_many_with_progress([query])[0]


def metrics(ranked, relevant, k):
    unique = list(dict.fromkeys(ranked[:k]))
    hits = [int(page in relevant) for page in unique]
    dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {"recall": len(set(unique) & relevant) / len(relevant),
            "mrr": next((1.0 / (i + 1) for i, h in enumerate(hits) if h), 0.0),
            "ndcg": dcg / ideal}


def run(encoder="tfidf", k=5, rerank=False):
    if k < 1:
        raise ValueError("k must be positive")
    fixture = json.loads((Path(__file__).parent / "benchmarks/calendar_questions.json").read_text())
    doc = PDFLoader(str(RAW_DATA_DIR / fixture["document"])).load()
    doc.source = fixture["document"]
    chunks = ChunkPipeline().process_documents([doc])
    embedder = LexicalVectorBaseline([c.text for c in chunks]) if encoder == "tfidf" else Embedder()
    embeddings, metadata = EmbeddingPipeline(embedder).embed_chunks(chunks)
    report = {"encoder": encoder, "corpus": fixture["document"],
              "scope": fixture["label_scope"], "passages": len(chunks), "k": k,
              "reranking": rerank, "modes": {}}
    with TemporaryDirectory() as temp:
        store = FAISSStore(Path(temp)/"passages.index", Path(temp)/"passages.json")
        store.add_embeddings(embeddings, metadata)
        dense, bm25, hybrid = build_retrievers(store)
        for mode in ("dense", "bm25", "hybrid", "adaptive"):
            pipeline = RetrievalPipeline(embedder=embedder, retriever=dense, bm25_retriever=bm25,
                                         hybrid_retriever=hybrid, retrieval_mode=mode, reranking_enabled=rerank)
            rows = []
            for item in fixture["queries"]:
                start = time.perf_counter()
                results = pipeline.retrieve(item["question"], top_k=k)
                elapsed = (time.perf_counter()-start)*1000
                if rerank and any(r.retrieval_method != "cross_encoder" for r in results):
                    raise RuntimeError("Cross-encoder reranking was requested but fell back; benchmark aborted.")
                ranked = [int(r.chunk.metadata["page_number"]) for r in results]
                relevant = set(item["relevant_pages"])
                rows.append({"id": item["id"], "pages": ranked, "relevant_pages": sorted(relevant),
                             "route": results[0].metadata.get("retrieval_route") if results else None,
                             "retrieval_method": results[0].retrieval_method if results else None,
                             "latency_ms": round(elapsed, 3),
                             "metrics": metrics(ranked, relevant, k) if relevant else None})
            scored = [r["metrics"] for r in rows if r["metrics"] is not None]
            latency = sorted(r["latency_ms"] for r in rows)
            report["modes"][mode] = {
                "answerable": len(scored), "unanswerable_probes": sum(r["metrics"] is None for r in rows),
                "mean_recall_at_k": round(statistics.mean(r["recall"] for r in scored), 4),
                "mrr_at_k": round(statistics.mean(r["mrr"] for r in scored), 4),
                "ndcg_at_k": round(statistics.mean(r["ndcg"] for r in scored), 4),
                "median_ms": round(statistics.median(latency), 3),
                "p95_ms": latency[math.ceil(.95 * len(latency))-1],
                "rows": rows}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=["tfidf","minilm"], default="tfidf")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("evaluation/benchmarks/pilot_results.json"))
    args = parser.parse_args()
    report = run(args.encoder, args.k, args.rerank)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    for mode, row in report["modes"].items():
        print(mode, {k:v for k,v in row.items() if k != "rows"})


if __name__ == "__main__":
    main()
