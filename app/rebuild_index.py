"""Explicitly build a fresh passage index from approved public PDFs.

Never scans the raw directory automatically. Use --replace only when the UI
is stopped and rebuilding the named corpus is intentional.
"""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from config import RAW_DATA_DIR, VECTORSTORE_INDEX_FILE, VECTORSTORE_METADATA_FILE, DOCUMENT_METADATA_FILE
from documents.metadata_store import DocumentMetadata, MetadataStore
from embeddings.embedding_pipeline import EmbeddingPipeline
from ingestion.pdf_loader import PDFLoader
from preprocessing.chunk_pipeline import ChunkPipeline
from vectorstore.faiss_store import FAISSStore


def rebuild(paths: list[Path], *, replace: bool = False) -> int:
    outputs = [VECTORSTORE_INDEX_FILE, VECTORSTORE_METADATA_FILE,
               VECTORSTORE_METADATA_FILE.with_suffix(".ids.json"), DOCUMENT_METADATA_FILE]
    if not replace and any(path.exists() for path in outputs):
        raise FileExistsError("New index already exists. Stop the UI and pass --replace to rebuild explicitly.")
    # Only allow approved raw files and avoid private academic records.
    paths = [path.resolve() for path in paths]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Provide distinct approved PDF file paths.")
    all_chunks, registry = [], []
    chunk_pipeline = ChunkPipeline()
    for path in paths:
        if path.parent != RAW_DATA_DIR.resolve() or path.suffix.lower() != ".pdf" or path.name.lower() == "asc.pdf":
            raise ValueError("Use approved non-private PDFs directly under data/raw.")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        document_id = f"pdf_{digest[:16]}"
        doc = PDFLoader(str(path)).load()
        doc.source = path.name
        doc.metadata["document_id"] = document_id
        chunks = chunk_pipeline.process_documents([doc])
        all_chunks.extend(chunks)
        now = datetime.now(timezone.utc).isoformat()
        registry.append(DocumentMetadata(document_id, path.name, path.stem, now, "pdf", path.stat().st_size,
                                        int(doc.metadata["total_pages"]), len(chunks), "indexed", now, now, digest))
    embeddings, metadata = EmbeddingPipeline().embed_chunks(all_chunks)
    # Build the entire new snapshot before replacing live files.
    VECTORSTORE_INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=VECTORSTORE_INDEX_FILE.parent) as staging:
        temp = Path(staging)
        store = FAISSStore(temp / VECTORSTORE_INDEX_FILE.name, temp / VECTORSTORE_METADATA_FILE.name)
        store.add_embeddings(embeddings, metadata)
        store.save()
        doc_store = MetadataStore(temp / DOCUMENT_METADATA_FILE.name)
        for item in registry:
            doc_store.add(item)
        for output in outputs:
            (temp / output.name).replace(output)
    return len(all_chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs="*", type=Path, default=[RAW_DATA_DIR / "Academic_Calendar_2026-27_FINAL.pdf"])
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    print(f"Indexed {rebuild(args.pdfs, replace=args.replace)} passages.")


if __name__ == "__main__":
    main()
