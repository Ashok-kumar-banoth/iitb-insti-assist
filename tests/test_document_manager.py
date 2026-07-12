"""Tests for the Document Manager and indexing workflows."""

from __future__ import annotations

from pathlib import Path
import io
import time

from documents.metadata_store import MetadataStore, DocumentMetadata
from documents.upload_handler import UploadHandler
from documents.document_manager import DocumentManager


def test_upload_and_duplicate_detection(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    metadata_path = tmp_path / "metadata.json"
    store = MetadataStore(metadata_path)
    handler = UploadHandler(raw_dir, store)

    file_content = b"PDF data page1"
    uploaded = io.BytesIO(file_content)
    uploaded.name = "test.pdf"

    metadata, created = handler.save_uploaded_file(uploaded)
    assert created is True
    assert metadata.filename == "test.pdf"
    assert store.exists_hash(metadata.hash)

    # duplicate
    uploaded2 = io.BytesIO(file_content)
    uploaded2.name = "copy.pdf"
    existing, created2 = handler.save_uploaded_file(uploaded2)
    assert created2 is False
    assert existing.document_id == metadata.document_id


def test_document_manager_indexing_and_deletion(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    index_path = tmp_path / "faiss.index"
    metadata_path = tmp_path / "faiss.json"

    # create fake pdf file
    pdf_path = raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    test_file = raw_dir / "doc.pdf"
    test_file.write_bytes(b"This is a test pdf content for indexing.")

    manager = DocumentManager(raw_dir=raw_dir, index_path=index_path, metadata_path=metadata_path)

    # simulate upload entry
    from documents.metadata_store import DocumentMetadata
    meta = DocumentMetadata(document_id="pdf_1_doc.pdf", filename="doc.pdf", title="doc", upload_time="now", document_type="pdf", file_size=123, pages=1, chunks=0, status="uploaded", hash="abc123")
    manager.metadata_store.add(meta)

    # start indexing (background)
    manager.reindex(document_id=meta.document_id)
    time.sleep(1)

    # delete
    manager.delete(meta.document_id)
    assert manager.metadata_store.get(meta.document_id) is None
