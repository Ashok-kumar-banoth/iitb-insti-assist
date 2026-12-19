"""FAISS-based vector store for storing embeddings and metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

from documents.id_manager import IDManager
from documents.vector_metadata_store import VectorMetadataStore
from utils.logging_utils import setup_logging

logger = setup_logging("vectorstore.log")


class FAISSStore:
    """Manage a local FAISS index and synchronized metadata mapping."""

    def __init__(
        self,
        index_path: str | Path,
        metadata_path: Optional[str | Path] = None
    ) -> None:

        self.index_path = Path(index_path)

        self.vector_metadata_path = (
            Path(metadata_path)
            if metadata_path is not None
            else self.index_path.with_suffix(".vectors.json")
        )

        # ID manager path stored alongside vector metadata
        self.id_store_path = self.vector_metadata_path.with_suffix(".ids.json")

        self.index: Optional[faiss.Index] = None

        # vector_id -> metadata mapping
        self.vector_metadata = VectorMetadataStore(
            self.vector_metadata_path
        )

        self.id_manager = IDManager(
            self.id_store_path
        )

    def create_index(self, embedding_dim: int) -> faiss.Index:
        """
        Create a FAISS index with persistent IDs.
        """

        base = faiss.IndexFlatL2(embedding_dim)

        try:
            self.index = faiss.IndexIDMap2(base)
        except Exception:
            self.index = faiss.IndexIDMap(base)

        logger.info(
            "Created FAISS index with dimension %s (ID-mapped).",
            embedding_dim
        )

        return self.index


    def add_embeddings(
        self,
        embeddings: np.ndarray,
        metadata: List[Dict[str, Any]]
    ) -> List[int]:

        """
        Add embeddings with persistent vector IDs.
        """

        if embeddings.ndim != 2:
            raise ValueError(
                "Embeddings must be a 2D array."
            )

        if embeddings.shape[0] != len(metadata):
            raise ValueError(
                "Embedding count must match metadata count."
            )


        if self.index is None:
            self.create_index(
                embeddings.shape[1]
            )


        count = embeddings.shape[0]

        ids = self.id_manager.allocate_ids(count)

        ids_array = np.array(
            ids,
            dtype="int64"
        )


        vectors = np.asarray(embeddings, dtype=np.float32).copy()
        if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Embeddings must contain only finite, nonzero vectors.")
        faiss.normalize_L2(vectors)
        self.index.add_with_ids(
            vectors,
            ids_array
        )


        entries = {}

        for vector_id, meta in zip(ids, metadata):

            item = dict(meta)

            item["vector_id"] = int(vector_id)

            entries[int(vector_id)] = item


        self.vector_metadata.add_entries(
            entries
        )


        logger.info(
            "Added %s vectors to FAISS index with IDs %s.",
            count,
            ids[:3]
        )

        return ids



    def save(self) -> None:
        """
        Persist FAISS index.
        """

        if self.index is None:
            raise ValueError(
                "No FAISS index available to save."
            )


        self.index_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )


        faiss.write_index(
            self.index,
            str(self.index_path)
        )


        logger.info(
            "Saved FAISS index to %s",
            self.index_path
        )


        logger.info(
            "Vector metadata persisted to %s",
            self.vector_metadata.path
        )



    def load(self) -> None:
        """
        Load FAISS index.
        """

        if not self.index_path.exists():

            self.index = None

            logger.warning(
                "FAISS index file missing; vector metadata loaded without index."
            )

            return


        self.index = faiss.read_index(
            str(self.index_path)
        )


        logger.info(
            "Loaded FAISS index from %s",
            self.index_path
        )



    def stats(self) -> Dict[str, Any]:
        """
        Return index statistics.
        """

        if self.index is None:

            return {
                "ntotal": 0,
                "dimension": 0,
                "metadata_count": len(
                    self.vector_metadata.get_all()
                )
            }


        return {

            "ntotal": int(
                self.index.ntotal
            ),

            "dimension": int(
                self.index.d
            ),

            "metadata_count": len(
                self.vector_metadata.get_all()
            )

        }



    @property
    def metadata(self) -> List[Dict[str, Any]]:
        """
        Backward compatible metadata list.
        """

        return list(
            self.vector_metadata.get_all().values()
        )



    def get_metadata_by_vector_id(
        self,
        vector_id: int
    ) -> Optional[Dict[str, Any]]:

        return self.vector_metadata.get_all().get(
            int(vector_id)
        )



    def get_vector_ids_for_document(
        self,
        document_id: str
    ) -> List[int]:

        return self.vector_metadata.get_ids_for_document(
            document_id
        )



    def remove_ids(
        self,
        ids: List[int]
    ) -> None:

        """
        Remove vectors by persistent IDs
        and immediately persist changes.
        """

        if not ids:
            return


        if self.index is None:
            return


        ids_array = np.array(
            ids,
            dtype="int64"
        )


        try:

            selector = faiss.IDSelectorBatch(
                ids_array
            )

            self.index.remove_ids(
                selector
            )


        except Exception:

            try:

                self.index.remove_ids(
                    ids_array
                )

            except Exception as exc:

                logger.error(
                    "Failed to remove ids from FAISS index: %s",
                    exc
                )

                raise



        # Remove metadata mapping
        self.vector_metadata.remove_ids(
            ids
        )


        # IMPORTANT:
        # Persist updated FAISS index after deletion
        self.save()


        logger.info(
            "Removed %s vectors from FAISS index.",
            len(ids)
        )