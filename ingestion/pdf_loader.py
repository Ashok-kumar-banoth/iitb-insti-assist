"""PDF document loader with pdfplumber first and pypdf fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

from .base_loader import BaseLoader, Document


class PDFLoader(BaseLoader):
    """Load PDF documents using pdfplumber and fall back to pypdf."""

    def __init__(self, source: str) -> None:
        super().__init__(source=source, document_type="pdf")
        self._metadata: Dict[str, Any] = {}

    def load(self) -> Document:
        """Load text content from a PDF file."""
        path = Path(self.source)

        if not path.exists():
            raise FileNotFoundError(f"PDF file does not exist: {self.source}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Unsupported file type for PDF loader: {path.suffix}")

        try:
            pages = self._extract_with_pdfplumber(path)
        except Exception as pdfplumber_error:  # pragma: no cover - defensive fallback
            self.logger.warning(
                "pdfplumber failed for %s: %s. Falling back to pypdf.",
                self.source,
                pdfplumber_error,
            )
            try:
                pages = self._extract_with_pypdf(path)
            except Exception as pypdf_error:
                self.logger.error("Failed to load PDF %s: %s", self.source, pypdf_error)
                raise RuntimeError(f"Unable to read PDF document: {self.source}") from pypdf_error

        text = "\n\n".join(page for page in pages if page.strip())
        total_pages = len(pages)
        self._metadata = {
            "filename": path.name,
            "document_name": path.stem,
            "page_texts": pages,
            "total_pages": total_pages,
        }

        document = Document(
            content=text,
            metadata=self._metadata,
            source=self.source,
            document_type=self.document_type,
        )
        self.validate(document)
        self.logger.info("Successfully loaded PDF document from %s", self.source)
        return document

    def validate(self, document: Document) -> None:
        """Ensure the loaded document contains readable content."""
        if not isinstance(document.content, str) or not document.content.strip():
            raise ValueError("PDF content is empty.")
        if not document.metadata.get("filename"):
            raise ValueError("PDF metadata is missing filename.")

    def get_metadata(self) -> Dict[str, Any]:
        """Return the metadata collected for the last load operation."""
        return self._metadata

    def _extract_with_pdfplumber(self, path: Path) -> list[str]:
        import pdfplumber

        with pdfplumber.open(str(path)) as pdf:
            return [self._extract_page(page) for page in pdf.pages]

    @staticmethod
    def _extract_page(page: Any) -> str:
        """Preserve table row associations, rather than interleaving column text.

        Only use detected, ruled tables. On ambiguous/failed detection, retain
        the original page text rather than losing content.
        """
        raw = (page.extract_text() or "").strip()
        try:
            tables = sorted(page.find_tables(), key=lambda table: table.bbox[1])
            if not tables:
                return raw
            parts = []
            x0, top, x1, bottom = page.bbox
            cursor = top
            for table in tables:
                _, start, _, end = table.bbox
                if start < cursor or end > bottom or end <= start:
                    return raw
                # Only serialize tables spanning the main text area; otherwise
                # a vertical crop could discard prose beside a narrow table.
                outside = page.crop((x0, start, x1, end)).filter(
                    lambda obj: obj.get("object_type") != "char"
                    or obj["x1"] <= table.bbox[0] or obj["x0"] >= table.bbox[2]
                )
                if (outside.extract_text() or "").strip():
                    return raw
                rows = [
                    " | ".join(" ".join(cell.split()) for cell in row if cell and cell.strip())
                    for row in table.extract()
                ]
                if not any(rows):
                    return raw
                if start > cursor:
                    parts.append(page.crop((x0, cursor, x1, start)).extract_text() or "")
                parts.extend(row for row in rows if row)
                cursor = end
            if cursor < bottom:
                parts.append(page.crop((x0, cursor, x1, bottom)).extract_text() or "")
            return "\n".join(part.strip() for part in parts if part.strip()) or raw
        except Exception:
            return raw

    def _extract_with_pypdf(self, path: Path) -> list[str]:
        from pypdf import PdfReader

        return [(page.extract_text() or "").strip() for page in PdfReader(str(path)).pages]
