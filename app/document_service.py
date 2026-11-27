from pathlib import Path

from app.document_utils import calculate_document_id
from app.embedding_service import EmbeddingService
from app.pdf_reader import extract_pdf_pages
from app.qdrant_store import QdrantStore
from app.text_chunker import chunk_pages


class DocumentService:
    """Handle PDF ingestion and vector storage."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        qdrant_store: QdrantStore,
    ) -> None:
        self.embedding_service = embedding_service
        self.qdrant_store = qdrant_store

    def add_document(self, file_path: str | Path) -> dict:
        """Read, chunk, embed, and store a PDF document."""

        file_path = Path(file_path)

        if not file_path.is_file():
            raise FileNotFoundError(f"Document not found: {file_path}")

        if file_path.suffix.lower() != ".pdf":
            raise ValueError("Only PDF files are supported")

        document_id = calculate_document_id(file_path)

        pages = extract_pdf_pages(file_path)
        chunks = chunk_pages(pages)

        if not chunks:
            raise ValueError("No readable text found in the PDF")

        embeddings = self.embedding_service.encode_texts([chunk["text"] for chunk in chunks])

        self.qdrant_store.upsert_chunks(
            chunks=chunks,
            embeddings=embeddings,
            document_id=document_id,
        )

        return {
            "document_id": document_id,
            "document_name": file_path.name,
            "page_count": len(pages),
            "chunk_count": len(chunks),
        }

    def delete_document(self, document_id: str) -> None:
        """Remove a document's vectors from storage."""

        if not isinstance(document_id, str):
            raise TypeError("Document ID must be a string")

        if not document_id.strip():
            raise ValueError("Document ID must not be empty")

        self.qdrant_store.delete_document(document_id)

    def list_documents(self) -> list[dict]:
        """Return documents stored in Qdrant."""

        return self.qdrant_store.list_documents()
