
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.document_service import DocumentService


@pytest.fixture
def document_service():
    embedding_service = MagicMock()
    qdrant_store = MagicMock()

    return DocumentService(
        embedding_service=embedding_service,
        qdrant_store=qdrant_store,
    )


def test_add_document_success(document_service, tmp_path):
    pdf_path = tmp_path / "guide.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 test")

    pages = [
        {
            "document_name": "guide.pdf",
            "page_number": 1,
            "text": "Gençlerin ekonomik sorunları vardır.",
        }
    ]

    chunks = [
        {
            "chunk_id": 0,
            "document_name": "guide.pdf",
            "page_number": 1,
            "text": "Gençlerin ekonomik sorunları vardır.",
        }
    ]

    with (
        patch(
            "app.document_service.calculate_document_id",
            return_value="test-document-id",
        ),
        patch(
            "app.document_service.extract_pdf_pages",
            return_value=pages,
        ),
        patch(
            "app.document_service.chunk_pages",
            return_value=chunks,
        ),
    ):
        result = document_service.add_document(pdf_path)

    assert result == {
        "document_id": "test-document-id",
        "document_name": "guide.pdf",
        "page_count": 1,
        "chunk_count": 1,
    }

    document_service.embedding_service.encode_texts.assert_called_once_with(
        ["Gençlerin ekonomik sorunları vardır."]
    )

    document_service.qdrant_store.upsert_chunks.assert_called_once()


def test_add_document_rejects_non_pdf(document_service, tmp_path):
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("This is not a PDF.", encoding="utf-8")

    with pytest.raises(ValueError, match="Only PDF"):
        document_service.add_document(txt_path)

    document_service.qdrant_store.upsert_chunks.assert_not_called()



def test_add_document_rejects_empty_pdf(document_service, tmp_path):
    pdf_path = tmp_path / "empty.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 test")

    with (
        patch(
            "app.document_service.extract_pdf_pages",
            return_value=[],
        ),
        patch(
            "app.document_service.chunk_pages",
            return_value=[],
        ),
        pytest.raises(
            ValueError,
            match="No readable text",
        ),
    ):
        document_service.add_document(pdf_path)

    document_service.embedding_service.encode_texts.assert_not_called()
    document_service.qdrant_store.upsert_chunks.assert_not_called()



def test_add_document_rejects_missing_file(document_service):
    missing_path = Path("nonexistent_document_12345.pdf")

    with pytest.raises(FileNotFoundError):
        document_service.add_document(missing_path)

    document_service.qdrant_store.upsert_chunks.assert_not_called()



def test_delete_document_success(document_service):
    document_id = "sample-document-id"

    document_service.delete_document(document_id)

    document_service.qdrant_store.delete_document.assert_called_once_with(
        document_id
    )


def test_delete_document_rejects_empty_id(document_service):
    with pytest.raises(ValueError, match="must not be empty"):
        document_service.delete_document("   ")

    document_service.qdrant_store.delete_document.assert_not_called()


def test_delete_document_rejects_invalid_type(document_service):
    with pytest.raises(TypeError, match="must be a string"):
        document_service.delete_document(None)

    document_service.qdrant_store.delete_document.assert_not_called()



def test_list_documents_returns_stored_documents(
    document_service,
):
    """Return documents provided by the Qdrant store."""

    expected_documents = [
        {
            "document_id": "document-123",
            "document_name": "sample.pdf",
            "page_count": 2,
            "chunk_count": 5,
        },
        {
            "document_id": "document-456",
            "document_name": "research.pdf",
            "page_count": 4,
            "chunk_count": 12,
        },
    ]

    document_service.qdrant_store.list_documents.return_value = (
        expected_documents
    )

    result = document_service.list_documents()

    assert result == expected_documents

    document_service.qdrant_store.list_documents.assert_called_once_with()
