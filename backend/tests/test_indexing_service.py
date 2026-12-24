from unittest.mock import Mock, patch

import pytest

from app.ingestion.models import (
    DocumentPage,
    ParsedDocument,
    DocumentChunk
)

from app.services.indexing_service import IndexingService

@pytest.fixture
def sample_document():
    return ParsedDocument(
        document_id="doc-123",
        filename="authentication.pdf",
        total_pages=1,
        pages=[
            DocumentPage(
                page_number=1,
                text="JWT tokens authenticate API requests."
            )
        ]
    )

@pytest.fixture
def sample_chunks():
    return [
        DocumentChunk(
            chunk_id="chunk-1",
            document_id="doc-123",
            filename="authentication.pdf",
            page_number=1,
            chunk_index=0,
            text="JWT tokens authenticate API requests."
        )
    ]

@pytest.fixture
def dependencies():
    return {
        "dense": Mock(),
        "bm25": Mock(),
        "repository": Mock()
    }

def test_index_document_success(
    sample_document,
    sample_chunks,
    dependencies
):
    dependencies["repository"].get_all_chunks.return_value = (sample_chunks)
    service = IndexingService(
        dense_retriever=dependencies["dense"],
        bm25_retriever=dependencies["bm25"],
        chunk_repository=dependencies["repository"]
    )
    with (
        patch (
            "app.services.indexing_service.parse_pdf",
            return_value=sample_document
        ),
        patch (
            "app.services.indexing_service.chunk_document",
            return_value=sample_chunks
        ),
    ): 
        result = service.index_document(
            filename="authentication.pdf",
            content=b"fake-pdf-content"
        )

    dependencies["dense"].index.assert_called_once_with(sample_chunks)
    dependencies["repository"].save_chunks.assert_called_once_with(sample_chunks)
    dependencies["bm25"].index.assert_called_once_with(sample_chunks)

    assert result.document_id == "doc-123"
    assert result.filename == "authentication.pdf"
    assert result.chunks_indexed == 1
    assert result.status == "indexed"

def test_dense_indexing_failure(
    sample_document,
    sample_chunks,
    dependencies
): 
    dependencies["dense"].index.side_effect = RuntimeError(
        "Qdrant indexing failed"
    )
    service = IndexingService(
        dependencies["dense"],
        dependencies["bm25"],
        dependencies["repository"],
    )
    with (
        patch (
            "app.services.indexing_service.parse_pdf",
            return_value = sample_document
        ),
        patch (
            "app.services.indexing_service.chunk_document",
            return_value = sample_chunks
        )
    ):
        with pytest.raises(
            RuntimeError,
            match="Qdrant indexing failed"
        ):
            service.index_document(
                "authentication.pdf",
                b"fake-pdf-content"
            )

    dependencies["repository"].save_chunks.assert_not_called()
    dependencies["bm25"].index.assert_not_called()

def test_repository_failure(
    sample_document,
    sample_chunks,
    dependencies
): 
    dependencies["repository"].save_chunks.side_effect = (
        RuntimeError("SQLite storage failed")
    )
    service = IndexingService(
        dependencies["dense"],
        dependencies["bm25"],
        dependencies["repository"],
    )
    with (
        patch (
            "app.services.indexing_service.parse_pdf",
            return_value = sample_document
        ),
        patch (
            "app.services.indexing_service.chunk_document",
            return_value = sample_chunks
        )
    ):
        with pytest.raises(
            RuntimeError,
            match="SQLite storage failed"
        ):
            service.index_document(
                "authentication.pdf",
                b"fake-pdf-content"
            )

    dependencies["bm25"].index.assert_not_called()

def test_bm25_rebuild_includes_existing_documents(
    sample_document,
    sample_chunks,
    dependencies
): 
    existing_chunk = DocumentChunk(
        chunk_id="existing-chunk",
        document_id="existing-document",
        filename="existing.pdf",
        page_number=1,
        chunk_index=0,
        text="Existing document content."
    )
    all_chunks = [existing_chunk, *sample_chunks]

    dependencies["repository"].get_all_chunks.return_value = (all_chunks)
    service = IndexingService(
        dependencies["dense"],
        dependencies["bm25"],
        dependencies["repository"],
    )
    with (
        patch (
            "app.services.indexing_service.parse_pdf",
            return_value = sample_document
        ),
        patch (
            "app.services.indexing_service.chunk_document",
            return_value = sample_chunks
        )
    ):
        service.index_document(
            "authentication.pdf",
            b"fake-pdf-content"
        )

    dependencies["bm25"].index.assert_called_once_with(all_chunks)