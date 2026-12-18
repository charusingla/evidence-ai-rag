import pytest

from app.ingestion.models import DocumentChunk
from app.retrieval.bm25_retriever import BM25Retriever

@pytest.fixture
def sample_chunks() -> list[DocumentChunk]:
    documents = [
        (
            "Authentication failures return AUTH_401 "
            "when an access token is invalid."
        ),
        (
            "JWT tokens are used to authenticate "
            "API requests."
        ),
        (
            "Docker Compose manages application "
            "deployment."
        ),
        (
            "PostgreSQL stores application metadata "
            "and database configuration."
        )
    ]
    return [
        DocumentChunk(
            chunk_id=f"chunk-{index}",
            document_id="doc-123",
            filename="technical_documentation.pdf",
            page_number=index + 1,
            chunk_index=0,
            text=text
        )
        for index, text in enumerate(documents)
    ]

def test_tokenization_preserves_identifiers():
    tokens = BM25Retriever.tokenize(
        "AUTH_401 uses DATABASE_URL."
    )
    assert "auth_401" in tokens
    assert "database_url" in tokens

def test_bm25_index_creation(sample_chunks):
    retriever = BM25Retriever()
    retriever.index(sample_chunks)

    assert retriever.bm25 is not None
    assert len(retriever.chunks) == 4

def test_exact_identifier_search(sample_chunks):
    retriever = BM25Retriever()
    retriever.index(sample_chunks)

    results = retriever.retrieve(
        query="AUTH_401",
        top_k=3
    )

    assert len(results) >= 1
    assert results[0].chunk.page_number == 1
    assert "AUTH_401" in results[0].chunk.text

def test_database_keyword_search(sample_chunks):
    retriever = BM25Retriever()
    retriever.index(sample_chunks)

    results = retriever.retrieve(
        query="PostgreSQL",
        top_k=2
    )

    assert results
    assert results[0].chunk.page_number == 4

def test_preserves_citation_metadata(sample_chunks):
    retriever = BM25Retriever()
    retriever.index(sample_chunks)

    results = retriever.retrieve("AUTH_401")
    assert results[0].chunk.document_id == "doc-123"
    assert results[0].chunk.filename == "technical_documentation.pdf"
    assert results[0].chunk.page_number == 1
    assert results[0].chunk.chunk_id == "chunk-0"

def test_empty_index_returns_no_results():
    retriver = BM25Retriever()
    retriver.index([])
    assert retriver.retrieve("authentication") == []

def test_empty_query_returns_no_results(sample_chunks):
    retriever = BM25Retriever()
    retriever.index(sample_chunks)

    assert retriever.retrieve("  ") == []

def test_invalid_top_k_raises_error(sample_chunks):
    retriever = BM25Retriever()
    retriever.index(sample_chunks)

    with pytest.raises(ValueError):
        retriever.retrieve("authentication", top_k=0)

def test_reindex_replaces_old_documents(sample_chunks):
    retriever = BM25Retriever()
    retriever.index(sample_chunks)

    retriever.index(sample_chunks[:2])

    assert len(retriever.chunks) == 2
    results = retriever.retrieve("PostgresSQL")
    assert results == []