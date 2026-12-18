import uuid 

import pytest

from app.ingestion.models import DocumentChunk
from app.retrieval.vector_store import VectorStore

@pytest.fixture
def vector_store(tmp_path):
    store = VectorStore(
        path=tmp_path / "qdrant",
        collection_name="test_chunks",
        vector_size=3
    )
    yield store
    store.close()

def create_test_chunk() -> DocumentChunk:
    return DocumentChunk(
        chunk_id=str(uuid.uuid4()),
        document_id="doc-123",
        filename="authentication.pdf",
        page_number=2,
        chunk_index=0,
        text="JWT tokens authenticate requests."
    )

def test_collection_creation(vector_store):
    assert vector_store.client.collection_exists("test_chunks")

def test_upsert_and_search(vector_store):
    chunk = create_test_chunk()

    vector_store.upsert_chunks(
        chunks=[chunk],
        embeddings=[[1.0, 0.0, 0.0]]
    )
    results = vector_store.search(
        query_vector=[1.0, 0.0, 0.0],
        limit = 1
    )
    assert len(results) == 1
    assert results[0].payload["filename"] == ("authentication.pdf")
    assert results[0].payload["page_number"] == 2

def test_rejects_mismatched_lengths(vector_store):
    with pytest.raises(ValueError):
        vector_store.upsert_chunks(
            chunks=[create_test_chunk()],
            embeddings=[]
        )

def test_rejects_invalid_vector_dimension(vector_store):
    with pytest.raises(ValueError):
        vector_store.upsert_chunks(
            chunks=[create_test_chunk()],
            embeddings= [[1.0, 0.0]]
        )

def test_rejects_invalid_search_dimension(vector_store):
    with pytest.raises(ValueError):
        vector_store.search(query_vector=[1.0, 0.0])
