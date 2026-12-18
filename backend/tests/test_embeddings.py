import pytest 

from app.embeddings.encoder import EmbeddingService

@pytest.fixture
def embedding_service() -> EmbeddingService:
    """Fixture to create an instance of EmbeddingService for testing."""
    return EmbeddingService()

def test_embedding_dimension(embedding_service):
    assert embedding_service.dimension == 384

def test_embed_single_query(embedding_service):
    embedding = embedding_service.embed_query("How does JWT authentication work?")
    assert len(embedding) == embedding_service.dimension
    assert all(isinstance(value, float) for value in embedding)

def test_embed_multiple_documents(embedding_service):
    texts = [
        "JWT tokens authenticate API requests.",
        "Docker containers package applications."
    ]
    embeddings = embedding_service.embed_documents(texts)
    assert len(embeddings) == 2
    assert all(len(vector) == 384 for vector in embeddings)

def test_empty_document_list(embedding_service):
    assert embedding_service.embed_documents([]) == []

def test_empty_query_raises_error(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.embed_query(" ")