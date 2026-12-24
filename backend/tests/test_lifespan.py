from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.ingestion.models import DocumentChunk
from app.main import create_app

def test_lifespan_initializes_services(tmp_path):
    app = create_app()

    app.state.settings = Settings(
        database_path=tmp_path / "chunks.db",
        qdrant_path=tmp_path / "qdrant"
    )
    mock_embedding = Mock()
    mock_embedding.dimension = 384
    mock_vector_store = Mock()

    with (
        patch (
            "app.core.lifespan.EmbeddingService",
            return_value=mock_embedding
        ),
        patch (
            "app.core.lifespan.VectorStore",
            return_value=mock_vector_store
        )
    ):
        with TestClient(app) as client:
            response = client.get("/health")

            assert response.status_code == 200
            assert app.state.chunk_repository is not None
            assert app.state.dense_retriever is not None
            assert app.state.bm25_retriever is not None
            assert app.state.hybrid_retriever is not None
            assert app.state.indexing_service is not None

    mock_vector_store.close.assert_called_once()

def test_bm25_restores_stored_chunks(tmp_path):
    from app.storage.chunk_repository import ChunkRepository

    db_path = tmp_path / "chunks.db"

    repository = ChunkRepository(db_path)

    repository.save_chunks(
        [
            DocumentChunk(
                chunk_id="chunk-1",
                document_id="doc-123",
                filename="authentication.pdf",
                page_number=1,
                chunk_index=0,
                text="JWT tokens authenticate API requests."
            )
        ]
    )

    app = create_app()

    app.state.settings = Settings(
        database_path=db_path,
        qdrant_path=tmp_path / "qdrant"
    )

    mock_embedding = Mock()
    mock_embedding.dimension = 384

    with (
        patch (
            "app.core.lifespan.EmbeddingService",
            return_value=mock_embedding
        ),
        patch (
            "app.core.lifespan.VectorStore",
            return_value=Mock()
        )
    ):
        with TestClient(app):
            results = app.state.bm25_retriever.retrieve(
                query="JWT",
                top_k=1
            )

            assert len(results) == 1
            assert results[0].chunk.chunk_id == "chunk-1"