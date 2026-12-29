from unittest.mock import Mock

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.search_service import (
    SearchResponse,
    SearchResult,
    SearchStrategy
)
from app.ingestion.models import DocumentChunk

def test_search_api_returns_results():
    app = create_app()
    chunk = DocumentChunk(
        chunk_id="chunk-1",
        document_id="doc-123",
        filename="authentication.pdf",
        page_number=2,
        chunk_index=0,
        text="JWT tokens authenticate API requests."
    )
    mock_search_service = Mock()

    mock_search_service.search.return_value = SearchResponse(
        query="JWT authentication",
        strategy=SearchStrategy.HYBRID,
        results=[
            SearchResult(
                chunk=chunk,
                score=0.032,
                sources=["bm25", "dense"]
            )
        ]
    )
    app.state.search_service = mock_search_service
    client = TestClient(app)

    response = client.post(
        "/search",
        json={
            "query": "JWT authentication",
            "strategy": "hybrid",
            "top_k": 5
        }
    )
    assert response.status_code == 200
    data = response.json()

    assert data["strategy"] == "hybrid"
    assert len(data["results"]) == 1
    assert data["results"][0]["chunk"]["page_number"] == 2
    assert data["results"][0]["sources"] == [
        "bm25",
        "dense"
    ]

def test_search_api_rejects_invalid_strategy():
    app = create_app()
    client = TestClient(app)

    response = client.post(
        "/search",
        json={
            "query": "authentication",
            "strategy": "unknown"
        }
    )
    assert response.status_code == 422

def test_search_api_rejects_invalid_top_k():
    app = create_app()
    client = TestClient(app)

    response = client.post(
        "/search",
        json={
            "query": "authentication",
            "top_k": 0
        }
    )
    assert response.status_code == 422

def test_search_api_rejects_empty_query():
    app = create_app()
    client = TestClient(app)
    response = client.post(
        "/search",
        json={
            "query": "",
        }
    )
    assert response.status_code == 422

def test_hybrid_rerank_search_api():
    app = create_app()

    chunk = DocumentChunk(
        chunk_id="reranked-chunk-1",
        document_id="doc-123",
        filename="authentication.pdf",
        page_number=3,
        chunk_index=0,
        text="AUTH_401 occurs when an access token is invalid."
    )

    mock_search_service = Mock()

    mock_search_service.search.return_value = SearchResponse(
        query="Why does AUTH_401 occur?",
        strategy=SearchStrategy.HYBRID_RERANK,
        results=[
            SearchResult(
                chunk=chunk,
                score=8.5,
                sources=["bm25", "dense"],
            )
        ]
    )

    app.state.search_service = mock_search_service
    client = TestClient(app)

    response = client.post(
        "/search",
        json={
            "query": "Why does AUTH_401 occur?",
            "strategy": "hybrid_rerank",
            "top_k": 5,
        }
    )

    assert response.status_code == 200
    data = response.json()

    assert data["strategy"] == "hybrid_rerank"
    assert len(data["results"]) == 1

    result = data["results"][0]

    assert result["chunk"]["page_number"] == 3
    assert result["chunk"]["filename"] == "authentication.pdf"
    assert result["score"] == 8.5