from types import SimpleNamespace
from unittest.mock import Mock

from app.ingestion.models import DocumentChunk
from app.services.search_service import (
    SearchRequest,
    SearchService,
    SearchStrategy
)

def make_chunk(chunk_id: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id="doc-123",
        filename="authentication.pdf",
        page_number=2,
        chunk_index=0,
        text=f"Content for {chunk_id}",
    )

def test_hybrid_rerank_uses_cross_encoder():
    dense = Mock()
    bm25 = Mock()
    hybrid = Mock()
    reranker = Mock()

    candidates = [
        SimpleNamespace(
            chunk=make_chunk("chunk-1"),
            score=0.03,
            sources=["dense", "bm25"],
        ),
        SimpleNamespace(
            chunk=make_chunk("chunk-2"),
            score=0.02,
            sources=["dense"],
        ),
    ]
    hybrid.retrieve.return_value = candidates

    reranker.rerank.return_value = [
        SimpleNamespace(
            chunk=candidates[1].chunk,
            score=8.5,
            original_score=0.02,
            sources=["dense"]
        ),
        SimpleNamespace(
            chunk=candidates[0].chunk,
            score=3.2,
            original_score=0.03,
            sources=["dense", "bm25"],
        )
    ]

    service = SearchService(
        dense_retriever=dense,
        bm25_retriever=bm25,
        hybrid_retriever=hybrid,
        reranker=reranker
    )

    request = SearchRequest(
        query="Why does AUTH_401 occur?",
        strategy=SearchStrategy.HYBRID_RERANK,
        top_k=2
    )

    response = service.search(request)

    hybrid.retrieve.assert_called_once_with(
        query="Why does AUTH_401 occur?",
        top_k=20,
        candidate_k=20
    )

    reranker.rerank.assert_called_once_with(
        query="Why does AUTH_401 occur?",
        candidates=candidates,
        top_k=2,
    )

    assert response.strategy == SearchStrategy.HYBRID_RERANK
    assert len(response.results) == 2

    assert response.results[0].chunk.chunk_id == "chunk-2"
    assert response.results[0].score == 8.5
    assert response.results[0].sources == ["dense"]

def test_hybrid_rerank_requires_reranker():
    service = SearchService(
        dense_retriever= Mock(),
        bm25_retriever= Mock(),
        hybrid_retriever= Mock(),
    )

    request = SearchRequest(
        query="JWT authentication",
        strategy=SearchStrategy.HYBRID_RERANK
    )

    try:
        service.search(request)
        assert False, "Expected RuntimeError"
    except RuntimeError as exc:
        assert "not initialized" in str(exc)