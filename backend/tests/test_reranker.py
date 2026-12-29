from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.ingestion.models import DocumentChunk
from app.retrieval.reranker import CrossEncoderReranker

def make_candidate(
    chunk_id: str,
    text: str,
    score: float = 0.02,
):
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        document_id="doc-123",
        filename="authentication.pdf",
        page_number=1,
        chunk_index=0,
        text=text
    )
    return SimpleNamespace(
        chunk=chunk,
        score=score,
        sources=["dense", "bm25"]
    )

@pytest.fixture
def reranker():
    with patch("app.retrieval.reranker.CrossEncoder") as mock_encoder:
        instance = mock_encoder.return_value
        instance.predict.return_value = [
            0.2,
            0.9,
            0.5
        ]
        service = CrossEncoderReranker()
        yield service

def test_reranks_by_relevance(reranker):
    candidates = [
        make_candidate("a", "General authentication."),
        make_candidate("b", "AUTH_401 means invalid token."),
        make_candidate("c", "JWT token information.")
    ]

    results = reranker.rerank(
        query="What causes AUTH_401?",
        candidates=candidates,
        top_k=3
    )

    assert len(results) == 3
    assert [
        result.chunk.chunk_id
        for result in results
    ] == ["b","c","a"]

def test_limits_final_results(reranker):
    candidates = [
        make_candidate("a", "First passage."),
        make_candidate("b", "Second passage."),
        make_candidate("c", "Third passage.")
    ]
    results = reranker.rerank(
        query="authentication",
        candidates=candidates,
        top_k=2
    )
    assert len(results) == 2

def test_preserves_metadata(reranker):
    candidates = [
        make_candidate("a", "First passage."),
        make_candidate("b", "Second passage."),
        make_candidate("c", "Third passage.")
    ]

    results = reranker.rerank(
        query="authentication",
        candidates=candidates,
        top_k=3
    )

    assert results[0].chunk.document_id == "doc-123"
    assert results[0].chunk.filename == "authentication.pdf"
    assert results[0].chunk.page_number == 1
    assert results[0].sources == ["dense", "bm25"]

def test_preserves_original_score(reranker):
    candidates = [
        make_candidate("a", "First passage.", 0.03),
        make_candidate("b", "Second passage.", 0.04),
        make_candidate("c", "Third passage.", 0.05)
    ]
    results = reranker.rerank(
        query="authentication",
        candidates=candidates,
        top_k=3
    )
    result_b = next(
        result
        for result in results
        if result.chunk.chunk_id == "b"
    )

    assert result_b.original_score == 0.04

def test_rejects_empty_query(reranker):
    with pytest.raises(ValueError):
        reranker.rerank(
            query=" ",
            candidates=[]
        )

def test_rejects_invalid_top_k(reranker):
    with pytest.raises(ValueError):
        reranker.rerank(
            query="authentication",
            candidates=[],
            top_k=0
        )

def test_handles_empty_candidates(reranker):
    results = reranker.rerank(
        query="authentication",
        candidates=[]
    )
    assert results == []