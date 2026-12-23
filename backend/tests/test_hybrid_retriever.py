from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.ingestion.models import DocumentChunk
from app.retrieval.hybrid_retriever import HybridRetriever

def make_chunk(chunk_id: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id="doc-123",
        filename="technical.pdf",
        page_number=1,
        chunk_index=0,
        text=f"Content for {chunk_id}"
    )

def make_result(chunk_id: str):
    return SimpleNamespace(
        chunk=make_chunk(chunk_id),
        score=0.8
    )

def make_retriever(dense_ids, bm25_ids):
    dense = Mock()
    bm25 = Mock()

    dense.retrieve.return_value = [
        make_result(chunk_id)
        for chunk_id in dense_ids
    ]

    bm25.retrieve.return_value = [
        make_result(chunk_id)
        for chunk_id in bm25_ids
    ]

    return HybridRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25
    )

def test_combines_dense_and_bm25():
    retriever = make_retriever(
        dense_ids=["a", "b"],
        bm25_ids=["b", "c"]
    )
    results = retriever.retrieve(
        "authentication",
        top_k=3
    )
    assert len(results) == 3

    # Chunk b appears in both retrieval lists.
    assert results[0].chunk.chunk_id == "b"
    assert results[0].sources == ["bm25", "dense"]

def test_deduplicate_chunks():
    retriever = make_retriever(
        dense_ids=["a", "b"],
        bm25_ids=["a", "c"]
    )
    results = retriever.retrieve(
        "authentication",
        top_k=3
    )
    chunks_ids = [
        result.chunk.chunk_id
        for result in results
    ]

    assert len(chunks_ids) == len(set(chunks_ids))

def test_preserves_metadata():
    retriever = make_retriever(
        dense_ids=["a"],
        bm25_ids=["a"]
    )
    results = retriever.retrieve(
        "authentication",
        top_k=1
    )

    assert results[0].chunk.filename == "technical.pdf"
    assert results[0].chunk.document_id == "doc-123"
    assert results[0].chunk.page_number == 1

def test_rrf_score():
    retriever = make_retriever(
        dense_ids=["a"],
        bm25_ids=["a"]
    )
    results = retriever.retrieve(
        "authentication",
        top_k = 1
    )
    expected_score = 2 / 61
    assert results[0].score == pytest.approx(expected_score)

def test_empty_results():
    retriever = make_retriever(
        dense_ids=[],
        bm25_ids=[]
    )
    results = retriever.retrieve(
        "authentication",
        top_k=5
    )
    assert results == []

def test_rejects_empty_query():
    retriever = make_retriever([], [])
    with pytest.raises(ValueError):
        retriever.retrieve("  ")

def test_rejects_invalid_top_k():
    retriever = make_retriever([], [])
    with pytest.raises(ValueError):
        retriever.retrieve(
            "authentication",
            top_k=0
        )

def test_rejects_invalid_candidate_k():
    retriever = make_retriever([], [])
    with pytest.raises(ValueError):
        retriever.retrieve(
            "authentication",
            candidate_k=0
        )

def test_rejects_candidate_k_smaller_than_top_k():
    retriever = make_retriever([], [])
    with pytest.raises(ValueError):
        retriever.retrieve(
            "authentication",
            top_k=10,
            candidate_k=5
        )

def test_rejects_invalid_rrf_k():
    with pytest.raises(ValueError):
        HybridRetriever(
            dense_retriever=Mock(),
            bm25_retriever=Mock(),
            rrf_k=0
        )