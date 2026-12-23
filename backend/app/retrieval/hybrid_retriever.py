from dataclasses import dataclass, field

from app.ingestion.models import DocumentChunk
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.bm25_retriever import BM25Retriever

DEFAULT_RRF_K = 60

@dataclass
class HybridSearchResult:
    chunk: DocumentChunk
    score: float 
    sources: list[str] = field(default_factory=list)

class HybridRetriever:
    """Combines dense and BM25 retrieval using Reciprocal Rank Fusion."""
    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = DEFAULT_RRF_K
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")

        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    def retrieve(
        self, 
        query: str,
        top_k: int = 5,
        candidate_k: int = 20
    ) -> list:
        """Retrieve candidates from dense and BM25, then combine their rankings using RRF."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive.")
        if candidate_k < top_k:
            raise ValueError("candidate_k must be >= top_k.")

        dense_results = self.dense_retriever.retrieve(
            query=query,
            top_k=candidate_k
        )

        bm25_results = self.bm25_retriever.retrieve(
            query=query,
            top_k=candidate_k
        )

        fused_scores: dict[str, float] = {}
        chunk_lookup: dict[str, DocumentChunk] = {}
        source_lookup: dict[str, set[str]] = {}

        retrieval_lists = [
            ("dense", dense_results),
            ("bm25", bm25_results)
        ]

        for source_name, results in retrieval_lists:
            seen_in_source: set[str] = set()
            for rank, result in enumerate(results, start = 1):
                chunk = result.chunk
                chunk_id = chunk.chunk_id

                # Prevent duplicate contributions from the same retrieval source.
                if chunk_id in seen_in_source:
                    continue
                seen_in_source.add(chunk_id)
                rrf_score = 1.0 / (self.rrf_k + rank) 
                fused_scores[chunk_id] = (
                    fused_scores.get(chunk_id, 0.0) + rrf_score
                )
                chunk_lookup[chunk_id] = chunk
                source_lookup.setdefault(
                    chunk_id, set()
                ).add(source_name)

        ranked_chunk_ids = sorted(
            fused_scores,
            key=lambda chunk_id: (
                -fused_scores[chunk_id],
                chunk_id
            )
        )

        return [
            HybridSearchResult(
                chunk=chunk_lookup[chunk_id],
                score=fused_scores[chunk_id],
                sources=sorted(source_lookup[chunk_id])
            )
            for chunk_id in ranked_chunk_ids[:top_k]
        ]