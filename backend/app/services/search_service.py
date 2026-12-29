from enum import Enum

from pydantic import BaseModel, Field

from app.ingestion.models import DocumentChunk
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker

class SearchStrategy(str, Enum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"

class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    strategy: SearchStrategy = SearchStrategy.HYBRID
    top_k: int = Field(default=5, ge=1, le=50)

class SearchResult(BaseModel):
    chunk: DocumentChunk
    score: float
    sources: list[str]

class SearchResponse(BaseModel):
    query: str
    strategy: SearchStrategy
    results: list[SearchResult]

class SearchService:
    """
    Unified interface for dense, BM25 nad hybrid retrieval.
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        hybrid_retriever: HybridRetriever,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker

    def search(
        self,
        request: SearchRequest
    ) -> SearchResponse:
        query = request.query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        if request.strategy == SearchStrategy.DENSE:
            results = self.dense_retriever.retrieve(
                query = query,
                top_k = request.top_k
            )
            sources = ["dense"]

        elif request.strategy == SearchStrategy.BM25:
            results = self.bm25_retriever.retrieve(
                query = query,
                top_k = request.top_k
            )
            sources = ["bm25"]

        elif request.strategy == SearchStrategy.HYBRID:
            results = self.hybrid_retriever.retrieve(
                query = query,
                top_k = request.top_k,
                candidate_k=max(20, request.top_k)
            )
            sources = None

        elif request.strategy == SearchStrategy.HYBRID_RERANK:
            if self.reranker is None:
                raise RuntimeError("Cross-encoder reranker is not initialized.")

            candidate_k = max(20, request.top_k)
            candidates = self.hybrid_retriever.retrieve(
                query = query,
                top_k = candidate_k,
                candidate_k=candidate_k
            )
            results = self.reranker.rerank(
                query = query,
                candidates=candidates,
                top_k = request.top_k,
            )
            sources = None

        else:
            raise ValueError("Unsupported Search Strategy.")

        return SearchResponse(
            query=query,
            strategy=request.strategy,
            results=[
                SearchResult(
                    chunk=result.chunk,
                    score=result.score,
                    sources=(
                        result.sources
                        if sources is None
                        else sources
                    )
                )
                for result in results
            ]
        )