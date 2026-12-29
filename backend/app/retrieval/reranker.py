from dataclasses import dataclass
from sentence_transformers import CrossEncoder
from app.ingestion.models import DocumentChunk

DEFAULT_RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

@dataclass
class RerankedResult:
    chunk: DocumentChunk
    score: float
    original_score: float
    sources: list[str]

class CrossEncoderReranker:
    """Reranks retrieved document chunks using a cross-encoder relevance model."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        batch_size: int = 16,    
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        self.model = CrossEncoder(model_name) 
        self.batch_size = batch_size

    def rerank(
        self,
        query: str,
        candidates: list,
        top_k: int = 5,
    ) -> list[RerankedResult]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not candidates:
            return []

        # Create query-document pairs.
        pairs = [
            (query, candidate.chunk.text)
            for candidate in candidates
        ]

        # Predict relevance scores.
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        if len(scores) != len(candidates):
            raise ValueError("Reranker returned an unexpected number of scores.")

        reranked_results = []

        for candidate, score in zip(candidates, scores):
            reranked_results.append(
                RerankedResult(
                    chunk = candidate.chunk,
                    score=float(score),
                    original_score=float(candidate.score),
                    sources=list(candidate.sources)
                )
            )

        # Highest relevance score first.
        reranked_results.sort(
            key=lambda result: (
                -result.score,
                result.chunk.chunk_id
            )
        )
        return reranked_results[:top_k]