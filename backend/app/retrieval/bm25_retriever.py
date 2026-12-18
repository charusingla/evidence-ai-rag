import re

from rank_bm25 import BM25Okapi

from app.ingestion.models import DocumentChunk

class BM25SearchResult:
    """Represents a BM25 search result with its relevance score."""

    def __init__(
        self,
        chunk: DocumentChunk,
        score: float
    ) -> None:
        self.chunk = chunk
        self.score = score

class BM25Retriever:
    """Keyword-based retriever using the BM25Okapi algorithm."""

    def __init__(self) -> None:
        self.chunks: list[DocumentChunk] = []
        self.bm25: BM25Okapi | None = None
        self.tokenized_corpus: list[list[str]] = []

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Normalize text into lowercase tokens. Underscores are preserved so identifiers such as AUTH_401 remain searchable as a single token."""
        return re.findall(r"\b\w+\b", text.lower())

    def index(self, chunks: list[DocumentChunk]) -> None:
        """Build the BM25 index from document chunks."""
        self.chunks = list(chunks)
        if not self.chunks:
            self.bm25 = None
            return
        self.tokenized_corpus = [
            self.tokenize(chunk.text)
            for chunk in self.chunks
        ]

        # Skip building an index if every chunk is empty.
        if not any(self.tokenized_corpus):
            self.bm25 = None
            return

        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def retrieve(
        self, 
        query: str,
        top_k: int = 5
    ) -> list[BM25SearchResult]:
        """Return the highest-scoring chunks for a query."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if self.bm25 is None:
            return []

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: (
                -float(scores[index]),
                self.chunks[index].chunk_id
            )
        )
        results: list[BM25SearchResult] = []
        for index in ranked_indices:
            document_tokens = set(
                self.tokenized_corpus[index]
            )

            # Include only chunks containing a query token.
            if not document_tokens.intersection(query_tokens):
                continue

            results.append(
                BM25SearchResult(
                    chunk = self.chunks[index],
                    score = float(scores[index])
                )
            )
            if len(results) >= top_k:
                break
            
        return results