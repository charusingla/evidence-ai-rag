from pydantic import BaseModel, Field

from app.embeddings.encoder import EmbeddingService 
from app.ingestion.models import DocumentChunk
from app.retrieval.vector_store import VectorStore

class RetrievalResult(BaseModel):
    chunk: DocumentChunk
    score: float = Field(ge=0)

class DenseRetriever:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def index(
        self,
        chunks: list[DocumentChunk]    
    ) -> None:
        if not chunks:
            return 
        texts = [chunk.text for chunk in chunks]

        embeddings = self.embedding_service.embed_documents(texts)
        self.vector_store.upsert_chunks(
            chunks = chunks,
            embeddings = embeddings
        )

    def retrieve(
            self,
            query: str,
            top_k: int = 5
    ) -> list:
        query_embedding = self.embedding_service.embed_query(query)
        matches = self.vector_store.search(
            query_vector=query_embedding,
            limit=top_k
        )
        results = []

        for match in matches:
            chunk = DocumentChunk.model_validate(match.payload)
            results.append(RetrievalResult(
                chunk=chunk,
                score=match.score
            ))
        return results
