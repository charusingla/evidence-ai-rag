import uuid
from pathlib import Path
from qdrant_client import QdrantClient, models
from app.ingestion.models import DocumentChunk

DEFAULT_COLLECTION = "evidence_chunks"

class VectorStore:
    def __init__(
            self, 
            path: str | Path = "data/qdrant",
            collection_name: str = DEFAULT_COLLECTION,
            vector_size: int = 384
        ) -> None:
        self.client = QdrantClient(path=str(path))
        self.collection_name = collection_name
        self.vector_size = vector_size
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            collection = self.client.get_collection(self.collection_name)
            existing_size = collection.config.params.vectors.size
            if existing_size != self.vector_size:
                raise ValueError("Existing collection has a different embedding dimension.")
            return 
        
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size = self.vector_size,
                distance = models.Distance.COSINE
            )
        )

    def upsert_chunks(
            self, 
            chunks: list[DocumentChunk],
            embeddings: list[list[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must have equal lengths.")
        if not chunks:
            return
        points = []

        for chunk, embedding in zip(chunks, embeddings):
            if len(embedding) != self.vector_size:
                raise ValueError("Embedding dimension mismatch.")
            points.append(models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)),
                vector=embedding,
                payload=chunk.model_dump()
            ))
        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True
        )

    def search(
        self,
        query_vector: list[float],
        limit: int = 5
    ) -> list[models.ScoredPoint]:
        if len(query_vector) != self.vector_size:
            raise ValueError("Query embedding dimension mismatch.")
        if limit <= 0:
            raise ValueError("Search limit must be greater than zero.")
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True
        )
        return response.points

    def close(self) -> None:
        self.client.close()
