from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import Settings, settings
from app.embeddings.encoder import EmbeddingService
from app.retrieval.vector_store import VectorStore
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.storage.chunk_repository import ChunkRepository
from app.services.indexing_service import IndexingService
from app.services.search_service import SearchService
from app.retrieval.reranker import CrossEncoderReranker

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize shared services on startup and release resources on shutdown.
    """
    config: Settings = getattr(
        app.state,
        "settings",
        settings
    )
    # 1. Initialize SQLite repository.
    chunk_repository = ChunkRepository(
        db_path=config.database_path
    )

    # 2. Initialize embedding model.
    embedding_service = EmbeddingService(
        model_name=config.embedding_model
    )
    if embedding_service.dimension != config.embedding_dimension:
        raise ValueError(
            "Embedding dimension does not match configuration."
        )

    # 3. Initialize Qdrant vector store.
    vector_store = VectorStore(
        path=config.qdrant_path,
        collection_name=config.qdrant_collection,
        vector_size=embedding_service.dimension
    )
    try:
        # 4. Initialize dense retrieval.
        dense_retriever = DenseRetriever(
            embedding_service=embedding_service,
            vector_store=vector_store
        )

        # 5. Initialize BM25 retrieval.
        bm25_retriever = BM25Retriever()

        # 6. Restore BM25 index from SQLite.
        stored_chunks = chunk_repository.get_all_chunks()

        bm25_retriever.index(stored_chunks)

        # 7. Initialize hybrid retrieval.
        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            bm25_retriever=bm25_retriever
        )

        # 8. Initialize indexing service.
        indexing_service = IndexingService(
            dense_retriever=dense_retriever,
            bm25_retriever=bm25_retriever,
            chunk_repository=chunk_repository
        )

        # Initialize Reranker service.
        reranker = CrossEncoderReranker(
            model_name=config.reranker_model,
            batch_size=config.reranker_batch_size,
        )

        # Initialize search service.
        search_service = SearchService(
            dense_retriever=dense_retriever,
            bm25_retriever=bm25_retriever,
            hybrid_retriever=hybrid_retriever,
            reranker=reranker
        )

        # 9. Register shared services.
        app.state.chunk_repository = chunk_repository
        app.state.embedding_service = embedding_service
        app.state.vector_store = vector_store
        app.state.dense_retriever = dense_retriever
        app.state.bm25_retriever = bm25_retriever
        app.state.hybrid_retriever = hybrid_retriever
        app.state.indexing_service = indexing_service
        app.state.reranker = reranker
        app.state.search_service = search_service

        print(
            f"EvidenceAI startup complete. "
            f"Restored {len(stored_chunks)} chunks."
        )

        yield

    finally:
        # Close the Qdrant client on shutdown.
        vector_store.close()
        print("EvidenceAI shutdown complete.")