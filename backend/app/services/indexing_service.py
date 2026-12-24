from pydantic import BaseModel, Field

from app.ingestion.parser import parse_pdf
from app.ingestion.chunker import chunk_document
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.storage.chunk_repository import ChunkRepository

class IndexingResult(BaseModel):
    document_id: str
    filename: str
    chunks_indexed: int = Field(ge=0)
    status: str

class IndexingService:
    """
    Coordinates document ingestion and indexing.

    Responsibilities:
    - Parse uploaded PDFs
    - Generate document chunks
    - Index dense vectors in Qdrant
    - Persist chunks in SQLite
    - Rebuild the BM25 index
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        chunk_repository: ChunkRepository
    ) -> None:
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.chunk_repository = chunk_repository

    def index_document(
        self,
        filename: str,
        content: bytes
    ) -> IndexingResult:
        """Process and index a PDF document."""
        # Step 1: Parse and validate PDF.
        document = parse_pdf(
            filename=filename,
            content=content
        )
        # Step 2: Generate page-aware chunks.
        chunks = chunk_document(document)
        # Step 3: Index embeddings in Qdrant.
        self.dense_retriever.index(chunks)
        # Step 4: Persist chunk metadata in SQLite.
        self.chunk_repository.save_chunks(chunks)
        # Step 5: Rebuild BM25 from all stored chunks.
        all_chunks = self.chunk_repository.get_all_chunks()

        self.bm25_retriever.index(all_chunks)

        return IndexingResult(
            document_id=document.document_id,
            filename=document.filename,
            chunks_indexed=len(chunks),
            status="indexed"
        )