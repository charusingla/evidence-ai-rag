from pathlib import Path 
from tempfile import TemporaryDirectory

import pymupdf

from app.embeddings.encoder import EmbeddingService
from app.ingestion.chunker import chunk_document
from app.ingestion.parser import parse_pdf
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.vector_store import VectorStore

def create_sample_pdf() -> bytes:
    documents = [
        (
            "Authentication failures return AUTH_401 when an access token is invalid."
        ),
        (
            "JWT tokens authenticate API requests. "
            "Clients must include a bearer token."     
        ),
        (
            "Docker Compose manages application deployment."
        ),
        (
            "PostgreSQL stores application metadata."
        )
    ]

    with pymupdf.open() as pdf:
        for text in documents:
            page = pdf.new_page()
            remaining = page.insert_textbox(
                pymupdf.Rect(72, 72, 520, 750),
                text,
                fontsize=11
            )
            if remaining < 0:
                raise ValueError("PDF text does not fit.")

        return pdf.tobytes()

def main() -> None:
    document = parse_pdf(
        filename="technical_documentation.pdf",
        content=create_sample_pdf()
    )
    chunks = chunk_document(
        document,
        chunk_size=50,
        chunk_overlap=10
    )
    embedding_service = EmbeddingService()

    with TemporaryDirectory() as temp_dir:
        vector_store = VectorStore(
            path=Path(temp_dir) / "qdrant",
            collection_name="hybrid_demo",
            vector_size=embedding_service.dimension
        )
        try:
            dense = DenseRetriever(
                embedding_service,
                vector_store
            )
            dense.index(chunks)
            bm25 = BM25Retriever()
            bm25.index(chunks)

            hybrid = HybridRetriever(
                dense_retriever=dense,
                bm25_retriever=bm25
            )

            queries= [
                "Why am I getting AUTH_401?",
                "How are API requests authenticated?",
                "How is the application deployed?",
                "Where is the application metadata stored?"
            ]

            for query in queries:
                print(f"\nQuestion: {query}")
                results = hybrid.retrieve(
                    query=query,
                    top_k=3,
                    candidate_k=4
                )

                for rank, result in enumerate(
                    results,
                    start=1
                ):
                    print(f"\nRank: {rank}")
                    print(f"RRF score: {result.score:.5f}")
                    print(f"Sources: {result.sources}")
                    print(f"Page: {result.chunk.page_number}")
                    print(f"Text: {result.chunk.text}")

        finally: 
            vector_store.close()

if __name__ == "__main__":
    main()