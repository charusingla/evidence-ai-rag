from pathlib import Path
import tempfile

import pymupdf

from app.ingestion.parser import parse_pdf
from app.ingestion.chunker import chunk_document
from app.embeddings.encoder import EmbeddingService
from app.retrieval.vector_store import VectorStore
from app.retrieval.dense_retriever import DenseRetriever

def create_sample_pdf() -> bytes:
    """Generate a sample PDF containing technical documentation with properly wrapped text."""

    with pymupdf.open() as pdf:
        documents = [
            (
                "The API uses JWT tokens for authentication. "
                "Clients must include a valid bearer token "
                "in the Authorisation header. "
                "Tokens expire after 30 minutes."
            ),
            (
                "The application is deployed using docker containers. "
                "Docker Compose manages the backend and Database services."
            ),
            (
                "PostgresSQL stores application metadata. "
                "Database connections are configured using environment variables."
            )
        ]

        for text in documents:
            page = pdf.new_page()
            rect = pymupdf.Rect(72, 72, 520, 750)
            remaining_space = page.insert_textbox(
                rect,
                text,
                fontsize=11,
                lineheight=1.5
            )
            if (remaining_space < 0) : 
                raise ValueError("Text does not fit inside the PDF page.")
        
        return pdf.tobytes()

def main() -> None:
    print("\n=== EvidenceAI Dense Retrieval Experiment ===")

    # 1. Generate PDF:
    pdf_content = create_sample_pdf()

    # 2. Parse PDF:
    document = parse_pdf(
        filename="technical_documentation.pdf",
        content=pdf_content
    )

    print(f"\nDocument ID: {document.document_id}")
    print(f"\nTotal Pages: {document.total_pages}")

    # 3. Chunk Document:
    chunks = chunk_document(
        document,
        chunk_size=50,
        chunk_overlap=10
    )
    print(f"Generated Chunks: {len(chunks)}")

    for chunk in chunks:
        print(
            f"Page {chunk.page_number}, "
            f"Chunk {chunk.chunk_index}: "
            f"{chunk.text[:80]}"
        )

    # Initialize Embedding Model:
    print("\nLoading Embedding Model...")

    embedding_service = EmbeddingService()

    print(
        f"Embedding Dimension: "
        f"{embedding_service.dimension}"
    )

    # Initialize Qdrant:
    # Temporary Storage keeps this experiment isolated.
    with tempfile.TemporaryDirectory() as temp_dir:
        vector_store = VectorStore(
            path=Path(temp_dir) / "qdrant",
            collection_name="demo_documents",
            vector_size=embedding_service.dimension
        )

        try:
            # 6. Initialize Retriever:
            retriever = DenseRetriever(
                embedding_service=embedding_service,
                vector_store=vector_store
            )

            # 7. Index Chunks:
            print("\nIndexing document chunks...")
            retriever.index(chunks)
            print("Indexing Completed.")

            # 8. Ask Questions:
            queries = [
                "How are API requests authenticated?",
                "How is the application deployed?",
                "Where is the application metadata stored?"
            ]

            for query in queries:
                print(f"\nQuestion: {query}")
                results = retriever.retrieve(
                    query=query,
                    top_k=3
                )

                for rank, result in enumerate(
                    results,
                    start=1
                ):
                    print(f"\nResult {rank}")
                    print(f"Score: {result.score:.4f}")
                    print(f"Document: {result.chunk.filename}")
                    print(f"Page: {result.chunk.page_number}")
                    print(f"Chunk ID: {result.chunk.chunk_id}")
                    print(f"Text: {result.chunk.text}")
        finally:
            vector_store.close()

if __name__ == "__main__":
    main()