import pymupdf

from app.embeddings.encoder import EmbeddingService
from app.ingestion.chunker import chunk_document
from app.ingestion.parser import parse_pdf
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.vector_store import VectorStore

def test_end_to_end_test_retrieval(tmp_path):
    # Create a sample PDF
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text(
            (72,72),
            "JWT tokens are used for API authentication."
        )
        pdf_content = pdf.tobytes()

    # Parse and Chunk
    document = parse_pdf(
        filename="authentication.pdf",
        content=pdf_content
    )

    chunks = chunk_document(
        document,
        chunk_size=50,
        chunk_overlap=10
    )

    # Generate embeddings
    embedding_service = EmbeddingService()

    # Initialize isolated vector store
    vector_store = VectorStore(
        path=tmp_path / "qdrant",
        collection_name="integration_test",
        vector_size=embedding_service.dimension
    )

    try:
        retriever = DenseRetriever(
            embedding_service,
            vector_store
        )

        # Index
        retriever.index(chunks)

        # Retrieve
        results = retriever.retrieve(
            query="How are API requests authenticated?",
            top_k=1
        )

        assert len(results) == 1
        result = results[0]

        assert result.chunk.document_id == document.document_id
        assert result.chunk.filename == "authentication.pdf"
        assert result.chunk.page_number == 1
        assert result.chunk.chunk_id == chunks[0].chunk_id
        assert "JWT" in result.chunk.text

    finally:
        vector_store.close()