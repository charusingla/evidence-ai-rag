from unittest.mock import Mock

from app.ingestion.models import DocumentChunk
from app.retrieval.dense_retriever import DenseRetriever

def test_dense_retriever_indexes_chunks():
    embedding_service = Mock()
    vector_store = Mock()

    embedding_service.embed_documents.return_value = [[0.1, 0.2, 0.3]]
    chunk = DocumentChunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        filename="test.pdf",
        page_number=1,
        chunk_index=0,
        text="JWT authentication"
    )
    retriever = DenseRetriever(
        embedding_service,
        vector_store
    )
    retriever.index([chunk])
    embedding_service.embed_documents.assert_called_once_with(
        ["JWT authentication"]
    )
    vector_store.upsert_chunks.assert_called_once()