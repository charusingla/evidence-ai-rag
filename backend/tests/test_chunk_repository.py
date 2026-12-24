import pytest

from app.ingestion.models import DocumentChunk
from app.storage.chunk_repository import ChunkRepository

@pytest.fixture
def repository(tmp_path):
    return ChunkRepository(
        db_path=tmp_path / "chunks.db"
    )

@pytest.fixture
def sample_chunks():
    return [
        DocumentChunk(
            chunk_id="chunk-1",
            document_id="doc-123",
            filename="authentication.pdf",
            page_number=1,
            chunk_index=0,
            text="JWT tokens authenticate API requests."
        ),
        DocumentChunk(
            chunk_id="chunk-2",
            document_id="doc-123",
            filename="authentication.pdf",
            page_number=2,
            chunk_index=0,
            text="Access tokens expire after 30 minutes."
        ),
        DocumentChunk(
            chunk_id="chunk-3",
            document_id="doc-456",
            filename="authentication.pdf",
            page_number=1,
            chunk_index=0,
            text="Docker Compose manages deployment."
        ),
    ]

def test_database_initialization(repository):
    assert repository.db_path.exists()

def test_save_and_retrieve_chunks(
    repository,
    sample_chunks
):
    repository.save_chunks(sample_chunks)
    stored = repository.get_all_chunks()
    assert len(stored) == 3
    assert {chunk.chunk_id for chunk in stored} == {
        "chunk-1",
        "chunk-2",
        "chunk-3"
    }

def test_retrieve_chunks_by_document(
    repository,
    sample_chunks
):
    repository.save_chunks(sample_chunks)
    chunks = repository.get_chunks_by_document("doc-123")
    assert len(chunks) == 2
    assert all(
        chunk.document_id == "doc-123"
        for chunk in chunks
    )

def test_upsert_does_not_duplicate_chunks(
    repository,
    sample_chunks
):
    repository.save_chunks(sample_chunks)
    repository.save_chunks(sample_chunks)

    stored = repository.get_all_chunks()
    assert len(stored) == 3

def test_upsert_updates_existing_chunk(
    repository,
    sample_chunks
):
    repository.save_chunks(sample_chunks)
    updated_chunk = sample_chunks[0].model_copy(
        update={
            "text": "Updated authentication documentation."
        }
    )
    repository.save_chunks([updated_chunk])
    stored = repository.get_chunks_by_document("doc-123")

    assert stored[0].text == (
        "Updated authentication documentation."
    )

def test_delete_document(
    repository,
    sample_chunks
):
    repository.save_chunks(sample_chunks)
    deleted_count = repository.delete_document("doc-123")
    assert deleted_count == 2

    remaining = repository.get_all_chunks()
    assert len(remaining) == 1
    assert remaining[0].document_id == "doc-456"

def test_delete_nonexistent_document(repository):
    deleted_count = repository.delete_document("nonexistent")
    assert deleted_count == 0

def test_empty_save(repository):
    repository.save_chunks([])
    assert repository.get_all_chunks() == []

def test_data_persists_across_instances(
    tmp_path,
    sample_chunks
):
    db_path = tmp_path / "persistent.db"
    first_repository = ChunkRepository(db_path)
    first_repository.save_chunks(sample_chunks)

    # Simulate application restart by creating another repository instance.
    second_repository = ChunkRepository(db_path)
    stored = second_repository.get_all_chunks()
    assert len(stored) == 3
    assert stored[0].document_id == "doc-123"