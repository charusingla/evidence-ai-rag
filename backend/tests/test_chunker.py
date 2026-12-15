import pytest 

from app.ingestion.chunker import chunk_document, generate_chunk_id
from app.ingestion.models import DocumentPage, ParsedDocument

@pytest.fixture
def sample_document() -> ParsedDocument:
    """Fixture to create a sample ParsedDocument for testing."""
    return ParsedDocument(
        document_id="test-document-123",
        filename="sample.pdf",
        total_pages=2,
        pages=[
            DocumentPage(page_number=1, text="one two three four five six seven eight"),
            DocumentPage(page_number=2, text="alpha beta gamma delta")
        ]
    )

def test_chunking_preserves_metadata(sample_document):
    chunks = chunk_document(sample_document, chunk_size=4, chunk_overlap=1)
    assert len(chunks) == 4
    assert chunks[0].document_id == "test-document-123"
    assert chunks[0].filename == "sample.pdf"
    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 2

def test_chunking_preserves_overlap(sample_document):
    chunks = chunk_document(sample_document, chunk_size=4, chunk_overlap=1)
    assert chunks[0].text == "one two three four"
    assert chunks[1].text == "four five six seven"
    assert chunks[2].text == "seven eight"

def test_chunk_ids_are_deterministic():
    first = generate_chunk_id("doc123", 1, 0)
    second = generate_chunk_id("doc123", 1, 0)
    assert first == second

def test_rejects_invalid_chunk_size(sample_document):
    with pytest.raises(ValueError):
        chunk_document(sample_document, chunk_size=0)

def test_rejects_invalid_overlap(sample_document):
    with pytest.raises(ValueError):
        chunk_document(sample_document, chunk_size=4, chunk_overlap=4)

def test_empty_pages_are_skipped():
    document = ParsedDocument(
        document_id="empty-pages-doc",
        filename="empty.pdf",
        total_pages=1,
        pages=[DocumentPage(page_number=1, text="")]
    )
    chunks = chunk_document(document, chunk_size=4, chunk_overlap=1)
    assert chunks == []