import pymupdf
from fastapi.testclient import TestClient

from app.main import create_app

def create_test_pdf() -> bytes:
    """Create a simple PDF file in memory for testing."""
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "EvidenceAI document ingestion test!")
        return pdf.tobytes()

def test_upload_pdf():
    app = create_app()
    client = TestClient(app)

    content = create_test_pdf()

    with TestClient(app) as client:
        response = client.post("/documents/upload", files={"file": ("test_document.pdf", content, "application/pdf")})

    assert response.status_code == 200
    result = response.json()
    assert result["filename"] == "test_document.pdf"
    assert result["total_pages"] == 1
    assert len(result["pages"]) == 1
    assert result["pages"][0]["page_number"] == 1
    assert "EvidenceAI document ingestion test!" in result["pages"][0]["text"]

def test_upload_rejects_invalid_pdf():
    app = create_app()

    with TestClient(app) as client:
        response = client.post("/documents/upload", files={"file": ("invalid_document.pdf", b"Invalid PDF content", "application/pdf")})

    assert response.status_code == 400

def test_create_document_chunks():
    app = create_app()
    content = create_test_pdf()

    with TestClient(app) as client:
        response = client.post("/documents/chunks", files={"file": ("sample.pdf", content, "application/pdf")})

    assert response.status_code == 200
    chunks = response.json()
    assert len(chunks) >= 1  # At least one chunk should be created
    assert chunks[0]["filename"] == "sample.pdf"
    assert chunks[0]["page_number"] == 1
    assert "EvidenceAI" in chunks[0]["text"]