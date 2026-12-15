import hashlib

import pymupdf
import pytest

from app.ingestion.validator import DocumentValidationError
from app.ingestion.parser import parse_pdf

def create_test_pdf() -> bytes:
    """Create a simple PDF file in memory for testing."""
    pdf = pymupdf.open()
    try:
        page1 = pdf.new_page()
        page1.insert_text((72, 72), "Authentication uses JWT tokens!")
        page2 = pdf.new_page()
        page2.insert_text((72, 72), "Tokens expire after 30 minutes.")
        return pdf.tobytes()
    finally:
        pdf.close()

def test_extracts_text_from_multiple_pages():
    content = create_test_pdf()
    result = parse_pdf("authentication.pdf", content)

    assert result.filename == "authentication.pdf"
    assert result.total_pages == 2
    assert len(result.pages) == 2
    assert result.pages[0].page_number == 1
    assert result.pages[1].page_number == 2
    assert "JWT tokens" in result.pages[0].text
    assert "Tokens expire" in result.pages[1].text

def test_generates_stable_document_id():
    content = create_test_pdf()
    result1 = parse_pdf("document.pdf", content)
    result2 = parse_pdf("document.pdf", content)
    expected_document_id = hashlib.sha256(content).hexdigest()

    assert result1.document_id == result2.document_id
    assert result1.document_id == expected_document_id

def test_rejects_corrupted_pdf():
    content = b"%PDF-1.7\n%Corrupted content"
    with pytest.raises(DocumentValidationError):
        parse_pdf("corrupted.pdf", content)

def test_preserves_empty_pages():
    pdf = pymupdf.open()
    try:
        pdf.new_page() # (empty)
        content = pdf.tobytes()
    finally:
        pdf.close()

    result = parse_pdf("empty_page.pdf", content)

    assert result.total_pages == 1
    assert len(result.pages) == 1
    assert result.pages[0].page_number == 1
    assert result.pages[0].text == ""  # Empty page should have empty text