import pytest

from app.ingestion.validator import validate_pdf, DocumentValidationError, MAX_FILE_SIZE

def test_rejects_empty_filename():
    with pytest.raises(DocumentValidationError):
        validate_pdf("", b"%PDF-1.7")

def test_rejects_non_pdf_extension():
    with pytest.raises(DocumentValidationError):
        validate_pdf("document.txt", b"%PDF-1.7")

def test_rejects_empty_file():
    with pytest.raises(DocumentValidationError):
        validate_pdf("document.pdf", b"")

def test_rejects_oversized_file():
    with pytest.raises(DocumentValidationError):
        validate_pdf("document.pdf", b"A" * (MAX_FILE_SIZE + 1))

def test_rejects_invalid_pdf_signature():
    with pytest.raises(DocumentValidationError):
        validate_pdf("document.pdf", b"Not a PDF file")

def test_accepts_valid_pdf_signature():
    validate_pdf("document.pdf", b"%PDF-1.7")  # Should not raise an exception