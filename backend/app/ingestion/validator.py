MAX_FILE_SIZE = 20* 1024 * 1024  # 20 MB

class DocumentValidationError(ValueError):
    """Raised when an uploaded document is invalid."""

def validate_pdf(filename: str, content: bytes) -> None:
    if not filename:
        raise DocumentValidationError("Filename is required.")
    if not filename.lower().endswith(".pdf"):
        raise DocumentValidationError("Only PDF files are allowed.")
    if not content:
        raise DocumentValidationError("The uploaded file is empty.")
    if len(content) > MAX_FILE_SIZE:
        raise DocumentValidationError("PDF file exceeds the 20 MiB limit.")
    if not content.startswith(b"%PDF-"):
        raise DocumentValidationError("The uploaded file is not a valid PDF.")