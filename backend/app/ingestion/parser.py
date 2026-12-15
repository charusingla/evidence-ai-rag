import hashlib
import pymupdf

from app.ingestion.models import DocumentPage, ParsedDocument
from app.ingestion.validator import (
    DocumentValidationError,
    validate_pdf,
)

def parse_pdf(filename: str, content: bytes) -> ParsedDocument:
    """Parse a PDF file and return a ParsedDocument object."""
    # Validate the PDF file
    validate_pdf(filename, content)

    document_id = hashlib.sha256(content).hexdigest()

    try:
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise DocumentValidationError("Password-protected PDFs are not supported.")
            if pdf.page_count == 0:
                raise DocumentValidationError("The uploaded PDF has no pages.")

            pages = []
            for index, page in enumerate(pdf):
                text = page.get_text("text")
                pages.append(DocumentPage(page_number=index + 1, text=text.strip()))

            return ParsedDocument(
                document_id=document_id,
                filename=filename,
                total_pages=pdf.page_count,
                pages=pages,
            )

    except DocumentValidationError:
            raise

    except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
        raise DocumentValidationError("The PDF could not be opened or is corrupted.") from exc
            