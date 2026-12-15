from fastapi import APIRouter, File, HTTPException, UploadFile

from app.ingestion.parser import parse_pdf
from app.ingestion.validator import DocumentValidationError, MAX_FILE_SIZE
from app.ingestion.models import ParsedDocument

router = APIRouter(prefix="/documents", tags=["documents"])

@router.post("/upload", response_model=ParsedDocument)
async def upload_document(file: UploadFile = File(...))-> ParsedDocument:
    """Endpoint to upload and parse a PDF document."""
    try:
        content = await file.read(MAX_FILE_SIZE + 1)  # Read up to MAX_FILE_SIZE + 1 bytes to check for size limit
        return parse_pdf(file.filename or "", content=content)
    except DocumentValidationError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    finally:
        await file.close()