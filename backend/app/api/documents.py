from fastapi import APIRouter, File, HTTPException, UploadFile, Request

from app.ingestion.parser import parse_pdf
from app.ingestion.validator import DocumentValidationError, MAX_FILE_SIZE
from app.ingestion.models import ParsedDocument, DocumentChunk
from app.ingestion.chunker import chunk_document
from app.services.indexing_service import IndexingResult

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

@router.post("/chunks", response_model=list[DocumentChunk])
async def create_document_chunks(file: UploadFile = File(...)) -> list[DocumentChunk]:
    """Endpoint to upload a PDF document and return its chunks."""
    try:
        content = await file.read(MAX_FILE_SIZE + 1)  # Read up to MAX_FILE_SIZE + 1 bytes to check for size limit
        parsed_document = parse_pdf(file.filename or "", content=content)
        return chunk_document(parsed_document)
    except DocumentValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()

@router.post("/index", response_model=IndexingResult)
async def index_document(
    request: Request,
    file: UploadFile = File(...),
) -> IndexingResult:
    try:
        content = await file.read(MAX_FILE_SIZE + 1)
        indexing_service = request.app.state.indexing_service
        return indexing_service.index_document(
            filename=file.filename or "",
            content = content
        )
    except DocumentValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc
    finally:
        await file.close()