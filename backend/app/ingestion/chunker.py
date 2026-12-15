import hashlib

from app.ingestion.models import DocumentChunk, ParsedDocument

DEFAULT_CHUNK_SIZE = 200  # Default chunk size in characters
DEFAULT_OVERLAP_SIZE = 40  # Default overlap size in characters

def generate_chunk_id(document_id: str, page_number: int, chunk_index: int) -> str:
    """Generate a unique chunk ID based on document ID, page number, and chunk index."""
    raw_id = f"{document_id}:{page_number}:{chunk_index}"
    return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()

def chunk_document(document: ParsedDocument, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_OVERLAP_SIZE) -> list:
    """Split a parsed document into overlapping word-based chunks.
        Chunks never cross PDF page boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be less than chunk_size.")

    chunks: list[DocumentChunk] = []
    step = chunk_size - chunk_overlap

    for page in document.pages:
        words = page.text.split()
        if not words:
            continue  # Skip empty pages
        chunk_index = 0
        for start in range(0, len(words), step):
            end = min(start + chunk_size, len(words))
            chunk_text = " ".join(words[start:end])
            chunks.append(DocumentChunk(
                chunk_id=generate_chunk_id(document_id=document.document_id, page_number=page.page_number, chunk_index=chunk_index),
                document_id=document.document_id,
                filename=document.filename,
                page_number=page.page_number,
                chunk_index=chunk_index,
                text=chunk_text
            ))
            chunk_index += 1
            if end == len(words):
                break  # Stop if we've reached the end of the words

    return chunks
