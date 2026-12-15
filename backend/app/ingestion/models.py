from pydantic import BaseModel, Field

class DocumentPage(BaseModel):
    page_number: int = Field(ge=1)
    text: str

class ParsedDocument(BaseModel):
    document_id: str
    filename: str
    total_pages: int = Field(ge=1)
    pages: list[DocumentPage]

class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)