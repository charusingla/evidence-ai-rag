from pydantic import BaseModel, Field

class DocumentPage(BaseModel):
    page_number: int = Field(ge=1)
    text: str

class ParsedDocument(BaseModel):
    document_id: str
    filename: str
    total_pages: int = Field(ge=1)
    pages: list[DocumentPage]