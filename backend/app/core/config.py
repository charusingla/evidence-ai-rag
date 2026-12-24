from pathlib import Path

from pydantic import BaseModel, Field

class Settings(BaseModel):
    """
    Application configuration for EvidenseAI.
    """

    database_path: Path = ("data/chunks.db")
    qdrant_path: Path = ("data/qdrant")
    qdrant_collection: str = "evidence_chunks"
    embedding_model: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_dimension: int = Field(
        default=384,
        gt=0
    )

settings = Settings()