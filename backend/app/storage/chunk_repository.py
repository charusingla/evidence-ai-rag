import sqlite3
from pathlib import Path

from app.ingestion.models import DocumentChunk

class ChunkRepository:
    """
    Persistent storage for document chunks using SQLite.
    
    Responsibilities:
    - Initialize the database schema
    - Save document chunks
    - Retrieve stored chunks
    - Retrieve chunks belonging to a document
    - Delete chunks belongin to a document
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

        # Ensure the database directory exists.
        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )
        self._initialize_database()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)

        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_database(self) -> None:
        """
        Create the chunks table if it does not exist.
        """
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_chunks_document_id
                ON chunks(document_id)
                """
            )
    def save_chunks(
        self,
        chunks: list[DocumentChunk]
    ) -> None:
        """
        Insert or update document chunks.
        """
        if not chunks:
            return
        records = [
            (
                chunk.chunk_id,
                chunk.document_id,
                chunk.filename,
                chunk.page_number,
                chunk.chunk_index,
                chunk.text
            )
            for chunk in chunks
        ]

        with self._connect() as connection:
            connection.executemany(
                """
                    INSERT INTO chunks (
                    chunk_id,
                    document_id,
                    filename,
                    page_number,
                    chunk_index,
                    text
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id)
                DO UPDATE SET
                    document_id = excluded.document_id,
                    filename = excluded.filename,
                    page_number = excluded.page_number,
                    chunk_index = excluded.chunk_index,
                    text = excluded.text
                """,
                records,
            )

    def get_all_chunks(self) -> list[DocumentChunk]:
        """
        Retrieve every stored chunk.
        """
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM chunks
                ORDER BY document_id, page_number, chunk_index
                """
            ).fetchall()
        return [
            self._row_to_chunk(row)
            for row in rows
        ]

    def get_chunks_by_document(
        self,
        document_id: str,
    ) -> list[DocumentChunk]:
        """
        Retrieve chunks belonging to a specific document.
        """
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM chunks
                WHERE document_id = ?
                ORDER BY page_number, chunk_index
                """,
                (document_id,),
            ).fetchall()

        return [
            self._row_to_chunk(row)
            for row in rows
        ]

    def delete_document(
        self,
        document_id: str,
    ) -> int:
        """
        Delete all chunks belonging to a document.
        Returns the number of deleted chunks. 
        """

        with self._connect() as connection:
            cursor = connection.execute(
                """
                DELETE FROM chunks
                WHERE document_id = ?
                """,
                (document_id,),
            )
            return cursor.rowcount

    @staticmethod
    def _row_to_chunk(
        row: sqlite3.Row,
    ) -> DocumentChunk:
        """
        Convert a SQLite row into a DocumentChunk.
        """
        return DocumentChunk(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            filename=row["filename"],
            page_number=row["page_number"],
            chunk_index=row["chunk_index"],
            text=row["text"]
        )