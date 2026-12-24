import pymupdf

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app

def create_test_pdf() -> bytes:
    """
    Generate a PDF containing three tecnical topics.
    """
    documents = [
        (
            "JWT tokens authenticate API requests. "
            "Clients must include a valid bearer token."
        ),
        (
            "Docker compose manages application deployment."
        ),
        (
            "PostgreSQL stores application metadata."
        )
    ]

    with pymupdf.open() as pdf:
        for text in documents:
            page = pdf.new_page()
            remaining = page.insert_textbox(
                pymupdf.Rect(72, 72, 520, 750),
                text,
                fontsize=11
            )
            if remaining < 0:
                raise ValueError("PDF text does not fit.")
            
        return pdf.tobytes()

def test_index_and_search_survives_restart(tmp_path):
    """
    Verify that indexed documents remain searchable after recreating the FastAPI application.
    """
    config = Settings(
        database_path=tmp_path / "chunks.db",
        qdrant_path=tmp_path / "qdrant",
        qdrant_collection="integration_test"
    )

    pdf_content = create_test_pdf()

    # First application instance
    app1 = create_app()
    app1.state.settings = config

    with TestClient(app1) as client:
        response = client.post(
            "/documents/index",
            files={
                "file": (
                    "technical_documentation.pdf",
                    pdf_content,
                    "application/pdf"
                )
            }
        )
        assert response.status_code == 200
        indexing_result = response.json()

        assert indexing_result["status"] == "indexed"
        assert indexing_result["chunks_indexed"] == 3

        document_id = indexing_result["document_id"]

        # Search before restart
        response = client.post(
            "/search",
            json={
                "query": "JWT authentication",
                "strategy": "hybrid",
                "top_k": 3
            }
        )
        assert response.status_code == 200
        initial_results = response.json()["results"]

        assert initial_results

        initial_chunk_ids = {
            result["chunk"]["chunk_id"]
            for result in initial_results
        }

    # First TestClient context exits.
    # This triggers application shutdown.

    # Second Application instance
    app2 = create_app()
    app2.state.settings = config

    with TestClient(app2) as client:
        for strategy in ["dense", "bm25", "hybrid"]:
            response = client.post(
                "/search",
                json={
                    "query": "JWT authentication",
                    "strategy": strategy,
                    "top_k": 3
                }
            )

            assert response.status_code == 200
            results = response.json()["results"]
            assert results, (
                f"No results returned for {strategy}"
            )
            assert all(
                result["chunk"]["document_id"] == document_id
                for result in results
            )
            assert all(
                result["chunk"]["filename"] == "technical_documentation.pdf"
                for result in results
            )
            assert all(
                result["chunk"]["page_number"] >= 1
                for result in results
            )

        # Check hybrid retrieval after restart
        response = client.post(
            "/search",
            json={
                "query": "JWT authentication",
                "strategy": "hybrid",
                "top_k": 3
            }
        )
        restarted_results = response.json()["results"]
        restarted_chunk_ids = {
            result["chunk"]["chunk_id"]
            for result in restarted_results
        }
        assert restarted_chunk_ids == initial_chunk_ids