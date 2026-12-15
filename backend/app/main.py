from fastapi import FastAPI

from app.api.documents import router as documents_router

def create_app() -> FastAPI:
    app = FastAPI(
        title="EvidenceAI",
        description="Evaluation-driven RAG with verifiable citations",
        version="0.1.0",
    )

    @app.get("/health", tags=["Health"])
    def healt_check() -> dict[str, str]:
        return {
            "status": "healthy",
            "service": "EvidenceAI",
            "version": "0.1.0",
        }
    app.include_router(documents_router)
    return app

app = create_app()