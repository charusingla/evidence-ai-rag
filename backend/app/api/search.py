from fastapi import APIRouter, HTTPException, Request

from app.services.search_service import (
    SearchRequest,
    SearchResponse
)

router = APIRouter(tags=["Search"])

@router.post("/search", response_model=SearchResponse)
def search_documents(
    request: Request,
    search_request: SearchRequest
) -> SearchResponse:
    search_service = request.app.state.search_service

    try:
        return search_service.search(search_request)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc