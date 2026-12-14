from fastapi.testclient import TestClient
from app.main import create_app

def test_health_endpoint():
    app = create_app()

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "service": "EvidenceAI",
        "version": "0.1.0",
    }