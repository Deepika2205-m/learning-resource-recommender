from fastapi.testclient import TestClient

from app.api import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_recommend_endpoint_accepts_user_id():
    response = client.post("/recommend", json={"user_id": "U001", "top_n": 2})

    assert response.status_code == 200
    payload = response.json()
    assert payload["query"]
    assert len(payload["recommendations"]) == 2


def test_recommend_endpoint_requires_user_or_topics():
    response = client.post("/recommend", json={"top_n": 2})

    assert response.status_code == 422


def test_feedback_endpoint_validates_rating():
    response = client.post(
        "/feedback",
        json={"user_id": "U001", "item_id": "R001", "rating": 6, "helpful": True},
    )

    assert response.status_code == 422
