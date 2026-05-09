from functools import lru_cache

from fastapi import FastAPI, HTTPException

from app.recommender import LearningResourceRecommender
from app.schemas import FeedbackRequest, RecommendationRequest, RecommendationResponse


app = FastAPI(
    title="Learning Resource Recommender",
    description="Baseline AI/ML recommender for weak-topic learning resources.",
    version="0.1.0",
)


@lru_cache(maxsize=1)
def get_recommender() -> LearningResourceRecommender:
    return LearningResourceRecommender.from_csv()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> dict:
    return get_recommender().metrics()


@app.post("/recommend", response_model=RecommendationResponse)
def recommend(payload: RecommendationRequest) -> dict:
    try:
        return get_recommender().recommend(
            user_id=payload.user_id,
            weak_topics=payload.weak_topics,
            top_n=payload.top_n,
            preferred_formats=payload.preferred_formats,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/feedback")
def feedback(payload: FeedbackRequest) -> dict:
    try:
        return get_recommender().capture_feedback(
            user_id=payload.user_id,
            item_id=payload.item_id,
            rating=payload.rating,
            helpful=payload.helpful,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
