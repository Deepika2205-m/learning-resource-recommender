from typing import Literal

from pydantic import BaseModel, Field, model_validator


class RecommendationRequest(BaseModel):
    user_id: str | None = Field(default=None, examples=["U001"])
    weak_topics: list[str] | None = Field(default=None, examples=[["quadratic equations", "factorisation"]])
    top_n: int = Field(default=5, ge=1, le=20)
    preferred_formats: list[Literal["video", "notes", "practice"]] | None = None

    @model_validator(mode="after")
    def require_user_or_topics(self) -> "RecommendationRequest":
        if not self.user_id and not self.weak_topics:
            raise ValueError("Provide either user_id or weak_topics.")
        return self


class RecommendationItem(BaseModel):
    item_id: str
    title: str
    resource_type: str
    subject: str
    difficulty: str
    url: str
    score: float
    explanation: str


class RecommendationResponse(BaseModel):
    query: str
    recommendations: list[RecommendationItem]


class FeedbackRequest(BaseModel):
    user_id: str = Field(min_length=1)
    item_id: str = Field(min_length=1)
    rating: int = Field(ge=1, le=5)
    helpful: bool
