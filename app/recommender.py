from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_DATA_FILES = ("users.csv", "resources.csv", "feedback.csv")


def resolve_data_dir(data_dir: Path | None = None) -> Path:
    candidates = [data_dir] if data_dir else [Path.cwd() / "data", PROJECT_ROOT / "data"]
    for candidate in candidates:
        if candidate and all((candidate / filename).exists() for filename in REQUIRED_DATA_FILES):
            return candidate
    checked = ", ".join(str(candidate) for candidate in candidates if candidate)
    raise FileNotFoundError(f"Could not find required CSV files in: {checked}")


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).lower().replace(";", " ").replace(",", " ").split())


def load_csv_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_dir = resolve_data_dir(data_dir)
    users = pd.read_csv(data_dir / "users.csv")
    resources = pd.read_csv(data_dir / "resources.csv")
    feedback = pd.read_csv(data_dir / "feedback.csv")
    return clean_users(users), clean_resources(resources), clean_feedback(feedback)


def clean_users(users: pd.DataFrame) -> pd.DataFrame:
    required = {"user_id", "weak_topics", "preferred_formats"}
    missing = required - set(users.columns)
    if missing:
        raise ValueError(f"users data is missing columns: {sorted(missing)}")

    cleaned = users.copy()
    cleaned["user_id"] = cleaned["user_id"].astype(str).str.strip()
    cleaned["weak_topics"] = cleaned["weak_topics"].map(normalize_text)
    cleaned["preferred_formats"] = cleaned["preferred_formats"].fillna("").map(normalize_text)
    cleaned = cleaned[cleaned["user_id"].ne("") & cleaned["weak_topics"].ne("")]
    return cleaned.drop_duplicates(subset=["user_id"]).reset_index(drop=True)


def clean_resources(resources: pd.DataFrame) -> pd.DataFrame:
    required = {
        "item_id",
        "title",
        "resource_type",
        "subject",
        "topics",
        "tags",
        "difficulty",
        "url",
        "description",
    }
    missing = required - set(resources.columns)
    if missing:
        raise ValueError(f"resources data is missing columns: {sorted(missing)}")

    cleaned = resources.copy()
    for column in required:
        cleaned[column] = cleaned[column].fillna("").astype(str).str.strip()

    cleaned["resource_type"] = cleaned["resource_type"].str.lower()
    cleaned["content_text"] = (
        cleaned["title"].map(normalize_text)
        + " "
        + cleaned["subject"].map(normalize_text)
        + " "
        + cleaned["topics"].map(normalize_text)
        + " "
        + cleaned["tags"].map(normalize_text)
        + " "
        + cleaned["description"].map(normalize_text)
    )
    cleaned = cleaned[cleaned["item_id"].ne("") & cleaned["content_text"].str.strip().ne("")]
    return cleaned.drop_duplicates(subset=["item_id"]).reset_index(drop=True)


def clean_feedback(feedback: pd.DataFrame) -> pd.DataFrame:
    required = {"user_id", "item_id", "rating", "helpful"}
    missing = required - set(feedback.columns)
    if missing:
        raise ValueError(f"feedback data is missing columns: {sorted(missing)}")

    cleaned = feedback.copy()
    cleaned["user_id"] = cleaned["user_id"].astype(str).str.strip()
    cleaned["item_id"] = cleaned["item_id"].astype(str).str.strip()
    cleaned["rating"] = pd.to_numeric(cleaned["rating"], errors="coerce").clip(1, 5)
    cleaned["helpful"] = cleaned["helpful"].astype(str).str.lower().isin(["true", "1", "yes"])
    cleaned = cleaned.dropna(subset=["rating"])
    return cleaned[cleaned["user_id"].ne("") & cleaned["item_id"].ne("")].reset_index(drop=True)


@dataclass
class LearningResourceRecommender:
    users: pd.DataFrame
    resources: pd.DataFrame
    feedback: pd.DataFrame
    vectorizer: TfidfVectorizer
    resource_matrix: object

    @classmethod
    def from_csv(cls, data_dir: Path | None = None) -> "LearningResourceRecommender":
        users, resources, feedback = load_csv_data(data_dir)
        return cls.train(users, resources, feedback)

    @classmethod
    def train(
        cls,
        users: pd.DataFrame,
        resources: pd.DataFrame,
        feedback: pd.DataFrame,
    ) -> "LearningResourceRecommender":
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        resource_matrix = vectorizer.fit_transform(resources["content_text"])
        return cls(users, resources, feedback, vectorizer, resource_matrix)

    def recommend(
        self,
        user_id: str | None = None,
        weak_topics: list[str] | None = None,
        top_n: int = 5,
        preferred_formats: list[str] | None = None,
    ) -> dict:
        query, formats = self._resolve_query(user_id, weak_topics, preferred_formats)
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.resource_matrix).flatten()

        ranked = self.resources.copy()
        ranked["base_score"] = scores
        feedback_boost = self._feedback_boost()
        ranked["score"] = ranked["base_score"] + ranked["item_id"].map(feedback_boost).fillna(0)

        if formats:
            normalized_formats = {normalize_text(item) for item in formats}
            ranked["score"] += ranked["resource_type"].isin(normalized_formats).astype(float) * 0.08

        ranked = ranked.sort_values(["score", "base_score"], ascending=False).head(top_n)
        recommendations = []
        query_terms = set(query.split())
        for _, row in ranked.iterrows():
            recommendations.append(
                {
                    "item_id": row["item_id"],
                    "title": row["title"],
                    "resource_type": row["resource_type"],
                    "subject": row["subject"],
                    "difficulty": row["difficulty"],
                    "url": row["url"],
                    "score": round(float(row["score"]), 4),
                    "explanation": self._explain(row, query_terms),
                }
            )

        return {"query": query, "recommendations": recommendations}

    def capture_feedback(self, user_id: str, item_id: str, rating: int, helpful: bool) -> dict:
        if item_id not in set(self.resources["item_id"]):
            raise ValueError(f"Unknown item_id: {item_id}")

        new_row = pd.DataFrame(
            [{"user_id": user_id, "item_id": item_id, "rating": rating, "helpful": helpful}]
        )
        self.feedback = pd.concat([self.feedback, clean_feedback(new_row)], ignore_index=True)
        return {"status": "captured", "feedback_count": int(len(self.feedback))}

    def metrics(self) -> dict:
        coverage = self.feedback["item_id"].nunique() / max(len(self.resources), 1)
        avg_rating = self.feedback["rating"].mean() if not self.feedback.empty else 0
        return {
            "resource_count": int(len(self.resources)),
            "user_count": int(len(self.users)),
            "feedback_count": int(len(self.feedback)),
            "catalog_coverage": round(float(coverage), 4),
            "average_rating": round(float(avg_rating), 2),
        }

    def _resolve_query(
        self,
        user_id: str | None,
        weak_topics: list[str] | None,
        preferred_formats: list[str] | None,
    ) -> tuple[str, list[str] | None]:
        if weak_topics:
            return normalize_text(" ".join(weak_topics)), preferred_formats

        user = self.users[self.users["user_id"].eq(str(user_id))]
        if user.empty:
            raise ValueError(f"Unknown user_id: {user_id}")

        row = user.iloc[0]
        user_formats = preferred_formats or [
            item.strip() for item in row["preferred_formats"].split() if item.strip()
        ]
        return row["weak_topics"], user_formats

    def _feedback_boost(self) -> pd.Series:
        if self.feedback.empty:
            return pd.Series(dtype=float)

        grouped = self.feedback.groupby("item_id").agg(rating=("rating", "mean"), helpful=("helpful", "mean"))
        return ((grouped["rating"] - 3) * 0.025) + (grouped["helpful"] * 0.05)

    def _explain(self, row: pd.Series, query_terms: set[str]) -> str:
        resource_terms = set(normalize_text(f"{row['topics']} {row['tags']}").split())
        matched = sorted(query_terms & resource_terms)
        if matched:
            return f"Matches weak topic signals: {', '.join(matched[:5])}."
        return f"Relevant {row['resource_type']} based on similar subject and metadata."
