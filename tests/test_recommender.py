import pandas as pd
import pytest

from app.recommender import LearningResourceRecommender, clean_resources, clean_users, load_csv_data


def test_clean_users_removes_blank_topics_and_normalizes_text():
    users = pd.DataFrame(
        [
            {"user_id": " U100 ", "weak_topics": "Fractions; Decimals", "preferred_formats": "Video; Notes"},
            {"user_id": "U101", "weak_topics": "", "preferred_formats": "Practice"},
        ]
    )

    cleaned = clean_users(users)

    assert cleaned["user_id"].tolist() == ["U100"]
    assert cleaned.loc[0, "weak_topics"] == "fractions decimals"
    assert cleaned.loc[0, "preferred_formats"] == "video notes"


def test_clean_resources_builds_content_text():
    resources = pd.DataFrame(
        [
            {
                "item_id": "R100",
                "title": "Linear Equations",
                "resource_type": "Video",
                "subject": "Math",
                "topics": "Linear Equations",
                "tags": "Algebra",
                "difficulty": "beginner",
                "url": "https://example.edu",
                "description": "Worked examples",
            }
        ]
    )

    cleaned = clean_resources(resources)

    assert cleaned.loc[0, "resource_type"] == "video"
    assert "linear equations" in cleaned.loc[0, "content_text"]
    assert "worked examples" in cleaned.loc[0, "content_text"]


def test_training_and_recommendation_flow_returns_relevant_items():
    users, resources, feedback = load_csv_data()
    model = LearningResourceRecommender.train(users, resources, feedback)

    result = model.recommend(user_id="U001", top_n=3)
    titles = [item["title"] for item in result["recommendations"]]

    assert len(result["recommendations"]) == 3
    assert any("Quadratic" in title for title in titles)
    assert all(item["explanation"] for item in result["recommendations"])


def test_unknown_user_raises_validation_error():
    model = LearningResourceRecommender.from_csv()

    with pytest.raises(ValueError, match="Unknown user_id"):
        model.recommend(user_id="missing", top_n=3)
