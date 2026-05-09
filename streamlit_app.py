import pandas as pd
import streamlit as st

from app.recommender import LearningResourceRecommender


st.set_page_config(page_title="Learning Resource Recommender", layout="wide")


@st.cache_resource
def load_model() -> LearningResourceRecommender:
    return LearningResourceRecommender.from_csv()


model = load_model()
metrics = model.metrics()

st.title("Learning Resource Recommender")

metric_cols = st.columns(5)
metric_cols[0].metric("Resources", metrics["resource_count"])
metric_cols[1].metric("Learners", metrics["user_count"])
metric_cols[2].metric("Feedback", metrics["feedback_count"])
metric_cols[3].metric("Coverage", f"{metrics['catalog_coverage']:.0%}")
metric_cols[4].metric("Avg rating", metrics["average_rating"])

left, right = st.columns([0.34, 0.66], gap="large")

with left:
    st.subheader("Recommendation Input")
    mode = st.segmented_control("Mode", ["Existing learner", "Ad hoc topics"], default="Existing learner")
    top_n = st.slider("Top N", min_value=1, max_value=10, value=5)
    formats = st.multiselect("Preferred formats", ["video", "notes", "practice"])

    user_id = None
    weak_topics = None
    if mode == "Existing learner":
        user_options = model.users["user_id"].tolist()
        user_id = st.selectbox("Learner", user_options)
        learner = model.users[model.users["user_id"].eq(user_id)].iloc[0]
        st.caption(f"Weak topics: {learner['weak_topics']}")
    else:
        topic_text = st.text_area("Weak topics", "quadratic equations, factorisation")
        weak_topics = [topic.strip() for topic in topic_text.split(",") if topic.strip()]

    run = st.button("Recommend", type="primary", use_container_width=True)

with right:
    st.subheader("Top Resources")
    if run:
        result = model.recommend(
            user_id=user_id,
            weak_topics=weak_topics,
            top_n=top_n,
            preferred_formats=formats or None,
        )
        rows = pd.DataFrame(result["recommendations"])
        st.dataframe(
            rows[["score", "title", "resource_type", "subject", "difficulty", "explanation", "url"]],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.dataframe(
            model.resources[["item_id", "title", "resource_type", "subject", "difficulty"]],
            hide_index=True,
            use_container_width=True,
        )

st.subheader("Feedback Capture")
feedback_cols = st.columns([0.2, 0.2, 0.2, 0.2])
fb_user = feedback_cols[0].selectbox("User", model.users["user_id"].tolist(), key="fb_user")
fb_item = feedback_cols[1].selectbox("Resource", model.resources["item_id"].tolist(), key="fb_item")
fb_rating = feedback_cols[2].slider("Rating", 1, 5, 4)
fb_helpful = feedback_cols[3].toggle("Helpful", value=True)

if st.button("Save feedback"):
    saved = model.capture_feedback(fb_user, fb_item, fb_rating, fb_helpful)
    st.success(f"Feedback captured. Total feedback rows: {saved['feedback_count']}")
