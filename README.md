# Learning Resource Recommender

Week 1 baseline for `PRJ-075`: an education recommender that suggests videos, notes, and practice sets from learner weak topics.

## Features

- CSV ingestion for learners, resources, and feedback
- Text preprocessing over weak topics, tags, title, and description
- Baseline TF-IDF cosine similarity recommender
- Feedback-aware ranking boost
- Explanation notes for each recommendation
- FastAPI prediction and metrics endpoints
- Streamlit dashboard for simple exploration
- Tests for cleaning, model flow, and API validation

## Project Structure

```text
app/
  api.py                FastAPI app
  recommender.py        Data loading, training, ranking, metrics
  schemas.py            Request/response validation models
data/
  users.csv             Sample learner records
  resources.csv         Sample videos, notes, and practice sets
  feedback.csv          Sample learner-resource ratings
streamlit_app.py        Dashboard
tests/                  Week 1 tests
```

## Run Locally

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Start the API:

```powershell
uvicorn app.api:app --reload
```

Open the dashboard:

```powershell
streamlit run streamlit_app.py
```

Run tests:

```powershell
pytest
```

## Example API Request

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/recommend `
  -ContentType "application/json" `
  -Body '{"user_id":"U001","top_n":5}'
```

You can also send ad hoc weak topics:

```json
{
  "weak_topics": ["quadratic equations", "factorisation"],
  "top_n": 3
}
```
