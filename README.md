# BioVeritas

Medical article credibility checker — a Flask app that combines an ML classifier
with live cross-referencing against PubMed and Wikipedia.

## What it does

- Classifies a medical article as Genuine / Fake with a confidence score
- Breaks the article into sentences and scores each one individually
- Extracts medical keywords and verifies them against PubMed + Wikipedia
- Produces a combined credibility score, reliability rating and charts

## Running locally

Requires Python 3.11+ and the packages listed in `pyproject.toml`
(flask, joblib, nltk, numpy, pandas, requests, scikit-learn).

```bash
python3 app.py
```

Then open http://127.0.0.1:5001

Notes:
- The default port is **5001**, not 5000, because macOS AirPlay Receiver
  occupies 5000. Override with `PORT=8080 python3 app.py`.
- On first run NLTK downloads its `punkt`, `stopwords` and `wordnet` corpora.
  This can take a few minutes; subsequent starts are fast.
- A pre-trained `model.pkl` ships with the repo. If it is missing or fails to
  load, the app trains a fresh model on startup and saves it.

## Endpoints

- `GET  /` — web UI
- `POST /predict` — `{"text": "..."}` → analysis JSON
- `GET  /health` — liveness check
