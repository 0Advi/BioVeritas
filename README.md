# BioVeritas

Medical article credibility checker — a Flask app that scores medical text with
an ML ensemble and looks its terminology up in PubMed and Wikipedia.

## What it does

- Classifies an article as Genuine / Fake using a soft-voting ensemble
  (Logistic Regression + calibrated LinearSVC + Random Forest over TF-IDF)
- Scores each sentence individually and highlights them in place
- Extracts medical terms, ranked by salience, and reports their coverage in
  PubMed and Wikipedia
- Charts the sentence breakdown and the overall credibility score

## What it does *not* do

**It does not fact-check claims.** The model judges how a text is written, not
whether it is true, and the PubMed/Wikipedia lookups only establish that a
*topic* appears in the literature — PubMed returns hits for "arsenic" and
"cancer" whether an article reports a real trial or invents one. Literature
coverage is therefore shown as context and deliberately does **not** move the
credibility score. Treat the output as a prompt to look closer, never as a
verdict on a medical claim.

## Model performance

Measured by 5-fold stratified cross-validation over 110 labelled samples:

| Metric | Score |
|---|---|
| Accuracy | 81.8% (± 4.1%) |
| Precision | 81.4% |
| Recall | 88.3% |
| F1 | 84.2% |

Vectorisation happens inside the scikit-learn `Pipeline`, so the TF-IDF
vocabulary is fit per fold. Fitting it over the whole dataset before splitting
leaks test data into training and reports a meaningless ~100%.

### Why the dataset is shaped the way it is

`dataset.py` is built as four quadrants:

|  | academic voice | plain voice |
|---|---|---|
| **genuine** | 30 samples | 30 samples |
| **fake** | 25 samples | 25 samples (conspiratorial) |

A corpus containing only the diagonal — academic-sounding truths and
conspiratorial falsehoods — teaches the classifier to detect *register* rather
than truth. It then blesses any falsehood in journal language and rejects
accurate advice written plainly. The off-diagonal quadrants exist to remove
that shortcut; `tests/test_bioveritas.py` guards both directions.

## Running locally

Requires Python 3.11+.

```bash
pip install -r requirements.txt
python3 app.py
```

Then open http://127.0.0.1:5001

- Port defaults to **5001** (macOS AirPlay Receiver occupies 5000).
  Override with `PORT=8080 python3 app.py`.
- Debug mode is off by default. Enable it locally with `FLASK_DEBUG=1` —
  never in a deployed environment, as the Werkzeug debugger allows remote
  code execution.
- First run downloads NLTK `punkt`, `stopwords` and `wordnet`, which can take
  a few minutes. Later starts are fast.
- If `model.pkl` is absent or unreadable, the app trains and saves a new model
  on startup.

### Optional environment variables

| Variable | Purpose |
|---|---|
| `PORT` | HTTP port (default 5001) |
| `FLASK_DEBUG` | `1` enables the debugger. Local use only. |
| `SESSION_SECRET` | Flask secret key |
| `NCBI_EMAIL` | Contact address sent to NCBI, per their usage policy |
| `NCBI_API_KEY` | Raises the NCBI rate limit from 3 to 10 requests/sec |

## Tests

```bash
python3 -m pytest tests/ -q
```

Network calls are stubbed, so the suite runs offline and does not call NCBI.

## Endpoints

- `GET  /` — web UI
- `POST /predict` — `{"text": "..."}` → analysis JSON
- `GET  /health` — liveness check

## Retraining

```bash
python3 model_train.py
```

Prints cross-validated metrics and writes `model.pkl`.
