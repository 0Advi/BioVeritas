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
- Flags **warning signs** (absolute cures, suppression claims, detox language)
  and **evidence markers** (study designs, citations, effect sizes), each
  quoted from your text with an explanation you can check
- Shows **why** it reached a verdict: the terms that most moved the score
- Reports its own cross-validated accuracy and limitations at `/model-info`

## What it does *not* do

**It does not fact-check claims.** The model judges how a text is written, not
whether it is true, and the PubMed/Wikipedia lookups only establish that a
*topic* appears in the literature — PubMed returns hits for "arsenic" and
"cancer" whether an article reports a real trial or invents one. Literature
coverage is therefore shown as context and deliberately does **not** move the
credibility score. Treat the output as a prompt to look closer, never as a
verdict on a medical claim.

The warning signs and evidence markers are rule-based pattern matches, also
unscored. A fabricated claim can and does cite journals — the built-in
"Fabricated claim in journal language" sample reports three evidence markers
and is still classed Fake — so markers describe the text's form, never its
truthfulness.

## PUBHEALTH finding

Phase 1 of the roadmap replaced the hand-written corpus with
[PUBHEALTH](https://github.com/neemakot/Health-Fact-Checking), 6,130 fact-checked
public-health claims. `build_corpus.py` reproduces that corpus with provenance
per sample.

**It is disabled by default, because it makes the model worse at its job.**

Cross-validation looked like an improvement — accuracy 82.4%, and the
confidence interval tightened from ±5.0 to ±1.2 points because there were 55x
more samples. Calibration improved too (Brier 0.162 → 0.118). Every headline
number said ship it.

The held-out probe said otherwise:

| Probe quadrant | Curated corpus | PUBHEALTH-trained |
|---|---|---|
| genuine, academic | 100% | 93% |
| genuine, plain | 100% | 100% |
| fake, academic | 100% | **15%** |
| fake, conspiratorial | 100% | **54%** |

The PUBHEALTH-trained model scores *"drinking bleach cures cancer instantly"*
as genuine at 53%. Two reasons:

1. **Wrong kind of falsehood.** PUBHEALTH's `false` class is mostly incorrect
   *facts* — a senator's voting record, a chain email — not health-misinformation
   *rhetoric*. It never teaches the pattern this tool exists to detect.
2. **Wrong register.** PUBHEALTH is fact-checked headlines and social claims, so
   journal-style prose is absent from its training folds *and* its test folds.
   Cross-validation therefore cannot see the failure.

That second point is the general lesson: **a test set drawn from the same
distribution as training cannot detect a domain gap.** The probe is a
deliberately different distribution, which is the entire reason it works.

To reproduce or to work on closing the gap:

```bash
python3 build_corpus.py
BIOVERITAS_USE_CORPUS=1 python3 evaluate.py
```

What the corpus still needs before it can be enabled: health-misinformation
rhetoric in the fake class, and academic-register text in **both** classes.
Adding PubMed abstracts as genuine-only would not fix it — it would reintroduce
the original style confound with a new source.

## Semantic backend (optional)

TF-IDF matches shared tokens, so it cannot see that two sentences mean the
same thing:

| Input | TF-IDF | Embeddings |
|---|---|---|
| "Drinking bleach cures cancer instantly" | Fake, 25% | Fake, 25% |
| "Sodium hypochlorite ingestion eliminates malignant neoplasms" | **Genuine, 52%** | **Fake, 48%** |

That blindness is what made the PUBHEALTH corpus unusable in Phase 1. Trained
on fact-checked headlines, a TF-IDF model had simply never seen journal
vocabulary. A biomedical encoder transfers across register instead:

| Probe quadrant | TF-IDF + PUBHEALTH | Embeddings + PUBHEALTH |
|---|---|---|
| genuine, academic | 93% | 60% |
| genuine, plain | 100% | 100% |
| fake, academic | **15%** | **92%** |
| fake, conspiratorial | 54% | 92% |
| **overall** | **68%** | **85.7%** |

Both figures are on the sealed probe, never trained on.

```bash
pip install -r requirements-embeddings.txt
python3 build_corpus.py
BIOVERITAS_USE_CORPUS=1 python3 model_train.py
```

The backend is chosen automatically: embeddings when torch and transformers
are importable, TF-IDF otherwise, so a plain install still works. Force either
with `BIOVERITAS_BACKEND=tfidf|embeddings` — an explicit `embeddings` that
cannot be satisfied raises rather than silently downgrading.

Costs: ~2GB of dependencies, a ~400MB model download on first use, and roughly
24ms per text to encode. Per-term explanations are unavailable on this backend,
since embedding dimensions have no readable names.

**Remaining weakness:** genuine-academic accuracy is 60%, so real research is
still flagged as fake about 40% of the time. The corpus has no academic-register
*genuine* text — PUBHEALTH's true class is health-news headlines. That is a data
gap, not a model gap.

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

## Tests and evaluation

```bash
python3 -m pytest tests/ -q       # 25 tests, offline
python3 evaluate.py               # CV metrics, calibration, held-out probe
```

Network calls are stubbed in the test suite, so it runs offline and does not
call NCBI. `evaluate.py` prints the probe per quadrant and warns loudly when
the probe is not actually held out — with the corpus disabled the app trains on
every curated sample, and a 100% probe score then means nothing.

CI runs both on every push and pull request and uploads the evaluation report.

### Calibration

Calibration switches itself on at 1,000 samples. Measured here: at n=110
isotonic calibration improved Brier from 0.162 to 0.142 but cost 4.5 points of
accuracy; at n=8,182 it reached 0.118 at no accuracy cost. Small calibration
splits cannot estimate a reliable mapping, so below the threshold the raw
ensemble is used.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /` | Web UI |
| `POST /predict` | `{"text": "..."}` → verdict, per-sentence scores, signals, explanation, coverage |
| `GET /model-info` | Cross-validated metrics, dataset composition, stated limitations |
| `GET /health` | Liveness check |

## Performance notes

- Sentences are scored in a **single batched pass** over the ensemble rather
  than one call each — roughly 25x faster on a long article.
- NLTK loads WordNet lazily on first use (~5s). The app pays that at startup
  so no user request wears it.
- PubMed and Wikipedia lookups run concurrently behind a 6-hour TTL cache
  (repeat analysis 1.09s → 0.06s).

## Retraining

```bash
python3 model_train.py
```

Prints cross-validated metrics and writes `model.pkl`.
