import os

from flask import Flask, jsonify, render_template, request

from api_utils import APIVerifier
from model_train import MedicalArticleClassifier
from preprocess import TextPreprocessor
from signals import analyze_signals

try:
    import evidence
except ImportError:  # pragma: no cover - evidence is optional
    evidence = None

app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-key-change-in-production")

MIN_ARTICLE_LENGTH = 20
MAX_ARTICLE_LENGTH = 20000

# Sentence bands, expressed against the model's probability that the text is
# genuine. Both the badge and the score come from this one quantity, so they
# cannot contradict each other.
FAKE_BELOW = 40
GENUINE_ABOVE = 60

classifier = MedicalArticleClassifier()
api_verifier = APIVerifier()
preprocessor = TextPreprocessor()

if not classifier.load_model():
    print("No usable model found. Training...")
    metrics = classifier.train()
    classifier.save_model()
    print(
        f"Trained on {metrics['n_samples']} samples - "
        f"{metrics['cv_splits']}-fold CV accuracy {metrics['accuracy']:.1%} "
        f"(+/- {metrics['accuracy_std']:.1%})"
    )

# NLTK loads the WordNet corpus lazily on first lemmatisation, which costs
# about five seconds. Pay it at startup so no user request wears it.
classifier.predict_sentences(["warming the lemmatiser corpus at startup"])


def _reliability_band(score):
    if score >= 70:
        return "High"
    if score >= 50:
        return "Medium"
    return "Low"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or {}
        article_text = (data.get("text") or "").strip()

        if len(article_text) < MIN_ARTICLE_LENGTH:
            return (
                jsonify(
                    {
                        "error": f"Please provide a medical article of at least "
                        f"{MIN_ARTICLE_LENGTH} characters."
                    }
                ),
                400,
            )

        if len(article_text) > MAX_ARTICLE_LENGTH:
            return (
                jsonify(
                    {
                        "error": f"Article is too long (limit "
                        f"{MAX_ARTICLE_LENGTH:,} characters)."
                    }
                ),
                400,
            )

        overall = classifier.predict(article_text)

        sentences = [
            sentence
            for sentence in preprocessor.split_sentences(article_text)
            if len(sentence.strip()) > 10
        ]
        # One batched pass over the ensemble instead of one call per
        # sentence; roughly 25x faster on a long article.
        sentence_results = classifier.predict_sentences(sentences)

        sentence_analyses = []
        counts = {"fake": 0, "genuine": 0, "uncertain": 0}

        for idx, (sentence, result) in enumerate(zip(sentences, sentence_results)):
            score = result["credibility_score"]
            if score < FAKE_BELOW:
                status = "fake"
            elif score > GENUINE_ABOVE:
                status = "genuine"
            else:
                status = "uncertain"
            counts[status] += 1

            sentence_analyses.append(
                {
                    "index": idx,
                    "text": sentence,
                    "credibility_score": score,
                    "confidence": result["confidence"],
                    "status": status,
                    "label": result["label"],
                    "medical_terms_found": result["medical_terms_found"],
                }
            )

        keywords = preprocessor.extract_keywords(article_text)
        coverage = api_verifier.verify_keywords(keywords)
        signals = analyze_signals(article_text)
        explanation = classifier.explain(article_text)

        # The credibility score IS the model's genuine-probability. Literature
        # coverage is reported next to it as context but deliberately does not
        # move it: a PubMed hit for "cancer" says nothing about whether this
        # particular article is telling the truth.
        credibility = overall["genuine_score"]
        total = len(sentence_analyses) or 1

        analytics = {
            "total_sentences": len(sentence_analyses),
            "fake_sentences": counts["fake"],
            "genuine_sentences": counts["genuine"],
            "uncertain_sentences": counts["uncertain"],
            "fake_percentage": counts["fake"] / total * 100,
            "genuine_percentage": counts["genuine"] / total * 100,
            "uncertain_percentage": counts["uncertain"] / total * 100,
            "total_keywords": len(keywords),
            "warning_signs": signals["warning_count"],
            "evidence_markers": signals["evidence_count"],
            "terms_checked": len(coverage["terms_checked"]),
            "pubmed_hits": coverage["coverage_summary"]["pubmed_verified"],
            "wikipedia_hits": coverage["coverage_summary"]["wikipedia_verified"],
        }

        return jsonify(
            {
                "overall_prediction": overall["label"],
                "model_confidence": overall["confidence"],
                "credibility_score": credibility,
                "reliability": _reliability_band(credibility),
                "sentence_analysis": sentence_analyses,
                "keywords": keywords,
                "coverage": coverage,
                "signals": signals,
                "explanation": explanation,
                "analytics": analytics,
            }
        )

    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": f"Analysis failed: {exc}"}), 500


@app.route("/verify", methods=["POST"])
def verify():
    """Check individual claims against retrieved PubMed abstracts.

    Deliberately separate from /predict. Each claim costs a PubMed search, an
    abstract fetch and several inference passes, so this takes tens of seconds
    where /predict takes under one. Folding it into /predict would make every
    request pay for a check most callers do not want.
    """
    if evidence is None or not evidence.is_available():
        return (
            jsonify(
                {
                    "error": "Claim verification needs the optional model stack. "
                    "Install it with: pip install -r requirements-embeddings.txt"
                }
            ),
            503,
        )

    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if len(text) < MIN_ARTICLE_LENGTH:
        return (
            jsonify(
                {"error": f"Provide at least {MIN_ARTICLE_LENGTH} characters to verify."}
            ),
            400,
        )
    if len(text) > MAX_ARTICLE_LENGTH:
        return jsonify({"error": "Text is too long to verify."}), 400

    try:
        checker = _evidence_checker()
        return jsonify(checker.check_article(text))
    except Exception as exc:
        app.logger.exception("Verification failed")
        return jsonify({"error": f"Verification failed: {exc}"}), 500


_checker = None


def _evidence_checker():
    global _checker
    if _checker is None:
        _checker = evidence.EvidenceChecker()
    return _checker


@app.route("/model-info", methods=["GET"])
def model_info():
    """Expose how the model was built and how well it actually scores.

    A credibility tool that hides its own error rate is asking for more
    trust than it has earned.
    """
    from dataset import quadrant_counts
    from model_train import active_backend

    return jsonify(
        {
            "metrics": classifier.metrics,
            "backend": active_backend(),
            "dataset": quadrant_counts(),
            "classifiers": ["LogisticRegression", "LinearSVC (calibrated)", "RandomForest"],
            "claim_verification": bool(evidence and evidence.is_available()),
            "limitations": [
                "The credibility score judges how text is written, not whether its "
                "claims are true; POST /verify checks individual claims against "
                "PubMed abstracts.",
                "Literature coverage shows topic presence only; it does not verify claims.",
                "Trained on a small curated corpus, so unfamiliar topics are less reliable.",
            ],
        }
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model_loaded": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    # Debug (and its interactive debugger) must be opt-in: enabling it by
    # default would expose remote code execution anywhere this is deployed.
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
