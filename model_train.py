"""Credibility classifier for medical text.

Design notes
------------
* Vectorisation lives *inside* a scikit-learn Pipeline. Fitting the TF-IDF
  vocabulary before splitting leaks test-set information into training and
  produces meaningless (near-perfect) scores, which is what the previous
  implementation did.
* Reported metrics come from stratified cross-validation, not from a single
  10-sample holdout.
* Scores are derived from the calibrated probability of the "genuine" class.
  There are no hand-tuned density bonuses: those rewarded medical jargon,
  which is the same style-over-substance shortcut the dataset works to avoid.
"""

import os

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import embeddings
from dataset import load_dataset
from preprocess import TextPreprocessor

MODEL_PATH = "model.pkl"

# Backend selection. "auto" uses embeddings when torch/transformers are
# installed, because they are strictly better when available -- on the sealed
# probe the same corpus scores 89% with embeddings against 68% with TF-IDF,
# and 92% against 15% on academic-register fakes. TF-IDF remains the fallback
# so the app runs on a plain `pip install -r requirements.txt`.
BACKEND = os.environ.get("BIOVERITAS_BACKEND", "auto")

# Sentences shorter than this (in tokens, after preprocessing) carry too
# little signal to classify; they are reported as indeterminate instead.
MIN_TOKENS_FOR_SENTENCE = 3


# Below this many samples, the held-out slice a calibrator trains on is too
# small to estimate a reliable mapping. Measured on this project: at n=110
# isotonic calibration improved Brier from 0.162 to 0.142 but cost 4.5 points
# of accuracy, while at n=8182 it improved Brier to 0.118 at no accuracy cost.
# So calibration switches itself on once the corpus is large enough to support
# it, rather than being on or off by decree.
MIN_SAMPLES_FOR_CALIBRATION = 1000


def active_backend():
    """Which feature backend will actually be used."""
    if BACKEND == "tfidf":
        return "tfidf"
    if BACKEND == "embeddings":
        if not embeddings.is_available():
            raise RuntimeError(
                "BIOVERITAS_BACKEND=embeddings but torch/transformers are not "
                "installed. pip install -r requirements-embeddings.txt"
            )
        return "embeddings"
    return "embeddings" if embeddings.is_available() else "tfidf"


def _build_pipeline(n_samples=None):
    """Feature backend + soft-voting ensemble, calibrated when data allows."""
    backend = active_backend()

    # Class weighting is backend-independent but corpus-dependent: "balanced"
    # suited the old 50/50 curated set. Against a corpus that is 2:1 genuine it
    # upweights the fake class hard enough to misclassify legitimate research
    # -- genuine-academic accuracy fell to 53% with it and recovers to 80%
    # without. Regularisation C was chosen on cross-validation, not on the
    # probe.
    if backend == "embeddings":
        class_weight, C = None, 4.0
    else:
        class_weight, C = "balanced", 1.0

    logistic = LogisticRegression(
        max_iter=3000, C=C, class_weight=class_weight, random_state=42
    )
    # LinearSVC has no predict_proba; calibration supplies one so the
    # ensemble can vote softly.
    svm = CalibratedClassifierCV(
        LinearSVC(C=C, class_weight=class_weight, random_state=42),
        cv=3,
    )
    forest = RandomForestClassifier(
        n_estimators=300, class_weight=class_weight, random_state=42, n_jobs=-1
    )

    ensemble = VotingClassifier(
        estimators=[("logistic", logistic), ("svm", svm), ("forest", forest)],
        voting="soft",
    )

    # The raw ensemble is under-confident: averaging three voters pulls
    # probabilities toward the middle, so scores cluster in the 0.4-0.6 band
    # the interface reports as "uncertain". Isotonic calibration maps them back
    # onto observed frequencies, which matters here because the probability
    # *is* the number shown to the reader -- but only once there is enough data
    # to fit the calibrator without eating accuracy.
    if n_samples is not None and n_samples >= MIN_SAMPLES_FOR_CALIBRATION:
        final = CalibratedClassifierCV(ensemble, method="isotonic", cv=3)
    else:
        final = ensemble

    if backend == "embeddings":
        featuriser = ("features", embeddings.EmbeddingVectorizer())
    else:
        featuriser = (
            "features",
            TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=1, max_df=0.9),
        )

    return Pipeline([featuriser, ("clf", final)])


def _logistic_member(estimator):
    """Find the fitted LogisticRegression inside the calibrated ensemble."""
    # Calibration wraps the ensemble, so the voter lives one level deeper.
    if isinstance(estimator, CalibratedClassifierCV):
        fitted = getattr(estimator, "calibrated_classifiers_", None)
        if not fitted:
            return None
        inner = getattr(fitted[0], "estimator", None)
        return _logistic_member(inner) if inner is not None else None
    named = getattr(estimator, "named_estimators_", None)
    if named and "logistic" in named:
        return named["logistic"]
    return None


class MedicalArticleClassifier:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.pipeline = _build_pipeline()
        self.metrics = None

    # -- training ---------------------------------------------------------
    def train(self, cv_splits=5):
        """Fit the pipeline and return honestly cross-validated metrics."""
        texts, labels = load_dataset()
        processed = [self.preprocessor.preprocess(t) for t in texts]
        X = np.array(processed)
        y = np.array(labels)

        # Rebuild now that the sample count is known, so calibration engages
        # only when the corpus is large enough for it.
        self.pipeline = _build_pipeline(n_samples=len(y))

        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
        scores = cross_validate(
            self.pipeline,
            X,
            y,
            cv=cv,
            scoring=["accuracy", "precision", "recall", "f1"],
            n_jobs=1,
        )

        metrics = {
            "accuracy": float(scores["test_accuracy"].mean()),
            "accuracy_std": float(scores["test_accuracy"].std()),
            "precision": float(scores["test_precision"].mean()),
            "recall": float(scores["test_recall"].mean()),
            "f1_score": float(scores["test_f1"].mean()),
            "cv_splits": cv_splits,
            "n_samples": int(len(y)),
            "calibrated": bool(len(y) >= MIN_SAMPLES_FOR_CALIBRATION),
            "backend": active_backend(),
        }

        # Final model is fit on everything once the estimate is in hand.
        self.pipeline.fit(X, y)
        self.metrics = metrics
        return metrics

    def save_model(self, path=MODEL_PATH):
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "preprocessor": self.preprocessor,
                "metrics": self.metrics,
            },
            path,
        )

    def load_model(self, path=MODEL_PATH):
        """Load a saved model. Returns False if it is missing or unreadable."""
        try:
            bundle = joblib.load(path)
            self.pipeline = bundle["pipeline"]
            self.preprocessor = bundle["preprocessor"]
            # Older bundles predate stored metrics.
            self.metrics = bundle.get("metrics")
            return True
        except FileNotFoundError:
            return False
        except Exception as exc:
            # A corrupt pickle or a scikit-learn version mismatch should mean
            # "retrain", not "crash on startup".
            print(f"Could not load {path} ({exc}); a new model will be trained.")
            return False

    # -- inference --------------------------------------------------------
    def _genuine_index(self):
        return list(self.pipeline.classes_).index(1)

    def _genuine_probabilities(self, processed_texts):
        """Score many already-preprocessed texts in one pass.

        Scoring sentences individually meant one predict_proba call per
        sentence against a three-model ensemble; batching a 30-sentence
        article is roughly 50x faster.
        """
        if not processed_texts:
            return []
        proba = self.pipeline.predict_proba(processed_texts)
        idx = self._genuine_index()
        return [float(row[idx]) for row in proba]

    def _genuine_probability(self, text):
        processed = self.preprocessor.preprocess(text)
        return self._genuine_probabilities([processed])[0]

    def explain(self, text, top_n=6):
        """Terms that pushed the verdict, and in which direction.

        Contributions come from the logistic-regression member of the
        ensemble (tf-idf weight x coefficient). It is one voter of three, so
        this explains the model's reasoning approximately rather than
        exactly -- but an approximate reason a reader can check beats a bare
        probability they cannot.
        """
        try:
            steps = self.pipeline.named_steps
            # "tfidf" is the step name used by models saved before the
            # embedding backend existed.
            tfidf = steps.get("features") or steps.get("tfidf")
            if tfidf is None or not hasattr(tfidf, "get_feature_names_out"):
                # Embedding dimensions have no human-readable names, so
                # per-term attribution is not meaningful for that backend.
                return {"supports_genuine": [], "supports_fake": [], "available": False}
            logistic = _logistic_member(self.pipeline.named_steps["clf"])
        except (KeyError, AttributeError, IndexError):
            logistic = None
        if logistic is None:
            return {"supports_genuine": [], "supports_fake": [], "available": False}

        processed = self.preprocessor.preprocess(text)
        vector = tfidf.transform([processed])
        names = tfidf.get_feature_names_out()
        coefs = logistic.coef_[0]

        contributions = []
        rows, cols = vector.nonzero()
        for col in cols:
            weight = float(vector[0, col] * coefs[col])
            if weight:
                contributions.append((names[col], weight))

        contributions.sort(key=lambda pair: pair[1], reverse=True)
        genuine = [
            {"term": t, "weight": round(w, 4)} for t, w in contributions[:top_n] if w > 0
        ]
        fake = [
            {"term": t, "weight": round(abs(w), 4)}
            for t, w in reversed(contributions[-top_n:])
            if w < 0
        ]
        return {"supports_genuine": genuine, "supports_fake": fake, "available": True}

    def predict_sentences(self, sentences):
        """Classify a list of sentences in a single batched pass."""
        processed = [self.preprocessor.preprocess(s) for s in sentences]
        scorable = [
            i for i, p in enumerate(processed) if len(p.split()) >= MIN_TOKENS_FOR_SENTENCE
        ]
        probabilities = self._genuine_probabilities([processed[i] for i in scorable])
        by_index = dict(zip(scorable, probabilities))

        results = []
        for i, sentence in enumerate(sentences):
            p_genuine = by_index.get(i)
            if p_genuine is None:
                results.append(
                    {
                        "prediction": -1,
                        "label": "Too Short",
                        "confidence": 0.0,
                        "credibility_score": 50.0,
                        "medical_terms_found": 0,
                    }
                )
                continue
            prediction = 1 if p_genuine >= 0.5 else 0
            results.append(
                {
                    "prediction": prediction,
                    "label": "Genuine" if prediction == 1 else "Fake",
                    "confidence": (p_genuine if prediction == 1 else 1 - p_genuine) * 100,
                    "credibility_score": p_genuine * 100,
                    "medical_terms_found": self.preprocessor.count_medical_terms(sentence),
                }
            )
        return results

    def predict(self, text):
        p_genuine = self._genuine_probability(text)
        prediction = 1 if p_genuine >= 0.5 else 0
        return {
            "prediction": prediction,
            "label": "Genuine" if prediction == 1 else "Fake",
            # Confidence in the decision actually made.
            "confidence": (p_genuine if prediction == 1 else 1 - p_genuine) * 100,
            # Probability the text is genuine, on a 0-100 scale. This is the
            # single quantity every downstream score derives from, so the
            # badge and the score can never disagree.
            "genuine_score": p_genuine * 100,
        }

    def predict_sentence(self, sentence):
        return self.predict_sentences([sentence])[0]


if __name__ == "__main__":
    from dataset import quadrant_counts

    classifier = MedicalArticleClassifier()
    print("Dataset quadrants:", quadrant_counts())
    print("Training...")
    m = classifier.train()
    print(f"Samples          : {m['n_samples']}")
    print(f"{m['cv_splits']}-fold CV accuracy: {m['accuracy']:.1%} (+/- {m['accuracy_std']:.1%})")
    print(f"Precision        : {m['precision']:.1%}")
    print(f"Recall           : {m['recall']:.1%}")
    print(f"F1               : {m['f1_score']:.1%}")
    classifier.save_model()
    print(f"Saved to {MODEL_PATH}")
