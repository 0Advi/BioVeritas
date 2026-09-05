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

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from dataset import load_dataset
from preprocess import TextPreprocessor

MODEL_PATH = "model.pkl"

# Sentences shorter than this (in tokens, after preprocessing) carry too
# little signal to classify; they are reported as indeterminate instead.
MIN_TOKENS_FOR_SENTENCE = 3


def _build_pipeline():
    """TF-IDF + soft-voting ensemble of three classifiers."""
    logistic = LogisticRegression(
        max_iter=2000, C=1.0, class_weight="balanced", random_state=42
    )
    # LinearSVC has no predict_proba; calibration supplies one so the
    # ensemble can vote softly.
    svm = CalibratedClassifierCV(
        LinearSVC(C=1.0, class_weight="balanced", random_state=42),
        cv=3,
    )
    forest = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1
    )

    ensemble = VotingClassifier(
        estimators=[("logistic", logistic), ("svm", svm), ("forest", forest)],
        voting="soft",
    )

    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=1, max_df=0.9),
            ),
            ("clf", ensemble),
        ]
    )


class MedicalArticleClassifier:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.pipeline = _build_pipeline()

    # -- training ---------------------------------------------------------
    def train(self, cv_splits=5):
        """Fit the pipeline and return honestly cross-validated metrics."""
        texts, labels = load_dataset()
        processed = [self.preprocessor.preprocess(t) for t in texts]
        X = np.array(processed)
        y = np.array(labels)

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
        }

        # Final model is fit on everything once the estimate is in hand.
        self.pipeline.fit(X, y)
        return metrics

    def save_model(self, path=MODEL_PATH):
        joblib.dump({"pipeline": self.pipeline, "preprocessor": self.preprocessor}, path)

    def load_model(self, path=MODEL_PATH):
        """Load a saved model. Returns False if it is missing or unreadable."""
        try:
            bundle = joblib.load(path)
            self.pipeline = bundle["pipeline"]
            self.preprocessor = bundle["preprocessor"]
            return True
        except FileNotFoundError:
            return False
        except Exception as exc:
            # A corrupt pickle or a scikit-learn version mismatch should mean
            # "retrain", not "crash on startup".
            print(f"Could not load {path} ({exc}); a new model will be trained.")
            return False

    # -- inference --------------------------------------------------------
    def _genuine_probability(self, text):
        processed = self.preprocessor.preprocess(text)
        proba = self.pipeline.predict_proba([processed])[0]
        classes = list(self.pipeline.classes_)
        return float(proba[classes.index(1)])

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
        processed = self.preprocessor.preprocess(sentence)
        if len(processed.split()) < MIN_TOKENS_FOR_SENTENCE:
            return {
                "prediction": -1,
                "label": "Too Short",
                "confidence": 0.0,
                "credibility_score": 50.0,
                "medical_terms_found": 0,
            }

        p_genuine = self._genuine_probability(sentence)
        prediction = 1 if p_genuine >= 0.5 else 0
        return {
            "prediction": prediction,
            "label": "Genuine" if prediction == 1 else "Fake",
            "confidence": (p_genuine if prediction == 1 else 1 - p_genuine) * 100,
            "credibility_score": p_genuine * 100,
            "medical_terms_found": self.preprocessor.count_medical_terms(sentence),
        }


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
