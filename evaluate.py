"""Evaluation harness: cross-validation, calibration, and the sealed probe.

Cross-validated accuracy alone is not enough to tell whether this model is fit
for purpose. PUBHEALTH is made of fact-checked claims and headlines, so
journal-style prose is absent from its training folds *and* its test folds --
a model can score well on it while performing at chance on the article text
users actually paste in. The probe is what catches that, which is why it runs
here alongside the headline metric and not as an afterthought.

    python3 evaluate.py            # human-readable report
    python3 evaluate.py --json report.json
"""

import argparse
import json
from collections import defaultdict

import numpy as np
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from dataset import load_dataset, load_probe, quadrant_counts, training_source
from model_train import _build_pipeline
from preprocess import TextPreprocessor

QUADRANTS = ["genuine_academic", "genuine_plain", "fake_academic", "fake_conspiracy"]
BINS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]


def cross_validated(X, y, splits=5):
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)
    proba = cross_val_predict(
        _build_pipeline(n_samples=len(y)), X, y, cv=cv, method="predict_proba"
    )[:, 1]
    predicted = (proba >= 0.5).astype(int)

    tp = int(((predicted == 1) & (y == 1)).sum())
    fp = int(((predicted == 1) & (y == 0)).sum())
    fn = int(((predicted == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    return {
        "accuracy": float((predicted == y).mean()),
        "precision": precision,
        "recall": recall,
        "f1": (2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
        "brier": float(brier_score_loss(y, proba)),
        "n_samples": int(len(y)),
        "cv_splits": splits,
    }, proba


def calibration_table(y, proba):
    rows = []
    for low, high in BINS:
        mask = (proba >= low) & (proba < high) if high < 1.0 else (proba >= low) & (proba <= 1.0)
        if not mask.sum():
            continue
        rows.append(
            {
                "bin": f"{low:.1f}-{high:.1f}",
                "n": int(mask.sum()),
                "predicted": float(proba[mask].mean()),
                "actual": float(y[mask].mean()),
                "gap": float(proba[mask].mean() - y[mask].mean()),
            }
        )
    return rows


def probe_is_sealed(training_texts):
    """True when no probe sample appears in training.

    Without the corpus enabled the app falls back to training on every curated
    sample, probe included -- at which point the probe scores 100% and means
    nothing. Better to say so than to print a flattering number.
    """
    training = {t.strip().lower() for t in training_texts}
    probe_texts, _, _ = load_probe()
    leaked = sum(1 for t in probe_texts if t.strip().lower() in training)
    return leaked == 0, leaked


def probe_report(pipeline, preprocessor):
    texts, labels, quadrants = load_probe()
    X = np.array([preprocessor.preprocess(t) for t in texts])
    predicted = pipeline.predict(X)

    per_quadrant = defaultdict(lambda: {"correct": 0, "total": 0})
    for prediction, truth, quadrant in zip(predicted, labels, quadrants):
        per_quadrant[quadrant]["total"] += 1
        if prediction == truth:
            per_quadrant[quadrant]["correct"] += 1

    return {
        "overall": float((predicted == np.array(labels)).mean()),
        "n_samples": len(labels),
        "per_quadrant": {
            q: {
                **per_quadrant[q],
                "accuracy": per_quadrant[q]["correct"] / per_quadrant[q]["total"],
            }
            for q in QUADRANTS
            if per_quadrant[q]["total"]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", help="also write the report to this path")
    parser.add_argument("--splits", type=int, default=5)
    args = parser.parse_args()

    preprocessor = TextPreprocessor()
    texts, labels = load_dataset()
    X = np.array([preprocessor.preprocess(t) for t in texts])
    y = np.array(labels)

    print(f"Training source : {training_source()}")
    print(f"Training samples: {len(y)}  ({int(y.sum())} genuine / {int((1 - y).sum())} fake)")
    print("Cross-validating...")
    metrics, proba = cross_validated(X, y, args.splits)

    pipeline = _build_pipeline(n_samples=len(y))
    pipeline.fit(X, y)
    probe = probe_report(pipeline, preprocessor)
    calibration = calibration_table(y, proba)
    sealed, leaked = probe_is_sealed(texts)
    probe["sealed"] = sealed
    probe["leaked_samples"] = leaked

    print(f"\n{metrics['cv_splits']}-fold cross-validation")
    print(f"  accuracy  {metrics['accuracy']:.1%}")
    print(f"  precision {metrics['precision']:.1%}")
    print(f"  recall    {metrics['recall']:.1%}")
    print(f"  f1        {metrics['f1']:.1%}")
    print(f"  brier     {metrics['brier']:.3f}   (lower is better; 0.25 = uninformative)")

    print("\nCalibration")
    print("  bin        n   predicted   actual     gap")
    for row in calibration:
        print(
            f"  {row['bin']}  {row['n']:>5}    {row['predicted']:.2f}      "
            f"{row['actual']:.2f}   {row['gap']:+.2f}"
        )

    if sealed:
        print(f"\nHeld-out probe ({probe['n_samples']} samples never trained on)")
    else:
        print(f"\nProbe ({probe['n_samples']} samples) -- NOT HELD OUT")
        print(
            f"  WARNING: {leaked} probe samples are in the training set, so these"
        )
        print("  numbers are in-sample and mean nothing. Enable the corpus")
        print("  (BIOVERITAS_USE_CORPUS=1) for a real held-out reading.")
    print(f"  overall   {probe['overall']:.1%}")
    for quadrant, stats in probe["per_quadrant"].items():
        print(
            f"  {quadrant:<18} {stats['correct']:>2}/{stats['total']:<3} {stats['accuracy']:.0%}"
        )

    report = {
        "training_source": training_source(),
        "cross_validation": metrics,
        "calibration": calibration,
        "probe": probe,
        "probe_composition": quadrant_counts(),
    }

    if args.json:
        with open(args.json, "w") as handle:
            json.dump(report, handle, indent=2)
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
