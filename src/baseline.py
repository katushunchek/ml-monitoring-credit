"""Тривиальный baseline: всегда предсказывать самый частый класс Train."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.dummy import DummyClassifier

from src.metrics import binary_metrics, positive_probability, write_json
from src.paths import REPORTS_METRICS
from src.schema import MODEL_FEATURES_FULL, RANDOM_STATE, TARGET_COLUMN
from src.split_data import load_splits
from src.train import feature_matrix


def fit_dummy(train):
    model = DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)
    features = feature_matrix(train, MODEL_FEATURES_FULL)
    model.fit(features, train[TARGET_COLUMN].astype(int))
    return model


def evaluate_dummy(model, frame) -> dict:
    features = feature_matrix(frame, MODEL_FEATURES_FULL)
    probability = positive_probability(model, features)
    prediction = model.predict(features).astype(int)
    metrics = binary_metrics(frame[TARGET_COLUMN], prediction, probability)
    metrics["prediction_rule"] = (
        "DummyClassifier(strategy='most_frequent') всегда возвращает самый частый класс Train. "
        "Порог 0,5 к этому правилу не применяется. predict_proba ставит 1 на этот класс и 0 на остальные."
    )
    return metrics


def run_baseline(splits=None) -> dict:
    if splits is None:
        splits = load_splits()
    model = fit_dummy(splits["train"])
    majority = int(model.classes_[int(model.class_prior_.argmax())])
    payload = {
        "model": "dummy",
        "strategy": "most_frequent",
        "trained_on": "train",
        "majority_class": majority,
        "features_ignored": True,
        "feature_columns_passed_for_shape": list(MODEL_FEATURES_FULL),
        "random_state": RANDOM_STATE,
        "reference": evaluate_dummy(model, splits["reference"]),
        "current": evaluate_dummy(model, splits["current"]),
    }
    write_json(REPORTS_METRICS / "baseline_metrics.json", payload)
    return payload


def main() -> None:
    payload = run_baseline()
    for split in ("reference", "current"):
        metrics = payload[split]
        print(
            f"dummy {split}: accuracy={metrics['accuracy']:.4f} "
            f"f1={metrics['f1']:.4f} precision={metrics['precision']:.4f} "
            f"recall={metrics['recall']:.4f} roc_auc={metrics['roc_auc']:.4f}"
        )


if __name__ == "__main__":
    main()
