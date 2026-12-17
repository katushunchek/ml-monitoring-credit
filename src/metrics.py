"""Общие метрики качества. Положительный класс — bad = 1."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.schema import CLASSIFICATION_THRESHOLD, POSITIVE_CLASS


def to_builtin(value):
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if np.isnan(value):
            return None
        return round(float(value), 8)
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_builtin(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")


def predict_at_threshold(probabilities, threshold: float = CLASSIFICATION_THRESHOLD) -> np.ndarray:
    scores = np.asarray(probabilities, dtype=float)
    return (scores >= threshold).astype(int)


def positive_probability(model, features: pd.DataFrame) -> np.ndarray:
    """Вероятность класса bad=1. Индекс столбца берётся из model.classes_."""
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    class_ids = [int(value) for value in list(model.classes_)]
    if POSITIVE_CLASS not in class_ids:
        raise ValueError(f"В модели нет положительного класса {POSITIVE_CLASS}: {class_ids}")
    return probabilities[:, class_ids.index(POSITIVE_CLASS)]


def binary_metrics(y_true, y_pred, y_proba) -> dict:
    """Считает метрики bad=1. Предупреждения sklearn сохраняются, а не скрываются."""
    actual = np.asarray(y_true).astype(int)
    predicted = np.asarray(y_pred).astype(int)
    probability = np.asarray(y_proba, dtype=float)
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in matrix.ravel()
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        roc_auc = float(roc_auc_score(actual, probability))
        average_precision = float(average_precision_score(actual, probability))
        logloss = float(log_loss(actual, np.column_stack([1.0 - probability, probability]), labels=[0, 1]))
    report = classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["good", "bad"],
        zero_division=0,
        output_dict=True,
    )
    return {
        "n": int(len(actual)),
        "positive_class": POSITIVE_CLASS,
        "threshold": CLASSIFICATION_THRESHOLD,
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, pos_label=POSITIVE_CLASS, zero_division=0)),
        "recall": float(recall_score(actual, predicted, pos_label=POSITIVE_CLASS, zero_division=0)),
        "f1": float(f1_score(actual, predicted, pos_label=POSITIVE_CLASS, zero_division=0)),
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "log_loss": logloss,
        "tn": true_negative,
        "fp": false_positive,
        "fn": false_negative,
        "tp": true_positive,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "sklearn_warnings": [str(item.message) for item in caught],
        "probability_min": float(np.min(probability)),
        "probability_max": float(np.max(probability)),
        "n_predicted_positive": int(predicted.sum()),
    }
