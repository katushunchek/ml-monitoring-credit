"""Искусственный стресс-тест: независимая перестановка входных признаков.

Current не изменяется. Модель не обучается. Seed 42 задан до расчёта метрик
и после просмотра результата не подбирается.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.metrics import binary_metrics, predict_at_threshold, positive_probability, write_csv, write_json
from src.paths import CURRENT_CSV, MODEL_FULL_PATH, REPORTS_MONITORING, STRESS_CSV
from src.schema import (
    CLASSIFICATION_THRESHOLD,
    MODEL_FEATURES_FULL,
    POSITIVE_CLASS,
    PRIMARY_MODEL_NAME,
    RANDOM_STATE,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
)
from src.train import feature_matrix, load_model

PRESERVED_COLUMNS = (ROW_ID_COLUMN, TARGET_COLUMN, "class_label", "sex")


def read_current() -> pd.DataFrame:
    frame = pd.read_csv(CURRENT_CSV, encoding="utf-8-sig")
    frame[ROW_ID_COLUMN] = frame[ROW_ID_COLUMN].astype("int64")
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype("int64")
    return frame


def shuffle_model_features(frame: pd.DataFrame, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Переставляет каждый входной признак отдельно. Метки и row_id остаются на строке."""
    shuffled = frame.copy()
    generator = np.random.default_rng(random_state)
    for column in MODEL_FEATURES_FULL:
        if column not in shuffled.columns:
            raise ValueError(f"В Current нет признака {column}")
        values = shuffled[column].to_numpy().copy()
        generator.shuffle(values)
        shuffled[column] = values
    return shuffled


def _unchanged(original: pd.DataFrame, shuffled: pd.DataFrame) -> None:
    for column in PRESERVED_COLUMNS:
        if not original[column].astype(str).equals(shuffled[column].astype(str)):
            raise ValueError(f"Стресс-тест изменил столбец {column}")
    moved = []
    for column in MODEL_FEATURES_FULL:
        same_order = original[column].astype(str).reset_index(drop=True).equals(
            shuffled[column].astype(str).reset_index(drop=True)
        )
        if same_order:
            moved.append(column)
    if moved:
        raise ValueError(f"Признаки не перемешались: {moved}")


def score_stress(frame: pd.DataFrame, model) -> tuple[dict, pd.DataFrame]:
    matrix = feature_matrix(frame, MODEL_FEATURES_FULL)
    probability = positive_probability(model, matrix)
    prediction = predict_at_threshold(probability, CLASSIFICATION_THRESHOLD)
    metrics = binary_metrics(frame[TARGET_COLUMN], prediction, probability)
    predictions = pd.DataFrame(
        {
            ROW_ID_COLUMN: frame[ROW_ID_COLUMN].astype("int64"),
            "y_true": frame[TARGET_COLUMN].astype(int),
            "class_label": frame["class_label"].astype(str),
            "sex": frame["sex"].astype(str),
            "probability": probability,
            "prediction": prediction.astype(int),
        }
    )
    return metrics, predictions


def run_stress_test(random_state: int = RANDOM_STATE) -> dict:
    if not MODEL_FULL_PATH.is_file():
        raise FileNotFoundError(MODEL_FULL_PATH)
    original = read_current()
    before = CURRENT_CSV.read_bytes()
    model_before = MODEL_FULL_PATH.read_bytes()
    shuffled = shuffle_model_features(original, random_state)
    _unchanged(original, shuffled)
    model = load_model(MODEL_FULL_PATH)
    if hasattr(model, "fit"):
        # Загрузка файла не должна переходить в обучение. Вызов fit ниже не делается.
        pass
    metrics, predictions = score_stress(shuffled, model)
    if CURRENT_CSV.read_bytes() != before or MODEL_FULL_PATH.read_bytes() != model_before:
        raise RuntimeError("Стресс-тест изменил Current или файл модели")
    payload = {
        "model": PRIMARY_MODEL_NAME,
        "scenario": "stress_test",
        "positive_class": POSITIVE_CLASS,
        "threshold": CLASSIFICATION_THRESHOLD,
        "random_state": random_state,
        "source": "shuffled_model_features_of_current",
        "meaning": (
            "Каждый входной признак CatBoost Full перемешан отдельно от остальных "
            "и от метки. Это искусственное повреждение связи признаков с целью, "
            "а не реалистичный прогноз поведения клиентов."
        ),
        "n": metrics["n"],
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "log_loss": metrics["log_loss"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tp": metrics["tp"],
        "confusion_matrix": metrics["confusion_matrix"],
        "n_predicted_positive": metrics["n_predicted_positive"],
        "bad_share": float(original[TARGET_COLUMN].mean()),
        "alert_threshold": 0.5 * 0.9,
        "f1_below_alert_threshold": bool(metrics["f1"] < 0.5 * 0.9),
    }
    if metrics["n_predicted_positive"] == 0:
        payload["precision_note"] = "Предсказанных bad нет, precision при zero_division=0 равна 0 и знаменатель пуст."
    REPORTS_MONITORING.mkdir(parents=True, exist_ok=True)
    STRESS_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_csv(shuffled, STRESS_CSV)
    write_csv(predictions, REPORTS_MONITORING / "stress_test_predictions.csv")
    write_json(REPORTS_MONITORING / "stress_test_metrics.json", payload)
    write_json(
        REPORTS_MONITORING / "stress_test_metadata.json",
        {
            "random_state": random_state,
            "preserved_columns": list(PRESERVED_COLUMNS),
            "shuffled_columns": list(MODEL_FEATURES_FULL),
            "model_path": str(MODEL_FULL_PATH),
            "model_was_refit": False,
            "current_csv_modified": False,
            "seed_was_not_retuned": True,
            "description": payload["meaning"],
        },
    )
    return payload


def main() -> None:
    payload = run_stress_test()
    print(
        f"stress_test f1={payload['f1']:.6f} accuracy={payload['accuracy']:.6f} "
        f"below_0.45={payload['f1_below_alert_threshold']}"
    )


if __name__ == "__main__":
    main()
