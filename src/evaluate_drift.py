"""Оценка сохранённых моделей CatBoost на сценариях дрифта. Обучение не выполняется."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.metrics import (
    binary_metrics,
    positive_probability,
    predict_at_threshold,
    write_csv,
    write_json,
)
from src.paths import MODEL_FULL_PATH, MODEL_REDUCED_PATH, REPORTS_DRIFT, REPORTS_METRICS
from src.plot_drift import save_drift_figures
from src.schema import (
    CLASSIFICATION_THRESHOLD,
    COMPARISON_MODEL_NAME,
    PRIMARY_MODEL_NAME,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
)
from src.simulate_drift import SCENARIO_ORDER
from src.train import feature_matrix, load_model

COMPARISONS = (
    ("age_drift", "control"),
    ("target_drift", "control_matched"),
    ("combined_drift", "control_matched"),
    ("combined_drift", "target_drift"),
)
METRIC_FIELDS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
    "log_loss",
    "tn",
    "fp",
    "fn",
    "tp",
)


def load_saved_model_metadata() -> dict:
    path = REPORTS_METRICS / "model_metadata.json"
    if not path.is_file():
        raise FileNotFoundError(f"Нет метаданных модели: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_scenarios() -> dict[str, pd.DataFrame]:
    from src.simulate_drift import SCENARIO_FILES

    loaded = {}
    for name in SCENARIO_ORDER:
        path = SCENARIO_FILES[name]
        if not path.is_file():
            raise FileNotFoundError(f"Нет сценария {path}. Сначала запустите src/simulate_drift.py")
        frame = pd.read_csv(path, encoding="utf-8-sig")
        frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype("int64")
        frame[ROW_ID_COLUMN] = frame[ROW_ID_COLUMN].astype("int64")
        loaded[name] = frame
    return loaded


def _relative_change(current: float, baseline: float) -> float | None:
    if baseline == 0:
        return None
    return (current - baseline) / baseline


def _score(model, frame: pd.DataFrame, features: list[str], threshold: float) -> tuple[dict, pd.Series, pd.Series]:
    matrix = feature_matrix(frame, features)
    probability = positive_probability(model, matrix)
    prediction = predict_at_threshold(probability, threshold)
    metrics = binary_metrics(frame[TARGET_COLUMN], prediction, probability)
    return metrics, pd.Series(probability, index=frame.index), pd.Series(prediction, index=frame.index)


def evaluate_drift() -> dict:
    metadata = load_saved_model_metadata()
    if float(metadata["primary_model_reference_f1"]) != 0.5:
        raise ValueError(
            "Эталонный F1 CatBoost Full на Reference должен быть 0.5, "
            f"в метаданных {metadata['primary_model_reference_f1']}"
        )
    if float(metadata["classification_threshold"]) != CLASSIFICATION_THRESHOLD:
        raise ValueError("Порог в метаданных модели отличается от 0.5")
    scenarios = load_scenarios()
    specs = {
        PRIMARY_MODEL_NAME: {
            "path": MODEL_FULL_PATH,
            "features": list(metadata["models"][PRIMARY_MODEL_NAME]["features"]),
            "reference_f1": float(metadata["primary_model_reference_f1"]),
        },
        COMPARISON_MODEL_NAME: {
            "path": MODEL_REDUCED_PATH,
            "features": list(metadata["models"][COMPARISON_MODEL_NAME]["features"]),
            "reference_f1": float(metadata["models"][COMPARISON_MODEL_NAME]["reference_f1"]),
        },
    }
    models = {}
    metric_rows = []
    matrices = {}
    prediction_frames = []
    f1_lookup = {}

    for model_name, spec in specs.items():
        model = load_model(spec["path"])
        if list(model.feature_names_) != spec["features"]:
            raise ValueError(f"{model_name}: порядок признаков модели не совпал с метаданными")
        models[model_name] = model
        matrices[model_name] = {}
        for scenario in SCENARIO_ORDER:
            frame = scenarios[scenario]
            metrics, probability, prediction = _score(
                model, frame, spec["features"], CLASSIFICATION_THRESHOLD
            )
            row = {"model": model_name, "scenario": scenario, "n": metrics["n"]}
            for field in METRIC_FIELDS:
                row[field] = metrics[field]
            metric_rows.append(row)
            f1_lookup[(model_name, scenario)] = float(metrics["f1"])
            matrices[model_name][scenario] = {
                "labels": ["good (0)", "bad (1)"],
                "matrix": metrics["confusion_matrix"],
                "tn": metrics["tn"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "tp": metrics["tp"],
                "n": metrics["n"],
            }
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "scenario": scenario,
                        "model": model_name,
                        ROW_ID_COLUMN: frame[ROW_ID_COLUMN].astype(int).to_numpy(),
                        "y_true": frame[TARGET_COLUMN].astype(int).to_numpy(),
                        "class_label": frame["class_label"].astype(str).to_numpy(),
                        "sex": frame["sex"].astype(str).to_numpy(),
                        "probability": probability.to_numpy(),
                        "prediction": prediction.to_numpy(),
                    }
                )
            )

    metrics_frame = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    changes = []
    for model_name, spec in specs.items():
        reference_f1 = spec["reference_f1"]
        for scenario in SCENARIO_ORDER:
            f1_value = f1_lookup[(model_name, scenario)]
            changes.append(
                {
                    "model": model_name,
                    "scenario": scenario,
                    "comparison": "reference",
                    "baseline_name": "reference",
                    "f1": f1_value,
                    "baseline_f1": reference_f1,
                    "absolute_change": f1_value - reference_f1,
                    "relative_change": _relative_change(f1_value, reference_f1),
                }
            )
        for scenario, baseline in COMPARISONS:
            f1_value = f1_lookup[(model_name, scenario)]
            baseline_f1 = f1_lookup[(model_name, baseline)]
            changes.append(
                {
                    "model": model_name,
                    "scenario": scenario,
                    "comparison": "control_scenario",
                    "baseline_name": baseline,
                    "f1": f1_value,
                    "baseline_f1": baseline_f1,
                    "absolute_change": f1_value - baseline_f1,
                    "relative_change": _relative_change(f1_value, baseline_f1),
                }
            )

    changes_frame = pd.DataFrame(changes)
    write_csv(metrics_frame, REPORTS_DRIFT / "drift_model_metrics.csv")
    write_json(REPORTS_DRIFT / "drift_confusion_matrices.json", matrices)
    write_csv(changes_frame, REPORTS_DRIFT / "f1_changes.csv")
    write_csv(predictions, REPORTS_DRIFT / "scenario_predictions.csv")
    summary = pd.read_csv(REPORTS_DRIFT / "scenario_summary.csv", encoding="utf-8-sig")
    save_drift_figures(
        scenarios,
        summary,
        metrics_frame,
        predictions,
        changes_frame,
        reference_f1=float(metadata["primary_model_reference_f1"]),
    )
    return {
        "metrics": metrics_frame,
        "changes": changes_frame,
        "matrices": matrices,
        "metadata": metadata,
    }


def main() -> None:
    result = evaluate_drift()
    print(result["metrics"].to_string(index=False))
    print(result["changes"].to_string(index=False))


if __name__ == "__main__":
    main()
