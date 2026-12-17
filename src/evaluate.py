"""Оценка DummyClassifier и двух моделей CatBoost на Reference и Current."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from importlib.metadata import version

import numpy as np
import pandas as pd

from src.baseline import fit_dummy
from src.metrics import (
    binary_metrics,
    positive_probability,
    predict_at_threshold,
    write_csv,
    write_json,
)
from src.paths import (
    MODEL_FULL_PATH,
    MODEL_REDUCED_PATH,
    REPORTS_METRICS,
)
from src.plot_training import (
    plot_baseline_comparison,
    plot_confusion,
    plot_cross_validation,
    plot_feature_importance,
    plot_model_metrics,
    plot_precision_recall,
    plot_roc,
)
from src.schema import (
    CLASSIFICATION_THRESHOLD,
    COMPARISON_MODEL_NAME,
    MODEL_FEATURES_FULL,
    MODEL_FEATURES_REDUCED,
    POSITIVE_CLASS,
    PRIMARY_MODEL_NAME,
    RANDOM_STATE,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
)
from src.split_data import load_splits
from src.train import SPECIFICATIONS, categorical_columns, feature_matrix, load_model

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


def _score_frame(model, frame, features: list[str], use_threshold: bool) -> tuple[dict, np.ndarray, np.ndarray]:
    matrix = feature_matrix(frame, features)
    probability = positive_probability(model, matrix)
    if use_threshold:
        prediction = predict_at_threshold(probability, CLASSIFICATION_THRESHOLD)
    else:
        prediction = np.asarray(model.predict(matrix)).astype(int)
    metrics = binary_metrics(frame[TARGET_COLUMN], prediction, probability)
    return metrics, probability, prediction


def _comparison_row(model_name: str, split_name: str, metrics: dict) -> dict:
    row = {"model": model_name, "split": split_name, "n": metrics["n"]}
    for field in METRIC_FIELDS:
        row[field] = metrics[field]
    return row


def _prediction_frame(frame, columns: dict[str, np.ndarray]) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            ROW_ID_COLUMN: frame[ROW_ID_COLUMN].astype(int).to_numpy(),
            "y_true": frame[TARGET_COLUMN].astype(int).to_numpy(),
            "class_label": frame["class_label"].astype(str).to_numpy(),
            "sex": frame["sex"].astype(str).to_numpy(),
        }
    )
    for name, values in columns.items():
        result[name] = values
    return result


def _load_cv(name: str) -> pd.DataFrame:
    path = REPORTS_METRICS / f"cv_results_{name}.csv"
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame["selected"] = frame["selected"].astype(str).str.lower().isin(["true", "1"])
    return frame


def run_evaluation() -> dict:
    splits = load_splits()
    dummy = fit_dummy(splits["train"])
    full = load_model(MODEL_FULL_PATH)
    reduced = load_model(MODEL_REDUCED_PATH)
    models = {
        "dummy": dummy,
        PRIMARY_MODEL_NAME: full,
        COMPARISON_MODEL_NAME: reduced,
    }
    feature_lists = {
        "dummy": MODEL_FEATURES_FULL,
        PRIMARY_MODEL_NAME: MODEL_FEATURES_FULL,
        COMPARISON_MODEL_NAME: MODEL_FEATURES_REDUCED,
    }
    stored = {}
    comparison_rows = []
    reports = {}
    matrices = {}
    prediction_columns = {name: {} for name in ("reference", "current")}

    for model_name, model in models.items():
        reports[model_name] = {}
        matrices[model_name] = {}
        use_threshold = model_name != "dummy"
        for split_name in ("reference", "current"):
            metrics, probability, prediction = _score_frame(
                model, splits[split_name], feature_lists[model_name], use_threshold
            )
            if model_name == "dummy":
                metrics["prediction_rule"] = (
                    "DummyClassifier(strategy='most_frequent') всегда возвращает самый частый класс Train. "
                    "Порог 0,5 к этому правилу не применяется. predict_proba ставит 1 на этот класс и 0 на остальные."
                )
            stored.setdefault(model_name, {})[split_name] = {
                "metrics": metrics,
                "probability": probability,
                "prediction": prediction,
            }
            comparison_rows.append(_comparison_row(model_name, split_name, metrics))
            reports[model_name][split_name] = metrics["classification_report"]
            matrices[model_name][split_name] = {
                "labels": ["good (0)", "bad (1)"],
                "matrix": metrics["confusion_matrix"],
                "tn": metrics["tn"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "tp": metrics["tp"],
                "n": metrics["n"],
            }
            prefix = "dummy" if model_name == "dummy" else model_name.removeprefix("catboost_")
            prediction_columns[split_name][f"proba_{prefix}"] = probability
            prediction_columns[split_name][f"pred_{prefix}"] = prediction

    comparison = pd.DataFrame(comparison_rows)
    write_csv(comparison, REPORTS_METRICS / "model_comparison.csv")
    write_json(
        REPORTS_METRICS / "baseline_metrics.json",
        {
            "model": "dummy",
            "strategy": "most_frequent",
            "trained_on": "train",
            "majority_class": int(dummy.classes_[int(np.argmax(dummy.class_prior_))]),
            "random_state": RANDOM_STATE,
            "probability_source": "predict_proba",
            "reference": stored["dummy"]["reference"]["metrics"],
            "current": stored["dummy"]["current"]["metrics"],
        },
    )
    write_json(REPORTS_METRICS / "confusion_matrices.json", matrices)
    write_json(REPORTS_METRICS / "classification_reports.json", reports)
    for split_name in ("reference", "current"):
        write_csv(
            _prediction_frame(splits[split_name], prediction_columns[split_name]),
            REPORTS_METRICS / f"{split_name}_predictions.csv",
        )

    primary_f1 = float(stored[PRIMARY_MODEL_NAME]["reference"]["metrics"]["f1"])
    metadata = {
        "primary_model": PRIMARY_MODEL_NAME,
        "comparison_model": COMPARISON_MODEL_NAME,
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "positive_class": POSITIVE_CLASS,
        "positive_class_label": "bad",
        "primary_model_reference_f1": primary_f1,
        "primary_f1_role": "Эталонный F1 основной модели мониторинга на выборке Reference",
        "random_state": RANDOM_STATE,
        "catboost_version": version("catboost"),
        "scikit_learn_version": version("scikit-learn"),
        "models": {},
    }
    import json

    for model_name, spec in SPECIFICATIONS.items():
        params = json.loads((REPORTS_METRICS / f"best_params_{model_name.removeprefix('catboost_')}.json").read_text(encoding="utf-8"))
        metadata["models"][model_name] = {
            "path": str(spec["path"]),
            "role": spec["role"],
            "features": list(spec["features"]),
            "feature_order_is_significant": True,
            "categorical_features": categorical_columns(spec["features"]),
            "hyperparameters": params["selected"],
            "fixed_params": params["fixed_params"],
            "threshold": CLASSIFICATION_THRESHOLD,
            "random_seed": RANDOM_STATE,
            "catboost_version": version("catboost"),
            "reference_f1": stored[model_name]["reference"]["metrics"]["f1"],
            "current_f1": stored[model_name]["current"]["metrics"]["f1"],
        }
    write_json(REPORTS_METRICS / "model_metadata.json", metadata)
    write_json(
        REPORTS_METRICS / "primary_model_reference_f1.json",
        {
            "model": PRIMARY_MODEL_NAME,
            "split": "reference",
            "positive_class": "bad",
            "positive_class_code": POSITIVE_CLASS,
            "threshold": CLASSIFICATION_THRESHOLD,
            "f1": primary_f1,
            "role": "Эталонный F1 основной модели мониторинга",
        },
    )

    _save_figures(splits, stored, comparison)
    return {"comparison": comparison, "metadata": metadata, "stored": stored}


def _save_figures(splits, stored, comparison: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    baseline_metrics = {split: stored["dummy"][split]["metrics"] for split in ("reference", "current")}
    fig = plot_baseline_comparison(baseline_metrics)
    from src.style import save_figure

    save_figure(fig, "baseline_model_comparison.png")
    plt.close(fig)

    fig = plot_model_metrics(comparison)
    save_figure(fig, "model_metrics_comparison.png")
    plt.close(fig)

    titles = {
        (PRIMARY_MODEL_NAME, "reference"): ("CatBoost Full, выборка Reference", "confusion_matrix_full_reference.png"),
        (PRIMARY_MODEL_NAME, "current"): ("CatBoost Full, выборка Current", "confusion_matrix_full_current.png"),
        (COMPARISON_MODEL_NAME, "reference"): ("CatBoost Reduced, выборка Reference", "confusion_matrix_reduced_reference.png"),
        (COMPARISON_MODEL_NAME, "current"): ("CatBoost Reduced, выборка Current", "confusion_matrix_reduced_current.png"),
    }
    for (model_name, split_name), (title, filename) in titles.items():
        matrix = np.asarray(stored[model_name][split_name]["metrics"]["confusion_matrix"], dtype=int)
        fig = plot_confusion(matrix, title)
        save_figure(fig, filename)
        plt.close(fig)

    reference = splits["reference"]
    curves = []
    for model_name in (PRIMARY_MODEL_NAME, COMPARISON_MODEL_NAME):
        curves.append(
            {
                "model": model_name,
                "y_true": reference[TARGET_COLUMN].to_numpy(),
                "y_proba": stored[model_name]["reference"]["probability"],
                "average_precision": stored[model_name]["reference"]["metrics"]["average_precision"],
            }
        )
    fig = plot_roc(curves, "reference", len(reference))
    save_figure(fig, "roc_curve_comparison.png")
    plt.close(fig)
    fig = plot_precision_recall(curves, "reference", len(reference), float(reference[TARGET_COLUMN].mean()))
    save_figure(fig, "precision_recall_curve_comparison.png")
    plt.close(fig)

    for model_name, filename in (
        (PRIMARY_MODEL_NAME, "feature_importance_full.png"),
        (COMPARISON_MODEL_NAME, "feature_importance_reduced.png"),
    ):
        importance = pd.read_csv(
            REPORTS_METRICS / f"feature_importance_{model_name.removeprefix('catboost_')}.csv",
            encoding="utf-8-sig",
        )
        model_title = "CatBoost Full" if model_name == PRIMARY_MODEL_NAME else "CatBoost Reduced"
        fig = plot_feature_importance(
            importance,
            f"Важность признаков, {model_title}\nтип PredictionValuesChange, обучающая выборка Train",
        )
        save_figure(fig, filename)
        plt.close(fig)

    full_cv = _load_cv("full")
    reduced_cv = _load_cv("reduced")
    fig = plot_cross_validation(full_cv, reduced_cv)
    save_figure(fig, "cross_validation_results.png")
    plt.close(fig)


def main() -> None:
    result = run_evaluation()
    print(result["comparison"].to_string(index=False))
    print("primary reference F1:", result["metadata"]["primary_model_reference_f1"])


if __name__ == "__main__":
    main()
