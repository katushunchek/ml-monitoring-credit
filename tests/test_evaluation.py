"""Проверки метрик и сохранённых предсказаний. Полное обучение не повторяется."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.metrics import binary_metrics, positive_probability
from src.paths import (
    MODEL_FULL_PATH,
    MODEL_REDUCED_PATH,
    REPORTS_METRICS,
)
from src.schema import CLASSIFICATION_THRESHOLD, MODEL_FEATURES_FULL, MODEL_FEATURES_REDUCED
from src.split_data import load_splits
from src.train import feature_matrix, load_model

REQUIRED_FILES = (
    "baseline_metrics.json",
    "model_comparison.csv",
    "cv_results_full.csv",
    "cv_results_reduced.csv",
    "best_params_full.json",
    "best_params_reduced.json",
    "feature_importance_full.csv",
    "feature_importance_reduced.csv",
    "reference_predictions.csv",
    "current_predictions.csv",
    "confusion_matrices.json",
    "model_metadata.json",
    "classification_reports.json",
    "primary_model_reference_f1.json",
    "split_summary.json",
    "split_distribution.csv",
)


def test_known_f1_example() -> None:
    metrics = binary_metrics(
        [0, 1, 1, 0],
        [0, 1, 0, 0],
        [0.1, 0.9, 0.4, 0.2],
    )
    assert metrics["tp"] == 1
    assert metrics["fp"] == 0
    assert metrics["fn"] == 1
    assert metrics["tn"] == 2
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5
    assert abs(metrics["f1"] - (2.0 / 3.0)) < 1e-8


def test_required_artifacts_exist() -> None:
    for name in REQUIRED_FILES:
        path = REPORTS_METRICS / name
        assert path.is_file(), name
        assert path.stat().st_size > 0
    comparison = pd.read_csv(REPORTS_METRICS / "model_comparison.csv", encoding="utf-8-sig")
    assert set(comparison["model"]) == {"dummy", "catboost_full", "catboost_reduced"}
    assert set(comparison["split"]) == {"reference", "current"}
    assert len(comparison) == 6


def test_saved_probabilities_and_threshold() -> None:
    for name in ("reference_predictions.csv", "current_predictions.csv"):
        frame = pd.read_csv(REPORTS_METRICS / name, encoding="utf-8-sig")
        for column in ("proba_full", "proba_reduced", "proba_dummy"):
            assert frame[column].between(0, 1).all()
        for prefix in ("full", "reduced"):
            expected = (frame[f"proba_{prefix}"] >= CLASSIFICATION_THRESHOLD).astype(int)
            assert expected.tolist() == frame[f"pred_{prefix}"].astype(int).tolist()
        assert set(frame["pred_dummy"].astype(int).unique()) == {0}


def test_loaded_models_match_saved_predictions() -> None:
    splits = load_splits()
    models = {
        "full": (load_model(MODEL_FULL_PATH), MODEL_FEATURES_FULL),
        "reduced": (load_model(MODEL_REDUCED_PATH), MODEL_FEATURES_REDUCED),
    }
    for split_name in ("reference", "current"):
        saved = pd.read_csv(REPORTS_METRICS / f"{split_name}_predictions.csv", encoding="utf-8-sig")
        frame = splits[split_name].sort_values("row_id")
        saved = saved.sort_values("row_id")
        assert frame["row_id"].tolist() == saved["row_id"].tolist()
        for prefix, (model, features) in models.items():
            probability = positive_probability(model, feature_matrix(frame, features))
            np.testing.assert_allclose(probability, saved[f"proba_{prefix}"].to_numpy(), atol=1e-6)


def test_primary_reference_f1_matches_comparison() -> None:
    comparison = pd.read_csv(REPORTS_METRICS / "model_comparison.csv", encoding="utf-8-sig")
    row = comparison.loc[
        (comparison["model"] == "catboost_full") & (comparison["split"] == "reference")
    ].iloc[0]
    recorded = json.loads((REPORTS_METRICS / "primary_model_reference_f1.json").read_text(encoding="utf-8"))
    metadata = json.loads((REPORTS_METRICS / "model_metadata.json").read_text(encoding="utf-8"))
    assert recorded["threshold"] == 0.5
    assert abs(float(recorded["f1"]) - float(row["f1"])) < 1e-8
    assert abs(float(metadata["primary_model_reference_f1"]) - float(row["f1"])) < 1e-8


def test_confusion_counts_match_comparison() -> None:
    matrices = json.loads((REPORTS_METRICS / "confusion_matrices.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(REPORTS_METRICS / "model_comparison.csv", encoding="utf-8-sig")
    for model_name in ("dummy", "catboost_full", "catboost_reduced"):
        for split_name in ("reference", "current"):
            matrix = matrices[model_name][split_name]
            row = comparison.loc[
                (comparison["model"] == model_name) & (comparison["split"] == split_name)
            ].iloc[0]
            assert matrix["tn"] == int(row["tn"])
            assert matrix["fp"] == int(row["fp"])
            assert matrix["fn"] == int(row["fn"])
            assert matrix["tp"] == int(row["tp"])
            assert matrix["tn"] + matrix["fp"] + matrix["fn"] + matrix["tp"] == int(row["n"])
