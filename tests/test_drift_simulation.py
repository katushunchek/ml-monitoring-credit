"""Проверки сценариев дрифта. Модели не обучаются."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.evaluate_drift import evaluate_drift
from src.metrics import binary_metrics
from src.paths import (
    CURRENT_CSV,
    DRIFT_DIR,
    MODEL_FULL_PATH,
    MODEL_REDUCED_PATH,
    REFERENCE_CSV,
    REPORTS_DRIFT,
    REPORTS_METRICS,
    TRAIN_CSV,
)
from src.schema import ROW_ID_COLUMN, TARGET_COLUMN
from src.simulate_drift import AGE_SHIFT_YEARS, build_scenarios, load_current, simulate_drift

EXPECTED_COUNTS = {
    "control": (200, 140, 60),
    "age_drift": (200, 140, 60),
    "control_matched": (100, 70, 30),
    "target_drift": (100, 40, 60),
    "combined_drift": (100, 40, 60),
}


def _read(path):
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype("int64")
    frame[ROW_ID_COLUMN] = frame[ROW_ID_COLUMN].astype("int64")
    return frame


def test_split_files_are_not_modified() -> None:
    before = {path: path.read_bytes() for path in (TRAIN_CSV, REFERENCE_CSV, CURRENT_CSV)}
    model_before = {
        path: path.read_bytes() for path in (MODEL_FULL_PATH, MODEL_REDUCED_PATH)
    }
    simulate_drift()
    after = {path: path.read_bytes() for path in before}
    assert before == after
    assert model_before == {path: path.read_bytes() for path in model_before}


def test_scenario_sizes_balances_and_unique_ids() -> None:
    current = load_current()
    scenarios = build_scenarios(current)
    for name, (n, n_good, n_bad) in EXPECTED_COUNTS.items():
        frame = scenarios[name]
        assert len(frame) == n
        assert int((frame[TARGET_COLUMN] == 0).sum()) == n_good
        assert int((frame[TARGET_COLUMN] == 1).sum()) == n_bad
        assert frame[ROW_ID_COLUMN].is_unique
        assert set(frame[ROW_ID_COLUMN]).issubset(set(current[ROW_ID_COLUMN]))


def test_age_shift_changes_only_age() -> None:
    current = load_current()
    scenarios = build_scenarios(current)
    control = scenarios["control"]
    shifted = scenarios["age_drift"]
    assert control.reset_index(drop=True).equals(current.reset_index(drop=True))
    assert (shifted["age"] - control["age"] == AGE_SHIFT_YEARS).all()
    other = [column for column in control.columns if column != "age"]
    assert shifted[other].reset_index(drop=True).equals(control[other].reset_index(drop=True))
    combined = scenarios["combined_drift"]
    target = scenarios["target_drift"]
    assert combined[ROW_ID_COLUMN].tolist() == target[ROW_ID_COLUMN].tolist()
    assert (combined["age"] - target["age"] == AGE_SHIFT_YEARS).all()


def test_labels_match_current_and_sampling_is_reproducible() -> None:
    current = load_current()
    first = build_scenarios(current)
    second = build_scenarios(current)
    for name, frame in first.items():
        assert frame[ROW_ID_COLUMN].tolist() == second[name][ROW_ID_COLUMN].tolist()
        merged = frame[[ROW_ID_COLUMN, TARGET_COLUMN, "class_label", "sex"]].merge(
            current[[ROW_ID_COLUMN, TARGET_COLUMN, "class_label", "sex"]],
            on=ROW_ID_COLUMN,
            suffixes=("_scenario", "_current"),
        )
        for column in (TARGET_COLUMN, "class_label", "sex"):
            assert merged[f"{column}_scenario"].equals(merged[f"{column}_current"])


def test_scenarios_exclude_train_and_reference() -> None:
    current_ids = set(_read(CURRENT_CSV)[ROW_ID_COLUMN])
    forbidden = set(_read(TRAIN_CSV)[ROW_ID_COLUMN]) | set(_read(REFERENCE_CSV)[ROW_ID_COLUMN])
    assert current_ids.isdisjoint(forbidden)
    for name in EXPECTED_COUNTS:
        frame = _read(DRIFT_DIR / f"{name}.csv")
        identifiers = set(frame[ROW_ID_COLUMN])
        assert identifiers.isdisjoint(forbidden)
        assert identifiers <= current_ids


def test_saved_metrics_match_predictions_and_reference_f1() -> None:
    metrics = pd.read_csv(REPORTS_DRIFT / "drift_model_metrics.csv", encoding="utf-8-sig")
    predictions = pd.read_csv(REPORTS_DRIFT / "scenario_predictions.csv", encoding="utf-8-sig")
    changes = pd.read_csv(REPORTS_DRIFT / "f1_changes.csv", encoding="utf-8-sig")
    for _, row in metrics.iterrows():
        part = predictions.loc[
            (predictions["model"] == row["model"]) & (predictions["scenario"] == row["scenario"])
        ]
        assert (part["probability"].between(0, 1)).all()
        expected_pred = (part["probability"] >= 0.5).astype(int)
        assert expected_pred.tolist() == part["prediction"].astype(int).tolist()
        recomputed = binary_metrics(part["y_true"], part["prediction"], part["probability"])
        assert abs(recomputed["f1"] - float(row["f1"])) < 1e-8
        assert recomputed["tn"] == int(row["tn"])
        assert recomputed["fp"] == int(row["fp"])
        assert recomputed["fn"] == int(row["fn"])
        assert recomputed["tp"] == int(row["tp"])
    full_reference = changes.loc[
        (changes["model"] == "catboost_full")
        & (changes["comparison"] == "reference")
        & (changes["scenario"] == "control")
    ].iloc[0]
    assert float(full_reference["baseline_f1"]) == 0.5
    current_metrics = pd.read_csv(REPORTS_METRICS / "model_comparison.csv", encoding="utf-8-sig")
    saved_current = current_metrics.loc[
        (current_metrics["model"] == "catboost_full") & (current_metrics["split"] == "current")
    ].iloc[0]
    control = metrics.loc[
        (metrics["model"] == "catboost_full") & (metrics["scenario"] == "control")
    ].iloc[0]
    assert abs(float(control["f1"]) - float(saved_current["f1"])) < 1e-8


def test_evaluation_does_not_fit_models(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_fit(*_args, **_kwargs):
        raise AssertionError("Повторное обучение модели запрещено")

    monkeypatch.setattr("catboost.CatBoostClassifier.fit", fail_fit)
    before = MODEL_FULL_PATH.read_bytes()
    evaluate_drift()
    assert MODEL_FULL_PATH.read_bytes() == before
    metadata = json.loads((REPORTS_DRIFT / "scenario_metadata.json").read_text(encoding="utf-8"))
    assert metadata["models_refit"] is False
    assert metadata["labels_rewritten"] is False
