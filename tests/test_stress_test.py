"""Стресс-тест повреждения признаков. Seed не подбирается, модель не обучается."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix, f1_score

from src.paths import CURRENT_CSV, DRIFT_DIR, MODEL_FULL_PATH, REPORTS_MONITORING
from src.schema import MODEL_FEATURES_FULL, POSITIVE_CLASS, RANDOM_STATE, TARGET_COLUMN
from src.stress_test import PRESERVED_COLUMNS, read_current, run_stress_test, shuffle_model_features


def test_shuffle_is_reproducible_and_keeps_labels() -> None:
    original = read_current()
    first = shuffle_model_features(original, RANDOM_STATE)
    second = shuffle_model_features(original, RANDOM_STATE)
    pd.testing.assert_frame_equal(first, second)
    for column in PRESERVED_COLUMNS:
        pd.testing.assert_series_equal(
            original[column].reset_index(drop=True),
            first[column].reset_index(drop=True),
            check_names=True,
        )
    moved = [
        column
        for column in MODEL_FEATURES_FULL
        if not original[column].astype(str).reset_index(drop=True).equals(first[column].astype(str).reset_index(drop=True))
    ]
    assert moved == list(MODEL_FEATURES_FULL)
    assert RANDOM_STATE == 42


def test_scoring_uses_saved_model_and_leaves_sources_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse_fit(*_args, **_kwargs):
        raise AssertionError("модель не должна обучаться")

    monkeypatch.setattr("catboost.CatBoostClassifier.fit", refuse_fit)
    current_before = CURRENT_CSV.read_bytes()
    model_before = MODEL_FULL_PATH.read_bytes()
    other_before = {
        path.name: path.read_bytes()
        for path in DRIFT_DIR.glob("*.csv")
        if path.name != "stress_test.csv"
    }
    payload = run_stress_test(RANDOM_STATE)
    assert CURRENT_CSV.read_bytes() == current_before
    assert MODEL_FULL_PATH.read_bytes() == model_before
    other_after = {
        path.name: path.read_bytes()
        for path in DRIFT_DIR.glob("*.csv")
        if path.name != "stress_test.csv"
    }
    assert other_after == other_before
    assert payload["random_state"] == 42
    assert payload["threshold"] == 0.5
    assert payload["f1"] < 0.45
    assert payload["f1_below_alert_threshold"] is True
    predictions = pd.read_csv(REPORTS_MONITORING / "stress_test_predictions.csv", encoding="utf-8-sig")
    recomputed = float(f1_score(predictions["y_true"], predictions["prediction"], pos_label=POSITIVE_CLASS, zero_division=0))
    assert recomputed == pytest.approx(payload["f1"], abs=1e-12)
    assert recomputed < 0.45
    matrix = confusion_matrix(predictions["y_true"], predictions["prediction"], labels=[0, 1])
    assert matrix.ravel().tolist() == [payload["tn"], payload["fp"], payload["fn"], payload["tp"]]
    saved = json.loads((REPORTS_MONITORING / "stress_test_metrics.json").read_text(encoding="utf-8"))
    assert saved["f1"] == pytest.approx(recomputed, abs=1e-8)
    metadata = json.loads((REPORTS_MONITORING / "stress_test_metadata.json").read_text(encoding="utf-8"))
    assert metadata["model_was_refit"] is False
    assert metadata["current_csv_modified"] is False
    assert metadata["seed_was_not_retuned"] is True
    stress = pd.read_csv(DRIFT_DIR / "stress_test.csv", encoding="utf-8-sig")
    current = pd.read_csv(CURRENT_CSV, encoding="utf-8-sig")
    pd.testing.assert_series_equal(stress[TARGET_COLUMN], current[TARGET_COLUMN], check_names=True)
    assert not stress["age"].astype(str).equals(current["age"].astype(str))
