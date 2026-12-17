"""Проверки мониторинга Evidently. Модели не обучаются, выборки не переписываются."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.evidently_monitoring import (
    DRIFT_SHARE,
    EXCLUDED_FROM_FEATURES,
    FEATURE_COLUMNS,
    PRIMARY_SCENARIOS,
    _json_ready,
    feature_data_definition,
    feature_frame,
    load_population,
    load_primary_predictions,
    parse_snapshot,
    run_snapshot,
)
from src.paths import (
    CURRENT_CSV,
    DRIFT_DIR,
    EVIDENTLY_DIR,
    MODEL_FULL_PATH,
    MODEL_REDUCED_PATH,
    REFERENCE_CSV,
    TRAIN_CSV,
)
from src.schema import CATEGORICAL_FEATURES, MODEL_FEATURES_FULL, NUMERIC_FEATURES

FEATURE_HTML = [
    "reference_vs_control",
    "reference_vs_age_drift",
    "reference_vs_control_matched",
    "reference_vs_target_drift",
    "reference_vs_combined_drift",
    "diagnostic_control_vs_age_drift",
    "diagnostic_control_matched_vs_target_drift",
    "diagnostic_target_drift_vs_combined_drift",
]
TARGET_HTML = [f"target_reference_vs_{name}" for name in PRIMARY_SCENARIOS]
PREDICTION_HTML = [f"prediction_reference_vs_{name}" for name in PRIMARY_SCENARIOS]
SOURCE_PATHS = [
    TRAIN_CSV,
    REFERENCE_CSV,
    CURRENT_CSV,
    MODEL_FULL_PATH,
    MODEL_REDUCED_PATH,
    *[DRIFT_DIR / f"{name}.csv" for name in PRIMARY_SCENARIOS],
]


def _features() -> pd.DataFrame:
    return pd.read_csv(EVIDENTLY_DIR / "evidently_feature_drift.csv", encoding="utf-8-sig")


def _datasets() -> pd.DataFrame:
    return pd.read_csv(EVIDENTLY_DIR / "evidently_dataset_summary.csv", encoding="utf-8-sig")


def test_feature_list_is_the_twenty_full_model_columns() -> None:
    assert FEATURE_COLUMNS == list(MODEL_FEATURES_FULL)
    assert len(FEATURE_COLUMNS) == 20
    assert len(set(FEATURE_COLUMNS)) == 20


def test_technical_columns_are_excluded_from_feature_analysis() -> None:
    required = {"class", "class_label", "sex", "row_id"}
    assert required <= set(EXCLUDED_FROM_FEATURES)
    assert set(FEATURE_COLUMNS).isdisjoint(EXCLUDED_FROM_FEATURES)
    frame = feature_frame(load_population("reference"))
    assert list(frame.columns) == FEATURE_COLUMNS
    assert set(frame.columns).isdisjoint(EXCLUDED_FROM_FEATURES)


def test_declared_feature_types_match_the_schema() -> None:
    definition = feature_data_definition()
    assert definition.get_numerical_columns() == list(NUMERIC_FEATURES)
    assert definition.get_categorical_columns() == list(CATEGORICAL_FEATURES)
    assert set(NUMERIC_FEATURES).isdisjoint(CATEGORICAL_FEATURES)
    assert set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES) == set(FEATURE_COLUMNS)
    for column in NUMERIC_FEATURES:
        assert definition.get_column_type(column).name == "Numerical"
    for column in CATEGORICAL_FEATURES:
        assert definition.get_column_type(column).name == "Categorical"
    assert definition.get_column_type("class").name == "Unknown"
    assert definition.get_column_type("prediction_probability").name == "Unknown"


def test_saved_feature_drift_aggregation_uses_only_input_columns() -> None:
    features = _features()
    datasets = _datasets()
    forbidden = {"class", "class_label", "sex", "row_id", "prediction_probability", "prediction_class"}
    assert set(features["feature"]).isdisjoint(forbidden)
    assert set(datasets["comparison"]) == set(features["comparison"])
    for comparison, group in features.groupby("comparison"):
        assert list(group["feature"]) == FEATURE_COLUMNS or set(group["feature"]) == set(FEATURE_COLUMNS)
        assert len(group) == 20
        summary = datasets.loc[datasets["comparison"] == comparison].iloc[0]
        counted = int(group["drift_detected"].sum())
        assert int(summary["n_columns"]) == 20
        assert int(summary["n_drifted_columns"]) == counted
        assert abs(float(summary["share_drifted_columns"]) - counted / 20) < 1e-8
        assert float(summary["drift_share"]) == DRIFT_SHARE
        detected = bool(summary["dataset_drift"])
        assert detected == (float(summary["share_drifted_columns"]) >= DRIFT_SHARE)


def test_saved_json_matches_the_feature_table() -> None:
    payload = json.loads((EVIDENTLY_DIR / "reference_vs_control.json").read_text(encoding="utf-8"))
    rows, summary = parse_snapshot(payload, "reference_vs_control", "primary")
    saved = _features()
    saved = saved.loc[saved["comparison"] == "reference_vs_control"].set_index("feature")
    assert summary["n_columns"] == 20
    assert summary["n_drifted_columns"] == int(saved["drift_detected"].sum())
    for row in rows:
        stored = saved.loc[row["feature"]]
        assert row["method"] == stored["method"]
        assert abs(row["drift_score"] - float(stored["drift_score"])) < 1e-12
        assert abs(row["threshold"] - float(stored["threshold"])) < 1e-12
        assert bool(row["drift_detected"]) == bool(stored["drift_detected"])


def test_html_and_json_reports_exist() -> None:
    stems = FEATURE_HTML + TARGET_HTML + PREDICTION_HTML
    missing = [stem for stem in stems if not (EVIDENTLY_DIR / f"{stem}.html").is_file() or not (EVIDENTLY_DIR / f"{stem}.json").is_file()]
    assert missing == []
    for name in (
        "evidently_feature_drift.csv",
        "evidently_dataset_summary.csv",
        "evidently_target_drift.csv",
        "evidently_prediction_drift.csv",
        "age_statistical_tests.csv",
        "monitoring_summary.csv",
    ):
        assert (EVIDENTLY_DIR / name).is_file()


def test_reading_populations_does_not_change_sources_or_models() -> None:
    before = {path: path.read_bytes() for path in SOURCE_PATHS}
    for name in ("reference", *PRIMARY_SCENARIOS):
        feature_frame(load_population(name))
    load_primary_predictions()
    after = {path: path.read_bytes() for path in SOURCE_PATHS}
    assert before == after


def test_strong_synthetic_shift_is_detected() -> None:
    rng = np.random.default_rng(42)
    reference = pd.DataFrame({"x": rng.normal(0.0, 1.0, 400)})
    current = pd.DataFrame({"x": rng.normal(8.0, 1.0, 400)})
    from evidently import DataDefinition
    from evidently.metrics import ValueDrift

    snapshot = run_snapshot(
        [ValueDrift(column="x")],
        current,
        reference,
        DataDefinition(numerical_columns=["x"]),
    )
    payload = _json_ready(snapshot.dict())
    drift_tests = [test for test in payload["tests"] if test["id"] == "drift"]
    assert len(drift_tests) == 1
    assert str(drift_tests[0]["status"]).upper().endswith("FAIL")


def test_small_synthetic_shift_is_scored_without_requiring_detection() -> None:
    rng = np.random.default_rng(7)
    reference = pd.DataFrame({"x": rng.normal(0.0, 1.0, 80)})
    current = pd.DataFrame({"x": rng.normal(0.05, 1.0, 80)})
    from evidently import DataDefinition
    from evidently.metrics import ValueDrift

    snapshot = run_snapshot(
        [ValueDrift(column="x")],
        current,
        reference,
        DataDefinition(numerical_columns=["x"]),
    )
    payload = _json_ready(snapshot.dict())
    scores = [float(metric["value"]) for metric in payload["metrics"]]
    assert scores and all(np.isfinite(score) for score in scores)
    statuses = [str(test["status"]).upper() for test in payload["tests"] if test["id"] == "drift"]
    assert len(statuses) == 1
    assert statuses[0].endswith("SUCCESS") or statuses[0].endswith("FAIL")
