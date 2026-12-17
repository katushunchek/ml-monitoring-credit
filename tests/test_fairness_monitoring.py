"""Проверки fairness-аудита. Модели не обучаются, файлы данных не переписываются."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    demographic_parity_difference,
    equal_opportunity_difference,
    equalized_odds_difference,
    true_positive_rate,
)

from src.fairness_monitoring import (
    GROUPS,
    MODELS,
    SCENARIOS,
    align_observations,
    audit_split,
    bootstrap_reference,
    group_metric_row,
    group_metrics_table,
    load_population,
    load_saved_predictions,
    manual_disparities,
)
from src.paths import (
    CURRENT_CSV,
    DRIFT_DIR,
    MODEL_FULL_PATH,
    MODEL_REDUCED_PATH,
    REFERENCE_CSV,
    REPORTS_DRIFT,
    REPORTS_FAIRNESS,
    REPORTS_METRICS,
    TRAIN_CSV,
)
from src.schema import POSITIVE_CLASS

SOURCE_PATHS = [
    TRAIN_CSV,
    REFERENCE_CSV,
    CURRENT_CSV,
    MODEL_FULL_PATH,
    MODEL_REDUCED_PATH,
    REPORTS_METRICS / "reference_predictions.csv",
    REPORTS_DRIFT / "scenario_predictions.csv",
    *[DRIFT_DIR / f"{name}.csv" for name in SCENARIOS if name != "reference"],
]


def _synthetic():
    y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0, 1, 1, 0, 0])
    sex = np.array(["female", "female", "female", "female", "male", "male", "male", "male"])
    return y_true, y_pred, sex


def test_both_groups_exist_in_every_saved_scenario() -> None:
    groups = pd.read_csv(REPORTS_FAIRNESS / "group_metrics.csv", encoding="utf-8-sig")
    for model in MODELS:
        for scenario in SCENARIOS:
            present = set(groups.loc[(groups["model"] == model) & (groups["scenario"] == scenario), "group"])
            assert present == set(GROUPS)
            sizes = groups.loc[(groups["model"] == model) & (groups["scenario"] == scenario), "n"]
            assert (sizes > 0).all()


def test_row_id_alignment_matches_labels_and_sex() -> None:
    population = load_population("reference")
    predictions = load_saved_predictions()["reference"]["catboost_full"]
    aligned = align_observations(population, predictions, "reference-full")
    assert aligned["row_id"].is_unique
    assert aligned["row_id"].is_monotonic_increasing
    assert set(aligned["sex"]) == {"female", "male"}
    assert aligned["y_true"].isin([0, 1]).all()
    merged = population.merge(aligned, on="row_id", validate="one_to_one")
    assert merged["class"].astype(int).equals(merged["y_true"].astype(int))
    assert merged["sex_x"].astype(str).equals(merged["sex_y"].astype(str))


def test_selection_rate_uses_predicted_bad_over_group_size() -> None:
    y_true, y_pred, sex = _synthetic()
    table = group_metrics_table(y_true, y_pred, sex)
    female = table.loc[table["group"] == "female"].iloc[0]
    assert female["n_predicted_bad"] == 2
    assert female["selection_rate_denominator"] == 4
    assert female["selection_rate"] == 0.5
    assert POSITIVE_CLASS == 1


def test_group_tpr_fpr_and_f1() -> None:
    y_true, y_pred, sex = _synthetic()
    table = group_metrics_table(y_true, y_pred, sex).set_index("group")
    assert table.loc["female", "tp"] == 1
    assert table.loc["female", "fp"] == 1
    assert table.loc["female", "tpr"] == 0.5
    assert table.loc["female", "fpr"] == 0.5
    assert table.loc["female", "tpr_denominator"] == 2
    assert table.loc["female", "fpr_denominator"] == 2
    assert table.loc["female", "f1"] == 0.5
    assert table.loc["male", "tpr"] == 1
    assert table.loc["male", "fpr"] == 0
    assert table.loc["male", "f1"] == 1


def test_manual_gaps_match_fairlearn_on_known_example() -> None:
    y_true, y_pred, sex = _synthetic()
    table = group_metrics_table(y_true, y_pred, sex)
    manual = manual_disparities(table)
    sensitive = pd.Series(sex, name="sex")
    assert manual["demographic_parity_difference"] == 0
    assert manual["equal_opportunity_difference"] == 0.5
    assert manual["equalized_odds_difference"] == 0.5
    assert manual["demographic_parity_difference"] == demographic_parity_difference(
        y_true, y_pred, sensitive_features=sensitive
    )
    assert manual["equal_opportunity_difference"] == equal_opportunity_difference(
        y_true, y_pred, sensitive_features=sensitive
    )
    assert manual["equalized_odds_difference"] == equalized_odds_difference(
        y_true, y_pred, sensitive_features=sensitive
    )


def test_missing_positive_class_stays_undefined() -> None:
    row = group_metric_row(np.array([0, 0, 0, 0]), np.array([0, 1, 0, 0]), "female")
    assert row["selection_rate"] == 0.25
    assert np.isnan(row["tpr"])
    assert np.isnan(row["f1"])
    assert "нет фактических bad" in row["undefined_metrics"]
    library_rate = true_positive_rate(np.array([0, 0, 0, 0]), np.array([0, 1, 0, 0]), pos_label=1)
    assert np.isfinite(library_rate)
    assert np.isnan(row["tpr"])
    no_positive_prediction = group_metric_row(np.array([1, 1, 0]), np.array([0, 0, 0]), "female")
    assert no_positive_prediction["recall"] == 0
    assert np.isnan(no_positive_prediction["precision"])
    assert np.isnan(no_positive_prediction["f1"])


def test_bootstrap_is_reproducible_with_shared_indices() -> None:
    population = load_population("reference")
    predictions = load_saved_predictions()["reference"]
    full = align_observations(population, predictions["catboost_full"], "full")
    reduced = align_observations(population, predictions["catboost_reduced"], "reduced")
    first = bootstrap_reference(full, reduced, n_boot=20, random_state=42)
    second = bootstrap_reference(full, reduced, n_boot=20, random_state=42)
    pd.testing.assert_frame_equal(first, second)
    assert first["paired_indices"].all()
    assert set(first["model"]) == {"catboost_full", "catboost_reduced"}


def test_saved_reference_matches_fresh_audit_and_sources_stay_unchanged() -> None:
    before = {path: path.read_bytes() for path in SOURCE_PATHS}
    population = load_population("reference")
    predictions = load_saved_predictions()["reference"]["catboost_full"]
    frame = align_observations(population, predictions, "reference-full")
    _table, record, _matrix = audit_split(
        frame["y_true"], frame["prediction"], frame["sex"], "catboost_full", "reference"
    )
    saved = pd.read_csv(REPORTS_FAIRNESS / "fairness_metrics.csv", encoding="utf-8-sig")
    stored = saved.loc[
        (saved["model"] == "catboost_full") & (saved["scenario"] == "reference")
    ].iloc[0]
    assert abs(record["demographic_parity_difference"] - stored["demographic_parity_difference"]) < 1e-12
    assert abs(record["equal_opportunity_difference"] - stored["equal_opportunity_difference"]) < 1e-12
    assert abs(record["equalized_odds_difference"] - stored["equalized_odds_difference"]) < 1e-12
    assert bool(stored["fairlearn_matches_manual"])
    assert {path: path.read_bytes() for path in SOURCE_PATHS} == before
