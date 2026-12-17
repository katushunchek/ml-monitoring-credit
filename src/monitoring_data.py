"""Снимок метрик CatBoost Full из сохранённых отчётов.

Evidently и Fairlearn здесь не запускаются. Для стресс-теста читается уже
посчитанный файл. Отсутствующая величина остаётся None и не подменяется нулём.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.metrics import f1_score

from src.paths import (
    EVIDENTLY_DIR,
    REFERENCE_CSV,
    REPORTS_DRIFT,
    REPORTS_FAIRNESS,
    REPORTS_METRICS,
    REPORTS_MONITORING,
    STRESS_CSV,
)
from src.schema import CLASSIFICATION_THRESHOLD, POSITIVE_CLASS, PRIMARY_MODEL_NAME, TARGET_COLUMN

F1_DEGRADATION_RATIO = 0.9
SCENARIOS = (
    "reference",
    "control",
    "age_drift",
    "control_matched",
    "target_drift",
    "combined_drift",
    "stress_test",
)
QUALITY_KEYS = (
    "ml_model_f1",
    "ml_model_reference_f1",
    "ml_model_accuracy",
    "ml_model_precision",
    "ml_model_recall",
    "ml_model_roc_auc",
    "ml_model_log_loss",
    "ml_model_f1_threshold",
)
DRIFT_KEYS = (
    "ml_feature_drift_share",
    "ml_feature_drift_count",
    "ml_dataset_drift",
    "ml_age_drift",
    "ml_target_drift",
    "ml_prediction_drift",
)
FAIRNESS_KEYS = (
    "ml_fairness_demographic_parity_difference",
    "ml_fairness_equal_opportunity_difference",
    "ml_fairness_equalized_odds_difference",
)
BATCH_KEYS = ("ml_batch_size", "ml_batch_bad_share")
GAUGE_KEYS = QUALITY_KEYS + DRIFT_KEYS + FAIRNESS_KEYS + BATCH_KEYS


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def reference_f1() -> float:
    payload = json.loads((REPORTS_METRICS / "primary_model_reference_f1.json").read_text(encoding="utf-8"))
    if payload.get("model") != PRIMARY_MODEL_NAME:
        raise ValueError("Эталонный F1 записан не для CatBoost Full")
    value = float(payload["f1"])
    if abs(value - 0.5) > 1e-12:
        raise ValueError(f"Эталонный F1 в файле равен {value}, ожидалось 0.5")
    return value


def f1_alert_threshold(reference: float | None = None) -> float:
    base = reference_f1() if reference is None else float(reference)
    return base * F1_DEGRADATION_RATIO


def _f1_of(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0))


def _check_f1(reported: float, recomputed: float, scenario: str) -> None:
    if abs(reported - recomputed) > 1e-6:
        raise ValueError(f"{scenario}: F1 отчёта {reported} не совпал с пересчётом {recomputed}")


def _prediction_f1(scenario: str) -> tuple[float, int, float]:
    if scenario == "reference":
        frame = _read_csv(REPORTS_METRICS / "reference_predictions.csv")
        recomputed = _f1_of(frame["y_true"], frame["pred_full"])
        labels = frame["y_true"]
    elif scenario == "stress_test":
        frame = _read_csv(REPORTS_MONITORING / "stress_test_predictions.csv")
        recomputed = _f1_of(frame["y_true"], frame["prediction"])
        labels = frame["y_true"]
    elif scenario in SCENARIOS:
        frame = _read_csv(REPORTS_DRIFT / "scenario_predictions.csv")
        frame = frame.loc[frame["model"] == PRIMARY_MODEL_NAME]
        frame = frame.loc[frame["scenario"] == scenario]
        if frame.empty:
            raise ValueError(f"Нет сохранённых предсказаний для {scenario}")
        recomputed = _f1_of(frame["y_true"], frame["prediction"])
        labels = frame["y_true"]
    else:
        raise KeyError(scenario)
    return recomputed, int(len(labels)), float(labels.mean())


def _quality_row(scenario: str) -> dict:
    if scenario == "reference":
        table = _read_csv(REPORTS_METRICS / "model_comparison.csv")
        row = table.loc[(table["model"] == PRIMARY_MODEL_NAME) & (table["split"] == "reference")].iloc[0]
    elif scenario == "stress_test":
        payload = json.loads((REPORTS_MONITORING / "stress_test_metrics.json").read_text(encoding="utf-8"))
        row = pd.Series(payload)
    else:
        table = _read_csv(REPORTS_DRIFT / "drift_model_metrics.csv")
        row = table.loc[(table["model"] == PRIMARY_MODEL_NAME) & (table["scenario"] == scenario)].iloc[0]
    recomputed, _n, _share = _prediction_f1(scenario)
    reported = float(row["f1"])
    _check_f1(reported, recomputed, scenario)
    return {
        "ml_model_f1": reported,
        "ml_model_accuracy": float(row["accuracy"]),
        "ml_model_precision": float(row["precision"]),
        "ml_model_recall": float(row["recall"]),
        "ml_model_roc_auc": float(row["roc_auc"]),
        "ml_model_log_loss": float(row["log_loss"]),
    }


def _drift_row(scenario: str) -> dict[str, float | None]:
    empty = {key: None for key in DRIFT_KEYS}
    if scenario in {"reference", "stress_test"}:
        return empty
    table = _read_csv(EVIDENTLY_DIR / "monitoring_summary.csv")
    matched = table.loc[table["scenario"] == scenario]
    if matched.empty:
        return empty
    row = matched.iloc[0]
    return {
        "ml_feature_drift_share": float(row["share_drifted_features"]),
        "ml_feature_drift_count": float(row["n_drifted_features"]),
        "ml_dataset_drift": float(bool(row["dataset_drift"])),
        "ml_age_drift": float(bool(row["age_drift"])),
        "ml_target_drift": float(bool(row["target_drift"])),
        "ml_prediction_drift": float(bool(row["prediction_drift"])),
    }


def _fairness_row(scenario: str) -> dict[str, float | None]:
    empty = {key: None for key in FAIRNESS_KEYS}
    if scenario == "stress_test":
        return empty
    table = _read_csv(REPORTS_FAIRNESS / "fairness_metrics.csv")
    matched = table.loc[(table["model"] == PRIMARY_MODEL_NAME) & (table["scenario"] == scenario)]
    if matched.empty:
        return empty
    row = matched.iloc[0]
    return {
        "ml_fairness_demographic_parity_difference": float(row["demographic_parity_difference"]),
        "ml_fairness_equal_opportunity_difference": float(row["equal_opportunity_difference"]),
        "ml_fairness_equalized_odds_difference": float(row["equalized_odds_difference"]),
    }


def scenario_snapshot(scenario: str) -> dict:
    if scenario not in SCENARIOS:
        raise KeyError(f"Неизвестный сценарий {scenario}. Допустимы: {', '.join(SCENARIOS)}")
    if scenario == "stress_test" and not STRESS_CSV.is_file():
        raise FileNotFoundError("Нет data/drift/stress_test.csv. Сначала запустите src/stress_test.py")
    reference = reference_f1()
    _recomputed, batch_size, bad_share = _prediction_f1(scenario)
    metrics: dict[str, float | None] = {
        "ml_model_reference_f1": reference,
        "ml_model_f1_threshold": f1_alert_threshold(reference),
        **_quality_row(scenario),
        **_drift_row(scenario),
        **_fairness_row(scenario),
        "ml_batch_size": float(batch_size),
        "ml_batch_bad_share": bad_share,
    }
    if scenario == "reference":
        population = _read_csv(REFERENCE_CSV)
        if int((population[TARGET_COLUMN] == POSITIVE_CLASS).sum()) != int(round(bad_share * batch_size)):
            raise ValueError("Доля bad Reference не сошлась с файлом выборки")
    unavailable = [key for key, value in metrics.items() if value is None]
    return {
        "model": PRIMARY_MODEL_NAME,
        "scenario": scenario,
        "positive_class": POSITIVE_CLASS,
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "f1_degradation_ratio": F1_DEGRADATION_RATIO,
        "quality_source": "catboost_full_saved_or_stress_prediction",
        "f1_is_synthetic": False,
        "metrics": metrics,
        "unavailable": unavailable,
    }


def degradation_triggered(f1: float | None, reference: float | None = None) -> bool:
    """То же неравенство, что в правиле ModelF1Degradation. None не считается нулём."""
    if f1 is None:
        return False
    base = reference_f1() if reference is None else float(reference)
    return float(f1) < base * F1_DEGRADATION_RATIO
