"""Мониторинг Evidently 0.7 на сохранённых выборках и предсказаниях.

Модели не загружаются и не обучаются. Train, Reference, Current и файлы сценариев
только читаются.
"""

from __future__ import annotations

import json
import sys
from enum import Enum
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from evidently.presets import DataDriftPreset

from src.metrics import write_csv
from src.paths import (
    DRIFT_DIR,
    EVIDENTLY_DIR,
    MODEL_FULL_PATH,
    MODEL_REDUCED_PATH,
    REFERENCE_CSV,
    REPORTS_DRIFT,
    REPORTS_METRICS,
)
from src.plot_evidently import save_monitoring_figures
from src.schema import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES_FULL,
    NUMERIC_FEATURES,
    PRIMARY_MODEL_NAME,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
)

DRIFT_SHARE = 0.5
FEATURE_COLUMNS = list(MODEL_FEATURES_FULL)
EXCLUDED_FROM_FEATURES = (
    "class",
    "class_label",
    "sex",
    "row_id",
    "y_true",
    "probability",
    "prediction",
    "prediction_probability",
    "prediction_class",
    "proba_full",
    "pred_full",
    "proba_reduced",
    "pred_reduced",
    "proba_dummy",
    "pred_dummy",
)
PRIMARY_SCENARIOS = (
    "control",
    "age_drift",
    "control_matched",
    "target_drift",
    "combined_drift",
)
COMPARISONS = (
    {
        "name": "reference_vs_control",
        "baseline": "reference",
        "current": "control",
        "role": "primary",
        "same_rows": False,
        "independent_samples": True,
    },
    {
        "name": "reference_vs_age_drift",
        "baseline": "reference",
        "current": "age_drift",
        "role": "primary",
        "same_rows": False,
        "independent_samples": True,
    },
    {
        "name": "reference_vs_control_matched",
        "baseline": "reference",
        "current": "control_matched",
        "role": "primary",
        "same_rows": False,
        "independent_samples": True,
    },
    {
        "name": "reference_vs_target_drift",
        "baseline": "reference",
        "current": "target_drift",
        "role": "primary",
        "same_rows": False,
        "independent_samples": True,
    },
    {
        "name": "reference_vs_combined_drift",
        "baseline": "reference",
        "current": "combined_drift",
        "role": "primary",
        "same_rows": False,
        "independent_samples": True,
    },
    {
        "name": "control_vs_age_drift",
        "baseline": "control",
        "current": "age_drift",
        "role": "diagnostic",
        "same_rows": True,
        "independent_samples": False,
    },
    {
        "name": "control_matched_vs_target_drift",
        "baseline": "control_matched",
        "current": "target_drift",
        "role": "diagnostic",
        "same_rows": False,
        "independent_samples": False,
    },
    {
        "name": "target_drift_vs_combined_drift",
        "baseline": "target_drift",
        "current": "combined_drift",
        "role": "diagnostic",
        "same_rows": True,
        "independent_samples": False,
    },
)


def feature_data_definition() -> DataDefinition:
    return DataDefinition(
        numerical_columns=list(NUMERIC_FEATURES),
        categorical_columns=list(CATEGORICAL_FEATURES),
    )


def target_data_definition() -> DataDefinition:
    return DataDefinition(categorical_columns=[TARGET_COLUMN])


def prediction_data_definition() -> DataDefinition:
    return DataDefinition(
        numerical_columns=["prediction_probability"],
        categorical_columns=["prediction_class"],
    )


def _read_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if ROW_ID_COLUMN in frame.columns:
        frame[ROW_ID_COLUMN] = frame[ROW_ID_COLUMN].astype("int64")
    if TARGET_COLUMN in frame.columns:
        frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype("int64")
    if "y_true" in frame.columns:
        frame["y_true"] = frame["y_true"].astype("int64")
    return frame


def load_population(name: str) -> pd.DataFrame:
    if name == "reference":
        path = REFERENCE_CSV
    elif name in PRIMARY_SCENARIOS:
        path = DRIFT_DIR / f"{name}.csv"
    else:
        raise KeyError(name)
    frame = _read_table(path)
    missing = [column for column in FEATURE_COLUMNS + [TARGET_COLUMN, ROW_ID_COLUMN, "sex"] if column not in frame.columns]
    if missing:
        raise ValueError(f"{name}: нет столбцов {missing}")
    return frame


def load_primary_predictions() -> dict[str, pd.DataFrame]:
    reference = _read_table(REPORTS_METRICS / "reference_predictions.csv")
    reference = reference.rename(columns={"proba_full": "probability", "pred_full": "prediction"})
    reference = reference[[ROW_ID_COLUMN, "y_true", "probability", "prediction"]]
    scenarios = _read_table(REPORTS_DRIFT / "scenario_predictions.csv")
    scenarios = scenarios.loc[scenarios["model"] == PRIMARY_MODEL_NAME].copy()
    stored = {"reference": reference}
    for name in PRIMARY_SCENARIOS:
        part = scenarios.loc[scenarios["scenario"] == name, [ROW_ID_COLUMN, "y_true", "probability", "prediction"]]
        if part.empty:
            raise ValueError(f"Нет сохранённых предсказаний основной модели для {name}")
        stored[name] = part.reset_index(drop=True)
    return stored


def feature_frame(population: pd.DataFrame) -> pd.DataFrame:
    leaked = [column for column in FEATURE_COLUMNS if column in EXCLUDED_FROM_FEATURES]
    if leaked:
        raise ValueError(f"В список входных признаков попали запрещённые столбцы: {leaked}")
    if FEATURE_COLUMNS != list(MODEL_FEATURES_FULL) or len(FEATURE_COLUMNS) != 20:
        raise ValueError("Анализ входных данных должен использовать 20 исходных признаков Full")
    frame = population.loc[:, FEATURE_COLUMNS].copy()
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype(str)
    return frame


def target_frame(population: pd.DataFrame) -> pd.DataFrame:
    return population.loc[:, [TARGET_COLUMN]].copy()


def prediction_frame(population: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    merged = population[[ROW_ID_COLUMN, TARGET_COLUMN]].merge(
        predictions,
        on=ROW_ID_COLUMN,
        how="left",
        validate="one_to_one",
    )
    if merged["probability"].isna().any() or merged["prediction"].isna().any():
        raise ValueError("Не у всех строк есть сохранённое предсказание основной модели")
    if not merged[TARGET_COLUMN].astype(int).equals(merged["y_true"].astype(int)):
        raise ValueError("Сохранённые метки предсказаний не совпали с метками выборки")
    return pd.DataFrame(
        {
            "prediction_probability": merged["probability"].astype(float),
            "prediction_class": merged["prediction"].astype(int).astype(str),
        }
    )


def _dataset(frame: pd.DataFrame, definition: DataDefinition) -> Dataset:
    return Dataset.from_pandas(frame, data_definition=definition)


def _status_text(status) -> str:
    if isinstance(status, Enum):
        return str(status.value)
    return str(status)


def _is_fail(status) -> bool:
    return _status_text(status).upper().endswith("FAIL")


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _score_kind(method: str) -> str:
    text = (method or "").lower()
    if "p_value" in text or "p-value" in text:
        return "p_value"
    if any(token in text for token in ("distance", "wasserstein", "psi", "jensen")):
        return "distance"
    return "unspecified"


def run_snapshot(metrics, current: pd.DataFrame, reference: pd.DataFrame, definition: DataDefinition):
    report = Report(metrics, include_tests=True)
    return report.run(
        _dataset(current, definition),
        _dataset(reference, definition),
        name="drift",
    )


def save_snapshot(snapshot, stem: str) -> None:
    EVIDENTLY_DIR.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(EVIDENTLY_DIR / f"{stem}.html"))
    payload = _json_ready(snapshot.dict())
    (EVIDENTLY_DIR / f"{stem}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_snapshot(payload: dict, comparison: str, role: str) -> tuple[list[dict], dict]:
    tests_by_metric = {}
    dataset_status = None
    for test in payload["tests"]:
        metric_id = test["metric_config"]["metric_id"]
        if test["id"] == "drift":
            tests_by_metric[metric_id] = test
        elif test["id"] == "lt":
            dataset_status = test
    rows = []
    summary = None
    for metric in payload["metrics"]:
        config = metric["config"]
        metric_type = str(config.get("type", ""))
        if metric_type.endswith("DriftedColumnsCount"):
            if dataset_status is None:
                raise ValueError(f"{comparison}: нет теста доли дрифта")
            count = int(metric["value"]["count"])
            share = float(metric["value"]["share"])
            detected = _is_fail(dataset_status["status"])
            threshold = float(config.get("drift_share", DRIFT_SHARE))
            expected = share >= threshold
            if detected != expected:
                raise ValueError(
                    f"{comparison}: статус dataset drift {detected} не совпал с share {share} и порогом {threshold}"
                )
            summary = {
                "comparison": comparison,
                "role": role,
                "n_columns": None,
                "n_drifted_columns": count,
                "share_drifted_columns": share,
                "drift_share": threshold,
                "dataset_drift": detected,
                "dataset_test": _status_text(dataset_status["status"]),
            }
            continue
        column = config["column"]
        test = tests_by_metric[metric["id"]]
        method = str(config.get("method"))
        rows.append(
            {
                "comparison": comparison,
                "role": role,
                "feature": column,
                "method": method,
                "drift_score": float(metric["value"]),
                "threshold": float(config["threshold"]),
                "drift_detected": _is_fail(test["status"]),
                "score_kind": _score_kind(method),
                "test_status": _status_text(test["status"]),
            }
        )
    if summary is None:
        raise ValueError(f"{comparison}: нет DriftedColumnsCount")
    summary["n_columns"] = len(rows)
    counted = sum(row["drift_detected"] for row in rows)
    if counted != summary["n_drifted_columns"]:
        raise ValueError(f"{comparison}: число дрейфующих признаков {counted} != {summary['n_drifted_columns']}")
    if summary["n_columns"] == 0:
        raise ValueError(f"{comparison}: пустой список признаков")
    expected_share = summary["n_drifted_columns"] / summary["n_columns"]
    if abs(expected_share - summary["share_drifted_columns"]) > 1e-8:
        raise ValueError(f"{comparison}: доля дрифта не равна числу / размеру списка")
    return rows, summary


def _bad_rate(frame: pd.DataFrame) -> float:
    return float((frame[TARGET_COLUMN] == 1).mean())


def age_statistics(comparison: dict, baseline: pd.DataFrame, current: pd.DataFrame) -> dict:
    ks_statistic, ks_pvalue = ks_2samp(baseline["age"], current["age"], alternative="two-sided", method="auto")
    paired_shift = None
    paired_note = "Строки разные, попарный сдвиг возраста не определён."
    if comparison["same_rows"]:
        merged = baseline[[ROW_ID_COLUMN, "age"]].merge(
            current[[ROW_ID_COLUMN, "age"]],
            on=ROW_ID_COLUMN,
            suffixes=("_baseline", "_current"),
            validate="one_to_one",
        )
        delta = merged["age_current"] - merged["age_baseline"]
        paired_shift = float(delta.iloc[0]) if delta.nunique() == 1 else None
        if paired_shift is not None and np.isclose(paired_shift, 5.0):
            paired_note = "Те же row_id: возраст каждой строки увеличен ровно на 5 лет. Это описание преобразования, не p-value."
        else:
            paired_note = "Те же row_id, но сдвиг возраста не является одной константой."
    shared = len(set(baseline[ROW_ID_COLUMN]) & set(current[ROW_ID_COLUMN]))
    return {
        "comparison": comparison["name"],
        "role": comparison["role"],
        "independent_samples": comparison["independent_samples"],
        "same_rows": comparison["same_rows"],
        "n_shared_row_id": shared,
        "n_baseline": int(len(baseline)),
        "n_current": int(len(current)),
        "ks_statistic": float(ks_statistic),
        "ks_pvalue": float(ks_pvalue),
        "age_mean_baseline": float(baseline["age"].mean()),
        "age_mean_current": float(current["age"].mean()),
        "age_mean_difference": float(current["age"].mean() - baseline["age"].mean()),
        "wasserstein_distance": float(wasserstein_distance(baseline["age"], current["age"])),
        "bad_rate_baseline": _bad_rate(baseline),
        "bad_rate_current": _bad_rate(current),
        "bad_rate_change_percentage_points": (_bad_rate(current) - _bad_rate(baseline)) * 100,
        "paired_age_shift_years": paired_shift,
        "paired_age_note": paired_note,
    }


def _column_type(column: str) -> str:
    if column in NUMERIC_FEATURES or column == "prediction_probability":
        return "numerical"
    if column in CATEGORICAL_FEATURES or column in {TARGET_COLUMN, "prediction_class"}:
        return "categorical"
    raise KeyError(column)


def run_monitoring() -> dict:
    populations = {name: load_population(name) for name in ("reference",) + PRIMARY_SCENARIOS}
    predictions = load_primary_predictions()
    for name, frame in populations.items():
        feature_frame(frame)
        prediction_frame(frame, predictions[name])

    feature_rows = []
    dataset_rows = []
    target_rows = []
    prediction_rows = []
    age_rows = []
    for comparison in COMPARISONS:
        baseline = populations[comparison["baseline"]]
        current = populations[comparison["current"]]
        print(f"feature drift {comparison['name']}", flush=True)
        feature_snapshot = run_snapshot(
            [DataDriftPreset(columns=FEATURE_COLUMNS, drift_share=DRIFT_SHARE)],
            feature_frame(current),
            feature_frame(baseline),
            feature_data_definition(),
        )
        save_snapshot(feature_snapshot, comparison["name"] if comparison["role"] == "primary" else f"diagnostic_{comparison['name']}")
        rows, summary = parse_snapshot(_json_ready(feature_snapshot.dict()), comparison["name"], comparison["role"])
        if summary["n_columns"] != 20:
            raise ValueError(f"{comparison['name']}: в feature drift {summary['n_columns']} столбцов, ожидалось 20")
        forbidden = [row["feature"] for row in rows if row["feature"] in EXCLUDED_FROM_FEATURES]
        if forbidden:
            raise ValueError(f"В feature drift попали запрещённые столбцы: {forbidden}")
        for row in rows:
            row["data_type"] = _column_type(row["feature"])
        feature_rows.extend(rows)
        dataset_rows.append(summary)

        print(f"target drift {comparison['name']}", flush=True)
        target_snapshot = run_snapshot(
            [ValueDrift(column=TARGET_COLUMN)],
            target_frame(current),
            target_frame(baseline),
            target_data_definition(),
        )
        if comparison["role"] == "primary":
            save_snapshot(target_snapshot, f"target_{comparison['name']}")
        target_only, _ignored = _value_rows(target_snapshot, comparison)
        for row in target_only:
            row["data_type"] = "categorical"
            row["bad_rate_baseline"] = _bad_rate(baseline)
            row["bad_rate_current"] = _bad_rate(current)
            row["bad_rate_change_percentage_points"] = (_bad_rate(current) - _bad_rate(baseline)) * 100
        target_rows.extend(target_only)

        if comparison["role"] == "primary":
            print(f"prediction drift {comparison['name']}", flush=True)
            prediction_snapshot = run_snapshot(
                [ValueDrift(column="prediction_probability"), ValueDrift(column="prediction_class")],
                prediction_frame(current, predictions[comparison["current"]]),
                prediction_frame(baseline, predictions[comparison["baseline"]]),
                prediction_data_definition(),
            )
            save_snapshot(prediction_snapshot, f"prediction_{comparison['name']}")
            predicted, _ignored = _value_rows(prediction_snapshot, comparison)
            for row in predicted:
                row["data_type"] = _column_type(row["feature"])
            prediction_rows.extend(predicted)

        age_row = age_statistics(comparison, baseline, current)
        age_match = next(row for row in rows if row["feature"] == "age")
        age_row.update(
            {
                "evidently_method": age_match["method"],
                "evidently_drift_score": age_match["drift_score"],
                "evidently_threshold": age_match["threshold"],
                "evidently_drift_detected": age_match["drift_detected"],
                "evidently_score_kind": age_match["score_kind"],
            }
        )
        age_rows.append(age_row)

    probabilities = {
        name: prediction_frame(frame, predictions[name])["prediction_probability"]
        for name, frame in populations.items()
    }
    features = pd.DataFrame(feature_rows)
    datasets = pd.DataFrame(dataset_rows)
    targets = pd.DataFrame(target_rows)
    predicted = pd.DataFrame(prediction_rows)
    ages = pd.DataFrame(age_rows)
    summary = _monitoring_summary(datasets, features, targets, predicted)
    write_csv(features, EVIDENTLY_DIR / "evidently_feature_drift.csv")
    write_csv(datasets, EVIDENTLY_DIR / "evidently_dataset_summary.csv")
    write_csv(targets, EVIDENTLY_DIR / "evidently_target_drift.csv")
    write_csv(predicted, EVIDENTLY_DIR / "evidently_prediction_drift.csv")
    write_csv(ages, EVIDENTLY_DIR / "age_statistical_tests.csv")
    write_csv(summary, EVIDENTLY_DIR / "monitoring_summary.csv")
    save_monitoring_figures(
        features, datasets, ages, targets, predicted, summary, populations, probabilities
    )
    return {
        "features": features,
        "datasets": datasets,
        "targets": targets,
        "predictions": predicted,
        "age": ages,
        "summary": summary,
    }


def _value_rows(snapshot, comparison: dict) -> tuple[list[dict], dict]:
    payload = _json_ready(snapshot.dict())
    tests_by_metric = {
        test["metric_config"]["metric_id"]: test for test in payload["tests"] if test["id"] == "drift"
    }
    rows = []
    for metric in payload["metrics"]:
        config = metric["config"]
        if not str(config.get("type", "")).endswith("ValueDrift"):
            continue
        test = tests_by_metric[metric["id"]]
        method = str(config.get("method"))
        rows.append(
            {
                "comparison": comparison["name"],
                "role": comparison["role"],
                "feature": config["column"],
                "method": method,
                "drift_score": float(metric["value"]),
                "threshold": float(config["threshold"]),
                "drift_detected": _is_fail(test["status"]),
                "score_kind": _score_kind(method),
                "test_status": _status_text(test["status"]),
            }
        )
    if not rows:
        raise ValueError(f"{comparison['name']}: ValueDrift не вернул строк")
    return rows, payload


def _monitoring_summary(datasets, features, targets, predictions) -> pd.DataFrame:
    quality = pd.read_csv(REPORTS_DRIFT / "drift_model_metrics.csv", encoding="utf-8-sig")
    quality = quality.loc[quality["model"] == PRIMARY_MODEL_NAME]
    rows = []
    for scenario in PRIMARY_SCENARIOS:
        comparison = f"reference_vs_{scenario}"
        dataset = datasets.loc[datasets["comparison"] == comparison].iloc[0]
        age = features.loc[(features["comparison"] == comparison) & (features["feature"] == "age")].iloc[0]
        target = targets.loc[targets["comparison"] == comparison].iloc[0]
        probability = predictions.loc[
            (predictions["comparison"] == comparison) & (predictions["feature"] == "prediction_probability")
        ].iloc[0]
        label = predictions.loc[
            (predictions["comparison"] == comparison) & (predictions["feature"] == "prediction_class")
        ].iloc[0]
        metric = quality.loc[quality["scenario"] == scenario].iloc[0]
        rows.append(
            {
                "scenario": scenario,
                "comparison": comparison,
                "n": int(metric["n"]),
                "n_drifted_features": int(dataset["n_drifted_columns"]),
                "share_drifted_features": float(dataset["share_drifted_columns"]),
                "dataset_drift": bool(dataset["dataset_drift"]),
                "age_drift": bool(age["drift_detected"]),
                "target_drift": bool(target["drift_detected"]),
                "prediction_drift": bool(probability["drift_detected"]),
                "prediction_class_drift": bool(label["drift_detected"]),
                "f1": float(metric["f1"]),
                "accuracy": float(metric["accuracy"]),
                "roc_auc": float(metric["roc_auc"]),
                "log_loss": float(metric["log_loss"]),
            }
        )
    return pd.DataFrame(rows)


def load_saved_tables() -> dict[str, pd.DataFrame]:
    names = (
        "evidently_feature_drift.csv",
        "evidently_dataset_summary.csv",
        "evidently_target_drift.csv",
        "evidently_prediction_drift.csv",
        "age_statistical_tests.csv",
        "monitoring_summary.csv",
    )
    return {path.stem: pd.read_csv(EVIDENTLY_DIR / path, encoding="utf-8-sig") for path in map(Path, names)}


def main() -> None:
    if not MODEL_FULL_PATH.is_file() or not MODEL_REDUCED_PATH.is_file():
        raise FileNotFoundError("Сохранённые модели CatBoost не найдены")
    result = run_monitoring()
    print(result["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
