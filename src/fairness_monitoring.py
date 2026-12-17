"""Fairness-аудит по признаку sex на сохранённых предсказаниях.

Модели не загружаются и не обучаются. Train, Reference, Current, сценарии
и файлы предсказаний только читаются.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    count,
    demographic_parity_difference,
    demographic_parity_ratio,
    equal_opportunity_difference,
    equalized_odds_difference,
    equalized_odds_ratio,
    false_negative_rate,
    false_positive_rate,
    selection_rate,
    true_negative_rate,
    true_positive_rate,
)

from src.metrics import write_csv, write_json
from src.paths import (
    DRIFT_DIR,
    MODEL_FULL_PATH,
    MODEL_REDUCED_PATH,
    REFERENCE_CSV,
    REPORTS_DRIFT,
    REPORTS_FAIRNESS,
    REPORTS_METRICS,
)
from src.plot_fairness import save_fairness_figures
from src.schema import (
    CLASSIFICATION_THRESHOLD,
    COMPARISON_MODEL_NAME,
    POSITIVE_CLASS,
    PRIMARY_MODEL_NAME,
    RANDOM_STATE,
    ROW_ID_COLUMN,
    SEX_ORDER,
    TARGET_COLUMN,
)

N_BOOT = 1000
CI_LOW = 0.025
CI_HIGH = 0.975
SCENARIOS = (
    "reference",
    "control",
    "age_drift",
    "control_matched",
    "target_drift",
    "combined_drift",
)
MODELS = (PRIMARY_MODEL_NAME, COMPARISON_MODEL_NAME)
GROUPS = tuple(SEX_ORDER)
RATE_METRICS = (
    ("tpr", true_positive_rate),
    ("fpr", false_positive_rate),
    ("fnr", false_negative_rate),
    ("tnr", true_negative_rate),
)


def _read_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame[ROW_ID_COLUMN] = frame[ROW_ID_COLUMN].astype("int64")
    if TARGET_COLUMN in frame.columns:
        frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype("int64")
    if "y_true" in frame.columns:
        frame["y_true"] = frame["y_true"].astype("int64")
    return frame


def load_population(name: str) -> pd.DataFrame:
    if name == "reference":
        path = REFERENCE_CSV
    elif name in SCENARIOS:
        path = DRIFT_DIR / f"{name}.csv"
    else:
        raise KeyError(name)
    frame = _read_table(path)
    required = [ROW_ID_COLUMN, TARGET_COLUMN, "class_label", "sex"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{name}: нет столбцов {missing}")
    return frame.loc[:, required].copy()


def load_saved_predictions() -> dict[str, dict[str, pd.DataFrame]]:
    """Предсказания обеих моделей по row_id. Модель не вызывается."""
    reference = _read_table(REPORTS_METRICS / "reference_predictions.csv")
    scenarios = _read_table(REPORTS_DRIFT / "scenario_predictions.csv")
    stored: dict[str, dict[str, pd.DataFrame]] = {name: {} for name in SCENARIOS}
    column_map = {
        PRIMARY_MODEL_NAME: ("proba_full", "pred_full"),
        COMPARISON_MODEL_NAME: ("proba_reduced", "pred_reduced"),
    }
    for model, (probability, prediction) in column_map.items():
        part = reference[
            [ROW_ID_COLUMN, "y_true", "class_label", "sex", probability, prediction]
        ].rename(columns={probability: "probability", prediction: "prediction"})
        stored["reference"][model] = part
        model_rows = scenarios.loc[scenarios["model"] == model]
        for scenario in SCENARIOS:
            if scenario == "reference":
                continue
            current = model_rows.loc[
                model_rows["scenario"] == scenario,
                [ROW_ID_COLUMN, "y_true", "class_label", "sex", "probability", "prediction"],
            ]
            if current.empty:
                raise ValueError(f"Нет сохранённых предсказаний {model} для {scenario}")
            stored[scenario][model] = current.reset_index(drop=True)
    return stored


def align_observations(population: pd.DataFrame, predictions: pd.DataFrame, name: str) -> pd.DataFrame:
    """Сверяет row_id, метку, текстовый класс и пол. Порядок фиксируется по row_id."""
    left = population.rename(
        columns={TARGET_COLUMN: "class_data", "class_label": "class_label_data", "sex": "sex_data"}
    )
    right = predictions.rename(columns={"class_label": "class_label_pred", "sex": "sex_pred"})
    frame = left.merge(right, on=ROW_ID_COLUMN, how="outer", validate="one_to_one", indicator=True)
    if not (frame["_merge"] == "both").all():
        missing = frame.loc[frame["_merge"] != "both", ROW_ID_COLUMN].tolist()
        raise ValueError(f"{name}: строки данных и предсказаний не совпали, row_id {missing[:8]}")
    if not frame["class_data"].astype(int).equals(frame["y_true"].astype(int)):
        raise ValueError(f"{name}: y_true не совпал с class")
    if not frame["class_label_data"].astype(str).equals(frame["class_label_pred"].astype(str)):
        raise ValueError(f"{name}: class_label данных и предсказаний различаются")
    if not frame["sex_data"].astype(str).equals(frame["sex_pred"].astype(str)):
        raise ValueError(f"{name}: sex данных и предсказаний различается")
    probability = frame["probability"].astype(float)
    prediction = frame["prediction"].astype(int)
    expected = (probability >= CLASSIFICATION_THRESHOLD).astype(int)
    if not prediction.equals(expected):
        raise ValueError(f"{name}: сохранённый класс не совпал с порогом {CLASSIFICATION_THRESHOLD}")
    aligned = pd.DataFrame(
        {
            ROW_ID_COLUMN: frame[ROW_ID_COLUMN].astype("int64"),
            "y_true": frame["y_true"].astype(int),
            "sex": frame["sex_data"].astype(str),
            "probability": probability,
            "prediction": prediction,
        }
    ).sort_values(ROW_ID_COLUMN, kind="mergesort")
    unknown = sorted(set(aligned["sex"]) - set(GROUPS))
    if unknown:
        raise ValueError(f"{name}: неизвестные значения sex {unknown}")
    present = set(aligned["sex"])
    if present != set(GROUPS):
        raise ValueError(f"{name}: ожидались группы {GROUPS}, найдены {sorted(present)}")
    return aligned.reset_index(drop=True)


def _safe_rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return float("nan")
    return float(numerator) / float(denominator)


def _f1(precision: float, recall: float) -> float:
    if not (np.isfinite(precision) and np.isfinite(recall)):
        return float("nan")
    total = precision + recall
    if total == 0:
        return 0.0
    return float(2 * precision * recall / total)


def group_metric_row(y_true, y_pred, group: str) -> dict:
    """Групповые метрики. Нулевой знаменатель остаётся NaN и поясняется."""
    actual = np.asarray(y_true, dtype=int)
    predicted = np.asarray(y_pred, dtype=int)
    n = int(len(actual))
    if n == 0:
        raise ValueError(f"Группа {group} пуста")
    true_negative = int(np.sum((actual == 0) & (predicted == 0)))
    false_positive = int(np.sum((actual == 0) & (predicted == 1)))
    false_negative = int(np.sum((actual == 1) & (predicted == 0)))
    true_positive = int(np.sum((actual == 1) & (predicted == 1)))
    n_good = true_negative + false_positive
    n_bad = false_negative + true_positive
    n_predicted_bad = true_positive + false_positive
    if n_good + n_bad != n or true_negative + false_positive + false_negative + true_positive != n:
        raise ValueError(f"{group}: матрица ошибок не сошлась с размером группы")
    precision = _safe_rate(true_positive, n_predicted_bad)
    recall = _safe_rate(true_positive, n_bad)
    tnr = _safe_rate(true_negative, n_good)
    balanced = float("nan")
    if np.isfinite(recall) and np.isfinite(tnr):
        balanced = float((recall + tnr) / 2)
    reasons = []
    if n_bad == 0:
        reasons.append("TPR, recall и FNR не определены: в группе нет фактических bad, знаменатель 0")
    if n_good == 0:
        reasons.append("FPR и TNR не определены: в группе нет фактических good, знаменатель 0")
    if n_predicted_bad == 0:
        reasons.append("precision не определена: нет предсказанных bad, знаменатель 0")
    if not np.isfinite(precision) or not np.isfinite(recall):
        reasons.append("F1 не определена: precision или recall не определены")
    if not np.isfinite(balanced):
        reasons.append("balanced accuracy не определена: TPR или TNR не определены")
    return {
        "group": group,
        "n": n,
        "n_good": n_good,
        "n_bad": n_bad,
        "bad_rate": _safe_rate(n_bad, n),
        "n_predicted_bad": n_predicted_bad,
        "selection_rate": _safe_rate(n_predicted_bad, n),
        "accuracy": _safe_rate(true_negative + true_positive, n),
        "balanced_accuracy": balanced,
        "precision": precision,
        "recall": recall,
        "tpr": recall,
        "fpr": _safe_rate(false_positive, n_good),
        "fnr": _safe_rate(false_negative, n_bad),
        "tnr": tnr,
        "f1": _f1(precision, recall),
        "tn": true_negative,
        "fp": false_positive,
        "fn": false_negative,
        "tp": true_positive,
        "selection_rate_denominator": n,
        "accuracy_denominator": n,
        "bad_rate_denominator": n,
        "tpr_denominator": n_bad,
        "recall_denominator": n_bad,
        "fnr_denominator": n_bad,
        "fpr_denominator": n_good,
        "tnr_denominator": n_good,
        "precision_denominator": n_predicted_bad,
        "undefined_metrics": "; ".join(reasons),
    }


def group_metrics_table(y_true, y_pred, sex) -> pd.DataFrame:
    actual = np.asarray(y_true, dtype=int)
    predicted = np.asarray(y_pred, dtype=int)
    sensitive = np.asarray(sex, dtype=str)
    rows = []
    for group in GROUPS:
        mask = sensitive == group
        rows.append(group_metric_row(actual[mask], predicted[mask], group))
    return pd.DataFrame(rows)


def _value(table: pd.DataFrame, group: str, column: str) -> float:
    return float(table.loc[table["group"] == group, column].iloc[0])


def _difference(left: float, right: float) -> float:
    if not (np.isfinite(left) and np.isfinite(right)):
        return float("nan")
    return float(abs(left - right))


def _ratio(left: float, right: float) -> float:
    if not (np.isfinite(left) and np.isfinite(right)):
        return float("nan")
    high = max(left, right)
    low = min(left, right)
    if high == 0:
        return float("nan")
    return float(low / high)


def _signed(table: pd.DataFrame, column: str) -> float:
    female = _value(table, "female", column)
    male = _value(table, "male", column)
    if not (np.isfinite(female) and np.isfinite(male)):
        return float("nan")
    return float(female - male)


def manual_disparities(table: pd.DataFrame) -> dict:
    """Разницы по уже посчитанным групповым метрикам. Две группы: max − min = |female − male|."""
    selection_gap = _difference(_value(table, "female", "selection_rate"), _value(table, "male", "selection_rate"))
    tpr_gap = _difference(_value(table, "female", "tpr"), _value(table, "male", "tpr"))
    fpr_gap = _difference(_value(table, "female", "fpr"), _value(table, "male", "fpr"))
    odds = float("nan")
    if np.isfinite(tpr_gap) and np.isfinite(fpr_gap):
        odds = float(max(tpr_gap, fpr_gap))
    tpr_ratio = _ratio(_value(table, "female", "tpr"), _value(table, "male", "tpr"))
    fpr_ratio = _ratio(_value(table, "female", "fpr"), _value(table, "male", "fpr"))
    odds_ratio = float("nan")
    if np.isfinite(tpr_ratio) and np.isfinite(fpr_ratio):
        odds_ratio = float(min(tpr_ratio, fpr_ratio))
    return {
        "demographic_parity_difference": selection_gap,
        "demographic_parity_ratio": _ratio(
            _value(table, "female", "selection_rate"),
            _value(table, "male", "selection_rate"),
        ),
        "equalized_odds_difference": odds,
        "equalized_odds_ratio": odds_ratio,
        "equal_opportunity_difference": tpr_gap,
        "fpr_difference": fpr_gap,
        "f1_difference": _difference(_value(table, "female", "f1"), _value(table, "male", "f1")),
        "selection_rate_female_minus_male": _signed(table, "selection_rate"),
        "tpr_female_minus_male": _signed(table, "tpr"),
        "fpr_female_minus_male": _signed(table, "fpr"),
        "fnr_female_minus_male": _signed(table, "fnr"),
        "f1_female_minus_male": _signed(table, "f1"),
    }


def _as_float(value) -> float:
    if isinstance(value, pd.Series):
        if len(value) != 1:
            raise ValueError(f"Ожидался скаляр Fairlearn, получено {value!r}")
        value = value.iloc[0]
    return float(value)


def fairlearn_disparities(y_true, y_pred, sex) -> dict:
    sensitive = pd.Series(np.asarray(sex, dtype=str), name="sex")
    metrics = {
        "count": count,
        "selection_rate": partial(selection_rate, pos_label=POSITIVE_CLASS),
    }
    for name, function in RATE_METRICS:
        metrics[name] = partial(function, pos_label=POSITIVE_CLASS)
    frame = MetricFrame(
        metrics=metrics,
        y_true=np.asarray(y_true, dtype=int),
        y_pred=np.asarray(y_pred, dtype=int),
        sensitive_features=sensitive,
    )
    return {
        "by_group": frame.by_group,
        "demographic_parity_difference": _as_float(
            demographic_parity_difference(
                y_true,
                y_pred,
                sensitive_features=sensitive,
                method="between_groups",
            )
        ),
        "demographic_parity_ratio": _as_float(
            demographic_parity_ratio(
                y_true,
                y_pred,
                sensitive_features=sensitive,
                method="between_groups",
            )
        ),
        "equalized_odds_difference": _as_float(
            equalized_odds_difference(
                y_true,
                y_pred,
                sensitive_features=sensitive,
                method="between_groups",
                agg="worst_case",
            )
        ),
        "equalized_odds_ratio": _as_float(
            equalized_odds_ratio(
                y_true,
                y_pred,
                sensitive_features=sensitive,
                method="between_groups",
                agg="worst_case",
            )
        ),
        "equal_opportunity_difference": _as_float(
            equal_opportunity_difference(
                y_true,
                y_pred,
                sensitive_features=sensitive,
                method="between_groups",
            )
        ),
    }


def _close(left: float, right: float, tolerance: float = 1e-8) -> bool:
    if np.isnan(left) and np.isnan(right):
        return True
    if np.isnan(left) or np.isnan(right):
        return False
    return abs(left - right) <= tolerance


def _check_fairlearn(table: pd.DataFrame, fairlearn: dict, name: str) -> None:
    by_group = fairlearn["by_group"]
    for group in GROUPS:
        manual = table.loc[table["group"] == group].iloc[0]
        if int(by_group.loc[group, "count"]) != int(manual["n"]):
            raise ValueError(f"{name}: count Fairlearn для {group} не совпал")
        for column in ("selection_rate", "tpr", "fpr", "fnr", "tnr"):
            if not _close(float(by_group.loc[group, column]), float(manual[column])):
                raise ValueError(
                    f"{name}: {column} группы {group}: Fairlearn {by_group.loc[group, column]}, ручной {manual[column]}"
                )
    for column in (
        "demographic_parity_difference",
        "demographic_parity_ratio",
        "equalized_odds_difference",
        "equalized_odds_ratio",
        "equal_opportunity_difference",
    ):
        manual = manual_disparities(table)[column]
        if not _close(fairlearn[column], manual):
            raise ValueError(f"{name}: {column}: Fairlearn {fairlearn[column]}, ручной {manual}")


def _overall_f1(y_true, y_pred) -> float:
    row = group_metric_row(y_true, y_pred, "all")
    return float(row["f1"])


def audit_split(y_true, y_pred, sex, model: str, scenario: str) -> tuple[pd.DataFrame, dict, dict]:
    table = group_metrics_table(y_true, y_pred, sex)
    table.insert(0, "scenario", scenario)
    table.insert(0, "model", model)
    fairlearn = fairlearn_disparities(y_true, y_pred, sex)
    _check_fairlearn(table, fairlearn, f"{model}/{scenario}")
    manual = manual_disparities(table)
    notes = [text for text in table["undefined_metrics"].tolist() if text]
    record = {
        "model": model,
        "scenario": scenario,
        "n": int(len(y_true)),
        "n_female": int(_value(table, "female", "n")),
        "n_male": int(_value(table, "male", "n")),
        "n_bad_female": int(_value(table, "female", "n_bad")),
        "n_bad_male": int(_value(table, "male", "n_bad")),
        "n_good_female": int(_value(table, "female", "n_good")),
        "n_good_male": int(_value(table, "male", "n_good")),
        **manual,
        "selection_rate_female": _value(table, "female", "selection_rate"),
        "selection_rate_male": _value(table, "male", "selection_rate"),
        "tpr_female": _value(table, "female", "tpr"),
        "tpr_male": _value(table, "male", "tpr"),
        "fpr_female": _value(table, "female", "fpr"),
        "fpr_male": _value(table, "male", "fpr"),
        "fnr_female": _value(table, "female", "fnr"),
        "fnr_male": _value(table, "male", "fnr"),
        "f1_female": _value(table, "female", "f1"),
        "f1_male": _value(table, "male", "f1"),
        "f1_overall": _overall_f1(y_true, y_pred),
        "fp_female": int(_value(table, "female", "fp")),
        "fn_female": int(_value(table, "female", "fn")),
        "fp_male": int(_value(table, "male", "fp")),
        "fn_male": int(_value(table, "male", "fn")),
        "tp_female": int(_value(table, "female", "tp")),
        "tn_female": int(_value(table, "female", "tn")),
        "tp_male": int(_value(table, "male", "tp")),
        "tn_male": int(_value(table, "male", "tn")),
        "fairlearn_matches_manual": True,
        "undefined_note": " | ".join(notes),
    }
    confusion = {
        group: {
            "tn": int(_value(table, group, "tn")),
            "fp": int(_value(table, group, "fp")),
            "fn": int(_value(table, group, "fn")),
            "tp": int(_value(table, group, "tp")),
            "n": int(_value(table, group, "n")),
        }
        for group in GROUPS
    }
    return table, record, confusion


def _resample_defined(actual, predicted, sensitive, indices) -> dict[str, float]:
    sample_y = actual[indices]
    sample_pred = predicted[indices]
    sample_sex = sensitive[indices]
    present = set(sample_sex)
    result = {
        "f1_female": float("nan"),
        "f1_male": float("nan"),
        "demographic_parity_difference": float("nan"),
        "equal_opportunity_difference": float("nan"),
    }
    if "female" in present:
        result["f1_female"] = group_metric_row(sample_y[sample_sex == "female"], sample_pred[sample_sex == "female"], "female")["f1"]
    if "male" in present:
        result["f1_male"] = group_metric_row(sample_y[sample_sex == "male"], sample_pred[sample_sex == "male"], "male")["f1"]
    if present != set(GROUPS):
        return result
    table = group_metrics_table(sample_y, sample_pred, sample_sex)
    manual = manual_disparities(table)
    result["demographic_parity_difference"] = manual["demographic_parity_difference"]
    result["equal_opportunity_difference"] = manual["equal_opportunity_difference"]
    return result


def bootstrap_reference(full: pd.DataFrame, reduced: pd.DataFrame, n_boot: int = N_BOOT, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Одинаковые индексы для обеих моделей. Невалидный повтор не входит в процентили."""
    if not full[ROW_ID_COLUMN].equals(reduced[ROW_ID_COLUMN]):
        raise ValueError("Bootstrap требует одинаковый порядок row_id у Full и Reduced")
    if not full["y_true"].equals(reduced["y_true"]) or not full["sex"].equals(reduced["sex"]):
        raise ValueError("Метки или пол Full и Reduced на Reference различаются")
    n = len(full)
    rng = np.random.default_rng(random_state)
    indices = rng.integers(0, n, size=(n_boot, n))
    actual = full["y_true"].to_numpy(dtype=int)
    sensitive = full["sex"].to_numpy(dtype=str)
    predictions = {
        PRIMARY_MODEL_NAME: full["prediction"].to_numpy(dtype=int),
        COMPARISON_MODEL_NAME: reduced["prediction"].to_numpy(dtype=int),
    }
    draws = {model: [] for model in MODELS}
    for draw in indices:
        for model, predicted in predictions.items():
            draws[model].append(_resample_defined(actual, predicted, sensitive, draw))
    point = {}
    for model, predicted in predictions.items():
        table = group_metrics_table(actual, predicted, sensitive)
        manual = manual_disparities(table)
        point[model] = {
            "f1_female": _value(table, "female", "f1"),
            "f1_male": _value(table, "male", "f1"),
            "demographic_parity_difference": manual["demographic_parity_difference"],
            "equal_opportunity_difference": manual["equal_opportunity_difference"],
        }
    notes = {
        "f1_female": "F1 группы female. Повтор невалиден, если группа пуста или F1 не определена.",
        "f1_male": "F1 группы male. Повтор невалиден, если группа пуста или F1 не определена.",
        "demographic_parity_difference": "Модуль разности selection rate. Повтор невалиден, если отсутствует одна из групп.",
        "equal_opportunity_difference": "Модуль разности TPR. Повтор невалиден, если отсутствует группа или TPR не определён.",
    }
    rows = []
    for model in MODELS:
        for quantity in notes:
            values = np.asarray([item[quantity] for item in draws[model]], dtype=float)
            valid = values[np.isfinite(values)]
            low = float("nan")
            high = float("nan")
            if len(valid):
                low = float(np.quantile(valid, CI_LOW))
                high = float(np.quantile(valid, CI_HIGH))
            rows.append(
                {
                    "model": model,
                    "scenario": "reference",
                    "quantity": quantity,
                    "point_estimate": point[model][quantity],
                    "ci_low": low,
                    "ci_high": high,
                    "n_boot": int(n_boot),
                    "n_valid": int(len(valid)),
                    "random_state": int(random_state),
                    "paired_indices": True,
                    "note": notes[quantity],
                }
            )
    return pd.DataFrame(rows)


def _comparison_table(fairness: pd.DataFrame) -> pd.DataFrame:
    rows = []
    difference_columns = (
        "demographic_parity_difference",
        "equalized_odds_difference",
        "equal_opportunity_difference",
        "fpr_difference",
        "f1_difference",
    )
    for scenario in SCENARIOS:
        full = fairness.loc[(fairness["model"] == PRIMARY_MODEL_NAME) & (fairness["scenario"] == scenario)].iloc[0]
        reduced = fairness.loc[(fairness["model"] == COMPARISON_MODEL_NAME) & (fairness["scenario"] == scenario)].iloc[0]
        row = {
            "scenario": scenario,
            "n": int(full["n"]),
            "n_female": int(full["n_female"]),
            "n_male": int(full["n_male"]),
            "n_bad_female": int(full["n_bad_female"]),
            "n_bad_male": int(full["n_bad_male"]),
            "full_f1": float(full["f1_overall"]),
            "reduced_f1": float(reduced["f1_overall"]),
            "f1_reduced_minus_full": float(reduced["f1_overall"] - full["f1_overall"]),
        }
        for column in difference_columns:
            row[f"full_{column}"] = float(full[column])
            row[f"reduced_{column}"] = float(reduced[column])
            row[f"{column}_reduced_minus_full"] = float(reduced[column] - full[column])
        for column in (
            "demographic_parity_ratio",
            "equalized_odds_ratio",
            "selection_rate_female_minus_male",
            "tpr_female_minus_male",
            "fpr_female_minus_male",
            "fnr_female_minus_male",
            "f1_female_minus_male",
            "f1_female",
            "f1_male",
            "fp_female",
            "fn_female",
            "fp_male",
            "fn_male",
        ):
            row[f"full_{column}"] = full[column]
            row[f"reduced_{column}"] = reduced[column]
            row[f"{column}_reduced_minus_full"] = float(reduced[column]) - float(full[column])
        rows.append(row)
    return pd.DataFrame(rows)


def _drift_table(fairness: pd.DataFrame) -> pd.DataFrame:
    columns = (
        "demographic_parity_difference",
        "demographic_parity_ratio",
        "equalized_odds_difference",
        "equalized_odds_ratio",
        "equal_opportunity_difference",
        "fpr_difference",
        "f1_difference",
        "selection_rate_female_minus_male",
        "tpr_female_minus_male",
        "fpr_female_minus_male",
        "f1_overall",
        "f1_female",
        "f1_male",
        "selection_rate_female",
        "selection_rate_male",
        "fp_female",
        "fn_female",
        "fp_male",
        "fn_male",
    )
    rows = []
    for model in MODELS:
        base = fairness.loc[(fairness["model"] == model) & (fairness["scenario"] == "reference")].iloc[0]
        for scenario in SCENARIOS:
            current = fairness.loc[(fairness["model"] == model) & (fairness["scenario"] == scenario)].iloc[0]
            row = {
                "model": model,
                "scenario": scenario,
                "n": int(current["n"]),
                "n_female": int(current["n_female"]),
                "n_male": int(current["n_male"]),
                "n_bad_female": int(current["n_bad_female"]),
                "n_bad_male": int(current["n_bad_male"]),
            }
            for column in columns:
                row[column] = float(current[column])
                row[f"{column}_minus_reference"] = float(current[column] - base[column])
            rows.append(row)
    return pd.DataFrame(rows)


def _summary(fairness: pd.DataFrame, bootstrap: pd.DataFrame) -> dict:
    import fairlearn

    reference = fairness.loc[fairness["scenario"] == "reference"]
    return {
        "fairlearn_version": fairlearn.__version__,
        "sensitive_feature": "sex",
        "positive_class": POSITIVE_CLASS,
        "positive_label": "bad",
        "threshold": CLASSIFICATION_THRESHOLD,
        "selection_rate_meaning": "доля предсказанных bad, pos_label=1",
        "disparity_cutoff_not_applied": True,
        "bootstrap": {
            "n_boot": N_BOOT,
            "random_state": RANDOM_STATE,
            "quantiles": [CI_LOW, CI_HIGH],
            "paired_indices": True,
            "n_valid": {
                f"{row.model}:{row.quantity}": int(row.n_valid)
                for row in bootstrap.itertuples(index=False)
            },
        },
        "reference": reference.to_dict(orient="records"),
        "interpretation": (
            "Различие групповых метрик описывает сохранённые прогнозы на исторической выборке. "
            "Оно не доказывает дискриминацию и не является решением банка об отказе в кредите. "
            "Пороги 0,1 и 80% как вердикт справедливости не используются."
        ),
    }


def run_fairness(n_boot: int = N_BOOT) -> dict:
    if not MODEL_FULL_PATH.is_file() or not MODEL_REDUCED_PATH.is_file():
        raise FileNotFoundError("Сохранённые модели CatBoost не найдены")
    populations = {name: load_population(name) for name in SCENARIOS}
    predictions = load_saved_predictions()
    group_frames = []
    records = []
    confusion = {"positive_class": POSITIVE_CLASS, "threshold": CLASSIFICATION_THRESHOLD, "label_order": ["good=0", "bad=1"], "models": {}}
    aligned = {}
    for scenario in SCENARIOS:
        confusion["models"][scenario] = {}
        aligned[scenario] = {}
        for model in MODELS:
            frame = align_observations(populations[scenario], predictions[scenario][model], f"{model}/{scenario}")
            aligned[scenario][model] = frame
            table, record, matrix = audit_split(
                frame["y_true"],
                frame["prediction"],
                frame["sex"],
                model,
                scenario,
            )
            group_frames.append(table)
            records.append(record)
            confusion["models"][scenario][model] = matrix
    groups = pd.concat(group_frames, ignore_index=True)
    fairness = pd.DataFrame(records)
    reference_ids = {
        model: aligned["reference"][model][ROW_ID_COLUMN].tolist()
        for model in MODELS
    }
    if reference_ids[PRIMARY_MODEL_NAME] != reference_ids[COMPARISON_MODEL_NAME]:
        raise ValueError("Reference Full и Reduced выровнены по разным row_id")
    bootstrap = bootstrap_reference(
        aligned["reference"][PRIMARY_MODEL_NAME],
        aligned["reference"][COMPARISON_MODEL_NAME],
        n_boot=n_boot,
    )
    comparison = _comparison_table(fairness)
    drift = _drift_table(fairness)
    summary = _summary(fairness, bootstrap)
    REPORTS_FAIRNESS.mkdir(parents=True, exist_ok=True)
    write_csv(groups, REPORTS_FAIRNESS / "group_metrics.csv")
    write_csv(fairness, REPORTS_FAIRNESS / "fairness_metrics.csv")
    write_json(REPORTS_FAIRNESS / "fairness_confusion_matrices.json", confusion)
    write_csv(comparison, REPORTS_FAIRNESS / "fairness_model_comparison.csv")
    write_csv(drift, REPORTS_FAIRNESS / "fairness_drift_comparison.csv")
    write_csv(bootstrap, REPORTS_FAIRNESS / "fairness_bootstrap_intervals.csv")
    write_json(REPORTS_FAIRNESS / "fairness_summary.json", summary)
    save_fairness_figures(groups, fairness, bootstrap)
    return {
        "groups": groups,
        "fairness": fairness,
        "comparison": comparison,
        "drift": drift,
        "bootstrap": bootstrap,
    }


def load_saved_tables() -> dict[str, pd.DataFrame]:
    names = (
        "group_metrics.csv",
        "fairness_metrics.csv",
        "fairness_model_comparison.csv",
        "fairness_drift_comparison.csv",
        "fairness_bootstrap_intervals.csv",
    )
    return {Path(name).stem: pd.read_csv(REPORTS_FAIRNESS / name, encoding="utf-8-sig") for name in names}


def main() -> None:
    result = run_fairness()
    view = result["fairness"][
        [
            "model",
            "scenario",
            "n_female",
            "n_male",
            "n_bad_female",
            "n_bad_male",
            "demographic_parity_difference",
            "equal_opportunity_difference",
            "equalized_odds_difference",
            "f1_female",
            "f1_male",
            "f1_overall",
        ]
    ]
    print(view.to_string(index=False))


if __name__ == "__main__":
    main()
