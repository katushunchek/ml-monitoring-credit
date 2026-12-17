"""Подбор гиперпараметров CatBoost только на Train и обучение двух итоговых моделей."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from importlib.metadata import version

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, EFstrType
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.metrics import positive_probability, predict_at_threshold, write_csv, write_json
from src.paths import MODEL_FULL_PATH, MODEL_REDUCED_PATH, REPORTS_METRICS
from src.schema import (
    CATBOOST_FIXED_PARAMS,
    CATBOOST_GRID,
    CATEGORICAL_FEATURES,
    CLASSIFICATION_THRESHOLD,
    COMPARISON_MODEL_NAME,
    EXPECTED_FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    MODEL_FEATURES_FULL,
    MODEL_FEATURES_REDUCED,
    N_CV_SPLITS,
    POSITIVE_CLASS,
    PRIMARY_MODEL_NAME,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.split_data import load_splits

SPECIFICATIONS = {
    PRIMARY_MODEL_NAME: {
        "features": MODEL_FEATURES_FULL,
        "path": MODEL_FULL_PATH,
        "includes_personal_status": True,
        "role": "primary_monitoring_model",
    },
    COMPARISON_MODEL_NAME: {
        "features": MODEL_FEATURES_REDUCED,
        "path": MODEL_REDUCED_PATH,
        "includes_personal_status": False,
        "role": "comparison_model",
    },
}


def categorical_columns(features: list[str]) -> list[str]:
    return [column for column in features if column in CATEGORICAL_FEATURES]


def feature_matrix(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Берёт только явный список столбцов. Запрещённые поля вызывают ошибку."""
    leaked = [column for column in features if column in LEAKAGE_COLUMNS]
    if leaked:
        raise ValueError(f"В матрицу признаков попали запрещённые столбцы: {leaked}")
    unknown = [column for column in features if column not in EXPECTED_FEATURE_COLUMNS]
    if unknown:
        raise ValueError(f"Признаки вне исходных 20 столбцов: {unknown}")
    duplicates = [column for column in features if features.count(column) > 1]
    if duplicates:
        raise ValueError(f"Повторяющиеся признаки: {sorted(set(duplicates))}")
    missing = [column for column in features if column not in frame.columns]
    if missing:
        raise ValueError(f"В выборке нет признаков: {missing}")
    matrix = frame.loc[:, list(features)].copy()
    if matrix.isna().any().any():
        raise ValueError("В признаках есть пропуски. Заполнение не выполняется.")
    for column in categorical_columns(features):
        matrix[column] = matrix[column].astype(str)
    return matrix


def make_estimator(depth: int, iterations: int, learning_rate: float) -> CatBoostClassifier:
    params = dict(CATBOOST_FIXED_PARAMS)
    params.update(depth=int(depth), iterations=int(iterations), learning_rate=float(learning_rate))
    return CatBoostClassifier(**params)


def parameter_grid() -> list[dict]:
    grid = []
    for depth in CATBOOST_GRID["depth"]:
        for iterations in CATBOOST_GRID["iterations"]:
            for learning_rate in CATBOOST_GRID["learning_rate"]:
                grid.append(
                    {"depth": int(depth), "iterations": int(iterations), "learning_rate": float(learning_rate)}
                )
    return grid


def make_folds(y: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=N_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    return list(splitter.split(np.zeros(len(y)), y.astype(int)))


def _fold_f1(estimator, x_valid, y_valid) -> float:
    probability = positive_probability(estimator, x_valid)
    prediction = predict_at_threshold(probability, CLASSIFICATION_THRESHOLD)
    return float(f1_score(y_valid, prediction, pos_label=POSITIVE_CLASS, zero_division=0))


def cross_validate_model(train: pd.DataFrame, features: list[str], folds) -> pd.DataFrame:
    matrix = feature_matrix(train, features)
    target = train[TARGET_COLUMN].astype(int).reset_index(drop=True)
    matrix = matrix.reset_index(drop=True)
    categorical = categorical_columns(features)
    rows = []
    for params in parameter_grid():
        scores = []
        for fold_number, (train_index, valid_index) in enumerate(folds, start=1):
            estimator = make_estimator(**params)
            estimator.fit(
                matrix.iloc[train_index],
                target.iloc[train_index],
                cat_features=categorical,
            )
            scores.append(_fold_f1(estimator, matrix.iloc[valid_index], target.iloc[valid_index]))
            print(
                f"  fold {fold_number}: f1={scores[-1]:.4f} params={params}",
                flush=True,
            )
        row = dict(params)
        for index, score in enumerate(scores, start=1):
            row[f"fold_{index}_f1"] = score
        row["mean_f1"] = float(np.mean(scores))
        row["std_f1"] = float(np.std(scores, ddof=1))
        row["selected"] = False
        rows.append(row)
        print(f"mean_f1={row['mean_f1']:.4f} std_f1={row['std_f1']:.4f}", flush=True)
    return pd.DataFrame(rows)


def select_best(results: pd.DataFrame) -> pd.Series:
    ordered = results.sort_values(
        by=["mean_f1", "std_f1", "depth", "iterations", "learning_rate"],
        ascending=[False, True, True, True, True],
    )
    return ordered.iloc[0]


def fit_final(train: pd.DataFrame, features: list[str], params: dict) -> CatBoostClassifier:
    estimator = make_estimator(
        depth=int(params["depth"]),
        iterations=int(params["iterations"]),
        learning_rate=float(params["learning_rate"]),
    )
    estimator.fit(
        feature_matrix(train, features),
        train[TARGET_COLUMN].astype(int),
        cat_features=categorical_columns(features),
    )
    return estimator


def feature_importance_frame(model: CatBoostClassifier, features: list[str]) -> pd.DataFrame:
    values = model.get_feature_importance(type=EFstrType.FeatureImportance)
    frame = pd.DataFrame({"feature": list(features), "importance": np.asarray(values, dtype=float)})
    frame = frame.sort_values(["importance", "feature"], ascending=[False, True]).reset_index(drop=True)
    frame.insert(0, "rank", np.arange(1, len(frame) + 1))
    frame["importance_type"] = "PredictionValuesChange"
    return frame


def _mark_selected(results: pd.DataFrame, best: pd.Series) -> pd.DataFrame:
    marked = results.copy()
    match = (
        (marked["depth"] == int(best["depth"]))
        & (marked["iterations"] == int(best["iterations"]))
        & np.isclose(marked["learning_rate"], float(best["learning_rate"]))
    )
    marked["selected"] = match
    if int(match.sum()) != 1:
        raise ValueError("Лучшая конфигурация не найдена ровно один раз")
    return marked


def _params_payload(model_name: str, best: pd.Series, features: list[str]) -> dict:
    return {
        "model": model_name,
        "selection_metric": "f1",
        "positive_class": POSITIVE_CLASS,
        "threshold": CLASSIFICATION_THRESHOLD,
        "cv": {"n_splits": N_CV_SPLITS, "shuffle": True, "random_state": RANDOM_STATE, "data": "train"},
        "tie_break": [
            "maximum mean F1",
            "minimum sample standard deviation of F1",
            "smaller depth",
            "fewer iterations",
            "smaller learning_rate",
        ],
        "selected": {
            "depth": int(best["depth"]),
            "iterations": int(best["iterations"]),
            "learning_rate": float(best["learning_rate"]),
            "mean_f1": float(best["mean_f1"]),
            "std_f1": float(best["std_f1"]),
        },
        "fixed_params": dict(CATBOOST_FIXED_PARAMS),
        "features": list(features),
        "categorical_features": categorical_columns(features),
        "reference_and_current_used_for_tuning": False,
        "early_stopping": False,
        "threshold_tuned": False,
    }


def _saved_training_ready() -> bool:
    required = (
        MODEL_FULL_PATH,
        MODEL_REDUCED_PATH,
        REPORTS_METRICS / "cv_results_full.csv",
        REPORTS_METRICS / "cv_results_reduced.csv",
        REPORTS_METRICS / "best_params_full.json",
        REPORTS_METRICS / "best_params_reduced.json",
        REPORTS_METRICS / "feature_importance_full.csv",
        REPORTS_METRICS / "feature_importance_reduced.csv",
    )
    return all(path.is_file() for path in required)


def load_trained_models() -> dict:
    """Читает уже сохранённые модели и отчёты подбора, не запуская сетку заново."""
    import json

    trained = {}
    for model_name, spec in SPECIFICATIONS.items():
        suffix = model_name.removeprefix("catboost_")
        params = json.loads((REPORTS_METRICS / f"best_params_{suffix}.json").read_text(encoding="utf-8"))
        results = pd.read_csv(REPORTS_METRICS / f"cv_results_{suffix}.csv", encoding="utf-8-sig")
        importance = pd.read_csv(REPORTS_METRICS / f"feature_importance_{suffix}.csv", encoding="utf-8-sig")
        model = load_model(spec["path"])
        trained[model_name] = {
            "model": model,
            "results": results,
            "params": params,
            "importance": importance,
            "features": list(spec["features"]),
            "categorical_features": categorical_columns(spec["features"]),
            "path": str(spec["path"]),
            "role": spec["role"],
            "tree_count": int(model.tree_count_),
            "catboost_version": version("catboost"),
            "loaded_from_disk": True,
        }
    return trained


def train_models(force: bool = False) -> dict:
    if not force and _saved_training_ready():
        print("saved models found; cross-validation is not repeated", flush=True)
        return load_trained_models()
    splits = load_splits()
    train = splits["train"].reset_index(drop=True)
    folds = make_folds(train[TARGET_COLUMN])
    trained = {}
    for model_name, spec in SPECIFICATIONS.items():
        print(f"cross-validation {model_name}", flush=True)
        results = cross_validate_model(train, spec["features"], folds)
        best = select_best(results)
        results = _mark_selected(results, best)
        write_csv(results, REPORTS_METRICS / f"cv_results_{model_name.removeprefix('catboost_')}.csv")
        payload = _params_payload(model_name, best, spec["features"])
        write_json(REPORTS_METRICS / f"best_params_{model_name.removeprefix('catboost_')}.json", payload)
        print(f"final fit {model_name}: {payload['selected']}", flush=True)
        model = fit_final(train, spec["features"], payload["selected"])
        spec["path"].parent.mkdir(parents=True, exist_ok=True)
        model.save_model(spec["path"])
        importance = feature_importance_frame(model, spec["features"])
        write_csv(importance, REPORTS_METRICS / f"feature_importance_{model_name.removeprefix('catboost_')}.csv")
        trained[model_name] = {
            "model": model,
            "results": results,
            "params": payload,
            "importance": importance,
            "features": list(spec["features"]),
            "categorical_features": categorical_columns(spec["features"]),
            "path": str(spec["path"]),
            "role": spec["role"],
            "tree_count": int(model.tree_count_),
            "catboost_version": version("catboost"),
        }
    return trained


def load_model(path: Path) -> CatBoostClassifier:
    model = CatBoostClassifier()
    model.load_model(path)
    return model


def main() -> None:
    trained = train_models(force=True)
    for name, item in trained.items():
        selected = item["params"]["selected"]
        print(
            f"{name}: depth={selected['depth']} iterations={selected['iterations']} "
            f"lr={selected['learning_rate']} cv_f1={selected['mean_f1']:.4f} "
            f"std={selected['std_f1']:.4f} trees={item['tree_count']}"
        )


if __name__ == "__main__":
    main()
