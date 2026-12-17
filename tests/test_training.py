"""Проверки признаков и уже сохранённых моделей. Полная сетка здесь не обучается."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.metrics import predict_at_threshold
from src.paths import MODEL_FULL_PATH, MODEL_REDUCED_PATH, REPORTS_METRICS
from src.schema import (
    CATBOOST_GRID,
    CATEGORICAL_FEATURES,
    CLASSIFICATION_THRESHOLD,
    EXPECTED_FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    MODEL_FEATURES_FULL,
    MODEL_FEATURES_REDUCED,
    RANDOM_STATE,
)
from src.split_data import load_splits
from src.train import categorical_columns, feature_matrix, load_model


def test_feature_allowlists_exclude_leakage() -> None:
    assert MODEL_FEATURES_FULL == list(EXPECTED_FEATURE_COLUMNS)
    assert len(MODEL_FEATURES_FULL) == 20
    assert "personal_status" in MODEL_FEATURES_FULL
    assert "personal_status" not in MODEL_FEATURES_REDUCED
    assert len(MODEL_FEATURES_REDUCED) == 19
    for features in (MODEL_FEATURES_FULL, MODEL_FEATURES_REDUCED):
        assert set(features).isdisjoint(LEAKAGE_COLUMNS)
        assert "class" not in features
        assert "class_label" not in features
        assert "sex" not in features
        assert "row_id" not in features


def test_categorical_columns_follow_the_allowlist() -> None:
    full_categorical = categorical_columns(MODEL_FEATURES_FULL)
    reduced_categorical = categorical_columns(MODEL_FEATURES_REDUCED)
    assert full_categorical == list(CATEGORICAL_FEATURES)
    assert "personal_status" in full_categorical
    assert "personal_status" not in reduced_categorical
    assert set(reduced_categorical) == set(full_categorical) - {"personal_status"}
    train = load_splits()["train"]
    matrix = feature_matrix(train, MODEL_FEATURES_REDUCED)
    assert list(matrix.columns) == MODEL_FEATURES_REDUCED
    assert matrix["checking_status"].dtype == object


def test_feature_matrix_rejects_forbidden_columns() -> None:
    train = load_splits()["train"]
    try:
        feature_matrix(train, ["sex", "age"])
    except ValueError as error:
        assert "sex" in str(error)
    else:
        raise AssertionError("sex должен быть отклонён")


def test_threshold_is_half() -> None:
    assert CLASSIFICATION_THRESHOLD == 0.5
    predicted = predict_at_threshold(np.array([0.49, 0.5, 0.5000001, 0.2]))
    assert predicted.tolist() == [0, 1, 1, 0]


def test_saved_models_use_declared_features_and_grid() -> None:
    assert MODEL_FULL_PATH.is_file()
    assert MODEL_REDUCED_PATH.is_file()
    for name, features, path in (
        ("full", MODEL_FEATURES_FULL, MODEL_FULL_PATH),
        ("reduced", MODEL_FEATURES_REDUCED, MODEL_REDUCED_PATH),
    ):
        params = json.loads((REPORTS_METRICS / f"best_params_{name}.json").read_text(encoding="utf-8"))
        selected = params["selected"]
        assert selected["depth"] in CATBOOST_GRID["depth"]
        assert selected["iterations"] in CATBOOST_GRID["iterations"]
        assert selected["learning_rate"] in CATBOOST_GRID["learning_rate"]
        assert params["reference_and_current_used_for_tuning"] is False
        assert params["early_stopping"] is False
        assert params["threshold_tuned"] is False
        assert params["features"] == list(features)
        model = load_model(path)
        assert list(model.feature_names_) == list(features)
        assert int(model.tree_count_) == int(selected["iterations"])
        assert model.get_params()["random_seed"] == RANDOM_STATE


def test_small_model_predictions_match_after_save(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "checking_status": ["a", "b", "a", "b", "a", "b"],
            "age": [20, 30, 40, 25, 35, 45],
        }
    )
    target = np.array([0, 1, 0, 1, 0, 1])
    model = CatBoostClassifier(
        iterations=5,
        depth=2,
        learning_rate=0.1,
        loss_function="Logloss",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=1,
        task_type="CPU",
    )
    model.fit(frame, target, cat_features=["checking_status"])
    destination = tmp_path / "tiny.cbm"
    model.save_model(destination)
    loaded = CatBoostClassifier()
    loaded.load_model(destination)
    np.testing.assert_allclose(model.predict_proba(frame), loaded.predict_proba(frame))
