"""Проверки разделения Train / Reference / Current."""

from __future__ import annotations

import json

import pandas as pd

from src.paths import CURRENT_CSV, PROCESSED_CSV, REFERENCE_CSV, REPORTS_METRICS, TRAIN_CSV
from src.schema import ROW_ID_COLUMN, TARGET_COLUMN
from src.split_data import load_processed, load_splits, make_splits

EXPECTED_CLASS = {
    "train": {"n": 600, "n_good": 420, "n_bad": 180},
    "reference": {"n": 200, "n_good": 140, "n_bad": 60},
    "current": {"n": 200, "n_good": 140, "n_bad": 60},
}
EXPECTED_SEX = {
    "train": {"female": 177, "male": 423},
    "reference": {"female": 65, "male": 135},
    "current": {"female": 68, "male": 132},
}


def test_split_sizes_and_class_balance() -> None:
    splits = load_splits()
    assert set(splits) == {"train", "reference", "current"}
    for name, expected in EXPECTED_CLASS.items():
        frame = splits[name]
        assert len(frame) == expected["n"]
        assert int((frame[TARGET_COLUMN] == 0).sum()) == expected["n_good"]
        assert int((frame[TARGET_COLUMN] == 1).sum()) == expected["n_bad"]


def test_split_identifiers_are_disjoint_and_complete() -> None:
    splits = load_splits()
    identifiers = {name: set(frame[ROW_ID_COLUMN].tolist()) for name, frame in splits.items()}
    assert identifiers["train"].isdisjoint(identifiers["reference"])
    assert identifiers["train"].isdisjoint(identifiers["current"])
    assert identifiers["reference"].isdisjoint(identifiers["current"])
    assert identifiers["train"] | identifiers["reference"] | identifiers["current"] == set(range(1000))


def test_split_is_reproducible() -> None:
    fresh = make_splits(load_processed())
    saved = load_splits()
    for name in ("train", "reference", "current"):
        assert fresh[name][ROW_ID_COLUMN].tolist() == saved[name][ROW_ID_COLUMN].tolist()


def test_sex_distribution_is_recorded() -> None:
    splits = load_splits()
    for name, expected in EXPECTED_SEX.items():
        counts = splits[name]["sex"].value_counts().to_dict()
        assert counts["female"] == expected["female"]
        assert counts["male"] == expected["male"]


def test_split_artifacts_exist_and_match_rows() -> None:
    for path, expected_rows in ((TRAIN_CSV, 600), (REFERENCE_CSV, 200), (CURRENT_CSV, 200)):
        frame = pd.read_csv(path, encoding="utf-8-sig")
        assert len(frame) == expected_rows
        assert ROW_ID_COLUMN in frame.columns
        assert "sex" in frame.columns
        assert TARGET_COLUMN in frame.columns
    summary = json.loads((REPORTS_METRICS / "split_summary.json").read_text(encoding="utf-8"))
    distribution = pd.read_csv(REPORTS_METRICS / "split_distribution.csv", encoding="utf-8-sig")
    assert summary["drift_applied"] is False
    assert summary["rows_preserved"] == 1000
    assert summary["random_state"] == 42
    assert list(distribution["split"]) == ["train", "reference", "current"]
    processed = pd.read_csv(PROCESSED_CSV, encoding="utf-8")
    assert ROW_ID_COLUMN not in processed.columns
