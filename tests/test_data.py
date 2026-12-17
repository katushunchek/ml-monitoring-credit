"""Проверки загрузки и подготовки German Credit."""

from __future__ import annotations

import pandas as pd
import pytest

from src.download_data import download_dataset, load_raw_dataset
from src.paths import PROCESSED_CSV, RAW_CSV
from src.prepare_data import prepare_dataframe
from src.schema import CLASS_MAP, EXPECTED_FEATURE_COLUMNS, SEX_MAP


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return load_raw_dataset()


@pytest.fixture(scope="module")
def prepared(raw: pd.DataFrame) -> pd.DataFrame:
    return prepare_dataframe(raw)


def _as_object_frame(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    for column in normalized.columns:
        if column == "class" and pd.api.types.is_numeric_dtype(normalized[column]):
            normalized[column] = normalized[column].astype("int64")
        elif pd.api.types.is_numeric_dtype(normalized[column]):
            normalized[column] = pd.to_numeric(normalized[column])
        else:
            normalized[column] = normalized[column].astype(str)
    return normalized


def test_raw_file_exists() -> None:
    assert RAW_CSV.is_file()
    assert RAW_CSV.stat().st_size > 0


def test_raw_shape_and_columns(raw: pd.DataFrame) -> None:
    assert len(raw) == 1000
    assert list(raw.columns) == EXPECTED_FEATURE_COLUMNS + ["class"]
    assert len(EXPECTED_FEATURE_COLUMNS) == 20


def test_required_columns_present(raw: pd.DataFrame) -> None:
    for column in ("class", "age", "personal_status"):
        assert column in raw.columns


def test_second_load_does_not_call_openml(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("OpenML не должен вызываться, если CSV уже сохранён")

    monkeypatch.setattr("src.download_data.fetch_openml", fail_if_called)
    loaded = download_dataset(force=False)
    assert len(loaded) == 1000
    assert "personal_status" in loaded.columns


def test_class_map_and_positive_label() -> None:
    assert CLASS_MAP == {"good": 0, "bad": 1}
    assert CLASS_MAP["bad"] == 1


def test_sex_map_matches_specification() -> None:
    assert SEX_MAP == {
        "male div/sep": "male",
        "male single": "male",
        "male mar/wid": "male",
        "female div/dep/mar": "female",
        "female single": "female",
    }


def test_target_transform_matches_labels(raw: pd.DataFrame, prepared: pd.DataFrame) -> None:
    assert set(prepared["class"].unique()) == {0, 1}
    mapped = prepared["class_label"].map(CLASS_MAP).astype("int64")
    assert mapped.tolist() == prepared["class"].astype("int64").tolist()
    assert (prepared.loc[prepared["class"] == 0, "class_label"] == "good").all()
    assert (prepared.loc[prepared["class"] == 1, "class_label"] == "bad").all()
    raw_counts = raw["class"].astype(str).value_counts()
    assert int((prepared["class"] == 0).sum()) == int(raw_counts["good"])
    assert int((prepared["class"] == 1).sum()) == int(raw_counts["bad"])


def test_sex_matches_personal_status(prepared: pd.DataFrame) -> None:
    expected = prepared["personal_status"].astype(str).map(SEX_MAP)
    assert expected.notna().all()
    assert prepared["sex"].tolist() == expected.tolist()
    assert set(prepared["sex"].unique()) <= {"female", "male"}
    assert int(prepared["sex"].isna().sum()) == 0


def test_row_count_and_original_features_are_preserved(
    raw: pd.DataFrame, prepared: pd.DataFrame
) -> None:
    assert len(prepared) == len(raw) == 1000
    assert set(prepared.columns) == set(raw.columns) | {"class_label", "sex"}
    for column in raw.columns:
        if column == "class":
            continue
        assert prepared[column].astype(str).tolist() == raw[column].astype(str).tolist()


def test_transform_is_reproducible(raw: pd.DataFrame) -> None:
    first = prepare_dataframe(raw)
    second = prepare_dataframe(raw)
    pd.testing.assert_frame_equal(first, second)


def test_processed_file_matches_transform(raw: pd.DataFrame) -> None:
    assert PROCESSED_CSV.is_file()
    saved = pd.read_csv(PROCESSED_CSV, encoding="utf-8")
    expected = prepare_dataframe(raw)
    pd.testing.assert_frame_equal(
        _as_object_frame(saved),
        _as_object_frame(expected),
        check_dtype=False,
        check_exact=False,
        rtol=0,
        atol=0,
    )


def test_observed_quality_and_group_counts(raw: pd.DataFrame, prepared: pd.DataFrame) -> None:
    assert int(raw.isna().sum().sum()) == 0
    assert int(raw.duplicated().sum()) == 0
    assert raw["class"].astype(str).value_counts().to_dict() == {"good": 700, "bad": 300}
    assert prepared["personal_status"].astype(str).value_counts().to_dict() == {
        "male single": 548,
        "female div/dep/mar": 310,
        "male mar/wid": 92,
        "male div/sep": 50,
    }
    assert prepared["sex"].value_counts().to_dict() == {"male": 690, "female": 310}
    assert "female single" not in set(prepared["personal_status"].astype(str))


def test_unknown_personal_status_raises(raw: pd.DataFrame) -> None:
    broken = raw.copy()
    broken.loc[broken.index[0], "personal_status"] = "robot"
    with pytest.raises(ValueError, match="personal_status"):
        prepare_dataframe(broken)


def test_unknown_class_raises(raw: pd.DataFrame) -> None:
    broken = raw.copy()
    broken.loc[broken.index[0], "class"] = "unknown"
    with pytest.raises(ValueError, match="class"):
        prepare_dataframe(broken)
