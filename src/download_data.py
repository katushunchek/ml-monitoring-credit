"""Загрузка German Credit (OpenML credit-g, data_id=31).

Повторный запуск читает data/raw/credit_g.csv и не обращается к OpenML,
пока не передан --force.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

from src.paths import OPENML_CACHE, RAW_CSV, RAW_SOURCE_JSON
from src.schema import OPENML_DATA_ID, OPENML_NAME, TARGET_COLUMN


def load_raw_dataset(path: Path = RAW_CSV) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Не найден исходный файл {path}. "
            r"Сначала выполните: .\.venv\Scripts\python.exe src\download_data.py"
        )
    return pd.read_csv(path, encoding="utf-8")


def _plain_frame(df: pd.DataFrame) -> pd.DataFrame:
    plain = df.copy()
    for column in plain.columns:
        if isinstance(plain[column].dtype, pd.CategoricalDtype):
            plain[column] = plain[column].astype(object)
    return plain.reset_index(drop=True)


def _frame_from_bunch(bunch) -> pd.DataFrame:
    frame = getattr(bunch, "frame", None)
    if frame is not None:
        df = frame.copy()
    else:
        df = bunch.data.copy()
        target = bunch.target
        target_name = getattr(target, "name", None) or TARGET_COLUMN
        df[target_name] = target.to_numpy()

    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"OpenML вернул повторяющиеся столбцы: {duplicates}")

    if TARGET_COLUMN not in df.columns:
        target = bunch.target
        target_name = getattr(target, "name", None)
        if target_name and target_name in df.columns:
            df = df.rename(columns={target_name: TARGET_COLUMN})
        else:
            raise ValueError(
                "В ответе OpenML нет целевого столбца class. "
                f"Столбцы: {list(df.columns)}. Имя цели: {target_name!r}."
            )
    return _plain_frame(df)


def _values_match(original: pd.DataFrame, reloaded: pd.DataFrame) -> None:
    if list(original.columns) != list(reloaded.columns):
        raise ValueError(
            "После записи CSV изменились столбцы: "
            f"было {list(original.columns)}, стало {list(reloaded.columns)}"
        )
    if len(original) != len(reloaded):
        raise ValueError(
            f"После записи CSV изменилось число строк: {len(original)} -> {len(reloaded)}"
        )
    for column in original.columns:
        left = original[column]
        right = reloaded[column]
        if pd.api.types.is_numeric_dtype(left):
            left_num = pd.to_numeric(left, errors="coerce")
            right_num = pd.to_numeric(right, errors="coerce")
            if int(left_num.isna().sum()) != int(left.isna().sum()):
                raise ValueError(f"Столбец {column}: числовое значение не читается обратно из CSV")
            if not np.allclose(
                left_num.to_numpy(dtype=float),
                right_num.to_numpy(dtype=float),
                equal_nan=True,
                rtol=0,
                atol=0,
            ):
                raise ValueError(f"Столбец {column}: значения изменились после сохранения CSV")
            continue
        left_text = left.astype(str).where(left.notna(), "<NA>").tolist()
        right_text = right.astype(str).where(right.notna(), "<NA>").tolist()
        if left_text != right_text:
            examples = [
                (before, after)
                for before, after in zip(left_text, right_text)
                if before != after
            ][:5]
            raise ValueError(
                f"Столбец {column}: текстовые значения изменились после сохранения CSV. "
                f"Примеры: {examples}"
            )


def build_profile(df: pd.DataFrame) -> dict:
    missing = df.isna().sum()
    categorical = [
        column
        for column in df.columns
        if column != TARGET_COLUMN and not pd.api.types.is_numeric_dtype(df[column])
    ]
    levels = {}
    for column in categorical:
        counts = df[column].astype(str).value_counts(dropna=False)
        levels[column] = {str(key): int(value) for key, value in counts.items()}
    class_counts = {}
    if TARGET_COLUMN in df.columns:
        counts = df[TARGET_COLUMN].astype(str).value_counts(dropna=False)
        class_counts = {str(key): int(value) for key, value in counts.items()}
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_features_excluding_class": int(sum(column != TARGET_COLUMN for column in df.columns)),
        "columns": [str(column) for column in df.columns],
        "has_class": TARGET_COLUMN in df.columns,
        "has_age": "age" in df.columns,
        "has_personal_status": "personal_status" in df.columns,
        "n_missing_cells": int(missing.sum()),
        "missing_by_column": {str(column): int(value) for column, value in missing.items()},
        "n_duplicate_extra_rows": int(df.duplicated().sum()),
        "n_rows_in_duplicate_groups": int(df.duplicated(keep=False).sum()),
        "dtypes": {str(column): str(df[column].dtype) for column in df.columns},
        "categorical_levels": levels,
        "class_counts": class_counts,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selected_details(bunch) -> dict:
    details = getattr(bunch, "details", {}) or {}
    keys = (
        "id",
        "name",
        "version",
        "licence",
        "url",
        "original_data_url",
        "default_target_attribute",
        "citation",
        "status",
    )
    selected = {}
    for key in keys:
        if key in details:
            value = details[key]
            selected[key] = value if isinstance(value, (str, int, float)) else str(value)
    return selected


def _write_table(df: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".csv.tmp")
    try:
        df.to_csv(temporary, index=False, encoding="utf-8", lineterminator="\n")
        reloaded = pd.read_csv(temporary, encoding="utf-8")
        _values_match(df, reloaded)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_source(payload: dict) -> None:
    RAW_SOURCE_JSON.parent.mkdir(parents=True, exist_ok=True)
    RAW_SOURCE_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def fetch_credit_g() -> tuple[pd.DataFrame, dict, list[str]]:
    OPENML_CACHE.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # version не передаётся: в scikit-learn 1.9 числовой data_id уже
        # выбирает конкретную версию OpenML, а совместная передача запрещена.
        bunch = fetch_openml(
            data_id=OPENML_DATA_ID,
            as_frame=True,
            data_home=str(OPENML_CACHE),
        )
    warning_texts = [str(item.message) for item in caught]
    frame = _frame_from_bunch(bunch)
    metadata = {
        "requested_data_id": OPENML_DATA_ID,
        "requested_name": OPENML_NAME,
        "requested_call": "fetch_openml(data_id=31, as_frame=True)",
        "openml": _selected_details(bunch),
        "sklearn_warnings": warning_texts,
    }
    return frame, metadata, warning_texts


def download_dataset(force: bool = False, destination: Path = RAW_CSV) -> pd.DataFrame:
    """Возвращает исходную таблицу. При наличии CSV сеть не используется."""
    if destination.is_file() and not force:
        df = load_raw_dataset(destination)
        print(f"source: local file {destination}")
        print("OpenML was not contacted")
        print(json.dumps(build_profile(df), ensure_ascii=False, indent=2))
        return df

    frame, metadata, warning_texts = fetch_credit_g()
    _write_table(frame, destination)
    saved = load_raw_dataset(destination)
    profile = build_profile(saved)
    payload = {
        "downloaded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sha256": _sha256(destination),
        "n_rows": profile["n_rows"],
        "n_columns": profile["n_columns"],
        "columns": profile["columns"],
        "profile": profile,
        **metadata,
    }
    _write_source(payload)
    print(f"source: OpenML data_id={OPENML_DATA_ID}")
    print(f"saved: {destination}")
    if warning_texts:
        print("sklearn_warnings:")
        for message in warning_texts:
            print(f"- {message}")
    print(json.dumps(profile, ensure_ascii=False, indent=2))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Загрузка OpenML credit-g (data_id=31) в data/raw/credit_g.csv"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Скачать датасет заново, даже если локальный CSV уже есть",
    )
    args = parser.parse_args()
    download_dataset(force=args.force)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
