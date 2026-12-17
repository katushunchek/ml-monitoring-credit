"""Подготовка German Credit без кодирования и без удаления строк.

Целевая переменная: good = 0, bad = 1. Положительный класс для F1 — bad.
Признак sex извлекается из personal_status явным словарём.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.download_data import load_raw_dataset
from src.paths import PROCESSED_CSV, RAW_CSV
from src.schema import CLASS_MAP, SEX_MAP, TARGET_COLUMN


def _require_known(series: pd.Series, mapping: dict[str, object], column_name: str) -> pd.Series:
    if series.isna().any():
        raise ValueError(
            f"Столбец {column_name} содержит {int(series.isna().sum())} пропущенных значений. "
            "Они не заполняются автоматически."
        )
    labels = series.astype(str)
    unknown = sorted(set(labels.unique()) - set(mapping))
    if unknown:
        rendered = ", ".join(repr(value) for value in unknown)
        raise ValueError(
            f"Столбец {column_name} содержит значения без явного сопоставления: {rendered}. "
            "Неизвестные категории не преобразуются."
        )
    return labels


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Возвращает копию таблицы с числовой целью, class_label и sex.

    Исходные признаки, включая personal_status, сохраняются.
    One-hot encoding, масштабирование, балансировка и удаление столбцов не выполняются.
    """
    required = [TARGET_COLUMN, "personal_status", "age"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"В данных нет обязательных столбцов: {missing}")

    class_labels = _require_known(df[TARGET_COLUMN], CLASS_MAP, TARGET_COLUMN)
    status_labels = _require_known(df["personal_status"], SEX_MAP, "personal_status")

    prepared = df.copy()
    prepared["class_label"] = class_labels
    prepared[TARGET_COLUMN] = class_labels.map(CLASS_MAP).astype("int64")
    prepared["sex"] = status_labels.map(SEX_MAP)
    if prepared["sex"].isna().any():
        raise ValueError("После сопоставления в столбце sex остались пропуски.")
    unexpected_sex = sorted(set(prepared["sex"].unique()) - {"female", "male"})
    if unexpected_sex:
        raise ValueError(f"Словарь пола вернул неожиданные значения: {unexpected_sex}")

    ordered: list[str] = []
    for column in df.columns:
        ordered.append(column)
        if column == TARGET_COLUMN:
            ordered.append("class_label")
    ordered.append("sex")
    prepared = prepared[ordered]

    if len(prepared) != len(df):
        raise ValueError("Подготовка изменила число наблюдений. Это не допускается.")
    return prepared


def prepare_dataset(raw_path=RAW_CSV, destination=PROCESSED_CSV) -> pd.DataFrame:
    raw = load_raw_dataset(raw_path)
    prepared = prepare_dataframe(raw)
    destination.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(destination, index=False, encoding="utf-8", lineterminator="\n")
    return prepared


def main() -> None:
    prepared = prepare_dataset()
    print(f"saved: {PROCESSED_CSV}")
    print(f"rows: {len(prepared)}")
    print(f"columns: {list(prepared.columns)}")
    print("class_counts:")
    print(prepared[TARGET_COLUMN].value_counts(dropna=False).sort_index().to_string())
    print("sex_counts:")
    print(prepared["sex"].value_counts(dropna=False).to_string())
    print("personal_status_counts:")
    print(prepared["personal_status"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
