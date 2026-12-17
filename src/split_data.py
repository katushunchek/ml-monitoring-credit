"""Разделение German Credit на Train, Reference и Current.

row_id — позиция строки в обработанном файле до перемешивания.
Это технический идентификатор для проверки пересечений. В модель он не передаётся.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.metrics import write_csv, write_json
from src.paths import CURRENT_CSV, PROCESSED_CSV, REFERENCE_CSV, REPORTS_METRICS, TRAIN_CSV
from src.plot_training import plot_split_figures
from src.schema import RANDOM_STATE, ROW_ID_COLUMN, TARGET_COLUMN

SPLIT_SPECS = (
    ("train", TRAIN_CSV, 0.60),
    ("reference", REFERENCE_CSV, 0.20),
    ("current", CURRENT_CSV, 0.20),
)


def load_processed() -> pd.DataFrame:
    if not PROCESSED_CSV.is_file():
        raise FileNotFoundError(f"Не найден {PROCESSED_CSV}")
    frame = pd.read_csv(PROCESSED_CSV, encoding="utf-8")
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype("int64")
    return frame


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _age_stats(series: pd.Series) -> dict:
    return {
        "count": int(series.count()),
        "mean": float(series.mean()),
        "std": float(series.std(ddof=1)),
        "min": float(series.min()),
        "q25": float(series.quantile(0.25)),
        "median": float(series.median()),
        "q75": float(series.quantile(0.75)),
        "max": float(series.max()),
    }


def _split_record(name: str, frame: pd.DataFrame) -> dict:
    class_counts = frame[TARGET_COLUMN].value_counts().sort_index()
    sex_counts = frame["sex"].value_counts()
    n = len(frame)
    n_good = int(class_counts.get(0, 0))
    n_bad = int(class_counts.get(1, 0))
    n_female = int(sex_counts.get("female", 0))
    n_male = int(sex_counts.get("male", 0))
    return {
        "split": name,
        "n": n,
        "share_of_dataset": n / 1000,
        "n_good": n_good,
        "n_bad": n_bad,
        "bad_rate": n_bad / n,
        "n_female": n_female,
        "n_male": n_male,
        "female_share": n_female / n,
        "male_share": n_male / n,
        "age": _age_stats(frame["age"]),
        "row_id_min": int(frame[ROW_ID_COLUMN].min()),
        "row_id_max": int(frame[ROW_ID_COLUMN].max()),
    }


def make_splits(processed: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Два последовательных train_test_split: 60% и затем половина оставшихся 40%."""
    if len(processed) != 1000:
        raise ValueError(f"Ожидалось 1000 строк обработанного файла, получено {len(processed)}")
    if ROW_ID_COLUMN in processed.columns:
        raise ValueError("В обработанных данных уже есть row_id. Исходный файл менять нельзя.")
    n_good = int((processed[TARGET_COLUMN] == 0).sum())
    n_bad = int((processed[TARGET_COLUMN] == 1).sum())
    if (n_good, n_bad) != (700, 300):
        raise ValueError(f"Баланс классов обработанного файла изменился: good={n_good}, bad={n_bad}")
    n_female = int((processed["sex"] == "female").sum())
    n_male = int((processed["sex"] == "male").sum())
    if (n_female, n_male) != (310, 690):
        raise ValueError(f"Распределение пола обработанного файла изменилось: female={n_female}, male={n_male}")
    labeled = processed.copy()
    labeled.insert(0, ROW_ID_COLUMN, np.arange(len(labeled), dtype=np.int64))
    if labeled[ROW_ID_COLUMN].nunique() != len(labeled):
        raise ValueError("row_id не уникален")

    train, holdout = train_test_split(
        labeled,
        test_size=0.40,
        random_state=RANDOM_STATE,
        stratify=labeled[TARGET_COLUMN],
    )
    reference, current = train_test_split(
        holdout,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=holdout[TARGET_COLUMN],
    )
    splits = {"train": train, "reference": reference, "current": current}
    _validate_splits(splits)
    return splits


def _validate_splits(splits: dict[str, pd.DataFrame]) -> None:
    expected = {"train": 600, "reference": 200, "current": 200}
    identifiers = {}
    for name, frame in splits.items():
        if len(frame) != expected[name]:
            raise ValueError(f"{name}: ожидалось {expected[name]} строк, получено {len(frame)}")
        identifiers[name] = set(frame[ROW_ID_COLUMN].tolist())
        if len(identifiers[name]) != len(frame):
            raise ValueError(f"{name}: повторяющиеся row_id")
    names = ("train", "reference", "current")
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1 :]:
            overlap = identifiers[left_name] & identifiers[right_name]
            if overlap:
                raise ValueError(f"Пересечение {left_name} и {right_name}: {len(overlap)} id")
    union = identifiers["train"] | identifiers["reference"] | identifiers["current"]
    if union != set(range(1000)):
        raise ValueError(
            f"Объединение выборок не равно 1000 исходным строкам: {len(union)} уникальных id"
        )


def distribution_frame(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, frame in splits.items():
        record = _split_record(name, frame)
        age = record.pop("age")
        record.pop("row_id_min")
        record.pop("row_id_max")
        record.update(
            {
                "age_mean": age["mean"],
                "age_std": age["std"],
                "age_min": age["min"],
                "age_q25": age["q25"],
                "age_median": age["median"],
                "age_q75": age["q75"],
                "age_max": age["max"],
            }
        )
        rows.append(record)
    return pd.DataFrame(rows)


def save_splits(splits: dict[str, pd.DataFrame]) -> dict:
    paths = {"train": TRAIN_CSV, "reference": REFERENCE_CSV, "current": CURRENT_CSV}
    for name, frame in splits.items():
        write_csv(frame, paths[name])
    records = {name: _split_record(name, frame) for name, frame in splits.items()}
    summary = {
        "source_processed_csv": str(PROCESSED_CSV),
        "source_sha256": _sha256(PROCESSED_CSV),
        "random_state": RANDOM_STATE,
        "method": (
            "train_test_split test_size=0.40, then train_test_split test_size=0.50 "
            "on the holdout. Both calls are stratified by class."
        ),
        "shares": {"train": 0.60, "reference": 0.20, "current": 0.20},
        "row_id_definition": (
            "Позиция наблюдения в data/processed/credit_g_processed.csv до разделения. "
            "В исходном исследовании отдельного идентификатора клиента нет. "
            "row_id не входит в признаки модели."
        ),
        "drift_applied": False,
        "splits": records,
        "intersections_empty": True,
        "rows_preserved": 1000,
    }
    write_json(REPORTS_METRICS / "split_summary.json", summary)
    write_csv(distribution_frame(splits), REPORTS_METRICS / "split_distribution.csv")
    plot_split_figures(splits)
    return summary


def split_dataset() -> dict[str, pd.DataFrame]:
    splits = make_splits(load_processed())
    save_splits(splits)
    return splits


def load_splits() -> dict[str, pd.DataFrame]:
    paths = {"train": TRAIN_CSV, "reference": REFERENCE_CSV, "current": CURRENT_CSV}
    loaded = {}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Не найдена выборка {path}. Сначала запустите src/split_data.py")
        frame = pd.read_csv(path, encoding="utf-8-sig")
        frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype("int64")
        frame[ROW_ID_COLUMN] = frame[ROW_ID_COLUMN].astype("int64")
        loaded[name] = frame
    _validate_splits(loaded)
    return loaded


def main() -> None:
    summary = save_splits(make_splits(load_processed()))
    print("splits saved")
    for name, record in summary["splits"].items():
        print(
            f"{name}: n={record['n']} good={record['n_good']} bad={record['n_bad']} "
            f"female={record['n_female']} male={record['n_male']} "
            f"age_mean={record['age']['mean']:.3f} age_median={record['age']['median']:.1f}"
        )


if __name__ == "__main__":
    main()
