"""Пять сценариев на основе сохранённой выборки Current.

Train, Reference и Current не изменяются. Целевые метки не переписываются:
смена доли bad получается отбором существующих строк без возвращения.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.metrics import write_csv, write_json
from src.paths import CURRENT_CSV, DRIFT_DIR, REFERENCE_CSV, REPORTS_DRIFT, TRAIN_CSV
from src.schema import RANDOM_STATE, ROW_ID_COLUMN, TARGET_COLUMN

AGE_SHIFT_YEARS = 5
SCENARIO_ORDER = (
    "control",
    "age_drift",
    "control_matched",
    "target_drift",
    "combined_drift",
)
SCENARIO_FILES = {name: DRIFT_DIR / f"{name}.csv" for name in SCENARIO_ORDER}

SPLIT_FILES = {
    "train": TRAIN_CSV,
    "reference": REFERENCE_CSV,
    "current": CURRENT_CSV,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_current() -> pd.DataFrame:
    if not CURRENT_CSV.is_file():
        raise FileNotFoundError(f"Не найдена выборка Current: {CURRENT_CSV}")
    frame = pd.read_csv(CURRENT_CSV, encoding="utf-8-sig")
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype("int64")
    frame[ROW_ID_COLUMN] = frame[ROW_ID_COLUMN].astype("int64")
    frame["age"] = pd.to_numeric(frame["age"])
    return frame


def _split_ids(path: Path) -> set[int]:
    frame = pd.read_csv(path, encoding="utf-8-sig", usecols=[ROW_ID_COLUMN])
    return set(frame[ROW_ID_COLUMN].astype("int64").tolist())


def sample_by_class(frame: pd.DataFrame, n_good: int, n_bad: int, random_state: int) -> pd.DataFrame:
    """Отбирает строки без возвращения отдельно внутри good и bad.

    Один и тот же random_state передаётся в каждый вызов sample.
    Если запрошены все строки группы, в выборку попадает вся группа.
    Итоговый порядок — по возрастанию row_id, а не порядок случайного отбора.
    """
    selected = []
    for class_value, count in ((0, n_good), (1, n_bad)):
        pool = frame.loc[frame[TARGET_COLUMN] == class_value]
        if count > len(pool):
            raise ValueError(
                f"В Current только {len(pool)} строк класса {class_value}, запрошено {count}"
            )
        drawn = pool.sample(n=count, replace=False, random_state=random_state)
        selected.append(drawn)
    result = pd.concat(selected, axis=0)
    if result[ROW_ID_COLUMN].duplicated().any():
        raise ValueError("Отбор создал повторяющиеся row_id")
    return result.sort_values(ROW_ID_COLUMN).reset_index(drop=True)


def shift_age(frame: pd.DataFrame, years: int = AGE_SHIFT_YEARS) -> pd.DataFrame:
    shifted = frame.copy()
    shifted["age"] = shifted["age"] + years
    return shifted


def build_scenarios(current: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Строит сценарии из копии Current. Исходный объект не меняется."""
    source = current.copy()
    control = source.copy()
    age_drift = shift_age(source)
    control_matched = sample_by_class(source, n_good=70, n_bad=30, random_state=RANDOM_STATE)
    target_drift = sample_by_class(source, n_good=40, n_bad=60, random_state=RANDOM_STATE)
    combined_drift = shift_age(target_drift)
    scenarios = {
        "control": control,
        "age_drift": age_drift,
        "control_matched": control_matched,
        "target_drift": target_drift,
        "combined_drift": combined_drift,
    }
    _validate_scenarios(source, scenarios)
    return scenarios


def _class_counts(frame: pd.DataFrame) -> tuple[int, int]:
    n_good = int((frame[TARGET_COLUMN] == 0).sum())
    n_bad = int((frame[TARGET_COLUMN] == 1).sum())
    return n_good, n_bad


def _validate_scenarios(current: pd.DataFrame, scenarios: dict[str, pd.DataFrame]) -> None:
    expected_counts = {
        "control": (200, 140, 60),
        "age_drift": (200, 140, 60),
        "control_matched": (100, 70, 30),
        "target_drift": (100, 40, 60),
        "combined_drift": (100, 40, 60),
    }
    current_ids = set(current[ROW_ID_COLUMN].tolist())
    train_ids = _split_ids(TRAIN_CSV)
    reference_ids = _split_ids(REFERENCE_CSV)
    if current_ids & train_ids or current_ids & reference_ids:
        raise ValueError("Current пересекается с Train или Reference. Разделение повреждено.")

    control = scenarios["control"]
    if not control.reset_index(drop=True).equals(current.reset_index(drop=True)):
        raise ValueError("control должен совпадать с Current построчно")

    age = scenarios["age_drift"]
    if not (age["age"] == control["age"] + AGE_SHIFT_YEARS).all():
        raise ValueError("age_drift не сдвигает возраст ровно на 5 лет")
    unchanged = [column for column in control.columns if column != "age"]
    if not age[unchanged].reset_index(drop=True).equals(control[unchanged].reset_index(drop=True)):
        raise ValueError("age_drift изменил столбец, кроме age")

    if scenarios["target_drift"][ROW_ID_COLUMN].tolist() != scenarios["combined_drift"][ROW_ID_COLUMN].tolist():
        raise ValueError("combined_drift должен содержать те же строки, что target_drift")
    if not (
        scenarios["combined_drift"]["age"] == scenarios["target_drift"]["age"] + AGE_SHIFT_YEARS
    ).all():
        raise ValueError("combined_drift не сдвигает возраст target_drift на 5 лет")

    for name, frame in scenarios.items():
        n, n_good, n_bad = expected_counts[name]
        if len(frame) != n or _class_counts(frame) != (n_good, n_bad):
            raise ValueError(f"{name}: ожидалось n={n}, good={n_good}, bad={n_bad}")
        if frame[ROW_ID_COLUMN].duplicated().any():
            raise ValueError(f"{name}: повторяющиеся row_id")
        identifiers = set(frame[ROW_ID_COLUMN].tolist())
        if not identifiers <= current_ids:
            raise ValueError(f"{name}: есть row_id вне Current")
        if identifiers & train_ids or identifiers & reference_ids:
            raise ValueError(f"{name}: попали строки Train или Reference")
        merged = frame[[ROW_ID_COLUMN, TARGET_COLUMN, "class_label", "sex"]].merge(
            current[[ROW_ID_COLUMN, TARGET_COLUMN, "class_label", "sex"]],
            on=ROW_ID_COLUMN,
            suffixes=("_scenario", "_current"),
        )
        for column in (TARGET_COLUMN, "class_label", "sex"):
            if not merged[f"{column}_scenario"].equals(merged[f"{column}_current"]):
                raise ValueError(f"{name}: столбец {column} не совпал с Current")


def scenario_summary(scenarios: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name in SCENARIO_ORDER:
        frame = scenarios[name]
        n_good, n_bad = _class_counts(frame)
        n = len(frame)
        rows.append(
            {
                "scenario": name,
                "n": n,
                "n_good": n_good,
                "n_bad": n_bad,
                "bad_rate": n_bad / n,
                "good_rate": n_good / n,
                "age_mean": float(frame["age"].mean()),
                "age_std": float(frame["age"].std(ddof=1)),
                "age_min": float(frame["age"].min()),
                "age_max": float(frame["age"].max()),
                "credit_amount_mean": float(frame["credit_amount"].mean()),
                "duration_mean": float(frame["duration"].mean()),
                "n_female": int((frame["sex"] == "female").sum()),
                "n_male": int((frame["sex"] == "male").sum()),
            }
        )
    return pd.DataFrame(rows)


def scenario_metadata(current: pd.DataFrame, scenarios: dict[str, pd.DataFrame]) -> dict:
    summary = scenario_summary(scenarios).set_index("scenario")
    descriptions = {
        "control": {
            "method": "Построчная копия data/splits/current.csv без изменений.",
            "random_state": None,
            "changed_features": [],
            "sampling": None,
        },
        "age_drift": {
            "method": "Копия Current, в которой к age каждого наблюдения прибавлено 5 лет.",
            "random_state": None,
            "changed_features": ["age"],
            "sampling": None,
        },
        "control_matched": {
            "method": (
                "Отбор без возвращения из Current: 70 строк good и 30 строк bad. "
                "Каждая группа отбирается pandas.DataFrame.sample с одним и тем же random_state. "
                "Файл упорядочен по row_id."
            ),
            "random_state": RANDOM_STATE,
            "changed_features": [],
            "sampling": {"n_good": 70, "n_bad": 30, "replace": False},
        },
        "target_drift": {
            "method": (
                "Отбор без возвращения из Current: 40 строк good и 60 строк bad. "
                "В Current только 60 меток bad, поэтому в сценарий входят все они. "
                "Метки существующих строк не переписываются. Файл упорядочен по row_id."
            ),
            "random_state": RANDOM_STATE,
            "changed_features": [],
            "sampling": {"n_good": 40, "n_bad": 60, "replace": False},
        },
        "combined_drift": {
            "method": "Копия target_drift.csv, в которой к age каждого наблюдения прибавлено 5 лет.",
            "random_state": RANDOM_STATE,
            "changed_features": ["age"],
            "sampling": {"inherited_from": "target_drift", "n_good": 40, "n_bad": 60, "replace": False},
        },
    }
    payload = {
        "source": "data/splits/current.csv",
        "source_sha256": _sha256(CURRENT_CSV),
        "source_rows": int(len(current)),
        "models_refit": False,
        "labels_rewritten": False,
        "duplicates_created": False,
        "age_shift_years": AGE_SHIFT_YEARS,
        "why_n_100": (
            "В Current 60 меток bad. Доля 40 good и 60 bad без замены меток и без дубликатов "
            "требует всех 60 строк bad и 40 строк good, всего 100 наблюдений. "
            "Выборка большего размера с такой долей из Current не собирается."
        ),
        "why_control_matched": (
            "control содержит 200 строк. Сравнение target_drift из 100 строк с control смешивало бы "
            "смену доли классов и смену размера. control_matched сохраняет исходную долю 70/30 "
            "и имеет те же 100 наблюдений."
        ),
        "selection_changes_features": (
            "Строки отбираются по метке класса. Признаки связаны с меткой, поэтому распределения "
            "входных признаков в target_drift и control_matched могут различаться. "
            "Этот эксперимент не доказывает чистый label shift и не является concept drift: "
            "правило, которым строке назначена метка, не менялось."
        ),
        "scenarios": {},
    }
    for name in SCENARIO_ORDER:
        record = descriptions[name]
        stats = summary.loc[name]
        record.update(
            {
                "file": str(SCENARIO_FILES[name]),
                "n": int(stats["n"]),
                "n_good": int(stats["n_good"]),
                "n_bad": int(stats["n_bad"]),
                "bad_rate": float(stats["bad_rate"]),
                "age_mean": float(stats["age_mean"]),
                "age_min": float(stats["age_min"]),
                "age_max": float(stats["age_max"]),
            }
        )
        payload["scenarios"][name] = record
    return payload


def save_scenarios(scenarios: dict[str, pd.DataFrame], metadata: dict) -> None:
    DRIFT_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in scenarios.items():
        write_csv(frame, SCENARIO_FILES[name])
    write_csv(scenario_summary(scenarios), REPORTS_DRIFT / "scenario_summary.csv")
    write_json(REPORTS_DRIFT / "scenario_metadata.json", metadata)


def simulate_drift() -> dict[str, pd.DataFrame]:
    hashes_before = {name: _sha256(path) for name, path in SPLIT_FILES.items()}
    current = load_current()
    scenarios = build_scenarios(current)
    metadata = scenario_metadata(current, scenarios)
    save_scenarios(scenarios, metadata)
    hashes_after = {name: _sha256(path) for name, path in SPLIT_FILES.items()}
    if hashes_before != hashes_after:
        raise RuntimeError("Сценарии изменили Train, Reference или Current")
    return scenarios


def main() -> None:
    scenarios = simulate_drift()
    summary = scenario_summary(scenarios)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
