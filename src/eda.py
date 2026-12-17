"""Исследовательский анализ German Credit и сохранение материалов для презентации.

Скрипт не обучает модель и не считает дрифт.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
from importlib.metadata import version

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from src.download_data import build_profile, load_raw_dataset
from src.paths import FIGURES_DIR, PROCESSED_CSV, RAW_SOURCE_JSON, REPORTS_EDA
from src.prepare_data import prepare_dataframe
from src.schema import (
    AGE_BIN_WIDTH_YEARS,
    CLASS_LABEL_ORDER,
    CLASS_MAP,
    CREDIT_AMOUNT_BIN_WIDTH,
    DURATION_BIN_WIDTH_MONTHS,
    EXPECTED_FEATURE_COLUMNS,
    FEATURE_DESCRIPTIONS,
    NUMERIC_FEATURES,
    POSITIVE_CLASS_LABEL,
    SEX_MAP,
    SEX_ORDER,
    TARGET_COLUMN,
)
from src.style import (
    CLASS_COLORS,
    COLOR_BAD,
    COLOR_CATEGORICAL,
    COLOR_GOOD,
    COLOR_MEAN,
    COLOR_MEDIAN,
    COLOR_PRIMARY,
    COLOR_TARGET_TYPE,
    COLOR_TEXT,
    SEX_COLORS,
    axis_plain,
    format_percent,
    format_stat,
    new_figure,
    save_figure,
)

INSTALLED_FOR_LATER = ("catboost", "evidently", "fairlearn", "prometheus-client", "plotly")
ANALYSIS_PACKAGES = ("pandas", "numpy", "scipy", "scikit-learn", "matplotlib", "seaborn")


def load_processed_dataset() -> pd.DataFrame:
    if not PROCESSED_CSV.is_file():
        raise FileNotFoundError(
            f"Не найден {PROCESSED_CSV}. "
            r"Сначала выполните: .\.venv\Scripts\python.exe src\prepare_data.py"
        )
    frame = pd.read_csv(PROCESSED_CSV, encoding="utf-8")
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype("int64")
    return frame


def _to_builtin(value):
    if isinstance(value, dict):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if np.isnan(value):
            return None
        return round(float(value), 6)
    return value


def _series_stats(series: pd.Series) -> dict:
    return {
        "count": int(series.count()),
        "mean": float(series.mean()),
        "std": float(series.std(ddof=1)),
        "min": float(series.min()),
        "q25": float(series.quantile(0.25)),
        "median": float(series.median()),
        "q75": float(series.quantile(0.75)),
        "max": float(series.max()),
        "skewness": float(series.skew()),
        "n_unique": int(series.nunique(dropna=True)),
    }


def _levels_text(series: pd.Series, limit: int = 20) -> str:
    if int(series.nunique(dropna=False)) > limit:
        return ""
    counts = series.astype(str).value_counts(dropna=False)
    return "; ".join(f"{key}: {int(value)}" for key, value in counts.items())


def _group_stats(frame: pd.DataFrame, column: str) -> dict:
    grouped = {}
    for label in CLASS_LABEL_ORDER:
        part = frame.loc[frame["class_label"] == label, column]
        grouped[label] = _series_stats(part)
    return grouped


def _validate_types(raw: pd.DataFrame) -> tuple[list[str], list[str]]:
    missing_numeric = [column for column in NUMERIC_FEATURES if column not in raw.columns]
    if missing_numeric:
        raise ValueError(f"В данных нет ожидаемых числовых признаков: {missing_numeric}")
    non_numeric = [
        column
        for column in NUMERIC_FEATURES
        if not pd.api.types.is_numeric_dtype(raw[column])
    ]
    if non_numeric:
        dtypes = {column: str(raw[column].dtype) for column in non_numeric}
        raise ValueError(
            "Ожидались числовые столбцы, но тип другой. Автоматическое приведение не выполняется. "
            f"{dtypes}"
        )
    categorical = [
        column
        for column in raw.columns
        if column not in NUMERIC_FEATURES and column != TARGET_COLUMN
    ]
    if len(NUMERIC_FEATURES) + len(categorical) + 1 != raw.shape[1]:
        raise ValueError("Числовые, категориальные и целевой столбец не покрывают таблицу.")
    return list(NUMERIC_FEATURES), categorical


def build_summary(raw: pd.DataFrame, processed: pd.DataFrame) -> dict:
    numeric, categorical = _validate_types(raw)
    for column in numeric:
        left = pd.to_numeric(raw[column], errors="raise")
        right = pd.to_numeric(processed[column], errors="raise")
        if not np.allclose(left.to_numpy(dtype=float), right.to_numpy(dtype=float), equal_nan=True):
            raise ValueError(f"Подготовка изменила числовой признак {column}.")

    profile = build_profile(raw)
    target_counts = processed[TARGET_COLUMN].value_counts().sort_index()
    target_rows = []
    for code, label in ((0, "good"), (1, "bad")):
        count = int(target_counts.get(code, 0))
        target_rows.append(
            {
                "class": code,
                "class_label": label,
                "count": count,
                "share": count / len(processed),
                "is_positive_class": label == POSITIVE_CLASS_LABEL,
            }
        )

    sex_counts = processed["sex"].value_counts()
    sex_rows = []
    target_by_sex_rows = []
    for sex in SEX_ORDER:
        count = int(sex_counts.get(sex, 0))
        sex_rows.append({"sex": sex, "count": count, "share": count / len(processed)})
        part = processed.loc[processed["sex"] == sex]
        n_good = int((part[TARGET_COLUMN] == 0).sum())
        n_bad = int((part[TARGET_COLUMN] == 1).sum())
        target_by_sex_rows.append(
            {
                "sex": sex,
                "count": count,
                "share_of_dataset": count / len(processed),
                "n_good": n_good,
                "n_bad": n_bad,
                "good_rate": (n_good / count) if count else None,
                "bad_rate": (n_bad / count) if count else None,
            }
        )

    status_counts = processed["personal_status"].astype(str).value_counts(dropna=False)
    observed_status = set(status_counts.index.astype(str))
    correlation = processed[numeric].corr(method="pearson")
    pearson_with_class = {
        column: float(processed[column].corr(processed[TARGET_COLUMN])) for column in numeric
    }
    pairs = []
    for left_index, left_name in enumerate(numeric):
        for right_name in numeric[left_index + 1 :]:
            pairs.append(
                {
                    "feature_a": left_name,
                    "feature_b": right_name,
                    "pearson": float(correlation.loc[left_name, right_name]),
                }
            )
    pairs.sort(key=lambda item: abs(item["pearson"]), reverse=True)

    by_target = {
        column: _group_stats(processed, column)
        for column in ("age", "credit_amount", "duration")
    }
    numerical_rows = []
    for column in numeric:
        row = {"feature": column, **_series_stats(processed[column])}
        row["pearson_with_class"] = pearson_with_class[column]
        numerical_rows.append(row)

    description_rows = []
    for column in list(raw.columns) + ["class_label", "sex"]:
        source = raw if column in raw.columns else processed
        if column == TARGET_COLUMN:
            role = "target"
            series = raw[column]
        elif column == "class_label":
            role = "trace_label"
            series = processed[column]
        elif column == "sex":
            role = "derived_for_fairness_audit"
            series = processed[column]
        elif column in numeric:
            role = "numeric_feature"
            series = raw[column]
        else:
            role = "categorical_feature"
            series = raw[column]
        description_rows.append(
            {
                "feature": column,
                "role": role,
                "storage_type": str(source[column].dtype) if column in source.columns else "",
                "n_missing": int(series.isna().sum()),
                "n_unique": int(series.nunique(dropna=True)),
                "description": FEATURE_DESCRIPTIONS[column],
                "observed_levels": _levels_text(series),
            }
        )

    missing_rows = [
        {
            "column": column,
            "n_missing": int(raw[column].isna().sum()),
            "missing_share": float(raw[column].isna().mean()),
            "dtype": str(raw[column].dtype),
        }
        for column in raw.columns
    ]

    source_meta = {}
    if RAW_SOURCE_JSON.is_file():
        source_meta = json.loads(RAW_SOURCE_JSON.read_text(encoding="utf-8"))

    environment = {
        "python": sys.version.split()[0],
        "analysis_packages": {name: version(name) for name in ANALYSIS_PACKAGES},
        "installed_not_used_in_this_stage": {name: version(name) for name in INSTALLED_FOR_LATER},
        "matplotlib_font": "DejaVu Sans",
    }

    return {
        "source": {
            "repository": "OpenML",
            "name": source_meta.get("openml", {}).get("name"),
            "data_id": source_meta.get("requested_data_id"),
            "version": source_meta.get("openml", {}).get("version"),
            "url": "https://www.openml.org/d/31",
            "licence": source_meta.get("openml", {}).get("licence"),
            "citation": source_meta.get("openml", {}).get("citation"),
            "sha256": source_meta.get("sha256"),
            "downloaded_at": source_meta.get("downloaded_at"),
            "sklearn_warnings": source_meta.get("sklearn_warnings", []),
        },
        "environment": environment,
        "raw": profile,
        "target_definition": {
            "mapping": CLASS_MAP,
            "positive_class_label": POSITIVE_CLASS_LABEL,
            "positive_class": CLASS_MAP[POSITIVE_CLASS_LABEL],
            "rationale": "bad denotes higher credit risk and is the positive class for future F1",
        },
        "sex_definition": {
            "source_column": "personal_status",
            "mapping": SEX_MAP,
            "observed_personal_status": {str(key): int(value) for key, value in status_counts.items()},
            "mapping_keys_not_observed": sorted(set(SEX_MAP) - observed_status),
            "unknown_personal_status": sorted(observed_status - set(SEX_MAP)),
        },
        "feature_roles": {
            "numeric": numeric,
            "categorical": categorical,
            "target": TARGET_COLUMN,
            "derived": ["sex"],
            "trace": ["class_label"],
        },
        "target_distribution": target_rows,
        "sex_distribution": sex_rows,
        "target_by_sex": target_by_sex_rows,
        "numerical_statistics": numerical_rows,
        "numerical_correlation": correlation.round(6).to_dict(),
        "strongest_numeric_correlations": pairs[:10],
        "distribution_by_target": by_target,
        "missing_values": missing_rows,
        "feature_description": description_rows,
        "expected_feature_columns": EXPECTED_FEATURE_COLUMNS,
        "plot_bin_widths": {
            "age_years": AGE_BIN_WIDTH_YEARS,
            "duration_months": DURATION_BIN_WIDTH_MONTHS,
            "credit_amount": CREDIT_AMOUNT_BIN_WIDTH,
        },
        "preparation_choices": [
            "Rows were not dropped.",
            "Features were not one-hot encoded, scaled, rebalanced, or removed.",
            "personal_status is retained; sex is an additional audit column.",
            "class_label keeps the original good/bad text next to the numeric class.",
        ],
    }


def _write_csv(frame: pd.DataFrame, name: str) -> None:
    REPORTS_EDA.mkdir(parents=True, exist_ok=True)
    frame.to_csv(REPORTS_EDA / name, index=False, encoding="utf-8-sig", lineterminator="\n")


def write_tables(summary: dict) -> None:
    REPORTS_EDA.mkdir(parents=True, exist_ok=True)
    (REPORTS_EDA / "dataset_summary.json").write_text(
        json.dumps(_to_builtin(summary), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_csv(pd.DataFrame(summary["feature_description"]), "feature_description.csv")
    _write_csv(pd.DataFrame(summary["numerical_statistics"]), "numerical_statistics.csv")
    _write_csv(pd.DataFrame(summary["target_distribution"]), "target_distribution.csv")
    _write_csv(pd.DataFrame(summary["sex_distribution"]), "sex_distribution.csv")
    _write_csv(pd.DataFrame(summary["target_by_sex"]), "target_by_sex.csv")
    _write_csv(pd.DataFrame(summary["missing_values"]), "missing_values.csv")
    correlation = pd.DataFrame(summary["numerical_correlation"])
    correlation.index.name = "feature"
    correlation.to_csv(
        REPORTS_EDA / "numerical_correlation.csv",
        encoding="utf-8-sig",
        lineterminator="\n",
    )


def _fixed_width_bins(series: pd.Series, width: float) -> np.ndarray:
    start = np.floor(float(series.min()) / width) * width
    stop = np.ceil(float(series.max()) / width) * width
    if stop == start:
        stop = start + width
    return np.arange(start, stop + width, width)


def _annotate_vertical_bars(ax, labels: list[str], ymax_factor: float = 1.28) -> None:
    heights = [patch.get_height() for patch in ax.patches]
    if not heights:
        return
    ax.set_ylim(0, max(heights) * ymax_factor)
    for patch, label in zip(ax.patches, labels):
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            patch.get_height(),
            label,
            ha="center",
            va="bottom",
            fontsize=11,
            color=COLOR_TEXT,
        )


def plot_target_distribution(processed: pd.DataFrame):
    fig, ax = new_figure()
    counts = [int((processed[TARGET_COLUMN] == code).sum()) for code in (0, 1)]
    labels = ["good (0)", "bad (1)"]
    colors = [COLOR_GOOD, COLOR_BAD]
    bars = ax.bar(labels, counts, color=colors, width=0.62, edgecolor="white", linewidth=0.8)
    total = len(processed)
    texts = [
        f"{count}\n({format_percent(count / total)})" for count in counts
    ]
    _annotate_vertical_bars(ax, texts)
    ax.set_title(f"Распределение целевой переменной\nn = {total}; положительный класс для F1: bad = 1")
    ax.set_xlabel("Класс кредитного риска")
    ax.set_ylabel("Число клиентов")
    axis_plain(ax.yaxis)
    ax.tick_params(axis="x", length=0)
    del bars
    return fig


def plot_numeric_distribution(
    frame: pd.DataFrame,
    column: str,
    title: str,
    xlabel: str,
    width: float,
    bin_note: str,
):
    fig, ax = new_figure()
    series = frame[column]
    bins = _fixed_width_bins(series, width)
    ax.hist(
        series.to_numpy(),
        bins=bins,
        color=COLOR_PRIMARY,
        edgecolor="white",
        linewidth=0.7,
        zorder=2,
    )
    mean = float(series.mean())
    median = float(series.median())
    digits = 1 if width < 100 else 1
    ax.axvline(mean, color=COLOR_MEAN, linestyle="--", linewidth=1.8, zorder=3)
    ax.axvline(median, color=COLOR_MEDIAN, linestyle="-", linewidth=1.8, zorder=3)
    legend = [
        Line2D([0], [0], color=COLOR_MEAN, linestyle="--", linewidth=1.8, label=f"Среднее: {format_stat(mean, digits)}"),
        Line2D([0], [0], color=COLOR_MEDIAN, linestyle="-", linewidth=1.8, label=f"Медиана: {format_stat(median, digits)}"),
    ]
    ax.legend(handles=legend, frameon=True, facecolor="white", edgecolor="#E4E9EE")
    ax.set_title(f"{title}\nn = {len(frame)}; {bin_note}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Число клиентов")
    axis_plain(ax.xaxis)
    axis_plain(ax.yaxis)
    return fig


def plot_sex_distribution(processed: pd.DataFrame):
    fig, ax = new_figure()
    total = len(processed)
    counts = [int((processed["sex"] == sex).sum()) for sex in SEX_ORDER]
    labels = ["женщины", "мужчины"]
    colors = [SEX_COLORS[sex] for sex in SEX_ORDER]
    ax.bar(labels, counts, color=colors, width=0.62, edgecolor="white", linewidth=0.8)
    texts = [f"{count}\n({format_percent(count / total)})" for count in counts]
    _annotate_vertical_bars(ax, texts)
    ax.set_title(f"Распределение клиентов по полу\nn = {total}")
    ax.set_xlabel("Пол, извлечённый из personal_status")
    ax.set_ylabel("Число клиентов")
    axis_plain(ax.yaxis)
    ax.tick_params(axis="x", length=0)
    return fig


def plot_target_by_sex(processed: pd.DataFrame):
    fig, ax = new_figure((11.2, 6.6))
    x = np.arange(len(SEX_ORDER))
    width = 0.36
    totals = {sex: int((processed["sex"] == sex).sum()) for sex in SEX_ORDER}
    for offset, label in ((-0.5, "good"), (0.5, "bad")):
        counts = [
            int(((processed["sex"] == sex) & (processed["class_label"] == label)).sum())
            for sex in SEX_ORDER
        ]
        bars = ax.bar(
            x + offset * width,
            counts,
            width=width,
            color=CLASS_COLORS[label],
            edgecolor="white",
            linewidth=0.7,
            label=f"{label} ({CLASS_MAP[label]})",
        )
        for bar, sex, count in zip(bars, SEX_ORDER, counts):
            share = count / totals[sex] if totals[sex] else 0
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{count}\n({format_percent(share)})",
                ha="center",
                va="bottom",
                fontsize=10,
                color=COLOR_TEXT,
            )
    highest = max(
        int(((processed["sex"] == sex) & (processed["class_label"] == label)).sum())
        for sex in SEX_ORDER
        for label in CLASS_LABEL_ORDER
    )
    ax.set_ylim(0, highest * 1.32)
    ax.set_xticks(x)
    ax.set_xticklabels(["женщины", "мужчины"])
    ax.set_title("Целевой класс внутри групп по полу\nпроценты считаются внутри группы")
    ax.set_xlabel("Пол")
    ax.set_ylabel("Число клиентов")
    ax.legend(title="Класс", frameon=True, facecolor="white", edgecolor="#E4E9EE", loc="upper left")
    axis_plain(ax.yaxis)
    ax.tick_params(axis="x", length=0)
    return fig


def plot_by_target(processed: pd.DataFrame, column: str, title: str, ylabel: str):
    fig, ax = new_figure()
    plot_frame = processed.copy()
    plot_frame["class_axis"] = plot_frame["class_label"].map({"good": "good (0)", "bad": "bad (1)"})
    order = ["good (0)", "bad (1)"]
    sns.boxplot(
        data=plot_frame,
        x="class_axis",
        y=column,
        order=order,
        hue="class_axis",
        hue_order=order,
        palette={"good (0)": COLOR_GOOD, "bad (1)": COLOR_BAD},
        legend=False,
        ax=ax,
        width=0.55,
        fliersize=3,
        medianprops={"color": "#1B2838", "linewidth": 1.8},
        whiskerprops={"color": "#425466"},
        capprops={"color": "#425466"},
        boxprops={"edgecolor": "#425466", "linewidth": 0.8},
    )
    lines = []
    for label in CLASS_LABEL_ORDER:
        part = processed.loc[processed["class_label"] == label, column]
        lines.append(
            f"{label}: медиана {format_stat(float(part.median()), 1)}, "
            f"среднее {format_stat(float(part.mean()), 1)}"
        )
    ax.set_title(title + "\n" + "   |   ".join(lines))
    ax.set_xlabel("Класс кредитного риска")
    ax.set_ylabel(ylabel)
    axis_plain(ax.yaxis)
    ax.tick_params(axis="x", length=0)
    return fig


def plot_correlation(processed: pd.DataFrame):
    fig, ax = new_figure((11.4, 8.8))
    correlation = processed[NUMERIC_FEATURES].corr(method="pearson")
    sns.heatmap(
        correlation,
        ax=ax,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.6,
        linecolor="white",
        square=True,
        cbar_kws={"label": "Коэффициент Пирсона", "shrink": 0.82},
        annot_kws={"size": 10},
    )
    ax.set_title("Корреляция Пирсона между числовыми признаками")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelrotation=30)
    ax.tick_params(axis="y", labelrotation=0)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.grid(False)
    return fig


def plot_missing_values(raw: pd.DataFrame):
    fig, ax = new_figure((10.8, 8.2))
    rows = list(raw.columns)[::-1]
    values = [int(raw[column].isna().sum()) for column in rows]
    ax.barh(rows, values, color=COLOR_PRIMARY, height=0.72, edgecolor="white")
    upper = max(values + [1])
    ax.set_xlim(0, upper if max(values) else 1)
    for y_pos, value in enumerate(values):
        ax.text(0.02 if max(values) == 0 else value + upper * 0.02, y_pos, str(value), va="center", fontsize=10)
    total = int(raw.isna().sum().sum())
    ax.set_title(f"Пропущенные значения по столбцам\nвсего пропущенных ячеек: {total}")
    ax.set_xlabel("Число пропусков")
    ax.set_ylabel("Столбец")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    return fig


def plot_feature_types(raw: pd.DataFrame):
    fig, ax = new_figure((10.2, 6.2))
    numeric, categorical = _validate_types(raw)
    labels = ["Числовые\nпризнаки", "Категориальные\nпризнаки", "Целевая\nпеременная"]
    counts = [len(numeric), len(categorical), 1]
    colors = [COLOR_PRIMARY, COLOR_CATEGORICAL, COLOR_TARGET_TYPE]
    ax.bar(labels, counts, color=colors, width=0.62, edgecolor="white")
    total = raw.shape[1]
    texts = [f"{count}\n({format_percent(count / total)})" for count in counts]
    _annotate_vertical_bars(ax, texts, ymax_factor=1.34)
    ax.set_title(
        "Состав исходной таблицы по типу столбцов\n"
        f"{raw.shape[0]} строк, {total} столбцов; производный признак sex не включён"
    )
    ax.set_xlabel("Роль столбца")
    ax.set_ylabel("Число столбцов")
    axis_plain(ax.yaxis)
    ax.tick_params(axis="x", length=0)
    return fig


def save_figures(raw: pd.DataFrame, processed: pd.DataFrame) -> list[str]:
    figures = {
        "target_distribution.png": plot_target_distribution(processed),
        "age_distribution.png": plot_numeric_distribution(
            raw,
            "age",
            "Распределение возраста",
            "Возраст, лет",
            AGE_BIN_WIDTH_YEARS,
            "ширина столбца 5 лет",
        ),
        "credit_amount_distribution.png": plot_numeric_distribution(
            raw,
            "credit_amount",
            "Распределение суммы кредита",
            "Сумма кредита",
            CREDIT_AMOUNT_BIN_WIDTH,
            "ширина столбца 1 000",
        ),
        "credit_duration_distribution.png": plot_numeric_distribution(
            raw,
            "duration",
            "Распределение срока кредита",
            "Срок кредита, месяцы",
            DURATION_BIN_WIDTH_MONTHS,
            "ширина столбца 6 месяцев",
        ),
        "sex_distribution.png": plot_sex_distribution(processed),
        "target_by_sex.png": plot_target_by_sex(processed),
        "age_by_target.png": plot_by_target(
            processed, "age", "Возраст в зависимости от целевого класса", "Возраст, лет"
        ),
        "credit_amount_by_target.png": plot_by_target(
            processed,
            "credit_amount",
            "Сумма кредита в зависимости от целевого класса",
            "Сумма кредита",
        ),
        "numerical_correlation_heatmap.png": plot_correlation(processed),
        "missing_values.png": plot_missing_values(raw),
        "feature_types.png": plot_feature_types(raw),
    }
    saved = []
    for name, fig in figures.items():
        save_figure(fig, name)
        saved.append(name)
        fig.clear()
        import matplotlib.pyplot as plt

        plt.close(fig)
    return saved


def main() -> dict:
    raw = load_raw_dataset()
    if PROCESSED_CSV.is_file():
        processed = load_processed_dataset()
        recomputed = prepare_dataframe(raw)
        if not processed.equals(recomputed):
            processed = recomputed
    else:
        processed = prepare_dataframe(raw)
    summary = build_summary(raw, processed)
    write_tables(summary)
    saved = save_figures(raw, processed)
    print(f"reports: {REPORTS_EDA}")
    print(f"figures: {FIGURES_DIR}")
    print("saved_figures:")
    for name in saved:
        print(f"- {name}")
    print(
        json.dumps(
            _to_builtin(
                {
                    "n_rows": summary["raw"]["n_rows"],
                    "n_columns": summary["raw"]["n_columns"],
                    "missing_cells": summary["raw"]["n_missing_cells"],
                    "duplicate_extra_rows": summary["raw"]["n_duplicate_extra_rows"],
                    "target_distribution": summary["target_distribution"],
                    "sex_distribution": summary["sex_distribution"],
                    "target_by_sex": summary["target_by_sex"],
                    "mapping_keys_not_observed": summary["sex_definition"]["mapping_keys_not_observed"],
                }
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
    return summary


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
