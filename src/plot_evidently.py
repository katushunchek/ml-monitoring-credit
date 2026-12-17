"""Графики мониторинга Evidently. На одной шкале не смешиваются p-value и расстояния."""

from __future__ import annotations

import numpy as np
import pandas as pd
import seaborn as sns

from src.schema import MODEL_FEATURES_FULL, TARGET_COLUMN
from src.style import (
    COLOR_BAD,
    COLOR_GOOD,
    COLOR_PRIMARY,
    COLOR_TEXT,
    format_stat,
    new_figure,
    save_figure,
)

PRIMARY_ORDER = (
    "control",
    "age_drift",
    "control_matched",
    "target_drift",
    "combined_drift",
)
PRIMARY_LABELS = {
    "control": "Контроль\n200, 30% bad",
    "age_drift": "Возраст +5\n200, 30% bad",
    "control_matched": "Контроль 70/30\n100",
    "target_drift": "Доля bad 60%\n100",
    "combined_drift": "Доля bad 60%\nи возраст +5",
}
SERIES_COLORS = {
    "reference": COLOR_PRIMARY,
    "control": "#3E7C78",
    "age_drift": "#C47B4A",
    "control_matched": "#6B7280",
    "target_drift": COLOR_BAD,
    "combined_drift": "#7A4E2D",
}


def _close(fig, filename: str) -> None:
    save_figure(fig, filename)
    import matplotlib.pyplot as plt

    plt.close(fig)


def plot_drift_heatmap(features: pd.DataFrame):
    primary = features.loc[features["role"] == "primary"].copy()
    primary["scenario"] = primary["comparison"].str.replace("reference_vs_", "", regex=False)
    matrix = (
        primary.pivot(index="feature", columns="scenario", values="drift_detected")
        .reindex(index=list(MODEL_FEATURES_FULL), columns=list(PRIMARY_ORDER))
        .astype(int)
    )
    fig, ax = new_figure((11.2, 8.6))
    sns.heatmap(
        matrix,
        ax=ax,
        cmap=sns.color_palette(["#F7F9FB", COLOR_PRIMARY], as_cmap=True),
        vmin=0,
        vmax=1,
        linewidths=0.6,
        linecolor="white",
        cbar=False,
        annot=matrix.replace({0: "нет", 1: "да"}),
        fmt="",
        annot_kws={"size": 8, "color": COLOR_TEXT},
    )
    ax.set_xticklabels([PRIMARY_LABELS[name].replace("\n", " ") for name in PRIMARY_ORDER], rotation=25, ha="right")
    ax.set_ylabel("Исходный признак")
    ax.set_xlabel("Сценарий относительно Reference")
    ax.set_title("Дрифт отдельных признаков\nда — тест Evidently обнаружил дрифт; числа разных методов не показаны")
    ax.tick_params(length=0)
    ax.grid(False)
    return fig


def plot_drifted_counts(summary: pd.DataFrame):
    fig, ax = new_figure((10.8, 6.4))
    order = list(PRIMARY_ORDER)
    part = summary.set_index("scenario").loc[order]
    bars = ax.bar(
        [PRIMARY_LABELS[name] for name in order],
        part["n_drifted_features"],
        color=[SERIES_COLORS[name] for name in order],
        edgecolor="white",
        width=0.62,
    )
    for bar, scenario in zip(bars, order):
        count = int(part.loc[scenario, "n_drifted_features"])
        share = float(part.loc[scenario, "share_drifted_features"])
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count} из 20\n{format_stat(share * 100, 0)}%",
            ha="center",
            va="bottom",
            fontsize=10,
            color=COLOR_TEXT,
        )
    ax.axhline(10, color="#1B2838", linestyle="--", linewidth=1.1, label="Порог dataset drift: 10 из 20")
    ax.set_ylim(0, 22)
    ax.set_ylabel("Число признаков с обнаруженным дрифтом")
    ax.set_title("Сколько из 20 входных признаков изменилось\ntarget и предсказания в этот счёт не входят")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E4E9EE")
    ax.tick_params(axis="x", length=0)
    return fig


def plot_age(populations: dict[str, pd.DataFrame]):
    fig, ax = new_figure((11.2, 6.6))
    bins = np.arange(15, 90, 5)
    for name in ("reference", "control", "age_drift", "combined_drift"):
        series = populations[name]["age"]
        ax.hist(
            series,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2.0,
            color=SERIES_COLORS[name],
            label=f"{name}, среднее {format_stat(float(series.mean()), 1)}, n = {len(series)}",
        )
    ax.set_xlabel("Возраст, лет")
    ax.set_ylabel("Плотность")
    ax.set_title("Возраст в Reference и сценариях\nсравнение распределений, без общей шкалы drift score")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E4E9EE", fontsize=9)
    return fig


def plot_target(populations: dict[str, pd.DataFrame]):
    fig, ax = new_figure((11.4, 6.6))
    names = ("reference",) + PRIMARY_ORDER
    x = np.arange(len(names))
    width = 0.36
    good_rates = []
    bad_rates = []
    good_counts = []
    bad_counts = []
    for name in names:
        frame = populations[name]
        n_bad = int((frame[TARGET_COLUMN] == 1).sum())
        n_good = int((frame[TARGET_COLUMN] == 0).sum())
        good_rates.append(n_good / len(frame))
        bad_rates.append(n_bad / len(frame))
        good_counts.append(n_good)
        bad_counts.append(n_bad)
    good_bars = ax.bar(x - width / 2, good_rates, width=width, color=COLOR_GOOD, edgecolor="white", label="good (0)")
    bad_bars = ax.bar(x + width / 2, bad_rates, width=width, color=COLOR_BAD, edgecolor="white", label="bad (1)")
    for bars, rates, counts in ((good_bars, good_rates, good_counts), (bad_bars, bad_rates, bad_counts)):
        for bar, rate, count in zip(bars, rates, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{format_stat(rate * 100, 0)}%\n{count}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=COLOR_TEXT,
            )
    labels = ["Reference\nn = 200"] + [PRIMARY_LABELS[name] for name in PRIMARY_ORDER]
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Доля класса")
    ax.set_title("Распределение целевого класса\nReference и пять сценариев")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E4E9EE")
    ax.tick_params(axis="x", length=0)
    return fig


def plot_predictions(probabilities: dict[str, pd.Series]):
    fig, ax = new_figure((11.4, 6.6))
    bins = np.linspace(0, 1, 21)
    for name in ("reference",) + PRIMARY_ORDER:
        series = probabilities[name]
        ax.hist(
            series,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.8,
            color=SERIES_COLORS[name],
            label=f"{name}, n = {len(series)}",
        )
    ax.axvline(0.5, color="#1B2838", linestyle="--", linewidth=1.1, label="порог 0,5")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Сохранённая вероятность bad, CatBoost Full")
    ax.set_ylabel("Плотность")
    ax.set_title("Распределение предсказаний основной модели\nвероятности взяты из сохранённых файлов")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E4E9EE", fontsize=8)
    return fig


def plot_drift_vs_f1(summary: pd.DataFrame):
    fig, ax = new_figure((10.2, 6.6))
    for scenario in PRIMARY_ORDER:
        row = summary.loc[summary["scenario"] == scenario].iloc[0]
        ax.scatter(
            float(row["share_drifted_features"]),
            float(row["f1"]),
            s=90,
            color=SERIES_COLORS[scenario],
            zorder=3,
            label=scenario,
        )
        ax.annotate(
            scenario,
            (float(row["share_drifted_features"]), float(row["f1"])),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
            color=COLOR_TEXT,
        )
    ax.axvline(0.5, color="#1B2838", linestyle="--", linewidth=1.1, label="порог доли признаков 0,5")
    ax.axhline(0.5, color="#9AA6B2", linestyle=":", linewidth=1.1, label="эталон F1 Full = 0,5")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Доля входных признаков с обнаруженным дрифтом")
    ax.set_ylabel("F1 bad CatBoost Full на сценарии")
    ax.set_title("Доля изменившихся признаков и F1\nось X — доля тестов, не drift score")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E4E9EE", fontsize=8)
    return fig


def plot_summary_table(summary: pd.DataFrame):
    fig, ax = new_figure((14.5, 4.8))
    ax.axis("off")
    display = summary.copy()
    columns = [
        ("scenario", "Сценарий"),
        ("n", "n"),
        ("n_drifted_features", "Признаков"),
        ("share_drifted_features", "Доля"),
        ("dataset_drift", "Dataset"),
        ("age_drift", "Age"),
        ("target_drift", "Target"),
        ("prediction_drift", "Вероятность"),
        ("prediction_class_drift", "Класс"),
        ("f1", "F1"),
        ("accuracy", "Accuracy"),
        ("roc_auc", "ROC-AUC"),
        ("log_loss", "Log Loss"),
    ]
    cell = []
    for _, row in display.iterrows():
        values = []
        for key, _title in columns:
            value = row[key]
            if key in {"share_drifted_features", "f1", "accuracy", "roc_auc", "log_loss"}:
                values.append(format_stat(float(value), 3))
            elif isinstance(value, (bool, np.bool_)):
                values.append("да" if bool(value) else "нет")
            else:
                values.append(str(value))
        cell.append(values)
    table = ax.table(
        cellText=cell,
        colLabels=[title for _key, title in columns],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.6)
    for (row_index, _column), cell_item in table.get_celld().items():
        cell_item.set_edgecolor("#E4E9EE")
        cell_item.set_facecolor("#F7F9FB" if row_index == 0 else "white")
        cell_item.set_text_props(color=COLOR_TEXT)
    ax.set_title("Сводка мониторинга относительно Reference\nда/нет — решение Evidently; F1 — качество CatBoost Full", pad=16)
    return fig


def save_monitoring_figures(
    features: pd.DataFrame,
    _datasets: pd.DataFrame,
    _ages: pd.DataFrame,
    _targets: pd.DataFrame,
    _predictions: pd.DataFrame,
    summary: pd.DataFrame,
    populations: dict[str, pd.DataFrame],
    probabilities: dict[str, pd.Series],
) -> None:
    _close(plot_drift_heatmap(features), "evidently_drift_heatmap.png")
    _close(plot_drifted_counts(summary), "evidently_drifted_features.png")
    _close(plot_age(populations), "evidently_age_comparison.png")
    _close(plot_target(populations), "evidently_target_comparison.png")
    _close(plot_predictions(probabilities), "evidently_prediction_comparison.png")
    _close(plot_drift_vs_f1(summary), "drift_vs_f1.png")
    _close(plot_summary_table(summary), "monitoring_summary.png")
