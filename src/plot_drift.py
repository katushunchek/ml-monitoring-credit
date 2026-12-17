"""Графики симуляции дрифта в стиле предыдущих этапов."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.schema import CLASSIFICATION_THRESHOLD, PRIMARY_MODEL_NAME
from src.style import (
    COLOR_BAD,
    COLOR_CATEGORICAL,
    COLOR_GOOD,
    COLOR_PRIMARY,
    COLOR_TARGET_TYPE,
    COLOR_TEXT,
    axis_plain,
    format_stat,
    new_figure,
    new_subplots,
    save_figure,
)

SCENARIO_ORDER = (
    "control",
    "age_drift",
    "control_matched",
    "target_drift",
    "combined_drift",
)
SCENARIO_LABELS = {
    "control": "Контроль\nисходная Current\nn = 200",
    "age_drift": "Возраст +5\nn = 200",
    "control_matched": "Контроль 70/30\nn = 100",
    "target_drift": "Доля bad 60%\nn = 100",
    "combined_drift": "Доля bad 60%\nи возраст +5\nn = 100",
}
SCENARIO_SHORT = {
    "control": "контроль, n = 200",
    "age_drift": "возраст +5, n = 200",
    "control_matched": "контроль 70/30, n = 100",
    "target_drift": "доля bad 60%, n = 100",
    "combined_drift": "доля bad 60% и возраст +5",
}
SCENARIO_COLORS = {
    "control": COLOR_PRIMARY,
    "age_drift": COLOR_CATEGORICAL,
    "control_matched": COLOR_TARGET_TYPE,
    "target_drift": COLOR_BAD,
    "combined_drift": "#C47B4A",
}
MODEL_COLORS = {
    "catboost_full": COLOR_PRIMARY,
    "catboost_reduced": "#C47B4A",
}
MODEL_LABELS = {
    "catboost_full": "CatBoost Full",
    "catboost_reduced": "CatBoost Reduced",
}
DELTA_ORDER = (
    ("age_drift", "control", "Возраст +5\nминус контроль 200"),
    ("target_drift", "control_matched", "Доля bad 60%\nминус контроль 100"),
    ("combined_drift", "control_matched", "Combined\nминус контроль 100"),
    ("combined_drift", "target_drift", "Возраст +5\nпри той же доле bad"),
)


def _close(fig, filename: str) -> None:
    save_figure(fig, filename)
    import matplotlib.pyplot as plt

    plt.close(fig)


def plot_age_shift(control: pd.DataFrame, shifted: pd.DataFrame):
    fig, ax = new_figure((10.8, 6.4))
    bins = np.arange(15, 90, 5)
    ax.hist(
        control["age"],
        bins=bins,
        color=SCENARIO_COLORS["control"],
        alpha=0.75,
        edgecolor="white",
        label=f"Current, среднее {format_stat(float(control['age'].mean()), 1)}",
    )
    ax.hist(
        shifted["age"],
        bins=bins,
        color=SCENARIO_COLORS["age_drift"],
        alpha=0.55,
        edgecolor="white",
        label=f"Возраст +5, среднее {format_stat(float(shifted['age'].mean()), 1)}",
    )
    ax.axvline(float(control["age"].mean()), color=COLOR_PRIMARY, linestyle="--", linewidth=1.2)
    ax.axvline(float(shifted["age"].mean()), color=COLOR_CATEGORICAL, linestyle="--", linewidth=1.2)
    ax.set_title("Сдвиг возраста на 5 лет\nте же 200 наблюдений Current, остальные признаки не изменены")
    ax.set_xlabel("Возраст, лет")
    ax.set_ylabel("Число наблюдений")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E4E9EE")
    axis_plain(ax.yaxis)
    return fig


def plot_target_shares(summary: pd.DataFrame):
    fig, ax = new_figure((11.2, 6.6))
    order = ["control", "control_matched", "target_drift", "combined_drift"]
    part = summary.set_index("scenario").loc[order]
    x = np.arange(len(order))
    width = 0.36
    good_bars = ax.bar(
        x - width / 2,
        part["good_rate"],
        width=width,
        color=COLOR_GOOD,
        edgecolor="white",
        label="good (0)",
    )
    bad_bars = ax.bar(
        x + width / 2,
        part["bad_rate"],
        width=width,
        color=COLOR_BAD,
        edgecolor="white",
        label="bad (1)",
    )
    for bars, column, count_column in (
        (good_bars, "good_rate", "n_good"),
        (bad_bars, "bad_rate", "n_bad"),
    ):
        for bar, (_, row) in zip(bars, part.iterrows()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{format_stat(float(row[column]) * 100, 0)}%\n{int(row[count_column])}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=COLOR_TEXT,
            )
    labels = [
        f"{SCENARIO_LABELS[name].split(chr(10))[0]}\nn = {int(part.loc[name, 'n'])}"
        for name in order
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Доля класса внутри сценария")
    ax.set_title("Доли классов\ncontrol и control matched сохраняют 70/30; target и combined — 40/60")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E4E9EE")
    ax.tick_params(axis="x", length=0)
    return fig


def plot_f1(metrics: pd.DataFrame, reference_f1: float):
    fig, ax = new_figure((12.2, 6.8))
    x = np.arange(len(SCENARIO_ORDER))
    width = 0.36
    for offset, model_name in ((-0.5, "catboost_full"), (0.5, "catboost_reduced")):
        part = metrics.loc[metrics["model"] == model_name].set_index("scenario").loc[list(SCENARIO_ORDER)]
        bars = ax.bar(
            x + offset * width,
            part["f1"],
            width=width,
            color=MODEL_COLORS[model_name],
            edgecolor="white",
            label=MODEL_LABELS[model_name],
        )
        for bar, value in zip(bars, part["f1"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                format_stat(float(value), 3),
                ha="center",
                va="bottom",
                fontsize=9,
                color=COLOR_TEXT,
            )
    ax.axhline(
        reference_f1,
        color="#1B2838",
        linestyle="--",
        linewidth=1.2,
        label=f"Эталон Full на Reference, F1 = {format_stat(reference_f1, 1)}",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIO_LABELS[name] for name in SCENARIO_ORDER])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("F1 класса bad")
    ax.set_title("F1 при пороге 0,5\nмодели не переобучались; размеры сценариев указаны на оси")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E4E9EE")
    ax.tick_params(axis="x", length=0)
    return fig


def plot_metrics(metrics: pd.DataFrame):
    fig, axes = new_subplots(1, 2, (14.2, 6.6))
    metric_names = ["precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Precision bad", "Recall bad", "F1 bad", "ROC-AUC"]
    x = np.arange(len(metric_names))
    width = 0.15
    for ax, model_name in zip(axes, ("catboost_full", "catboost_reduced")):
        part = metrics.loc[metrics["model"] == model_name]
        for index, scenario in enumerate(SCENARIO_ORDER):
            row = part.loc[part["scenario"] == scenario].iloc[0]
            offset = (index - 2) * width
            values = [float(row[name]) for name in metric_names]
            bars = ax.bar(
                x + offset,
                values,
                width=width,
                color=SCENARIO_COLORS[scenario],
                edgecolor="white",
                label=SCENARIO_SHORT[scenario],
            )
            for bar, value in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    format_stat(value, 2),
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=COLOR_TEXT,
                    rotation=90,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels)
        ax.set_ylim(0, 1.28)
        ax.set_title(MODEL_LABELS[model_name])
        ax.set_ylabel("Значение метрики")
        ax.tick_params(axis="x", length=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#E4E9EE",
        bbox_to_anchor=(0.5, -0.08),
    )
    fig.suptitle("Precision, Recall, F1 и ROC-AUC по сценариям", fontsize=16, fontweight="bold", color=COLOR_TEXT)
    return fig


def plot_probabilities(predictions: pd.DataFrame):
    fig, ax = new_figure((11.4, 6.6))
    primary = predictions.loc[predictions["model"] == PRIMARY_MODEL_NAME]
    bins = np.linspace(0, 1, 21)
    for scenario in SCENARIO_ORDER:
        scores = primary.loc[primary["scenario"] == scenario, "probability"]
        ax.hist(
            scores,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2.0,
            color=SCENARIO_COLORS[scenario],
            label=SCENARIO_SHORT[scenario],
        )
    ax.axvline(
        CLASSIFICATION_THRESHOLD,
        color="#1B2838",
        linestyle="--",
        linewidth=1.1,
        label="порог 0,5",
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Предсказанная вероятность класса bad")
    ax.set_ylabel("Плотность")
    ax.set_title("Распределение вероятностей CatBoost Full\nсохранённая модель, без переобучения")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E4E9EE", fontsize=9)
    return fig


def plot_f1_delta(changes: pd.DataFrame):
    fig, ax = new_figure((11.6, 6.6))
    x = np.arange(len(DELTA_ORDER))
    width = 0.36
    for offset, model_name in ((-0.5, "catboost_full"), (0.5, "catboost_reduced")):
        values = []
        for scenario, baseline, _label in DELTA_ORDER:
            row = changes.loc[
                (changes["model"] == model_name)
                & (changes["scenario"] == scenario)
                & (changes["baseline_name"] == baseline)
            ].iloc[0]
            values.append(float(row["absolute_change"]))
        bars = ax.bar(
            x + offset * width,
            values,
            width=width,
            color=MODEL_COLORS[model_name],
            edgecolor="white",
            label=MODEL_LABELS[model_name],
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                format_stat(value, 3),
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=9,
                color=COLOR_TEXT,
            )
    ax.axhline(0, color="#1B2838", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _scenario, _baseline, label in DELTA_ORDER])
    ax.set_ylabel("Изменение F1 bad")
    ax.set_title("Абсолютное изменение F1 относительно контроля\nположительное значение — F1 вырос")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E4E9EE")
    ax.tick_params(axis="x", length=0)
    return fig


def save_drift_figures(
    scenarios: dict[str, pd.DataFrame],
    summary: pd.DataFrame,
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    changes: pd.DataFrame,
    reference_f1: float,
) -> None:
    _close(plot_age_shift(scenarios["control"], scenarios["age_drift"]), "age_drift_distribution.png")
    _close(plot_target_shares(summary), "target_drift_distribution.png")
    _close(plot_f1(metrics, reference_f1), "drift_f1_comparison.png")
    _close(plot_metrics(metrics), "drift_metrics_comparison.png")
    _close(plot_probabilities(predictions), "drift_prediction_distribution.png")
    _close(plot_f1_delta(changes), "drift_f1_delta.png")
