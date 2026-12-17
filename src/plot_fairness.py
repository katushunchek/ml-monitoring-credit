"""Графики fairness-аудита. Порог 0,1 и правило 80% на графиках не проводятся."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.schema import COMPARISON_MODEL_NAME, PRIMARY_MODEL_NAME
from src.style import (
    COLOR_FEMALE,
    COLOR_MALE,
    COLOR_PRIMARY,
    COLOR_TEXT,
    format_stat,
    new_figure,
    new_subplots,
    save_figure,
)

MODEL_ORDER = (PRIMARY_MODEL_NAME, COMPARISON_MODEL_NAME)
MODEL_LABELS = {
    PRIMARY_MODEL_NAME: "CatBoost Full",
    COMPARISON_MODEL_NAME: "CatBoost Reduced",
}
MODEL_COLORS = {
    PRIMARY_MODEL_NAME: COLOR_PRIMARY,
    COMPARISON_MODEL_NAME: "#C47B4A",
}
SEX_LABELS = {"female": "female", "male": "male"}
SEX_COLORS = {"female": COLOR_FEMALE, "male": COLOR_MALE}
SCENARIO_ORDER = (
    "reference",
    "control",
    "age_drift",
    "control_matched",
    "target_drift",
    "combined_drift",
)
SCENARIO_LABELS = {
    "reference": "Reference",
    "control": "Контроль",
    "age_drift": "Возраст +5",
    "control_matched": "Контроль\n70/30",
    "target_drift": "Доля bad\n60%",
    "combined_drift": "Доля bad 60%\nи возраст +5",
}
GAP_LABELS = (
    ("demographic_parity_difference", "Demographic\nparity"),
    ("equal_opportunity_difference", "Equal\nopportunity"),
    ("fpr_difference", "Разница\nFPR"),
    ("equalized_odds_difference", "Equalized\nodds"),
    ("f1_difference", "Разница\nF1"),
)


def _close(fig, filename: str) -> None:
    save_figure(fig, filename)
    fig.clear()
    import matplotlib.pyplot as plt

    plt.close(fig)


def _reference_groups(groups: pd.DataFrame) -> pd.DataFrame:
    return groups.loc[groups["scenario"] == "reference"].copy()


def plot_group_sizes(groups: pd.DataFrame):
    sizes = (
        groups.loc[groups["model"] == PRIMARY_MODEL_NAME, ["scenario", "group", "n", "n_bad"]]
        .drop_duplicates()
        .copy()
    )
    fig, ax = new_figure((12.2, 6.4))
    x = np.arange(len(SCENARIO_ORDER))
    width = 0.36
    for offset, group in ((-width / 2, "female"), (width / 2, "male")):
        part = sizes.loc[sizes["group"] == group].set_index("scenario").loc[list(SCENARIO_ORDER)]
        bars = ax.bar(
            x + offset,
            part["n"],
            width=width,
            color=SEX_COLORS[group],
            label=group,
            zorder=3,
        )
        for bar, n_value, n_bad in zip(bars, part["n"], part["n_bad"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{int(n_value)}\nbad {int(n_bad)}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=COLOR_TEXT,
            )
    ax.set_xticks(x, [SCENARIO_LABELS[name] for name in SCENARIO_ORDER])
    ax.set_ylabel("Число наблюдений")
    ax.set_ylim(0, sizes["n"].max() * 1.28)
    ax.legend(title="Группа sex", frameon=False)
    ax.set_title("Размер групп female и male\nобе модели смотрят одни и те же строки; подпись — число bad")
    return fig


def plot_selection_rate(groups: pd.DataFrame):
    reference = _reference_groups(groups)
    fig, ax = new_figure((10.4, 6.4))
    x = np.arange(2)
    width = 0.36
    for offset, model in ((-width / 2, PRIMARY_MODEL_NAME), (width / 2, COMPARISON_MODEL_NAME)):
        part = reference.loc[reference["model"] == model].set_index("group").loc[["female", "male"]]
        bars = ax.bar(
            x + offset,
            part["selection_rate"],
            width=width,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
            zorder=3,
        )
        for bar, rate, numerator, denominator in zip(
            bars,
            part["selection_rate"],
            part["n_predicted_bad"],
            part["selection_rate_denominator"],
        ):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.008,
                f"{format_stat(rate, 3)}\n{int(numerator)}/{int(denominator)}",
                ha="center",
                va="bottom",
                fontsize=10,
                color=COLOR_TEXT,
            )
    ax.set_xticks(x, ["female", "male"])
    ax.set_ylabel("Selection rate: доля предсказанных bad")
    ax.set_ylim(0, max(0.35, reference["selection_rate"].max() * 1.45))
    ax.legend(frameon=False)
    ax.set_title("Selection rate на Reference\nзнаменатель — все наблюдения группы, порог 0,5")
    return fig


def plot_group_f1(groups: pd.DataFrame):
    reference = _reference_groups(groups)
    fig, ax = new_figure((10.4, 6.4))
    x = np.arange(2)
    width = 0.36
    for offset, model in ((-width / 2, PRIMARY_MODEL_NAME), (width / 2, COMPARISON_MODEL_NAME)):
        part = reference.loc[reference["model"] == model].set_index("group").loc[["female", "male"]]
        bars = ax.bar(x + offset, part["f1"], width=width, color=MODEL_COLORS[model], label=MODEL_LABELS[model], zorder=3)
        for bar, score, n_bad, n_value in zip(bars, part["f1"], part["n_bad"], part["n"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{format_stat(score, 3)}\nn={int(n_value)}, bad={int(n_bad)}",
                ha="center",
                va="bottom",
                fontsize=10,
                color=COLOR_TEXT,
            )
    ax.set_xticks(x, ["female", "male"])
    ax.set_ylabel("F1 класса bad")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.set_title("F1 по группам на Reference\nF1 определён, пока определены precision и recall")
    return fig


def plot_tpr_fpr(groups: pd.DataFrame):
    reference = _reference_groups(groups)
    fig, axes = new_subplots(1, 2, (12.6, 6.2))
    specs = (
        (axes[0], "tpr", "tpr_denominator", "TPR: TP / число фактических bad"),
        (axes[1], "fpr", "fpr_denominator", "FPR: FP / число фактических good"),
    )
    x = np.arange(2)
    width = 0.36
    for axis, column, denominator, title in specs:
        for offset, model in ((-width / 2, PRIMARY_MODEL_NAME), (width / 2, COMPARISON_MODEL_NAME)):
            part = reference.loc[reference["model"] == model].set_index("group").loc[["female", "male"]]
            bars = axis.bar(
                x + offset,
                part[column],
                width=width,
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
                zorder=3,
            )
            for bar, rate, numer, denom in zip(bars, part[column], part[{"tpr": "tp", "fpr": "fp"}[column]], part[denominator]):
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.015,
                    f"{format_stat(rate, 3)}\n{int(numer)}/{int(denom)}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=COLOR_TEXT,
                )
        axis.set_xticks(x, ["female", "male"])
        axis.set_ylim(0, 1.08)
        axis.set_title(title)
        axis.legend(frameon=False)
    fig.suptitle("Ошибки и обнаружение bad на Reference", fontsize=16, fontweight="bold", color=COLOR_TEXT)
    return fig


def plot_model_comparison(fairness: pd.DataFrame):
    reference = fairness.loc[fairness["scenario"] == "reference"].set_index("model")
    fig, ax = new_figure((11.2, 6.6))
    y = np.arange(len(GAP_LABELS))
    height = 0.36
    for offset, model in ((-height / 2, PRIMARY_MODEL_NAME), (height / 2, COMPARISON_MODEL_NAME)):
        values = [float(reference.loc[model, column]) for column, _label in GAP_LABELS]
        bars = ax.barh(
            y + offset,
            values,
            height=height,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
            zorder=3,
        )
        for bar, value in zip(bars, values):
            ax.text(
                value + 0.008,
                bar.get_y() + bar.get_height() / 2,
                format_stat(value, 3),
                va="center",
                ha="left",
                fontsize=10,
                color=COLOR_TEXT,
            )
    ax.axvline(0, color="#9AA5B1", linewidth=1, zorder=1)
    ax.set_yticks(y, [label for _column, label in GAP_LABELS])
    ax.set_xlabel("Модуль разности групп, female и male")
    widest = max(float(reference[column].max()) for column, _label in GAP_LABELS)
    ax.set_xlim(0, max(0.12, widest * 1.45))
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    n_female = int(reference.loc[PRIMARY_MODEL_NAME, "n_female"])
    n_male = int(reference.loc[PRIMARY_MODEL_NAME, "n_male"])
    ax.set_title(
        f"Различия групп на Reference, n female={n_female}, n male={n_male}\n"
        "ноль — равенство групп; линия не является порогом справедливости"
    )
    return fig


def plot_under_drift(fairness: pd.DataFrame):
    fig, axes = new_subplots(1, 2, (13.2, 6.4))
    specs = (
        (axes[0], "demographic_parity_difference", "Demographic parity difference"),
        (axes[1], "equal_opportunity_difference", "Equal opportunity difference"),
    )
    x = np.arange(len(SCENARIO_ORDER))
    for axis, column, title in specs:
        for model in MODEL_ORDER:
            part = fairness.loc[fairness["model"] == model].set_index("scenario").loc[list(SCENARIO_ORDER)]
            axis.plot(
                x,
                part[column],
                marker="o",
                linewidth=2.2,
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
                zorder=3,
            )
        axis.set_xticks(
            x,
            ["Reference", "Контроль", "Возраст +5", "70/30\nn=100", "bad 60%\nn=100", "60% и +5\nn=100"],
        )
        axis.set_ylabel("Модуль разности")
        axis.set_title(title)
        axis.set_ylim(0, max(0.45, fairness[column].max() * 1.25))
        axis.legend(frameon=False)
    fig.suptitle(
        "Как меняются различия групп по сценариям\nвыборки 100 строк шумнее, чем Reference и control",
        fontsize=16,
        fontweight="bold",
        color=COLOR_TEXT,
    )
    return fig


def plot_confidence_intervals(bootstrap: pd.DataFrame):
    order = (
        ("f1_female", "F1 female"),
        ("f1_male", "F1 male"),
        ("demographic_parity_difference", "Demographic parity"),
        ("equal_opportunity_difference", "Equal opportunity"),
    )
    fig, ax = new_figure((12.2, 6.8))
    y_base = np.arange(len(order))
    for offset, model in ((0.16, PRIMARY_MODEL_NAME), (-0.16, COMPARISON_MODEL_NAME)):
        part = bootstrap.loc[bootstrap["model"] == model].set_index("quantity")
        y = y_base + offset
        point = np.asarray([float(part.loc[key, "point_estimate"]) for key, _label in order])
        low = np.asarray([float(part.loc[key, "ci_low"]) for key, _label in order])
        high = np.asarray([float(part.loc[key, "ci_high"]) for key, _label in order])
        ax.errorbar(
            point,
            y,
            xerr=[point - low, high - point],
            fmt="o",
            color=MODEL_COLORS[model],
            ecolor=MODEL_COLORS[model],
            elinewidth=2,
            capsize=4,
            markersize=7,
            label=MODEL_LABELS[model],
            zorder=3,
        )
        for y_pos, high_value, key in zip(y, high, [key for key, _label in order]):
            n_valid = int(part.loc[key, "n_valid"])
            n_boot = int(part.loc[key, "n_boot"])
            ax.text(high_value + 0.015, y_pos, f"{n_valid}/{n_boot}", va="center", ha="left", fontsize=9, color=COLOR_TEXT)
    ax.axvline(0, color="#9AA5B1", linewidth=1, zorder=1)
    ax.set_yticks(y_base, [label for _key, label in order])
    ax.set_xlabel("Оценка и процентили 2,5–97,5")
    right = float(bootstrap["ci_high"].max())
    ax.set_xlim(-0.05, right + 0.22)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.42, -0.14), ncol=2)
    ax.set_title(
        "Приближённые 95% bootstrap-интервалы на Reference\n"
        "1000 повторов, одни и те же индексы для обеих моделей; подпись — число валидных повторов"
    )
    return fig


def save_fairness_figures(groups: pd.DataFrame, fairness: pd.DataFrame, bootstrap: pd.DataFrame) -> None:
    _close(plot_group_sizes(groups), "fairness_group_sizes.png")
    _close(plot_selection_rate(groups), "fairness_selection_rate.png")
    _close(plot_group_f1(groups), "fairness_group_f1.png")
    _close(plot_tpr_fpr(groups), "fairness_tpr_fpr.png")
    _close(plot_model_comparison(fairness), "fairness_model_comparison.png")
    _close(plot_under_drift(fairness), "fairness_under_drift.png")
    _close(plot_confidence_intervals(bootstrap), "fairness_confidence_intervals.png")
