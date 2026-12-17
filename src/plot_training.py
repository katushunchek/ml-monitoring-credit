"""Графики разделения выборки и качества моделей в стиле этапа EDA."""

from __future__ import annotations

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from src.schema import CLASSIFICATION_THRESHOLD, TARGET_COLUMN
from src.style import (
    CLASS_COLORS,
    COLOR_BAD,
    COLOR_CATEGORICAL,
    COLOR_PRIMARY,
    COLOR_TARGET_TYPE,
    COLOR_TEXT,
    SEX_COLORS,
    axis_plain,
    format_percent,
    format_stat,
    new_figure,
    new_subplots,
    save_figure,
)

SPLIT_ORDER = ("train", "reference", "current")
SPLIT_LABELS = {
    "train": "Train\nобучение",
    "reference": "Reference\nэталон",
    "current": "Current\nтекущая",
}
SPLIT_COLORS = {
    "train": COLOR_PRIMARY,
    "reference": COLOR_CATEGORICAL,
    "current": "#C47B4A",
}
MODEL_COLORS = {
    "dummy": COLOR_TARGET_TYPE,
    "catboost_full": COLOR_PRIMARY,
    "catboost_reduced": "#C47B4A",
}
MODEL_LABELS = {
    "dummy": "DummyClassifier",
    "catboost_full": "CatBoost Full",
    "catboost_reduced": "CatBoost Reduced",
}
COUNT_CMAP = LinearSegmentedColormap.from_list("credit_counts", ["#F7F9FB", "#1F4E79"])


def _close_after_save(fig, filename: str) -> None:
    save_figure(fig, filename)
    fig.clear()
    import matplotlib.pyplot as plt

    plt.close(fig)


def plot_split_figures(splits: dict[str, pd.DataFrame]) -> None:
    _close_after_save(plot_dataset_split(splits), "dataset_split.png")
    _close_after_save(plot_split_target(splits), "split_target_distribution.png")
    _close_after_save(plot_split_sex(splits), "split_sex_distribution.png")
    _close_after_save(plot_split_age(splits), "split_age_distribution.png")


def plot_dataset_split(splits: dict[str, pd.DataFrame]):
    fig, ax = new_figure()
    counts = [len(splits[name]) for name in SPLIT_ORDER]
    labels = [SPLIT_LABELS[name] for name in SPLIT_ORDER]
    colors = [SPLIT_COLORS[name] for name in SPLIT_ORDER]
    bars = ax.bar(labels, counts, color=colors, width=0.62, edgecolor="white")
    total = sum(counts)
    ax.set_ylim(0, max(counts) * 1.25)
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count}\n({format_percent(count / total)})",
            ha="center",
            va="bottom",
            fontsize=12,
            color=COLOR_TEXT,
        )
    ax.set_title(f"Разделение наблюдений\nвсего {total}; случайное, без искусственного дрифта")
    ax.set_xlabel("Выборка")
    ax.set_ylabel("Число наблюдений")
    axis_plain(ax.yaxis)
    ax.tick_params(axis="x", length=0)
    return fig


def plot_split_target(splits: dict[str, pd.DataFrame]):
    fig, ax = new_figure((11.2, 6.6))
    x = np.arange(len(SPLIT_ORDER))
    width = 0.36
    for offset, code, label, color in (
        (-0.5, 0, "good (0)", CLASS_COLORS["good"]),
        (0.5, 1, "bad (1)", CLASS_COLORS["bad"]),
    ):
        counts = [int((splits[name][TARGET_COLUMN] == code).sum()) for name in SPLIT_ORDER]
        totals = [len(splits[name]) for name in SPLIT_ORDER]
        bars = ax.bar(x + offset * width, counts, width=width, color=color, edgecolor="white", label=label)
        for bar, count, total in zip(bars, counts, totals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{count}\n({format_percent(count / total)})",
                ha="center",
                va="bottom",
                fontsize=10,
                color=COLOR_TEXT,
            )
    highest = max(int((frame[TARGET_COLUMN] == code).sum()) for frame in splits.values() for code in (0, 1))
    ax.set_ylim(0, highest * 1.32)
    ax.set_xticks(x)
    ax.set_xticklabels([SPLIT_LABELS[name] for name in SPLIT_ORDER])
    ax.set_title("Целевой класс внутри выборок\nпроценты считаются внутри выборки; стратификация по class")
    ax.set_xlabel("Выборка")
    ax.set_ylabel("Число наблюдений")
    ax.legend(title="Класс", frameon=True, facecolor="white", edgecolor="#E4E9EE")
    axis_plain(ax.yaxis)
    ax.tick_params(axis="x", length=0)
    return fig


def plot_split_sex(splits: dict[str, pd.DataFrame]):
    fig, ax = new_figure((11.2, 6.6))
    x = np.arange(len(SPLIT_ORDER))
    width = 0.36
    for offset, sex, label in ((-0.5, "female", "женщины"), (0.5, "male", "мужчины")):
        counts = [int((splits[name]["sex"] == sex).sum()) for name in SPLIT_ORDER]
        totals = [len(splits[name]) for name in SPLIT_ORDER]
        bars = ax.bar(
            x + offset * width,
            counts,
            width=width,
            color=SEX_COLORS[sex],
            edgecolor="white",
            label=label,
        )
        for bar, count, total in zip(bars, counts, totals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{count}\n({format_percent(count / total)})",
                ha="center",
                va="bottom",
                fontsize=10,
                color=COLOR_TEXT,
            )
    highest = max(int((frame["sex"] == sex).sum()) for frame in splits.values() for sex in ("female", "male"))
    ax.set_ylim(0, highest * 1.32)
    ax.set_xticks(x)
    ax.set_xticklabels([SPLIT_LABELS[name] for name in SPLIT_ORDER])
    ax.set_title("Пол внутри выборок\nsex не стратифицировался и в модель не входит")
    ax.set_xlabel("Выборка")
    ax.set_ylabel("Число наблюдений")
    ax.legend(title="Пол", frameon=True, facecolor="white", edgecolor="#E4E9EE")
    axis_plain(ax.yaxis)
    ax.tick_params(axis="x", length=0)
    return fig


def plot_split_age(splits: dict[str, pd.DataFrame]):
    fig, ax = new_figure()
    rows = []
    for name in SPLIT_ORDER:
        part = splits[name][["age"]].copy()
        part["split"] = SPLIT_LABELS[name].replace("\n", " ")
        rows.append(part)
    plot_frame = pd.concat(rows, ignore_index=True)
    order = [SPLIT_LABELS[name].replace("\n", " ") for name in SPLIT_ORDER]
    sns.boxplot(
        data=plot_frame,
        x="split",
        y="age",
        order=order,
        hue="split",
        hue_order=order,
        palette={label: SPLIT_COLORS[name] for name, label in zip(SPLIT_ORDER, order)},
        legend=False,
        ax=ax,
        width=0.55,
        fliersize=3,
        medianprops={"color": "#1B2838", "linewidth": 1.8},
    )
    lines = []
    for name in SPLIT_ORDER:
        age = splits[name]["age"]
        lines.append(f"{name}: медиана {format_stat(float(age.median()), 1)}")
    ax.set_title("Возраст в трёх выборках\n" + "   |   ".join(lines))
    ax.set_xlabel("Выборка")
    ax.set_ylabel("Возраст, лет")
    axis_plain(ax.yaxis)
    ax.tick_params(axis="x", length=0)
    return fig


def plot_baseline_comparison(metrics_by_split: dict[str, dict]):
    fig, ax = new_figure((11.4, 6.6))
    metric_names = ["accuracy", "balanced_accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Balanced\nAccuracy", "Precision\nbad", "Recall\nbad", "F1\nbad"]
    x = np.arange(len(metric_names))
    width = 0.36
    for offset, split, color in ((-0.5, "reference", SPLIT_COLORS["reference"]), (0.5, "current", SPLIT_COLORS["current"])):
        values = [metrics_by_split[split][name] for name in metric_names]
        bars = ax.bar(x + offset * width, values, width=width, color=color, edgecolor="white", label=split.capitalize())
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                format_stat(value, 3),
                ha="center",
                va="bottom",
                fontsize=9,
                color=COLOR_TEXT,
            )
    ax.set_ylim(0, 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    reference_accuracy = metrics_by_split["reference"]["accuracy"]
    reference_f1 = metrics_by_split["reference"]["f1"]
    ax.set_title(
        "DummyClassifier: всегда наиболее частый класс\n"
        f"Reference: Accuracy {format_stat(reference_accuracy, 3)}, F1 bad {format_stat(reference_f1, 3)}"
    )
    ax.set_ylabel("Значение метрики")
    ax.legend(title="Выборка", frameon=True, facecolor="white", edgecolor="#E4E9EE")
    ax.tick_params(axis="x", length=0)
    return fig


def plot_model_metrics(comparison: pd.DataFrame):
    fig, axes = new_subplots(1, 2, (13.6, 6.4))
    metric_names = ["f1", "precision", "recall", "roc_auc"]
    metric_labels = ["F1 bad", "Precision bad", "Recall bad", "ROC-AUC"]
    model_order = ["dummy", "catboost_full", "catboost_reduced"]
    x = np.arange(len(metric_names))
    width = 0.24
    for ax, split in zip(axes, ("reference", "current")):
        part = comparison.loc[comparison["split"] == split]
        for index, model_name in enumerate(model_order):
            row = part.loc[part["model"] == model_name].iloc[0]
            values = [float(row[name]) for name in metric_names]
            offset = (index - 1) * width
            bars = ax.bar(
                x + offset,
                values,
                width=width,
                color=MODEL_COLORS[model_name],
                edgecolor="white",
                label=MODEL_LABELS[model_name],
            )
            for bar, value in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    format_stat(value, 2),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=COLOR_TEXT,
                )
        ax.set_ylim(0, 1.22)
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels)
        ax.set_title(f"Выборка {split.capitalize()}, n={int(part['n'].iloc[0])}")
        ax.set_ylabel("Значение метрики")
        ax.tick_params(axis="x", length=0)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#E4E9EE", loc="upper right")
    fig.suptitle("Сравнение качества при пороге 0,5", fontsize=16, fontweight="bold", color=COLOR_TEXT)
    return fig


def plot_confusion(matrix: np.ndarray, title: str):
    fig, ax = new_figure((8.2, 6.8))
    sns.heatmap(
        matrix,
        ax=ax,
        cmap=COUNT_CMAP,
        annot=True,
        fmt="d",
        cbar=True,
        square=True,
        linewidths=1.2,
        linecolor="white",
        xticklabels=["good (0)", "bad (1)"],
        yticklabels=["good (0)", "bad (1)"],
        annot_kws={"size": 16, "color": COLOR_TEXT},
        cbar_kws={"label": "Число наблюдений", "shrink": 0.8},
    )
    ax.set_xlabel("Предсказанный класс\nдиагональ — верные ответы; светлая ячейка — меньше, тёмная — больше")
    ax.set_ylabel("Фактический класс")
    n = int(matrix.sum())
    ax.set_title(f"{title}\nn = {n}; положительный класс bad = 1; цвет — число наблюдений")
    ax.tick_params(length=0)
    ax.grid(False)
    cutoff = float(matrix.max()) * 0.45
    for text in ax.texts:
        try:
            value = float(text.get_text())
        except ValueError:
            continue
        text.set_color("white" if value >= cutoff else COLOR_TEXT)
    return fig


def plot_roc(curves: list[dict], split_name: str, n: int):
    fig, ax = new_figure((8.4, 7.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9AA6B2", linewidth=1.2, label="Случайный уровень 0,50")
    for curve in curves:
        false_positive, true_positive, _ = roc_curve(curve["y_true"], curve["y_proba"], pos_label=1)
        score = auc(false_positive, true_positive)
        ax.plot(
            false_positive,
            true_positive,
            color=MODEL_COLORS[curve["model"]],
            linewidth=2.2,
            label=f"{MODEL_LABELS[curve['model']]}: ROC-AUC {format_stat(score, 3)}",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Доля ложноположительных (good, принятый за bad)")
    ax.set_ylabel("Доля найденных bad (Recall)")
    ax.set_title(
        f"ROC-кривые CatBoost\nвыборка {split_name.capitalize()}, n = {n}; порог на графике не подбирался\n"
        "DummyClassifier не показан: всем строкам назначена вероятность bad = 0, ROC-AUC = 0,50"
    )
    ax.legend(frameon=True, facecolor="white", edgecolor="#E4E9EE", loc="lower right")
    return fig


def plot_precision_recall(curves: list[dict], split_name: str, n: int, prevalence: float):
    fig, ax = new_figure((8.4, 7.2))
    ax.hlines(
        prevalence,
        0,
        1,
        colors="#9AA6B2",
        linestyles="--",
        linewidth=1.2,
        label=f"Доля bad в выборке {format_stat(prevalence, 3)}",
    )
    for curve in curves:
        precision, recall, _ = precision_recall_curve(curve["y_true"], curve["y_proba"], pos_label=1)
        ax.plot(
            recall,
            precision,
            color=MODEL_COLORS[curve["model"]],
            linewidth=2.2,
            label=f"{MODEL_LABELS[curve['model']]}: AP {format_stat(float(curve['average_precision']), 3)}",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall bad")
    ax.set_ylabel("Precision bad")
    ax.set_title(
        f"Precision–Recall CatBoost\nвыборка {split_name.capitalize()}, n = {n}; порог {format_stat(CLASSIFICATION_THRESHOLD, 1)} на кривой не отмечен\n"
        "DummyClassifier не показан: положительные вероятности равны 0, Average Precision равна доле bad"
    )
    ax.legend(frameon=True, facecolor="white", edgecolor="#E4E9EE", loc="upper right")
    return fig


def plot_feature_importance(frame: pd.DataFrame, title: str):
    ordered = frame.sort_values("importance", ascending=True)
    fig, ax = new_figure((10.8, 8.2))
    bars = ax.barh(ordered["feature"], ordered["importance"], color=COLOR_PRIMARY, height=0.72, edgecolor="white")
    span = float(ordered["importance"].max()) if len(ordered) else 1.0
    ax.set_xlim(0, span * 1.18)
    for bar, value in zip(bars, ordered["importance"]):
        ax.text(value + span * 0.015, bar.get_y() + bar.get_height() / 2, format_stat(float(value), 2), va="center", fontsize=10)
    ax.set_title(title)
    ax.set_xlabel("Важность PredictionValuesChange")
    ax.set_ylabel("Признак")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    return fig


def plot_cross_validation(full: pd.DataFrame, reduced: pd.DataFrame):
    sort_columns = ["depth", "iterations", "learning_rate"]
    full = full.sort_values(sort_columns).reset_index(drop=True)
    reduced = reduced.sort_values(sort_columns).reset_index(drop=True)
    fig, ax = new_figure((12.4, 6.8))
    labels = [
        f"d={int(row.depth)}, it={int(row.iterations)}, lr={format_stat(float(row.learning_rate), 2)}"
        for row in full.itertuples(index=False)
    ]
    x = np.arange(len(labels))
    width = 0.38
    for offset, frame, name in ((-0.5, full, "catboost_full"), (0.5, reduced, "catboost_reduced")):
        means = frame["mean_f1"].to_numpy(dtype=float)
        stds = frame["std_f1"].to_numpy(dtype=float)
        bars = ax.bar(
            x + offset * width,
            means,
            width=width,
            color=MODEL_COLORS[name],
            edgecolor="white",
            label=MODEL_LABELS[name],
            yerr=stds,
            capsize=3,
            error_kw={"elinewidth": 1, "ecolor": "#425466"},
        )
        if "selected" in frame.columns:
            best_index = int(np.flatnonzero(frame["selected"].astype(bool).to_numpy())[0])
        else:
            best_index = int(frame["mean_f1"].to_numpy().argmax())
        bars[best_index].set_edgecolor("#1B2838")
        bars[best_index].set_linewidth(2.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Среднее F1 bad на 5 фолдах Train")
    ax.set_xlabel("Конфигурация")
    ax.set_title("Кросс-валидация только на Train\nусы — выборочное СКО F1; рамка — лучшее среднее")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E4E9EE")
    return fig
