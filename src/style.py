"""Единый стиль графиков для отчёта и презентации."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from src.paths import FIGURES_DIR

COLOR_PRIMARY = "#1F4E79"
COLOR_GOOD = "#2E7D4F"
COLOR_BAD = "#B85C38"
COLOR_FEMALE = "#C47B4A"
COLOR_MALE = "#1F4E79"
COLOR_CATEGORICAL = "#3E7C78"
COLOR_TARGET_TYPE = "#6B7280"
COLOR_MEAN = "#B85C38"
COLOR_MEDIAN = "#1B2838"
COLOR_TEXT = "#1F2933"
COLOR_GRID = "#E4E9EE"
COLOR_FACE = "#F7F9FB"
COLOR_EDGE = "#FFFFFF"

CLASS_COLORS = {"good": COLOR_GOOD, "bad": COLOR_BAD}
SEX_COLORS = {"female": COLOR_FEMALE, "male": COLOR_MALE}

_STYLE_READY = False


def apply_style() -> None:
    """Включает светлую тему и шрифт DejaVu Sans, в котором есть кириллица."""
    global _STYLE_READY
    if _STYLE_READY:
        return
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "axes.facecolor": COLOR_FACE,
            "axes.edgecolor": "#D5DDE5",
            "axes.labelcolor": COLOR_TEXT,
            "axes.titlecolor": COLOR_TEXT,
            "axes.titlesize": 16,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": COLOR_TEXT,
            "ytick.color": COLOR_TEXT,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
            "legend.title_fontsize": 12,
            "text.color": COLOR_TEXT,
            "grid.color": COLOR_GRID,
            "grid.linewidth": 0.8,
            "axes.unicode_minus": False,
        }
    )
    _STYLE_READY = True


def format_stat(value: float, digits: int) -> str:
    """Форматирует число с пробелом между разрядами и десятичной запятой."""
    sign = "-" if value < 0 else ""
    text = f"{abs(value):,.{digits}f}"
    text = text.replace(",", " ").replace(".", ",")
    return sign + text


def format_percent(share: float, digits: int = 1) -> str:
    return format_stat(share * 100, digits) + "%"


def axis_plain(axis) -> None:
    axis.set_major_formatter(FuncFormatter(lambda value, _pos: format_stat(value, 0)))


def new_figure(figsize: tuple[float, float] = (10.8, 6.4)) -> tuple[Figure, Axes]:
    apply_style()
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    return fig, ax


def new_subplots(nrows: int, ncols: int, figsize: tuple[float, float]):
    apply_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, constrained_layout=True)
    return fig, axes


def save_figure(fig: Figure, filename: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.35, facecolor="white")
    return path
