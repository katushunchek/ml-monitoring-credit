"""Графики этапа Prometheus по фактически измеренным рядам и сохранённым метрикам."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.monitoring_data import SCENARIOS, scenario_snapshot
from src.paths import REPORTS_MONITORING
from src.style import COLOR_BAD, COLOR_CATEGORICAL, COLOR_GOOD, COLOR_PRIMARY, format_stat, new_figure, new_subplots, save_figure

STATE_LEVEL = {"inactive": 0, "pending": 1, "firing": 2}
SCENARIO_LABELS = {
    "reference": "reference",
    "control": "control",
    "age_drift": "age",
    "control_matched": "matched",
    "target_drift": "target",
    "combined_drift": "combined",
    "stress_test": "stress",
}


def _timeline() -> pd.DataFrame:
    frame = pd.read_csv(REPORTS_MONITORING / "monitoring_timeline.csv", encoding="utf-8-sig")
    frame["observed_at"] = pd.to_datetime(frame["observed_at"])
    frame["ml_model_f1"] = pd.to_numeric(frame["ml_model_f1"], errors="coerce")
    return frame


def plot_f1_timeline() -> Path:
    frame = _timeline().dropna(subset=["ml_model_f1"])
    fig, ax = new_figure((11.2, 6.2))
    ax.plot(frame["observed_at"], frame["ml_model_f1"], color=COLOR_PRIMARY, linewidth=2.2, marker="o", markersize=4)
    ax.axhline(0.45, color=COLOR_BAD, linestyle="--", linewidth=1.4, label="порог алерта 0,45")
    ax.axhline(0.5, color=COLOR_GOOD, linestyle=":", linewidth=1.4, label="эталон Reference 0,50")
    ax.set_title("F1 CatBoost Full по ответам Prometheus\nодна линия: сценарий не входит в метку ряда")
    ax.set_xlabel("Время наблюдения")
    ax.set_ylabel("F1 класса bad")
    ax.set_ylim(0, 0.75)
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    return save_figure(fig, "prometheus_f1_timeline.png")


def plot_alert_timeline() -> Path:
    frame = _timeline()
    fig, ax = new_figure((11.2, 6.2))
    series = (
        ("model_f1_state", "ModelF1Degradation", COLOR_BAD),
        ("age_drift_state", "AgeDriftDetected", COLOR_CATEGORICAL),
        ("target_drift_state", "TargetDriftDetected", COLOR_PRIMARY),
    )
    for column, label, color in series:
        levels = frame[column].map(STATE_LEVEL)
        ax.step(frame["observed_at"], levels, where="post", color=color, linewidth=2.2, label=label)
    ax.set_yticks([0, 1, 2], labels=["inactive", "pending", "firing"])
    ax.set_ylim(-0.2, 2.4)
    ax.set_title("Состояния правил по опросу /api/v1/rules\nточки — фактические ответы, без дорисовки промежутков")
    ax.set_xlabel("Время наблюдения")
    ax.set_ylabel("Состояние")
    ax.legend(frameon=False, loc="upper right")
    fig.autofmt_xdate()
    return save_figure(fig, "prometheus_alert_timeline.png")


def plot_scenario_comparison() -> Path:
    payload = json.loads((REPORTS_MONITORING / "prometheus_query_results.json").read_text(encoding="utf-8"))
    rows = []
    for item in payload["scenario_f1"]:
        result = item["response"]["data"]["result"]
        if not result:
            continue
        rows.append({"scenario": item["scenario"], "f1": float(result[0]["value"][1])})
    frame = pd.DataFrame(rows)
    order = {name: index for index, name in enumerate(SCENARIOS)}
    frame = frame.sort_values(by="scenario", key=lambda column: column.map(order))
    fig, ax = new_figure((11.2, 6.2))
    colors = [COLOR_BAD if value < 0.45 else COLOR_PRIMARY for value in frame["f1"]]
    positions = range(len(frame))
    ax.bar(list(positions), frame["f1"], color=colors, width=0.72)
    ax.axhline(0.45, color=COLOR_BAD, linestyle="--", linewidth=1.4, label="порог 0,45")
    ax.set_xticks(list(positions), [SCENARIO_LABELS.get(name, name) for name in frame["scenario"]])
    ax.set_ylim(0, 0.75)
    ax.set_title("F1 сценариев, снятый с Prometheus\nstress — перемешанные признаки, не прогноз поведения клиентов")
    ax.set_ylabel("F1 класса bad")
    ax.legend(frameon=False)
    for position, value in zip(positions, frame["f1"]):
        ax.text(position, value + 0.02, format_stat(value, 3), ha="center", va="bottom", fontsize=10)
    return save_figure(fig, "monitoring_scenario_comparison.png")


def plot_stress_comparison() -> Path:
    names = ["reference", "control", "stress_test"]
    metrics = ["f1", "accuracy", "precision", "recall", "roc_auc"]
    labels = ["F1", "Accuracy", "Precision", "Recall", "ROC-AUC"]
    values = {name: scenario_snapshot(name)["metrics"] for name in names}
    fig, axes = new_subplots(1, 2, (12.4, 6.0))
    width = 0.24
    positions = list(range(len(metrics)))
    colors = {"reference": COLOR_GOOD, "control": COLOR_PRIMARY, "stress_test": COLOR_BAD}
    for offset, name in enumerate(names):
        series = [values[name][f"ml_model_{metric}"] for metric in metrics]
        axes[0].bar([item + (offset - 1) * width for item in positions], series, width=width, color=colors[name], label=name)
    axes[0].axhline(0.45, color=COLOR_BAD, linestyle="--", linewidth=1.2)
    axes[0].set_xticks(positions, labels)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Качество относительно Reference и control")
    axes[0].legend(frameon=False)
    loss = [values[name]["ml_model_log_loss"] for name in names]
    axes[1].bar(names, loss, color=[colors[name] for name in names])
    axes[1].set_title("Log loss\nвыше — хуже")
    axes[1].set_ylim(0, max(loss) * 1.25)
    fig.suptitle("Стресс-тест: признаки перемешаны независимо, метки сохранены", fontsize=16, fontweight="bold")
    return save_figure(fig, "stress_test_comparison.png")


def main() -> None:
    plot_f1_timeline()
    plot_alert_timeline()
    plot_scenario_comparison()
    plot_stress_comparison()


if __name__ == "__main__":
    main()