"""Экспорт метрик CatBoost Full в Prometheus.

Сценарий не входит в метки ряда F1. Его смена обновляет тот же ряд.
Недоступная величина публикуется как NaN, а не остаётся прежним числом и не становится нулём.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prometheus_client import CollectorRegistry, Gauge, generate_latest, start_http_server

from src.monitoring_data import GAUGE_KEYS, SCENARIOS, scenario_snapshot
from src.paths import SCENARIO_STATE_PATH

HELP = {
    "ml_model_f1": "F1 класса bad текущей порции CatBoost Full",
    "ml_model_reference_f1": "Эталонный F1 CatBoost Full на Reference",
    "ml_model_accuracy": "Accuracy текущей порции",
    "ml_model_precision": "Precision класса bad",
    "ml_model_recall": "Recall класса bad",
    "ml_model_roc_auc": "ROC-AUC текущей порции",
    "ml_model_log_loss": "Log loss текущей порции",
    "ml_model_f1_threshold": "Порог алерта: эталонный F1, умноженный на 0.9",
    "ml_feature_drift_share": "Доля входных признаков с дрифтом по Evidently",
    "ml_feature_drift_count": "Число входных признаков с дрифтом по Evidently",
    "ml_dataset_drift": "1, если Evidently обнаружил dataset drift",
    "ml_age_drift": "1, если Evidently обнаружил дрифт age",
    "ml_target_drift": "1, если Evidently обнаружил дрифт целевой переменной",
    "ml_prediction_drift": "1, если Evidently обнаружил дрифт вероятности bad",
    "ml_fairness_demographic_parity_difference": "Модуль разности selection rate female и male",
    "ml_fairness_equal_opportunity_difference": "Модуль разности TPR female и male",
    "ml_fairness_equalized_odds_difference": "Большая из разностей TPR и FPR",
    "ml_batch_size": "Число строк текущей порции",
    "ml_batch_bad_share": "Доля фактического класса bad в порции",
    "ml_batch_processed_timestamp_seconds": "Unix-время обновления текущей порции",
    "ml_current_scenario": "1 у активного сценария из фиксированного списка",
}


def read_scenario(path: Path = SCENARIO_STATE_PATH) -> str:
    if not path.is_file():
        return "reference"
    payload = json.loads(path.read_text(encoding="utf-8"))
    scenario = str(payload["scenario"])
    if scenario not in SCENARIOS:
        raise ValueError(f"В файле состояния неизвестный сценарий {scenario}")
    return scenario


def write_scenario(scenario: str, path: Path = SCENARIO_STATE_PATH) -> None:
    if scenario not in SCENARIOS:
        raise ValueError(f"Неизвестный сценарий {scenario}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps({"scenario": scenario}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def build_gauges(registry: CollectorRegistry) -> dict[str, Gauge]:
    gauges = {
        name: Gauge(name, HELP[name], ["model"], registry=registry)
        for name in (*GAUGE_KEYS, "ml_batch_processed_timestamp_seconds")
    }
    gauges["ml_current_scenario"] = Gauge(
        "ml_current_scenario",
        HELP["ml_current_scenario"],
        ["model", "scenario"],
        registry=registry,
    )
    return gauges


def publish(gauges: dict[str, Gauge], snapshot: dict, processed_at: float) -> None:
    model = snapshot["model"]
    for name in GAUGE_KEYS:
        value = snapshot["metrics"][name]
        metric = gauges[name].labels(model=model)
        if value is None:
            metric.set(float("nan"))
        else:
            metric.set(float(value))
    gauges["ml_batch_processed_timestamp_seconds"].labels(model=model).set(float(processed_at))
    for scenario in SCENARIOS:
        gauges["ml_current_scenario"].labels(model=model, scenario=scenario).set(
            1.0 if scenario == snapshot["scenario"] else 0.0
        )


def render_snapshot(snapshot: dict, processed_at: float, registry: CollectorRegistry | None = None) -> str:
    registry = CollectorRegistry() if registry is None else registry
    gauges = build_gauges(registry)
    publish(gauges, snapshot, processed_at)
    return generate_latest(registry).decode("utf-8")


def serve(host: str, port: int, state_path: Path = SCENARIO_STATE_PATH) -> None:
    registry = CollectorRegistry()
    gauges = build_gauges(registry)
    start_http_server(port, addr=host, registry=registry)
    print(f"exporter http://{host}:{port}/metrics", flush=True)
    current = None
    processed_at = time.time()
    while True:
        scenario = read_scenario(state_path)
        if scenario != current:
            snapshot = scenario_snapshot(scenario)
            processed_at = time.time()
            publish(gauges, snapshot, processed_at)
            current = scenario
            f1 = snapshot["metrics"]["ml_model_f1"]
            print(f"scenario={scenario} f1={f1} at={processed_at:.3f}", flush=True)
        time.sleep(1)


def demo(step_seconds: float, state_path: Path = SCENARIO_STATE_PATH) -> None:
    if step_seconds <= 0:
        raise ValueError("Длительность сценария должна быть положительной")
    for scenario in SCENARIOS:
        write_scenario(scenario, state_path)
        print(f"demo {scenario} for {step_seconds}s", flush=True)
        time.sleep(step_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Экспорт метрик CatBoost Full")
    sub = parser.add_subparsers(dest="command", required=True)
    serve_parser = sub.add_parser("serve")
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)
    set_parser = sub.add_parser("set-scenario")
    set_parser.add_argument("scenario", choices=SCENARIOS)
    show = sub.add_parser("show")
    show.add_argument("--scenario", choices=SCENARIOS)
    demo_parser = sub.add_parser("demo")
    demo_parser.add_argument("--step-seconds", type=float, default=30)
    args = parser.parse_args()
    if args.command == "serve":
        if not SCENARIO_STATE_PATH.is_file():
            write_scenario("reference")
        serve(args.host, args.port)
    elif args.command == "set-scenario":
        write_scenario(args.scenario)
        print(args.scenario)
    elif args.command == "show":
        scenario = args.scenario or read_scenario()
        snapshot = scenario_snapshot(scenario)
        print(json.dumps(snapshot, ensure_ascii=False, indent=2))
    elif args.command == "demo":
        demo(args.step_seconds)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
