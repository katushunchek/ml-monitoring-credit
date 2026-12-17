"""Снимает реальные ответы Prometheus и проводит алерт через четыре состояния.

Скрипт не подменяет ответы. Если переход не случился за отведённое время,
он записывает последний ответ и завершается с ошибкой.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.metrics_exporter import write_scenario
from src.monitoring_data import scenario_snapshot
from src.paths import REPORTS_MONITORING
from src.plot_monitoring import main as plot_main

EXPORTER = "http://127.0.0.1:8000"
PROMETHEUS = "http://127.0.0.1:9090"
ALERTS = ("ModelF1Degradation", "AgeDriftDetected", "TargetDriftDetected", "ExporterUnavailable")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def fetch(url: str, timeout: float = 10) -> bytes:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        body = error.read()
        raise RuntimeError(f"{url} вернул {error.code}: {body[:500]!r}") from error


def fetch_json(url: str) -> tuple[dict, bytes]:
    body = fetch(url)
    return json.loads(body.decode("utf-8")), body


def save_bytes(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)


def query(expression: str) -> dict:
    url = PROMETHEUS + "/api/v1/query?" + urllib.parse.urlencode({"query": expression})
    payload, _body = fetch_json(url)
    if payload.get("status") != "success":
        raise RuntimeError(f"Запрос не выполнен: {expression}: {payload}")
    return payload


def query_value(expression: str) -> float | None:
    result = query(expression)["data"]["result"]
    if not result:
        return None
    return float(result[0]["value"][1])


def rule_states(payload: dict) -> dict[str, str]:
    found = {}
    for group in payload["data"]["groups"]:
        for rule in group["rules"]:
            if rule.get("name") in ALERTS:
                found[rule["name"]] = rule.get("state", "")
    return found


def sample_row(scenario: str, phase: str) -> dict:
    rules, _body = fetch_json(PROMETHEUS + "/api/v1/rules")
    states = rule_states(rules)
    f1 = query_value('ml_model_f1{model="catboost_full"}')
    return {
        "observed_at": now_iso(),
        "scenario": scenario,
        "phase": phase,
        "ml_model_f1": f1,
        "model_f1_state": states.get("ModelF1Degradation"),
        "age_drift_state": states.get("AgeDriftDetected"),
        "target_drift_state": states.get("TargetDriftDetected"),
        "exporter_unavailable_state": states.get("ExporterUnavailable"),
    }


def wait_for(scenario: str, phase: str, predicate, timeout: float, rows: list[dict]) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = sample_row(scenario, phase)
        rows.append(last)
        rules, _body = fetch_json(PROMETHEUS + "/api/v1/rules")
        if predicate(last, rules):
            return rules
        time.sleep(2)
    raise TimeoutError(f"{phase}: состояние не достигнуто за {timeout:.0f} с. Последняя строка: {last}")


def wait_f1(scenario: str, timeout: float, rows: list[dict]) -> dict:
    expected = scenario_snapshot(scenario)["metrics"]["ml_model_f1"]

    def ready(row, _rules):
        value = row["ml_model_f1"]
        return value is not None and abs(value - expected) < 1e-5

    wait_for(scenario, f"measure-{scenario}", ready, timeout, rows)
    return query('ml_model_f1{model="catboost_full"}')


def state_is(name: str, expected: str):
    def check(_row, rules):
        return rule_states(rules).get(name) == expected

    return check


def main() -> None:
    REPORTS_MONITORING.mkdir(parents=True, exist_ok=True)
    started = now_iso()
    rows: list[dict] = []
    summary: dict = {"started_at": started, "ok": False}
    try:
        ready = fetch(PROMETHEUS + "/-/ready").decode("utf-8")
        summary["prometheus_ready"] = ready.strip()
        metrics_body = fetch(EXPORTER + "/metrics")
        save_bytes(REPORTS_MONITORING / "exporter_metrics.txt", metrics_body)
        buildinfo, build_body = fetch_json(PROMETHEUS + "/api/v1/status/buildinfo")
        digest = subprocess.check_output(
            ["docker", "image", "inspect", "prom/prometheus:v3.17.0", "--format", "{{index .RepoDigests 0}}"],
            text=True,
        ).strip()
        version = {
            "image": "prom/prometheus:v3.17.0",
            "repo_digest": digest,
            "buildinfo_raw": build_body.decode("utf-8"),
            "buildinfo": buildinfo,
        }
        (REPORTS_MONITORING / "prometheus_version.json").write_text(
            json.dumps(version, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        deadline = time.time() + 40
        active = []
        targets_body = b""
        while time.time() < deadline:
            _targets, targets_body = fetch_json(PROMETHEUS + "/api/v1/targets")
            active = [
                item
                for item in _targets["data"]["activeTargets"]
                if item.get("labels", {}).get("job") == "ml-monitoring" and item.get("health") == "up"
            ]
            if active:
                break
            time.sleep(2)
        save_bytes(REPORTS_MONITORING / "prometheus_targets.json", targets_body)
        if not active:
            raise RuntimeError("Цель ml-monitoring не перешла в up за 40 с")
        summary["target_health"] = active[0]["health"]
        summary["target_url"] = active[0].get("scrapeUrl")

        write_scenario("reference")
        reference_rules = wait_for("reference", "inactive-before", state_is("ModelF1Degradation", "inactive"), 40, rows)
        _rules_payload, rules_body = fetch_json(PROMETHEUS + "/api/v1/rules")
        save_bytes(REPORTS_MONITORING / "alert_inactive_before.json", rules_body)
        save_bytes(REPORTS_MONITORING / "prometheus_rules.json", rules_body)
        summary["inactive_before_at"] = rows[-1]["observed_at"]
        summary["inactive_before_state"] = rule_states(reference_rules)

        threshold = query("ml_model_reference_f1 * 0.9")
        threshold_value = float(threshold["data"]["result"][0]["value"][1])
        if abs(threshold_value - 0.45) > 1e-9:
            raise RuntimeError(f"Порог Prometheus равен {threshold_value}, ожидалось 0.45")
        summary["threshold"] = threshold_value

        scenario_queries = []
        reference_query = query('ml_model_f1{model="catboost_full"}')
        scenario_queries.append({"scenario": "reference", "observed_at": now_iso(), "response": reference_query})

        write_scenario("stress_test")
        wait_for("stress_test", "pending", state_is("ModelF1Degradation", "pending"), 30, rows)
        _pending, pending_body = fetch_json(PROMETHEUS + "/api/v1/rules")
        save_bytes(REPORTS_MONITORING / "alert_pending.json", pending_body)
        summary["pending_at"] = rows[-1]["observed_at"]
        wait_for("stress_test", "firing", state_is("ModelF1Degradation", "firing"), 30, rows)
        _firing, firing_body = fetch_json(PROMETHEUS + "/api/v1/rules")
        save_bytes(REPORTS_MONITORING / "alert_firing.json", firing_body)
        summary["firing_at"] = rows[-1]["observed_at"]
        stress_metrics = fetch(EXPORTER + "/metrics")
        save_bytes(REPORTS_MONITORING / "exporter_metrics_stress.txt", stress_metrics)
        scenario_queries.append(
            {"scenario": "stress_test", "observed_at": now_iso(), "response": query('ml_model_f1{model="catboost_full"}')}
        )

        write_scenario("reference")
        wait_for("reference", "recovered", state_is("ModelF1Degradation", "inactive"), 30, rows)
        _recovered, recovered_body = fetch_json(PROMETHEUS + "/api/v1/rules")
        save_bytes(REPORTS_MONITORING / "alert_recovered.json", recovered_body)
        summary["recovered_at"] = rows[-1]["observed_at"]

        write_scenario("age_drift")
        wait_for("age_drift", "age-firing", state_is("AgeDriftDetected", "firing"), 40, rows)
        age_rules, age_body = fetch_json(PROMETHEUS + "/api/v1/rules")
        save_bytes(REPORTS_MONITORING / "alert_age_drift_firing.json", age_body)
        if rule_states(age_rules).get("ModelF1Degradation") != "inactive":
            raise RuntimeError("На age_drift алерт F1 не остался inactive")
        summary["age_drift_firing_at"] = rows[-1]["observed_at"]
        scenario_queries.append(
            {"scenario": "age_drift", "observed_at": now_iso(), "response": query('ml_model_f1{model="catboost_full"}')}
        )

        write_scenario("target_drift")
        wait_for("target_drift", "target-firing", state_is("TargetDriftDetected", "firing"), 40, rows)
        target_rules, target_body = fetch_json(PROMETHEUS + "/api/v1/rules")
        save_bytes(REPORTS_MONITORING / "alert_target_drift_firing.json", target_body)
        states = rule_states(target_rules)
        if states.get("AgeDriftDetected") != "inactive":
            raise RuntimeError(f"На target_drift дрифт возраста не погас: {states}")
        if states.get("ModelF1Degradation") != "inactive":
            raise RuntimeError("На target_drift алерт F1 не остался inactive")
        summary["target_drift_firing_at"] = rows[-1]["observed_at"]
        scenario_queries.append(
            {"scenario": "target_drift", "observed_at": now_iso(), "response": query('ml_model_f1{model="catboost_full"}')}
        )

        for scenario in ("control", "control_matched", "combined_drift"):
            write_scenario(scenario)
            scenario_queries.append(
                {"scenario": scenario, "observed_at": now_iso(), "response": wait_f1(scenario, 25, rows)}
            )

        write_scenario("reference")

        def settled(row, rules):
            states = rule_states(rules)
            alerts_clear = all(states.get(name) == "inactive" for name in ALERTS)
            value = row["ml_model_f1"]
            return alerts_clear and value is not None and abs(value - 0.5) < 1e-6

        wait_for("reference", "final-reference", settled, 40, rows)
        final_metrics = fetch(EXPORTER + "/metrics")
        save_bytes(REPORTS_MONITORING / "exporter_metrics.txt", final_metrics)
        end = time.time()
        start_epoch = datetime.fromisoformat(rows[0]["observed_at"]).timestamp()
        range_url = PROMETHEUS + "/api/v1/query_range?" + urllib.parse.urlencode(
            {"query": "ml_model_f1", "start": f"{start_epoch:.3f}", "end": f"{end:.3f}", "step": "5"}
        )
        f1_range, _range_body = fetch_json(range_url)
        results = {
            "threshold_query": threshold,
            "scenario_f1": scenario_queries,
            "range_ml_model_f1": f1_range,
            "age_drift_on_reference": query('ml_age_drift{model="catboost_full"}'),
        }
        (REPORTS_MONITORING / "prometheus_query_results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        summary["scenario_f1"] = {
            item["scenario"]: float(item["response"]["data"]["result"][0]["value"][1]) for item in scenario_queries
        }
        summary["finished_at"] = now_iso()
        summary["ok"] = True
        summary["final_scenario"] = "reference"
    except Exception as error:
        summary["ok"] = False
        summary["error"] = f"{type(error).__name__}: {error}"
        summary["finished_at"] = now_iso()
        raise
    finally:
        if rows:
            pd.DataFrame(rows).to_csv(
                REPORTS_MONITORING / "monitoring_timeline.csv",
                index=False,
                encoding="utf-8-sig",
                lineterminator="\n",
            )
        (REPORTS_MONITORING / "integration_test_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if summary.get("ok") and (REPORTS_MONITORING / "monitoring_timeline.csv").is_file():
            plot_main()


if __name__ == "__main__":
    main()
