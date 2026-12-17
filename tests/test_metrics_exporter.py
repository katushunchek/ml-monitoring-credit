"""Проверки экспортёра. Prometheus и Docker не требуются."""

from __future__ import annotations

from pathlib import Path

import pytest
from prometheus_client import CollectorRegistry, generate_latest

from src.metrics_exporter import build_gauges, publish, read_scenario, render_snapshot, write_scenario
from src.monitoring_data import SCENARIOS, degradation_triggered, scenario_snapshot
from src.schema import PRIMARY_MODEL_NAME

ROOT = Path(__file__).resolve().parents[1]


def _samples(text: str, name: str) -> list[tuple[str, float]]:
    rows = []
    for line in text.splitlines():
        if line.startswith(f"{name}{{") or line.startswith(f"{name} "):
            body, value = line.rsplit(" ", 1)
            rows.append((body, float(value)))
    return rows


def test_reference_matches_saved_quality_and_threshold() -> None:
    metrics = scenario_snapshot("reference")["metrics"]
    assert metrics["ml_model_f1"] == 0.5
    assert metrics["ml_model_reference_f1"] == 0.5
    assert metrics["ml_model_f1_threshold"] == pytest.approx(0.45, abs=1e-12)
    assert metrics["ml_model_accuracy"] == 0.76
    assert metrics["ml_model_precision"] == pytest.approx(0.6666666666666666)
    assert metrics["ml_model_recall"] == 0.4
    assert metrics["ml_batch_size"] == 200
    assert metrics["ml_batch_bad_share"] == 0.3
    assert metrics["ml_age_drift"] is None
    assert metrics["ml_target_drift"] is None
    assert metrics["ml_feature_drift_share"] is None


def test_saved_scenario_f1_is_rechecked_against_predictions() -> None:
    expected = {
        "control": 0.5192307692307693,
        "age_drift": 0.49504950495049505,
        "control_matched": 0.5,
        "target_drift": 0.5934065934065934,
        "combined_drift": 0.5617977528089888,
        "stress_test": 0.16091954,
    }
    for scenario, f1 in expected.items():
        metrics = scenario_snapshot(scenario)["metrics"]
        assert metrics["ml_model_f1"] == pytest.approx(f1, abs=1e-8)
        assert metrics["ml_model_reference_f1"] == 0.5


def test_only_stress_crosses_the_f1_alert() -> None:
    for scenario in SCENARIOS:
        f1 = scenario_snapshot(scenario)["metrics"]["ml_model_f1"]
        assert degradation_triggered(f1) is (scenario == "stress_test")
    assert degradation_triggered(None) is False
    assert degradation_triggered(0.0) is True


def test_drift_and_fairness_follow_saved_reports() -> None:
    age = scenario_snapshot("age_drift")["metrics"]
    assert age["ml_age_drift"] == 1.0
    assert age["ml_target_drift"] == 0.0
    assert age["ml_feature_drift_count"] == 7
    target = scenario_snapshot("target_drift")["metrics"]
    assert target["ml_target_drift"] == 1.0
    assert target["ml_age_drift"] == 0.0
    assert target["ml_prediction_drift"] == 1.0
    assert target["ml_batch_bad_share"] == 0.6
    stress = scenario_snapshot("stress_test")
    assert stress["f1_is_synthetic"] is False
    assert stress["metrics"]["ml_fairness_demographic_parity_difference"] is None
    fairness = scenario_snapshot("reference")["metrics"]
    assert fairness["ml_fairness_demographic_parity_difference"] == pytest.approx(0.05242165242165242)


def test_exposition_keeps_one_f1_series_and_marks_gaps_as_nan() -> None:
    text = render_snapshot(scenario_snapshot("reference"), 1_700_000_000.0)
    f1 = _samples(text, "ml_model_f1")
    assert len(f1) == 1
    assert 'model="catboost_full"' in f1[0][0]
    assert "scenario=" not in f1[0][0]
    assert f1[0][1] == 0.5
    assert math_isnan(_samples(text, "ml_age_drift")[0][1])
    assert "row_id" not in text
    assert "personal_status" not in text
    scenario_rows = _samples(text, "ml_current_scenario")
    assert {name for name in SCENARIOS} <= {row[0].split('scenario="', 1)[1].split('"', 1)[0] for row in scenario_rows}
    active = [row for row in scenario_rows if row[1] == 1.0]
    assert len(active) == 1
    assert 'scenario="reference"' in active[0][0]


def test_next_scenario_replaces_the_previous_sample() -> None:
    registry = CollectorRegistry()
    gauges = build_gauges(registry)
    publish(gauges, scenario_snapshot("control"), 10.0)
    publish(gauges, scenario_snapshot("reference"), 20.0)
    text = generate_latest(registry).decode("utf-8")
    share = _samples(text, "ml_feature_drift_share")
    assert len(share) == 1
    assert math_isnan(share[0][1])
    assert _samples(text, "ml_model_f1")[0][1] == 0.5
    assert _samples(text, "ml_batch_processed_timestamp_seconds")[0][1] == 20.0


def test_scenario_file_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "scenario_state.json"
    write_scenario("combined_drift", path)
    assert read_scenario(path) == "combined_drift"
    with pytest.raises(ValueError):
        write_scenario("not_a_scenario", path)


def test_alert_rule_text_uses_the_reference_ratio() -> None:
    text = (ROOT / "monitoring" / "alert_rules.yml").read_text(encoding="utf-8")
    assert 'ml_model_f1{model="catboost_full"} < ml_model_reference_f1{model="catboost_full"} * 0.9' in text
    assert "for: 15s" in text
    assert "ModelF1Degradation" in text
    assert "AgeDriftDetected" in text
    assert "TargetDriftDetected" in text
    assert "ExporterUnavailable" in text
    assert PRIMARY_MODEL_NAME == "catboost_full"


def math_isnan(value: float) -> bool:
    return value != value
