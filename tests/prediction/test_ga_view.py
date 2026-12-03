import csv

from fastapi.testclient import TestClient

from app.api import research
from app.main import create_app


CSV_COLUMNS = [
    "started_at", "target", "seed", "generations", "population", "mutants_total",
    "ga_tests", "ga_killed", "ga_score_inprocess", "evaluations", "ga_seconds",
    "merge_file", "llm_score", "llm_ga_score", "error",
]


def test_saved_results_returns_empty_ga_list_when_file_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(research, "RESULTS_DIR", tmp_path)

    with TestClient(create_app()) as client:
        response = client.get("/api/research/results")

    assert response.status_code == 200
    assert response.json() == {"summary": [], "experiments": [], "ga": []}


def test_saved_results_reads_ga_metrics_and_error_rows(monkeypatch, tmp_path):
    with (tmp_path / "ga.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerow({
            "started_at": "2026-12-03T10:00:00+00:00",
            "target": "prediction/indicators.py",
            "ga_tests": 12,
            "ga_score_inprocess": 0.75,
            "ga_seconds": 8.5,
            "llm_score": "",
            "llm_ga_score": "",
            "error": "",
        })
        writer.writerow({
            "started_at": "2026-12-03T10:05:00+00:00",
            "target": "prediction/signals.py",
            "ga_tests": 3,
            "ga_score_inprocess": 0.2,
            "ga_seconds": 2.0,
            "error": "mutation command failed",
        })
    monkeypatch.setattr(research, "RESULTS_DIR", tmp_path)

    with TestClient(create_app()) as client:
        response = client.get("/api/research/results")

    rows = response.json()["ga"]
    assert rows[0]["target"] == "prediction/indicators.py"
    assert rows[0]["ga_tests"] == "12"
    assert rows[0]["ga_score_inprocess"] == "0.75"
    assert rows[0]["llm_score"] == ""
    assert rows[0]["llm_ga_score"] == ""
    assert rows[1]["error"] == "mutation command failed"
