from datetime import datetime, timezone
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api import live, research
from app.main import create_app
from app import startup


def test_static_frontend_and_spa_routes_keep_api_and_docs_available(tmp_path):
    (tmp_path / "index.html").write_text("<html>frontend shell</html>", encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "app.js").write_text("export {};", encoding="utf-8")
    application = create_app(static_dir=tmp_path)

    with TestClient(application) as client:
        assert client.get("/").text == "<html>frontend shell</html>"
        assert client.get("/live").text == "<html>frontend shell</html>"
        assert "export {}" in client.get("/assets/app.js").text
        assert client.get("/health").json() == {"status": "ok"}
        assert "swagger-ui" in client.get("/docs").text
        assert client.get("/api/unknown").status_code == 404


def test_bootstrap_logs_download_failures_and_continues(monkeypatch, tmp_path):
    attempts = []
    evaluations = []

    def failed_download(symbol, *, output_dir):
        attempts.append((symbol, output_dir))
        raise OSError("provider unavailable")

    monkeypatch.setattr(startup, "download_prices", failed_download)
    monkeypatch.setattr(startup, "refresh_evaluation_reports",
                        lambda data_dir, runs_dir: evaluations.append((data_dir, runs_dir)))

    startup.bootstrap_data(tmp_path / "data", tmp_path / "runs",
                            now=datetime(2026, 12, 1, tzinfo=timezone.utc))

    assert [symbol for symbol, _ in attempts] == ["THYAO", "ASELS", "TUPRS", "BIMAS", "AKBNK", "XU100"]
    assert all(directory == tmp_path / "data" for _, directory in attempts)
    assert evaluations == [(tmp_path / "data", tmp_path / "runs")]


def test_lifespan_survives_bootstrap_exception(monkeypatch, tmp_path):
    def fail(*_args, **_kwargs):
        raise OSError("market data unavailable")

    monkeypatch.setattr(live, "get_settings", lambda: SimpleNamespace(
        bootstrap_market_data=True, market_data_dir=tmp_path / "data",
        prediction_runs_dir=tmp_path / "runs",
    ))
    monkeypatch.setattr(live, "bootstrap_data", fail)

    with TestClient(create_app(static_dir=tmp_path)) as client:
        assert client.get("/health").status_code == 200


def test_saved_experiment_results_are_read_only(monkeypatch, tmp_path):
    (tmp_path / "summary.csv").write_text(
        "target,fmt,n,start_mean,final_mean,gain_mean,gain_std,rounds_mean,tokens_mean\n"
        "prediction/signals.py,score,2,0.6,0.75,0.15,0.1,2,3000\n",
        encoding="utf-8",
    )
    (tmp_path / "experiments.csv").write_text(
        "run_id,started_at,target,provider,model,fmt,repeat,round,tests_generated,tests_valid,"
        "mutants_total,mutants_survived,score,prompt_tokens,completion_tokens,llm_seconds,error\n"
        "run-1,2026-11-23T19:13:14+00:00,prediction/signals.py,openai,gpt-4o-mini,score,1,0,10,7,36,10,0.72,508,721,11.6,\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(research, "RESULTS_DIR", tmp_path)

    with TestClient(create_app()) as client:
        response = client.get("/api/research/results")
        assert response.status_code == 200
        assert response.json()["summary"][0]["fmt"] == "score"
        assert response.json()["experiments"][0]["run_id"] == "run-1"
        assert client.post("/api/research/results").status_code == 405
