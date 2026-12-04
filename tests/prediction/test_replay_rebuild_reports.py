from datetime import date
from types import SimpleNamespace

from app.api import replay


def test_historical_rebuild_does_not_scan_live_evaluation_reports(monkeypatch, tmp_path):
    live_reports = tmp_path / "runs"
    live_reports.mkdir()
    report = live_reports / "evaluation.json"
    report.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(replay, "get_settings", lambda: SimpleNamespace(
        market_data_dir=tmp_path, prediction_runs_dir=live_reports,
    ))
    monkeypatch.setattr(replay, "load_prices", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(replay, "fetch_intraday_day", lambda *_args: [{}])
    day = date(2026, 12, 2)
    record = {"symbol": "THYAO.IS", "as_of": "2026-12-02T10:00:00+03:00",
              "last_price": 100, "action": "hold", "provisional": True}
    temporary = []

    def generate(prices, session_date, bars, *, runs_dir):
        assert session_date == day
        assert runs_dir.is_dir() and not list(runs_dir.iterdir())
        temporary.append(runs_dir)
        return [record]

    monkeypatch.setattr(replay, "replay_session", generate)
    records, failures = replay._build_replay(day, ["THYAO"])

    assert records == [record] and failures == []
    assert report.is_file() and not temporary[0].exists()
    assert (tmp_path / "live_log" / f"{day}.csv").is_file()
