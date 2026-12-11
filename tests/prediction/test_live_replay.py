import csv
from datetime import datetime, time, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx
from fastapi.testclient import TestClient

from app import live_log
from app.api import live, replay
from app.main import create_app
from prediction import live as live_prediction

TZ = ZoneInfo("Europe/Istanbul")


def test_fetch_intraday_day_returns_only_requested_day_bars():
    start = datetime(2026, 12, 2, 10, 0, tzinfo=TZ)
    stamps = [
        int((start - timedelta(days=1)).timestamp()),
        int(start.timestamp()),
        int((start + timedelta(minutes=1)).timestamp()),
    ]
    payload = {"chart": {"result": [{
        "meta": {"symbol": "THYAO.IS", "exchangeTimezoneName": "Europe/Istanbul"},
        "timestamp": stamps,
        "indicators": {"quote": [{
            "open": [99, 100, 101], "high": [100, 102, 104],
            "low": [98, 99, 100], "close": [99.5, 101, 103], "volume": [5, 10, 20],
        }]},
    }], "error": None}}
    client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json=payload)
    ))

    bars = live_prediction.fetch_intraday_day("THYAO", client, "2026-12-02")

    assert len(bars) == 2
    assert bars[0]["as_of"] == start.isoformat()
    assert bars[-1]["close"] == 103
    assert bars[-1]["market_open"] is True
    client.close()


def test_replay_session_trains_before_day_and_builds_cumulative_partial_bars(monkeypatch, prices):
    day = prices.index[-3]
    fitted = []
    captured = []
    model = object()

    def fake_model(history, *, as_of=None):
        fitted.append((history.copy(), as_of))
        return model

    def fake_signal(history, bar, fitted_model, *, runs_dir):
        assert fitted_model is model
        captured.append((history.index.copy(), dict(bar)))
        return {"symbol": bar["symbol"], "as_of": bar["as_of"], "last_price": bar["close"]}

    monkeypatch.setattr(live_prediction, "daily_model", fake_model)
    monkeypatch.setattr(live_prediction, "provisional_signal", fake_signal)
    first = datetime.combine(day.date(), time(10), TZ)
    bars = [
        {"symbol": "THYAO.IS", "open": 104, "high": 106, "low": 103, "close": 105,
         "volume": 30, "as_of": (first + timedelta(minutes=2)).isoformat()},
        {"symbol": "THYAO.IS", "open": 101, "high": 104, "low": 100, "close": 103,
         "volume": 20, "as_of": (first + timedelta(minutes=1)).isoformat()},
        {"symbol": "THYAO.IS", "open": 100, "high": 102, "low": 99, "close": 101,
         "volume": 10, "as_of": first.isoformat()},
    ]

    rows = live_prediction.replay_session(prices, day, bars)

    assert len(fitted) == 1
    assert fitted[0][1] == day
    assert fitted[0][0].index.max() < day
    assert len(rows) == 3
    assert captured[0][1]["open"] == 100
    assert captured[0][1]["high"] == 102
    assert captured[0][1]["low"] == 99
    assert captured[0][1]["volume"] == 10
    assert captured[-1][1]["high"] == 106
    assert captured[-1][1]["low"] == 99
    assert captured[-1][1]["volume"] == 60


def test_daily_log_appends_once_and_prunes_after_thirty_days(tmp_path):
    record = {
        "as_of": "2026-12-02T10:01:00+03:00", "symbol": "THYAO.IS", "last_price": 101.5,
        "prob_buy": 0.4, "prob_hold": 0.3, "prob_sell": 0.3, "action": "buy",
        "provisional": True,
    }
    old = tmp_path / "live_log"
    old.mkdir()
    (old / "2026-11-02.csv").write_text("old", encoding="utf-8")
    (old / "2026-11-03.csv").write_text("recent", encoding="utf-8")

    assert live_log.append_signals(tmp_path, [record], today=datetime(2026, 12, 3).date()) == 1
    assert live_log.append_signals(tmp_path, [record], today=datetime(2026, 12, 3).date()) == 0
    rows = live_log.read_day(tmp_path, "2026-12-02")

    assert rows == [{
        "time": "2026-12-02T10:01:00+03:00", "symbol": "THYAO.IS", "price": 101.5,
        "prob_buy": 0.4, "prob_hold": 0.3, "prob_sell": 0.3, "action": "buy",
        "provisional": True,
    }]
    assert not (old / "2026-11-02.csv").exists()
    assert (old / "2026-11-03.csv").exists()
    with (old / "2026-12-02.csv").open(newline="", encoding="utf-8") as source:
        assert next(csv.reader(source)) == list(live_log.LOG_COLUMNS)


def test_successful_live_refresh_is_written_to_persistent_daily_log(monkeypatch, tmp_path):
    settings = SimpleNamespace(market_data_dir=tmp_path, prediction_runs_dir=tmp_path / "runs")
    monkeypatch.setattr(live, "get_settings", lambda: settings)
    monkeypatch.setattr(live, "_compute_signal", lambda _: {
        "symbol": "THYAO.IS", "as_of": "2026-12-02T10:01:00+03:00", "last_price": 101.5,
        "prob_buy": 0.6, "prob_hold": 0.2, "prob_sell": 0.2, "action": "buy",
        "provisional": True,
    })
    live._CACHE.clear()

    result = live._cached_signal("THYAO", force=True)

    rows = live_log.read_day(tmp_path, "2026-12-02")
    assert result["stale"] is False
    assert len(rows) == 1
    assert rows[0]["symbol"] == "THYAO.IS"
    assert rows[0]["price"] == 101.5
    assert rows[0]["provisional"] is True


def test_replay_api_generates_missing_log_and_lists_day(monkeypatch, tmp_path):
    settings = SimpleNamespace(
        market_data_dir=tmp_path, prediction_runs_dir=tmp_path / "runs", bootstrap_market_data=False,
    )
    monkeypatch.setattr(replay, "get_settings", lambda: settings)
    monkeypatch.setattr(live, "get_settings", lambda: settings)
    monkeypatch.setattr(replay, "SYMBOLS", ("THYAO",))

    def build(day, symbols):
        assert symbols == ["THYAO"]
        live_log.append_signals(tmp_path, [{
            "time": f"{day.isoformat()}T10:00:00+03:00", "symbol": "THYAO.IS", "price": 101.0,
            "prob_buy": 0.6, "prob_hold": 0.2, "prob_sell": 0.2, "action": "buy",
            "provisional": True,
        }])
        return [], []

    monkeypatch.setattr(replay, "_build_replay", build)
    with TestClient(create_app()) as client:
        response = client.get("/api/live/replay?date=2026-12-02")
        days = client.get("/api/live/replay/days")

    assert response.status_code == 200
    assert response.json()["date"] == "2026-12-02"
    assert response.json()["records"][0]["price"] == 101.0
    assert response.json()["records"][0]["provisional"] is True
    assert days.json() == ["2026-12-02"]
