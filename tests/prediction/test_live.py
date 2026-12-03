from datetime import datetime, time, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api import live
from app.main import app
from prediction.features import build_features
from prediction.live import (
    _MODEL_CACHE, daily_model, fetch_intraday, market_is_open, next_market_open,
    provisional_signal,
)

TZ = ZoneInfo("Europe/Istanbul")


@pytest.fixture(autouse=True)
def clear_model_cache():
    _MODEL_CACHE.clear()
    live._CACHE.clear()
    live._LAST_SUCCESSFUL_REFRESH = None
    yield
    _MODEL_CACHE.clear()
    live._CACHE.clear()
    live._LAST_SUCCESSFUL_REFRESH = None


def test_fetch_intraday_aggregates_today_minute_bars(monkeypatch):
    first = datetime.combine(datetime.now(TZ).date(), time(10), TZ)
    stamps = [int((first + timedelta(minutes=i)).timestamp()) for i in range(3)]
    payload = {"chart": {"result": [{
        "meta": {"symbol": "THYAO.IS", "exchangeTimezoneName": "Europe/Istanbul"},
        "timestamp": stamps,
        "indicators": {"quote": [{
            "open": [100, 102, 101], "high": [103, 104, 102],
            "low": [99, 101, 100], "close": [102, 101, 101.5], "volume": [10, 20, 30],
        }]},
    }], "error": None}}
    client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json=payload)
    ))
    monkeypatch.setattr("prediction.live.market_is_open", lambda: True)

    bar = fetch_intraday("THYAO", client)

    assert bar["open"] == 100
    assert bar["high"] == 104
    assert bar["low"] == 99
    assert bar["close"] == 101.5
    assert bar["volume"] == 60
    assert bar["as_of"] == (first + timedelta(minutes=2)).isoformat()
    assert bar["market_open"] is True
    client.close()


class RecordingModel:
    def predict_proba(self, features):
        self.features = features.copy()
        return pd.DataFrame([[0.2, 0.3, 0.5]], index=features.index,
                            columns=["buy", "hold", "sell"])


def _bar(day, *, close=123, market_open=True):
    stamp = pd.Timestamp(day).tz_localize(TZ) + pd.Timedelta(hours=12)
    return {"symbol": "THYAO.IS", "as_of": stamp.isoformat(), "open": 120,
            "high": 124, "low": 119, "close": close, "volume": 100,
            "market_open": market_open}


def test_daily_model_fits_and_caches_labelled_history(prices):
    model = daily_model(prices)

    assert model is daily_model(prices)
    assert model.predict_proba(build_features(prices).dropna().iloc[[-1]]).shape == (1, 3)


def test_provisional_signal_appends_today_and_marks_open_signal_provisional(prices):
    prices["symbol"] = "THYAO.IS"
    today = prices.index[-1] + pd.Timedelta(days=1)
    model = RecordingModel()

    result = provisional_signal(prices, _bar(today), model)

    assert model.features.index[-1] == today
    assert len(model.features) == 1
    assert model.features.return_1.iloc[-1] == pytest.approx(123 / prices.close.iloc[-1] - 1)
    assert result["action"] == "sell"
    assert result["provisional"] is True
    assert result["change_pct"] == pytest.approx(123 / prices.close.iloc[-1] - 1)
    assert result["model_accuracy"] is None
    assert result["majority_accuracy"] is None


def test_provisional_signal_replaces_existing_today_row_and_finalizes_after_close(prices):
    prices["symbol"] = "THYAO.IS"
    today = prices.index[-1]
    previous_close = prices.close.iloc[-2]
    prices.loc[today, ["open", "high", "low", "close", "adj_close", "volume"]] = [
        110, 115, 109, 112, 112, 50,
    ]
    model = RecordingModel()

    result = provisional_signal(prices, _bar(today, market_open=False), model)

    assert model.features.index[-1] == today
    assert len(model.features) == 1
    assert model.features.return_1.iloc[-1] == pytest.approx(123 / previous_close - 1)
    assert result["provisional"] is False


def test_signal_list_keeps_a_signal_row_for_one_failing_symbol(monkeypatch, tmp_path):
    monkeypatch.setattr(live, "SYMBOLS", ("THYAO", "ASELS"))
    monkeypatch.setattr(live, "get_settings", lambda: SimpleNamespace(
        market_data_dir=tmp_path, prediction_runs_dir=tmp_path / "runs",
        bootstrap_market_data=False,
    ))

    def compute(symbol):
        if symbol == "ASELS":
            raise RuntimeError("provider unavailable")
        return {"symbol": "THYAO.IS", "action": "hold"}

    monkeypatch.setattr(live, "_compute_signal", compute)
    with TestClient(app) as client:
        response = client.get("/api/live/signals")

    assert response.status_code == 200
    rows = response.json()
    assert rows[0]["action"] == "hold"
    assert rows[1]["symbol"] == "ASELS.IS"
    assert rows[1]["action"] == "hold"
    assert rows[1]["stale"] is True
    assert rows[1]["message"]
    assert "error" not in rows[1]


def test_stale_success_is_persisted_and_reused_after_cache_loss(monkeypatch, tmp_path):
    monkeypatch.setattr(live, "get_settings", lambda: SimpleNamespace(
        market_data_dir=tmp_path, prediction_runs_dir=tmp_path / "runs",
        bootstrap_market_data=False,
    ))
    monkeypatch.setattr(live, "_compute_signal", lambda _: {
        "symbol": "THYAO.IS", "as_of": "2026-12-02T18:10:00+03:00", "last_price": 120.0,
        "action": "buy", "provisional": False,
    })

    first = live._cached_signal("THYAO", force=True)
    live._CACHE.clear()
    monkeypatch.setattr(live, "_compute_signal", lambda _: (_ for _ in ()).throw(OSError("offline")))

    stale = live._cached_signal("THYAO", force=True)

    assert first["stale"] is False
    assert stale["action"] == "buy"
    assert stale["last_price"] == 120.0
    assert stale["stale"] is True
    assert stale["as_of"] == first["as_of"]


def test_daily_close_is_used_when_no_live_signal_has_been_saved(monkeypatch, tmp_path, prices):
    prices["symbol"] = "THYAO.IS"
    prices.to_csv(tmp_path / "THYAO.csv", index_label="date")
    monkeypatch.setattr(live, "get_settings", lambda: SimpleNamespace(
        market_data_dir=tmp_path, prediction_runs_dir=tmp_path / "runs",
    ))
    monkeypatch.setattr(live, "_compute_signal", lambda _: (_ for _ in ()).throw(OSError("offline")))

    result = live._cached_signal("THYAO", force=True)

    assert result["last_price"] == pytest.approx(prices.close.iloc[-1])
    assert result["action"] in {"buy", "hold", "sell"}
    assert result["provisional"] is False
    assert result["stale"] is True
    assert "kapanış" in result["message"]


def test_market_calendar_skips_weekends_and_new_year_holiday():
    friday_evening = datetime(2026, 12, 18, 18, 11, tzinfo=TZ)
    new_year_noon = datetime(2027, 1, 1, 12, 0, tzinfo=TZ)

    assert market_is_open(datetime(2026, 12, 18, 12, 0, tzinfo=TZ)) is True
    assert market_is_open(new_year_noon) is False
    assert next_market_open(friday_evening) == datetime(2026, 12, 21, 10, 0, tzinfo=TZ)
    assert next_market_open(new_year_noon) == datetime(2027, 1, 4, 10, 0, tzinfo=TZ)


def test_status_endpoint_reports_calendar_and_saved_refresh(monkeypatch, tmp_path):
    monkeypatch.setattr(live, "get_settings", lambda: SimpleNamespace(
        market_data_dir=tmp_path, prediction_runs_dir=tmp_path / "runs",
        bootstrap_market_data=False,
    ))
    monkeypatch.setattr(live, "market_is_open", lambda: False)
    monkeypatch.setattr(live, "next_market_open", lambda: datetime(2026, 12, 21, 10, 0, tzinfo=TZ))
    live._persist_signal("THYAO", {"symbol": "THYAO.IS", "action": "hold"},
                         refreshed_at="2026-12-18T14:32:00+03:00")

    with TestClient(app) as client:
        response = client.get("/api/live/status")

    assert response.status_code == 200
    assert response.json() == {
        "market_open": False,
        "next_session_open": "2026-12-21T10:00:00+03:00",
        "last_final_close": None,
        "last_successful_refresh": "2026-12-18T14:32:00+03:00",
    }


def test_closed_market_uses_latest_final_daily_bar(tmp_path, prices, monkeypatch):
    prices["symbol"] = "THYAO.IS"
    prices.to_csv(tmp_path / "THYAO.csv", index_label="date")
    monkeypatch.setattr(live, "get_settings", lambda: SimpleNamespace(
        market_data_dir=tmp_path, prediction_runs_dir=tmp_path / "runs",
    ))
    monkeypatch.setattr(live, "market_is_open", lambda: False)

    def no_intraday(*_):
        raise ValueError("No complete one-minute bars for THYAO.IS today")

    monkeypatch.setattr(live, "fetch_intraday", no_intraday)

    result = live._compute_signal("THYAO")

    assert result["provisional"] is False
    assert result["last_price"] == pytest.approx(prices.close.iloc[-1])
    assert result["as_of"].startswith(prices.index[-1].date().isoformat())
