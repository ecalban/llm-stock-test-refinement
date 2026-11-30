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
from prediction.live import _MODEL_CACHE, daily_model, fetch_intraday, provisional_signal

TZ = ZoneInfo("Europe/Istanbul")


@pytest.fixture(autouse=True)
def clear_model_cache():
    _MODEL_CACHE.clear()
    live._CACHE.clear()
    yield
    _MODEL_CACHE.clear()
    live._CACHE.clear()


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


def test_signal_list_keeps_error_entry_for_one_failing_symbol(monkeypatch):
    monkeypatch.setattr(live, "SYMBOLS", ("THYAO", "ASELS"))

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
    assert rows[1] == {"symbol": "ASELS.IS", "error": "provider unavailable"}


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
