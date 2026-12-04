import json
from datetime import datetime, timezone

import pandas as pd

from app import market_data


def write_prices(path, symbol="THYAO.IS"):
    dates = pd.date_range("2026-11-27", periods=5, freq="B")
    frame = pd.DataFrame({
        "date": dates, "open": [100, 101, 102, 103, 104],
        "high": [102, 103, 104, 105, 106], "low": [99, 100, 101, 102, 103],
        "close": [101, 102, 103, 104, 105], "adj_close": [101, 102, 103, 104, 105],
        "volume": [1000] * 5, "symbol": [symbol] * 5,
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    path.with_suffix(".source.json").write_text(json.dumps({
        "symbol": symbol,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }), encoding="utf-8")


def test_stock_history_download_is_limited_to_catalog_and_cached(tmp_path, monkeypatch):
    calls = []

    def download(symbol, *, period, output_dir):
        calls.append((symbol, period))
        write_prices(output_dir / f"{symbol}.csv", symbol=f"{symbol}.IS")

    monkeypatch.setattr(market_data, "download_prices", download)
    frame, source = market_data.ensure_stock_history(tmp_path, "THYAO.IS")

    assert calls == [("THYAO", "5y")]
    assert len(frame) == 5
    assert source["stale"] is False
    try:
        market_data.ensure_stock_history(tmp_path, "NOTBIST")
    except ValueError as exc:
        assert "BIST 30" in str(exc)
    else:
        raise AssertionError("unsupported ticker was accepted")


def test_quote_failure_uses_local_daily_close_and_marks_it_stale(tmp_path, monkeypatch):
    write_prices(tmp_path / "THYAO.csv")
    market_data.clear_quote_cache()

    def fail(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr(market_data, "fetch_intraday", fail)
    result = market_data.current_quote(tmp_path, "THYAO", force=True)

    assert result["price"] == 105
    assert result["stale"] is True
    assert result["source"] == "Yerel günlük CSV"
    assert result["data_as_of"] == "2026-12-03"
    market_data.clear_quote_cache()


def test_market_chart_history_is_saved_with_source_metadata(tmp_path, monkeypatch):
    payload = {
        "chart": {"result": [{
            "meta": {"symbol": "USDTRY=X", "exchangeTimezoneName": "Europe/Istanbul"},
            "timestamp": [1795737600, 1795824000],
            "indicators": {"quote": [{"close": [42.1, 42.3]}]},
        }], "error": None}
    }

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return json.dumps(payload).encode()

    monkeypatch.setattr(market_data.urllib.request, "urlopen", lambda *_a, **_k: Response())
    path = tmp_path / "usdtry.csv"
    metadata = market_data._download_market_series("USDTRY=X", path)

    assert pd.read_csv(path)["close"].tolist() == [42.1, 42.3]
    assert metadata["symbol"] == "USDTRY=X"
    assert path.with_suffix(".source.json").is_file()



def test_recent_sessions_fill_prior_gap_and_keep_partial_bar_out_of_csv(tmp_path, monkeypatch):
    from datetime import date
    from zoneinfo import ZoneInfo

    path = tmp_path / "THYAO.csv"
    write_prices(path)
    prices = market_data.load_prices(path).iloc[:-1]
    session = date(2026, 12, 3)
    minute = {"open": 104, "high": 106, "low": 103, "close": 105, "volume": 200}
    partial = {"date": "2026-12-04", **minute, "market_open": True}
    requested = []

    def completed(ticker, day):
        requested.append((ticker, day))
        return (minute, {**minute, "close": 106, "volume": 300})

    monkeypatch.setattr(market_data, "_completed_minutes", completed)
    now = datetime(2026, 12, 4, 12, tzinfo=ZoneInfo("Europe/Istanbul"))
    updated, warning = market_data.extend_with_recent_sessions("THYAO", prices, {"bar": partial}, now=now)

    assert warning is None
    assert requested == [("THYAO.IS", session)]
    assert updated.loc["2026-12-03", "volume"] == 500
    assert updated.loc["2026-12-04", "close"] == 105
    assert market_data.load_prices(path).index[-1] == pd.Timestamp(session)

    def unavailable(*args):
        raise OSError("offline")

    monkeypatch.setattr(market_data, "_completed_minutes", unavailable)
    unchanged, warning = market_data.extend_with_recent_sessions("THYAO", prices, {"bar": partial}, now=now)
    assert "03.12.2026" in warning
    pd.testing.assert_frame_equal(unchanged, prices)
