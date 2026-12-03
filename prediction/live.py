"""Intraday bars and provisional three-class signals for BIST stocks."""

from datetime import date, datetime, time, timedelta
import json
from pathlib import Path
import threading
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from prediction.data import normalize_symbol, validate_prices
from prediction.features import build_class_target, build_features
from prediction.model import SignalModel

TZ = ZoneInfo("Europe/Istanbul")
SESSION_OPEN = time(10)
SESSION_CLOSE = time(18, 10)
# BIST lists 2026 closures through October; the official 2027 holiday list has
# New Year's Day on January 1. See Borsa Istanbul and DHMI public calendars.
BIST_HOLIDAYS = frozenset({date(2027, 1, 1)})
_MODEL_CACHE = {}
_MODEL_LOCK = threading.Lock()


def is_trading_day(day):
    """Return whether a date is a regular BIST trading day in the supported calendar."""
    return day.weekday() < 5 and day not in BIST_HOLIDAYS


def market_is_open(now=None):
    now = now or datetime.now(TZ)
    local = now.replace(tzinfo=TZ) if now.tzinfo is None else now.astimezone(TZ)
    return is_trading_day(local.date()) and SESSION_OPEN <= local.time().replace(tzinfo=None) <= SESSION_CLOSE


def next_market_open(now=None):
    """Return the next regular session opening in Europe/Istanbul time."""
    now = now or datetime.now(TZ)
    local = now.replace(tzinfo=TZ) if now.tzinfo is None else now.astimezone(TZ)
    day = local.date()
    if local.time().replace(tzinfo=None) >= SESSION_OPEN:
        day += timedelta(days=1)
    while not is_trading_day(day):
        day += timedelta(days=1)
    return datetime.combine(day, SESSION_OPEN, TZ)


def fetch_intraday(symbol, client):
    """Fetch today's one-minute Yahoo bars and aggregate a partial daily bar."""
    ticker = normalize_symbol(symbol)
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=1d&interval=1m"
    response = client.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    response.raise_for_status()
    chart = response.json()["chart"]
    if chart.get("error") or not chart.get("result"):
        raise ValueError(f"No Yahoo intraday data for {ticker}: {chart.get('error')}")
    result = chart["result"][0]
    if result["meta"].get("symbol", "").upper() != ticker:
        raise ValueError("market-data symbol mismatch")
    tz = ZoneInfo(result["meta"].get("exchangeTimezoneName", "Europe/Istanbul"))
    today = datetime.now(tz).date()
    quote = result["indicators"]["quote"][0]
    bars = []
    for index, stamp in enumerate(result.get("timestamp", [])):
        moment = datetime.fromtimestamp(stamp, tz)
        if moment.date() != today:
            continue
        values = [quote[name][index] for name in ("open", "high", "low", "close", "volume")]
        if any(value is None or not np.isfinite(value) for value in values):
            continue
        bars.append((moment, *map(float, values)))
    if not bars:
        raise ValueError(f"No complete one-minute bars for {ticker} today")
    return {
        "symbol": ticker,
        "date": today.isoformat(),
        "open": bars[0][1],
        "high": max(bar[2] for bar in bars),
        "low": min(bar[3] for bar in bars),
        "close": bars[-1][4],
        "volume": int(sum(bar[5] for bar in bars)),
        "as_of": bars[-1][0].isoformat(),
        "market_open": market_is_open(),
    }


def daily_model(prices, *, as_of=None):
    """Fit or return a model cached for the live or requested historical day."""
    data = validate_prices(prices)
    ticker = normalize_symbol(data.symbol.iloc[0]) if "symbol" in data else "UNKNOWN.IS"
    today = pd.Timestamp(as_of).date() if as_of is not None else datetime.now(TZ).date()
    signature = (len(data), data.index[-1], float(data.close.iloc[-1]))
    key = (ticker, today, signature)
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
    history = data.loc[data.index.date < today]
    features = build_features(history)
    labels = build_class_target(history)
    valid = features.notna().all(axis=1) & labels.notna()
    model = SignalModel().fit(features.loc[valid], labels.loc[valid])
    with _MODEL_LOCK:
        return _MODEL_CACHE.setdefault(key, model)


def fetch_intraday_day(symbol, client, session_date):
    """Fetch one-minute bars for a historical day within Yahoo's recent-data window."""
    ticker = normalize_symbol(symbol)
    requested = pd.Timestamp(session_date).date()
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=7d&interval=1m"
    response = client.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    response.raise_for_status()
    chart = response.json()["chart"]
    if chart.get("error") or not chart.get("result"):
        raise ValueError(f"No Yahoo intraday history for {ticker}: {chart.get('error')}")
    result = chart["result"][0]
    if result["meta"].get("symbol", "").upper() != ticker:
        raise ValueError("market-data symbol mismatch")
    tz = ZoneInfo(result["meta"].get("exchangeTimezoneName", "Europe/Istanbul"))
    quote = result["indicators"]["quote"][0]
    bars = []
    for index, stamp in enumerate(result.get("timestamp", [])):
        moment = datetime.fromtimestamp(stamp, tz)
        if moment.date() != requested:
            continue
        if any(index >= len(quote.get(name, [])) for name in ("open", "high", "low", "close", "volume")):
            continue
        values = [quote[name][index] for name in ("open", "high", "low", "close", "volume")]
        if any(value is None or not np.isfinite(value) for value in values):
            continue
        bars.append({
            "symbol": ticker,
            "date": requested.isoformat(),
            "open": float(values[0]),
            "high": float(values[1]),
            "low": float(values[2]),
            "close": float(values[3]),
            "volume": int(values[4]),
            "as_of": moment.isoformat(),
            "market_open": True,
        })
    if not bars:
        raise ValueError(f"No Yahoo one-minute bars for {ticker} on {requested.isoformat()}")
    return bars


def replay_session(prices, session_date, minute_bars, *, runs_dir=Path("data/runs")):
    """Recompute one provisional signal per minute using only prior daily history."""
    data = validate_prices(prices)
    day = pd.Timestamp(session_date).normalize()
    history = data.loc[data.index < day]
    if history.empty:
        raise ValueError("daily history before replay date is required")
    if not minute_bars:
        raise ValueError("minute bars are required for replay")
    model = daily_model(history, as_of=day)
    ordered = sorted(minute_bars, key=lambda bar: pd.Timestamp(bar["as_of"]))
    first = ordered[0]["open"]
    high = low = None
    volume = 0
    output = []
    for minute in ordered:
        high = float(minute["high"]) if high is None else max(high, float(minute["high"]))
        low = float(minute["low"]) if low is None else min(low, float(minute["low"]))
        volume += int(minute["volume"])
        partial = {
            "symbol": minute.get("symbol") or (history.symbol.iloc[0] if "symbol" in history else ""),
            "date": day.date().isoformat(),
            "open": float(first),
            "high": high,
            "low": low,
            "close": float(minute["close"]),
            "volume": volume,
            "as_of": minute["as_of"],
            "market_open": True,
        }
        output.append(provisional_signal(history, partial, model, runs_dir=runs_dir))
    return output


def _latest_evaluation(symbol, runs_dir):
    if not symbol:
        return None, None
    latest = None
    for path in Path(runs_dir).glob("*.json"):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            if normalize_symbol(report.get("symbol", "")) != normalize_symbol(symbol):
                continue
            metrics = report.get("classification_metrics") or {}
            if "accuracy" not in metrics or "majority_accuracy" not in metrics:
                continue
            stamp = report.get("computed_at") or report.get("created_at")
            stamp = pd.Timestamp(stamp).timestamp() if stamp else path.stat().st_mtime
            if latest is None or stamp > latest[0]:
                latest = (stamp, metrics)
        except (OSError, ValueError, TypeError, AttributeError, json.JSONDecodeError):
            continue
    if latest is None:
        return None, None
    return latest[1].get("accuracy"), latest[1].get("majority_accuracy")


def provisional_signal(prices, bar, model, *, runs_dir=Path("data/runs")):
    """Predict today's class and include the latest saved evaluation metrics."""
    data = validate_prices(prices)
    stamp = pd.Timestamp(bar["as_of"])
    local_stamp = stamp.tz_convert(TZ) if stamp.tzinfo else stamp.tz_localize(TZ)
    day = pd.Timestamp(local_stamp.date())
    symbol = bar.get("symbol") or (data.symbol.iloc[0] if "symbol" in data else "")
    row = {name: bar[name] for name in ("open", "high", "low", "close", "volume")}
    row["adj_close"] = bar.get("adj_close", bar["close"])
    if "symbol" in data:
        row["symbol"] = data.symbol.iloc[0]
    daily_row = pd.DataFrame([row], index=pd.DatetimeIndex([day], name=data.index.name or "date"))
    if day in data.index:
        data.loc[day, daily_row.columns] = daily_row.iloc[0]
    else:
        data = pd.concat([data, daily_row]).sort_index()
    previous = validate_prices(prices).loc[lambda frame: frame.index < day]
    if previous.empty:
        raise ValueError("a previous close is required for the daily change")
    features = build_features(data)
    if day not in features.index or features.loc[day].isna().any():
        raise ValueError("not enough history to calculate today's features")
    probabilities = model.predict_proba(features.loc[[day]]).iloc[0]
    action = probabilities[["hold", "buy", "sell"]].idxmax()
    accuracy, majority = _latest_evaluation(symbol, runs_dir)
    return {
        "symbol": normalize_symbol(symbol) if symbol else None,
        "as_of": local_stamp.isoformat(),
        "last_price": float(bar["close"]),
        "change_pct": float(bar["close"] / previous.close.iloc[-1] - 1),
        "action": str(action),
        "prob_buy": float(probabilities["buy"]),
        "prob_hold": float(probabilities["hold"]),
        "prob_sell": float(probabilities["sell"]),
        "provisional": bool(bar["market_open"]),
        "model_accuracy": accuracy,
        "majority_accuracy": majority,
    }
