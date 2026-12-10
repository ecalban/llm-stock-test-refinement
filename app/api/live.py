"""Live intraday signal endpoints and refresh scheduler."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, time
import json
import logging
from pathlib import Path
import threading
import time as monotonic_time
from zoneinfo import ZoneInfo

import httpx
from fastapi import APIRouter, HTTPException
import pandas as pd

from app.config import get_settings
from app.live_log import append_signals
from app.startup import bootstrap_data, refresh_evaluation_reports
from prediction.data import load_prices, normalize_symbol, validate_prices
from prediction.live import (
    daily_model, fetch_intraday, is_trading_day, market_is_open, next_market_open,
    provisional_signal,
)


@asynccontextmanager
async def _live_lifespan(_app):
    settings = get_settings()
    if settings.bootstrap_market_data:
        try:
            await asyncio.to_thread(
                bootstrap_data, Path(settings.market_data_dir), Path(settings.prediction_runs_dir)
            )
        except Exception:
            _logger.exception("Startup market-data bootstrap failed")
    task = asyncio.create_task(_scheduler())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


router = APIRouter(prefix="/api/live", tags=["live signals"], lifespan=_live_lifespan)
SYMBOLS = ("THYAO", "ASELS", "TUPRS", "BIMAS", "AKBNK")
TZ = ZoneInfo("Europe/Istanbul")
_CACHE = {}
_CACHE_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
_LAST_SUCCESSFUL_REFRESH = None
_logger = logging.getLogger(__name__)


def _state_path():
    return Path(get_settings().market_data_dir) / "live_signal_state.json"


def _read_state():
    try:
        value = json.loads(_state_path().read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, TypeError):
        _logger.exception("Could not read persisted live signal state")
        return {}


def _persist_signal(symbol, result, *, refreshed_at=None):
    path = _state_path()
    try:
        with _STATE_LOCK:
            state = _read_state()
            signals = state.setdefault("signals", {})
            signals[symbol] = result
            if refreshed_at is not None:
                state["last_successful_refresh"] = refreshed_at
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
            temporary.replace(path)
    except (OSError, TypeError, ValueError):
        _logger.exception("Could not persist live signal for %s", symbol)


def _persisted_signal(symbol):
    with _STATE_LOCK:
        value = _read_state().get("signals", {}).get(symbol)
    return dict(value) if isinstance(value, dict) else None


def _daily_close_signal(symbol):
    """Build a final fallback from the latest local daily close without network access."""
    settings = get_settings()
    prices = load_prices(Path(settings.market_data_dir) / f"{symbol}.csv", symbol=symbol)
    last = prices.iloc[-1]
    close_day = prices.index[-1].date()
    stamp = datetime.combine(close_day, time(18, 10), TZ)
    bar = {
        "symbol": normalize_symbol(symbol),
        "date": close_day.isoformat(),
        **{name: float(last[name]) for name in ("open", "high", "low", "close", "volume")},
        "adj_close": float(last.adj_close),
        "as_of": stamp.isoformat(),
        "market_open": False,
    }
    result = provisional_signal(
        prices, bar, daily_model(prices), runs_dir=settings.prediction_runs_dir
    )
    result.update({
        "stale": True,
        "message": "Güncel veri alınamadı; son günlük kapanış sinyali gösteriliyor.",
    })
    return result


def _neutral_fallback(symbol):
    return {
        "symbol": normalize_symbol(symbol),
        "as_of": None,
        "last_price": None,
        "change_pct": None,
        "action": "hold",
        "prob_buy": None,
        "prob_hold": None,
        "prob_sell": None,
        "provisional": False,
        "model_accuracy": None,
        "majority_accuracy": None,
        "stale": True,
        "message": "Fiyat verisi henüz alınamadı; nötr TUT yedeği gösteriliyor.",
    }


def _compute_signal(symbol):
    settings = get_settings()
    prices = load_prices(Path(settings.market_data_dir) / f"{symbol}.csv", symbol=symbol)
    with httpx.Client() as client:
        try:
            bar = fetch_intraday(symbol, client)
        except ValueError as exc:
            if market_is_open() or "No complete one-minute bars" not in str(exc):
                raise
            last = prices.iloc[-1]
            stamp = datetime.combine(prices.index[-1].date(), time(18, 10), TZ)
            bar = {"symbol": normalize_symbol(symbol), "date": prices.index[-1].date().isoformat(),
                   **{name: float(last[name]) for name in ("open", "high", "low", "close", "volume")},
                   "adj_close": float(last.adj_close), "as_of": stamp.isoformat(),
                   "market_open": False}
    model = daily_model(prices)
    return provisional_signal(prices, bar, model, runs_dir=settings.prediction_runs_dir)


def _cached_signal(symbol, *, force=False):
    global _LAST_SUCCESSFUL_REFRESH
    now = monotonic_time.monotonic()
    with _CACHE_LOCK:
        cached = _CACHE.get(symbol)
        changed_session_state = cached and "provisional" in cached[1] and cached[1]["provisional"] != market_is_open()
        if not force and cached and now - cached[0] < 60 and not changed_session_state:
            return dict(cached[1])
    try:
        result = _compute_signal(symbol)
        refreshed_at = datetime.now(TZ).isoformat()
        result.update({"stale": False, "message": None})
        _LAST_SUCCESSFUL_REFRESH = refreshed_at
        _persist_signal(symbol, result, refreshed_at=refreshed_at)
        try:
            append_signals(get_settings().market_data_dir, [result])
        except Exception:
            _logger.exception("Could not write live signal log for %s", symbol)
    except Exception:
        _logger.exception("Live signal calculation failed for %s", symbol)
        result = None
        previous = cached[1] if cached and cached[1].get("last_price") is not None else _persisted_signal(symbol)
        if previous and previous.get("last_price") is not None and previous.get("action"):
            result = dict(previous)
            result.update({
                "stale": True,
                "message": "Güncel veri alınamadı; son başarılı sinyal gösteriliyor.",
            })
        if result is None:
            try:
                result = _daily_close_signal(symbol)
                _persist_signal(symbol, result)
            except Exception:
                _logger.exception("Daily-close fallback failed for %s", symbol)
                result = _neutral_fallback(symbol)
    with _CACHE_LOCK:
        _CACHE[symbol] = (monotonic_time.monotonic(), result)
    return dict(result)


def refresh_signal_cache():
    for symbol in SYMBOLS:
        _cached_signal(symbol, force=True)


def _download_daily_prices():
    from scripts.download_prices import download_prices

    settings = get_settings()
    data_symbols = (*SYMBOLS, "XU100")
    for symbol in data_symbols:
        try:
            download_prices(symbol, output_dir=Path(settings.market_data_dir))
        except Exception:
            _logger.exception("Daily price download failed for %s", symbol)
        if symbol not in SYMBOLS:
            continue
        try:
            with httpx.Client() as client:
                bar = fetch_intraday(symbol, client)
            path = Path(settings.market_data_dir) / f"{symbol}.csv"
            data = load_prices(path, symbol=symbol)
            row = {name: bar[name] for name in ("open", "high", "low", "close", "volume")}
            row.update({"adj_close": bar["close"], "symbol": normalize_symbol(symbol)})
            data.loc[pd.Timestamp(bar["date"])] = row
            temporary = path.with_suffix(".csv.tmp")
            try:
                validate_prices(data.sort_index()).to_csv(temporary, index_label="date")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        except Exception:
            _logger.exception("Final daily bar update failed for %s", symbol)
    with _CACHE_LOCK:
        _CACHE.clear()
    refresh_evaluation_reports(
        Path(settings.market_data_dir), Path(settings.prediction_runs_dir)
    )


async def _scheduler():
    downloaded = None
    await asyncio.sleep(60)
    while True:
        tick = asyncio.get_running_loop().time()
        now = datetime.now(TZ)
        if is_trading_day(now.date()):
            current = now.time().replace(tzinfo=None)
            if time(10) <= current <= time(18, 10):
                await asyncio.to_thread(refresh_signal_cache)
            elif current >= time(18, 15) and downloaded != now.date():
                await asyncio.to_thread(_download_daily_prices)
                downloaded = now.date()
        await asyncio.sleep(max(0, 60 - (asyncio.get_running_loop().time() - tick)))


@router.get("/signals")
def signals():
    return [_cached_signal(symbol) for symbol in SYMBOLS]


def _last_final_close():
    settings = get_settings()
    dates = []
    for symbol in SYMBOLS:
        try:
            prices = load_prices(Path(settings.market_data_dir) / f"{symbol}.csv", symbol=symbol)
            dates.append(prices.index[-1].date())
        except Exception:
            _logger.exception("Could not read last final close for %s", symbol)
    return min(dates).isoformat() if len(dates) == len(SYMBOLS) else None


@router.get("/status")
def status():
    state = _read_state()
    return {
        "market_open": market_is_open(),
        "next_session_open": next_market_open().isoformat(),
        "last_final_close": _last_final_close(),
        "last_successful_refresh": _LAST_SUCCESSFUL_REFRESH or state.get("last_successful_refresh"),
    }


@router.get("/signals/{symbol}")
def signal(symbol: str):
    try:
        ticker = normalize_symbol(symbol)
    except ValueError as exc:
        raise HTTPException(404, "Unknown stock symbol") from exc
    plain = ticker.removesuffix(".IS")
    if plain not in SYMBOLS:
        raise HTTPException(404, "Unknown stock symbol")
    return _cached_signal(plain)
