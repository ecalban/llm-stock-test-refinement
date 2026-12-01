"""Live intraday signal endpoints and refresh scheduler."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, time
import logging
from pathlib import Path
import threading
import time as monotonic_time
from zoneinfo import ZoneInfo

import httpx
from fastapi import APIRouter, HTTPException
import pandas as pd

from app.config import get_settings
from app.startup import bootstrap_data, refresh_evaluation_reports
from prediction.data import load_prices, normalize_symbol, validate_prices
from prediction.live import daily_model, fetch_intraday, market_is_open, provisional_signal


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
_logger = logging.getLogger(__name__)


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
    now = monotonic_time.monotonic()
    with _CACHE_LOCK:
        cached = _CACHE.get(symbol)
        changed_session_state = cached and "provisional" in cached[1] and cached[1]["provisional"] != market_is_open()
        if not force and cached and now - cached[0] < 60 and not changed_session_state:
            return dict(cached[1])
    try:
        result = _compute_signal(symbol)
    except Exception as exc:
        result = {"symbol": normalize_symbol(symbol), "error": str(exc)}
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
        if now.weekday() < 5:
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
