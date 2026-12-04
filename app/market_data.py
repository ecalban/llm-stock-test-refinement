"""Yahoo-backed BIST quotes and cached daily market-factor history."""

from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
import json
import logging
import math
from pathlib import Path
import threading
import time
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from app.bist30 import BIST30_NAMES
from app.market_calendar import is_bist_session
from prediction.data import load_prices, normalize_symbol, validate_prices
from prediction.live import SESSION_CLOSE, SESSION_OPEN, fetch_intraday, fetch_intraday_day
from scripts.download_prices import download_prices

LOGGER = logging.getLogger(__name__)
MARKET_FACTORS = {
    "xu100": {"symbol": "XU100", "name": "BIST 100", "file": "XU100.csv"},
    "usdtry": {"symbol": "USDTRY=X", "name": "USD/TRY", "file": "usdtry.csv"},
    "brent": {"symbol": "BZ=F", "name": "Brent Petrol", "file": "brent.csv"},
    "gold": {"symbol": "GC=F", "name": "Altın", "file": "gold.csv"},
}
DATA_MAX_AGE = timedelta(hours=24)
QUOTE_CACHE_SECONDS = 60
ISTANBUL = ZoneInfo("Europe/Istanbul")
_QUOTE_CACHE = {}
_QUOTE_LOCK = threading.Lock()


class MarketDataUnavailable(RuntimeError):
    """Raised when neither a fresh provider response nor a local fallback exists."""


def _metadata_path(path: Path) -> Path:
    return path.with_suffix(".source.json")


def _is_fresh(path: Path, now: datetime | None = None) -> bool:
    metadata = _metadata_path(path)
    try:
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        retrieved = datetime.fromisoformat(saved["downloaded_at_utc"])
        if retrieved.tzinfo is None:
            retrieved = retrieved.replace(tzinfo=timezone.utc)
        return (now or datetime.now(timezone.utc)) - retrieved.astimezone(timezone.utc) <= DATA_MAX_AGE
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def ensure_stock_history(data_dir: Path, symbol: str) -> tuple[pd.DataFrame, dict]:
    """Load a BIST 30 daily CSV, downloading it only when absent or stale."""
    base = normalize_symbol(symbol)[:-3]
    if base not in BIST30_NAMES:
        raise ValueError("Bu hisse BIST 30 kataloğunda bulunmuyor.")
    data_dir = Path(data_dir)
    path = data_dir / f"{base}.csv"
    if not path.is_file() or not _is_fresh(path):
        try:
            download_prices(base, period="5y", output_dir=data_dir)
        except Exception:
            LOGGER.exception("Yahoo daily history refresh failed for %s", base)
            if not path.is_file():
                raise MarketDataUnavailable(f"{base} için Yahoo geçmiş verisi alınamadı.")
    try:
        frame = load_prices(path, symbol=base)
    except (OSError, ValueError) as exc:
        raise MarketDataUnavailable(f"{base} yerel fiyat dosyası okunamadı: {exc}") from exc
    metadata = {}
    try:
        metadata = json.loads(_metadata_path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        metadata = {"symbol": normalize_symbol(base), "source_url": "Yahoo Finance chart API"}
    metadata.update({"file": path.name, "as_of": frame.index[-1].date().isoformat(),
                     "stale": not _is_fresh(path)})
    return frame, metadata


def _download_market_series(symbol: str, destination: Path) -> dict:
    """Download a close-only Yahoo chart series for a fixed macro instrument."""
    query = urllib.parse.urlencode({"range": "5y", "interval": "1d"})
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol, safe='=^-')}?{query}"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        chart = json.load(response)["chart"]
    if chart.get("error") or not chart.get("result"):
        raise ValueError(f"Yahoo returned no daily data for {symbol}")
    result = chart["result"][0]
    if result.get("meta", {}).get("symbol", "").upper() != symbol.upper():
        raise ValueError("Yahoo market-factor symbol mismatch")
    timezone_name = result.get("meta", {}).get("exchangeTimezoneName", "UTC")
    zone = ZoneInfo(timezone_name)
    closes = result.get("indicators", {}).get("quote", [{}])[0].get("close", [])
    rows = []
    for stamp, value in zip(result.get("timestamp", []), closes):
        if value is None or not math.isfinite(float(value)) or float(value) <= 0:
            continue
        rows.append({"date": datetime.fromtimestamp(stamp, zone).date().isoformat(),
                     "close": float(value)})
    frame = pd.DataFrame(rows).drop_duplicates("date", keep="last").sort_values("date")
    if frame.empty:
        raise ValueError(f"Yahoo returned no valid closes for {symbol}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    metadata_path = _metadata_path(destination)
    metadata_temp = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    metadata = {"symbol": symbol, "source_url": url,
                "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "first_date": frame.iloc[0]["date"], "last_date": frame.iloc[-1]["date"],
                "rows": len(frame)}
    try:
        frame.to_csv(temporary, index=False)
        metadata_temp.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
        temporary.replace(destination)
        metadata_temp.replace(metadata_path)
    finally:
        temporary.unlink(missing_ok=True)
        metadata_temp.unlink(missing_ok=True)
    return metadata


def _load_market_series(data_dir: Path, key: str) -> tuple[pd.Series, dict]:
    settings = MARKET_FACTORS[key]
    if key == "xu100":
        path = Path(data_dir) / settings["file"]
        if not path.is_file() or not _is_fresh(path):
            try:
                download_prices("XU100", period="5y", output_dir=Path(data_dir))
            except Exception:
                LOGGER.exception("Yahoo XU100 history refresh failed")
                if not path.is_file():
                    raise MarketDataUnavailable("XU100 geçmiş verisi alınamadı.")
        frame = load_prices(path, symbol="XU100")
        series = frame.adj_close.astype(float).rename(key)
        metadata = {"symbol": "XU100.IS", "source": "Yerel Yahoo CSV",
                    "as_of": frame.index[-1].date().isoformat(), "stale": not _is_fresh(path)}
        return series, metadata

    directory = Path(data_dir) / "market_factors"
    path = directory / settings["file"]
    if not path.is_file() or not _is_fresh(path):
        try:
            _download_market_series(settings["symbol"], path)
        except Exception:
            LOGGER.exception("Yahoo market-factor refresh failed for %s", key)
            if not path.is_file():
                raise MarketDataUnavailable(f"{settings['name']} geçmiş verisi alınamadı.")
    try:
        frame = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
        close = pd.to_numeric(frame["close"], errors="raise").astype(float)
        if close.empty or not close.map(math.isfinite).all() or (close <= 0).any() or close.index.has_duplicates:
            raise ValueError("invalid close history")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise MarketDataUnavailable(f"{settings['name']} geçmiş verisi okunamadı.") from exc
    metadata = {"symbol": settings["symbol"], "source": "Yahoo Finance chart API",
                "as_of": close.index[-1].date().isoformat(), "stale": not _is_fresh(path)}
    return close.rename(key), metadata


def load_market_factors(data_dir: Path) -> tuple[dict[str, pd.Series], list[dict]]:
    """Return cached local daily closes for XU100, USD/TRY, Brent and gold."""
    factors, sources = {}, []
    for key in MARKET_FACTORS:
        series, metadata = _load_market_series(Path(data_dir), key)
        factors[key] = series
        previous = series.iloc[-2] if len(series) > 1 else None
        sources.append({"key": key, "name": MARKET_FACTORS[key]["name"], **metadata,
                        "last_close": float(series.iloc[-1]),
                        "change": float(series.iloc[-1] / previous - 1) if previous else None})
    return factors, sources


def current_quote(data_dir: Path, symbol: str, *, force: bool = False) -> dict:
    """Return a cached intraday quote or a clearly marked local-close fallback."""
    ticker = normalize_symbol(symbol)
    if ticker[:-3] not in BIST30_NAMES:
        raise ValueError("Bu hisse BIST 30 kataloğunda bulunmuyor.")
    cache_key = (Path(data_dir).resolve(), ticker)
    with _QUOTE_LOCK:
        cached = _QUOTE_CACHE.get(cache_key)
        if not force and cached and time.monotonic() - cached[0] < QUOTE_CACHE_SECONDS:
            return dict(cached[1])
    try:
        with httpx.Client(timeout=22) as client:
            bar = fetch_intraday(ticker, client)
        result = {"symbol": ticker, "price": float(bar["close"]), "as_of": bar["as_of"],
                  "market_open": bool(bar["market_open"]), "source": "Yahoo Finance",
                  "stale": False, "delayed": True,
                  "message": "Yahoo fiyatları gecikmeli olabilir.", "bar": bar}
    except Exception:
        LOGGER.warning("Yahoo intraday quote failed for %s", ticker, exc_info=True)
        try:
            frame = load_prices(Path(data_dir) / f"{ticker[:-3]}.csv", symbol=ticker)
        except (OSError, ValueError):
            frame = None
        previous = cached[1] if cached and cached[1]["source"] == "Yahoo Finance" else None
        close_time = (datetime.combine(frame.index[-1].date(), SESSION_CLOSE, ISTANBUL)
                      if frame is not None else None)
        if previous and (close_time is None or datetime.fromisoformat(previous["as_of"]) > close_time):
            result = {**previous, "stale": True,
                      "message": "Canlı fiyat alınamadı; son başarılı Yahoo fiyatı gösteriliyor."}
        elif frame is not None:
            result = {"symbol": ticker, "price": float(frame.close.iloc[-1]),
                      "as_of": close_time.isoformat(), "source": "Yerel günlük CSV",
                      "market_open": False, "stale": True, "delayed": True,
                      "message": "Canlı fiyat alınamadı; yerel CSV’deki son kapanış gösteriliyor.",
                      "data_as_of": frame.index[-1].date().isoformat()}
        else:
            raise MarketDataUnavailable(f"{ticker} için güncel veya kayıtlı fiyat bulunamadı.") from None
    with _QUOTE_LOCK:
        _QUOTE_CACHE[cache_key] = (time.monotonic(), result)
    return dict(result)


def clear_quote_cache() -> None:
    """Clear quote cache for isolated tests."""
    with _QUOTE_LOCK:
        _QUOTE_CACHE.clear()


def _aggregate_daily_bar(bars: list[dict], prices: pd.DataFrame, ticker: str) -> dict:
    if not bars:
        raise ValueError("no intraday bars to aggregate")
    latest = prices.iloc[-1]
    adjustment = float(latest.adj_close / latest.close)
    closes = [float(bar["close"]) for bar in bars]
    return {
        "open": float(bars[0]["open"]), "high": max(float(bar["high"]) for bar in bars),
        "low": min(float(bar["low"]) for bar in bars), "close": closes[-1],
        "adj_close": closes[-1] * adjustment,
        "volume": int(sum(int(bar["volume"]) for bar in bars)),
        "symbol": ticker,
    }


@lru_cache(maxsize=90)
def _completed_minutes(ticker: str, session: date) -> tuple[dict, ...]:
    with httpx.Client(timeout=22) as client:
        return tuple(fetch_intraday_day(ticker, client, session))


def extend_with_recent_sessions(symbol: str, prices: pd.DataFrame, quote: dict,
                                *, now: datetime | None = None) -> tuple[pd.DataFrame, str | None]:
    """Build a continuous inference input without changing the historical CSV."""
    ticker = normalize_symbol(symbol)
    data = validate_prices(prices).copy()
    last_day = data.index[-1].date()
    local_now = (now or datetime.now(ISTANBUL)).astimezone(ISTANBUL)
    today = local_now.date()
    quote_bar = quote.get("bar")
    if quote_bar and quote_bar["date"] == today.isoformat() and last_day == today:
        data = data.iloc[:-1].copy()
        if data.empty:
            raise ValueError("Güncel sinyal için geçmiş veri yetersiz.")
        last_day = data.index[-1].date()
    days = pd.date_range(last_day + timedelta(days=1), today, freq="D")
    sessions = [stamp.date() for stamp in days if is_bist_session(stamp.date())
                and (stamp.date() < today or local_now.time() >= SESSION_OPEN)]
    if sessions and (today - sessions[0]).days >= 7:
        return data, "Günlük veri ile son seans arasındaki boşluk Yahoo dakika geçmişini aşıyor."
    for session in sessions:
        try:
            if session == today:
                if not quote_bar or quote_bar["date"] != session.isoformat():
                    raise ValueError("missing current session")
                bars = [quote_bar]
            else:
                bars = _completed_minutes(ticker, session)
            data.loc[pd.Timestamp(session)] = _aggregate_daily_bar(bars, data, ticker)
        except Exception:
            LOGGER.warning("Missing session %s for %s", session, ticker, exc_info=True)
            return validate_prices(data), (
                f"{session:%d.%m.%Y} seansı alınamadı. Sinyal son kesintisiz veriye dayanıyor."
            )
    return validate_prices(data), None
