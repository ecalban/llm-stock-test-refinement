"""Recorded and Yahoo-backed one-minute signal replay endpoints."""

from datetime import date as date_type, datetime
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import httpx
from fastapi import APIRouter, HTTPException, Query

from app.config import get_settings
from app.live_log import append_signals, read_day
from app.api.live import SYMBOLS
from prediction.data import load_prices
from prediction.live import fetch_intraday_day, is_trading_day, replay_session

router = APIRouter(prefix="/api/live/replay", tags=["live replay"])
TZ = ZoneInfo("Europe/Istanbul")
_logger = logging.getLogger(__name__)


def _build_replay(session_date, symbols):
    settings = get_settings()
    records = []
    failures = []
    # Replay rows do not store evaluation metrics. Avoid scanning the live
    # evaluation reports for each minute while rebuilding a historical session.
    with TemporaryDirectory(prefix="bist-replay-") as empty_runs, httpx.Client() as client:
        for symbol in symbols:
            try:
                prices = load_prices(Path(settings.market_data_dir) / f"{symbol}.csv", symbol=symbol)
                bars = fetch_intraday_day(symbol, client, session_date)
                predictions = replay_session(
                    prices, session_date, bars, runs_dir=Path(empty_runs)
                )
                records.extend(predictions)
            except Exception:
                _logger.exception("Could not generate replay data for %s on %s", symbol, session_date)
                failures.append(symbol)
    if records:
        try:
            append_signals(settings.market_data_dir, records)
        except Exception:
            _logger.exception("Could not persist generated replay for %s", session_date)
    return records, failures


@router.get("/days")
def replay_days() -> list[str]:
    settings = get_settings()
    root = Path(settings.market_data_dir) / "live_log"
    days = []
    for path in root.glob("*.csv"):
        try:
            log_date = date_type.fromisoformat(path.stem)
        except ValueError:
            continue
        if path.stat().st_size > 0 and read_day(settings.market_data_dir, log_date):
            days.append(path.stem)
    return sorted(set(days), reverse=True)


@router.get("")
def replay(session_date: date_type = Query(alias="date")) -> dict:
    today = datetime.now(TZ).date()
    if session_date > today:
        raise HTTPException(400, "Gelecek tarih için seans oynatılamaz.")
    if not is_trading_day(session_date):
        raise HTTPException(400, "Seçilen tarih BIST işlem günü değil.")

    settings = get_settings()
    records = read_day(settings.market_data_dir, session_date)
    present = {row["symbol"].removesuffix(".IS") for row in records}
    missing = [symbol for symbol in SYMBOLS if symbol not in present]
    failures = []
    if missing:
        _, failures = _build_replay(session_date, missing)
        records = read_day(settings.market_data_dir, session_date)
    if not records:
        raise HTTPException(502, "Seans kaydı bulunamadı; Yahoo dakika verisi alınamadı.")
    return {
        "date": session_date.isoformat(),
        "records": records,
        "unavailable_symbols": failures,
    }
