"""Startup data refresh and saved walk-forward evaluation reports."""

from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path

from prediction.service import PredictionService
from scripts.download_prices import download_prices

logger = logging.getLogger(__name__)
STOCK_SYMBOLS = ("THYAO", "ASELS", "TUPRS", "BIMAS", "AKBNK")
MARKET_SYMBOLS = (*STOCK_SYMBOLS, "XU100")
MAX_DATA_AGE = timedelta(hours=24)


def _price_file_is_stale(data_dir: Path, symbol: str, now: datetime) -> bool:
    price_path = data_dir / f"{symbol}.csv"
    metadata_path = data_dir / f"{symbol}.source.json"
    if not price_path.is_file() or not metadata_path.is_file():
        return True
    try:
        downloaded_at = datetime.fromisoformat(
            json.loads(metadata_path.read_text(encoding="utf-8"))["downloaded_at_utc"]
        )
        if downloaded_at.tzinfo is None:
            downloaded_at = downloaded_at.replace(tzinfo=timezone.utc)
        return now - downloaded_at.astimezone(timezone.utc) > MAX_DATA_AGE
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return True


def ensure_market_data(data_dir: Path, *, now: datetime | None = None) -> None:
    """Download missing or stale stock and benchmark CSVs without aborting startup."""
    data_dir = Path(data_dir)
    now = now or datetime.now(timezone.utc)
    data_dir.mkdir(parents=True, exist_ok=True)
    for symbol in MARKET_SYMBOLS:
        if not _price_file_is_stale(data_dir, symbol, now):
            continue
        try:
            download_prices(symbol, output_dir=data_dir)
        except Exception:
            logger.exception("Startup price download failed for %s", symbol)


def refresh_evaluation_reports(data_dir: Path, runs_dir: Path) -> None:
    """Save one current PredictionService analysis for each available stock CSV."""
    service = PredictionService(Path(data_dir), Path(runs_dir))
    has_benchmark = (Path(data_dir) / "XU100.csv").is_file()
    for symbol in STOCK_SYMBOLS:
        try:
            service.analyse(symbol, benchmark=has_benchmark)
        except Exception:
            logger.exception("Evaluation report generation failed for %s", symbol)


def bootstrap_data(data_dir: Path, runs_dir: Path, *, now: datetime | None = None) -> None:
    """Refresh local prices, then persist evaluation metrics for live signals."""
    ensure_market_data(Path(data_dir), now=now)
    refresh_evaluation_reports(Path(data_dir), Path(runs_dir))
