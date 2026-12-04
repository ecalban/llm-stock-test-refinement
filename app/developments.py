"""Load locally curated company developments without contacting their publishers."""

import csv
from datetime import datetime, timedelta
import logging
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from prediction.data import normalize_symbol

TZ = ZoneInfo("Europe/Istanbul")
WINDOW_DAYS = 14
COLUMNS = ("symbol", "published_at", "kind", "title", "source", "url", "fact", "scenario")
KINDS = {"KAP", "Haber"}
logger = logging.getLogger(__name__)


def recent_developments(path: Path, symbol: str, *, days: int = WINDOW_DAYS, now: datetime | None = None) -> dict:
    """Return sourced events in the requested calendar window, including today."""
    now = (now or datetime.now(TZ)).astimezone(TZ)
    first = now.date() - timedelta(days=days - 1)
    items = {}
    state = "ok"
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not set(COLUMNS).issubset(reader.fieldnames or []):
                raise ValueError("missing developments CSV columns")
            for row in reader:
                try:
                    item = {key: (row.get(key) or "").strip() for key in COLUMNS}
                    if not all(item.values()) or normalize_symbol(item["symbol"]) != symbol:
                        continue
                    published = datetime.fromisoformat(item["published_at"])
                    published = published.replace(tzinfo=TZ) if published.tzinfo is None else published.astimezone(TZ)
                    url = urlsplit(item["url"])
                    if (item["kind"] not in KINDS or url.scheme != "https" or not url.hostname
                            or url.username or url.password or not (first <= published.date() and published <= now)):
                        continue
                    item["published_at"] = published.isoformat()
                    item["symbol"] = symbol
                    items.setdefault(item["url"], item)
                except ValueError:
                    logger.warning("Skipping invalid developments CSV row %s", reader.line_num)
    except FileNotFoundError:
        state = "missing"
    except (OSError, ValueError, csv.Error):
        logger.warning("Cannot read local developments file", exc_info=True)
        state = "unavailable"
    return {"symbol": symbol, "first_date": first.isoformat(), "as_of": now.isoformat(),
            "state": state, "items": sorted(items.values(), key=lambda item: item["published_at"], reverse=True)}
