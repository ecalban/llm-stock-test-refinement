"""Persistent daily signal logs used by live monitoring and session replay."""

import csv
from datetime import date, datetime, timedelta
from pathlib import Path
import threading
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Europe/Istanbul")
LOG_NAME = "live_log"
LOG_COLUMNS = (
    "time", "symbol", "price", "prob_buy", "prob_hold", "prob_sell", "action", "provisional",
)
_LOCK = threading.Lock()


def _local_timestamp(value):
    moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return moment.replace(tzinfo=TZ) if moment.tzinfo is None else moment.astimezone(TZ)


def prune_live_logs(data_dir, *, today=None):
    """Remove dated signal-log files older than thirty calendar days."""
    root = Path(data_dir) / LOG_NAME
    today = today or datetime.now(TZ).date()
    for path in root.glob("*.csv"):
        try:
            log_date = date.fromisoformat(path.stem)
        except ValueError:
            continue
        if today - log_date > timedelta(days=30):
            path.unlink(missing_ok=True)


def append_signals(data_dir, records, *, today=None):
    """Append each timestamp/symbol once and maintain the thirty-day retention window."""
    root = Path(data_dir) / LOG_NAME
    pending = {}
    for record in records:
        value = record.get("time") or record.get("as_of")
        symbol = record.get("symbol")
        if not value or not symbol:
            continue
        local_time = _local_timestamp(value)
        filename = local_time.date().isoformat()
        row = {
            "time": local_time.isoformat(),
            "symbol": symbol,
            "price": record.get("price", record.get("last_price")),
            "prob_buy": record.get("prob_buy"),
            "prob_hold": record.get("prob_hold"),
            "prob_sell": record.get("prob_sell"),
            "action": record.get("action"),
            "provisional": record.get("provisional", False),
        }
        pending.setdefault(filename, []).append(row)

    if not pending:
        return 0
    written = 0
    with _LOCK:
        root.mkdir(parents=True, exist_ok=True)
        for filename, rows in pending.items():
            path = root / f"{filename}.csv"
            seen = set()
            if path.is_file():
                with path.open(newline="", encoding="utf-8") as source:
                    seen = {(row.get("time"), row.get("symbol")) for row in csv.DictReader(source)}
            is_new = not path.is_file() or path.stat().st_size == 0
            with path.open("a", newline="", encoding="utf-8") as target:
                writer = csv.DictWriter(target, fieldnames=LOG_COLUMNS, extrasaction="ignore")
                if is_new:
                    writer.writeheader()
                for row in rows:
                    key = (row["time"], row["symbol"])
                    if key in seen:
                        continue
                    writer.writerow(row)
                    seen.add(key)
                    written += 1
        prune_live_logs(data_dir, today=today)
    return written


def read_day(data_dir, session_date):
    """Read one daily log and convert its typed columns for API responses."""
    path = Path(data_dir) / LOG_NAME / f"{_iso_date(session_date)}.csv"
    with _LOCK:
        if not path.is_file():
            return []
        with path.open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
    for row in rows:
        for key in ("price", "prob_buy", "prob_hold", "prob_sell"):
            row[key] = float(row[key]) if row.get(key) not in (None, "") else None
        row["provisional"] = str(row.get("provisional", "false")).lower() == "true"
    return sorted(rows, key=lambda row: (row.get("time", ""), row.get("symbol", "")))


def _iso_date(value):
    if isinstance(value, datetime):
        value = value.date()
    return value.isoformat() if isinstance(value, date) else date.fromisoformat(str(value)).isoformat()
