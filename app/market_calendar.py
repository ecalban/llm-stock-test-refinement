"""Supported BIST trading dates for next-session labels in the local demo."""

from datetime import date, timedelta

OFFICIAL_HOLIDAYS_2026 = frozenset({
    date(2026, 1, 1), date(2026, 3, 20), date(2026, 3, 21), date(2026, 3, 22),
    date(2026, 4, 23), date(2026, 5, 1), date(2026, 5, 19), date(2026, 5, 27),
    date(2026, 5, 28), date(2026, 5, 29), date(2026, 5, 30), date(2026, 7, 15),
    date(2026, 10, 29),
})
KNOWN_HOLIDAYS = OFFICIAL_HOLIDAYS_2026 | {date(2027, 1, 1)}
CALENDAR_CONFIRMED_THROUGH = date(2027, 1, 1)
CALENDAR_SOURCE = "https://www.borsaistanbul.com/en/official-holidays"


def is_bist_session(day: date) -> bool:
    """Return true for weekdays outside the supported official closure list."""
    return day.weekday() < 5 and day not in KNOWN_HOLIDAYS


def next_bist_session(after: date) -> dict:
    """Return the next weekday not on the known holiday list and its certainty."""
    candidate = after + timedelta(days=1)
    while not is_bist_session(candidate):
        candidate += timedelta(days=1)
    confirmed = candidate <= CALENDAR_CONFIRMED_THROUGH
    return {
        "date": candidate.isoformat(),
        "calendar_confirmed": confirmed,
        "calendar_note": None if confirmed else "Bu tarihten sonrası için resmî BIST takvimi doğrulanmadı.",
        "calendar_source": CALENDAR_SOURCE,
    }
