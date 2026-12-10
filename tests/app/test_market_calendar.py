from datetime import date

from app.market_calendar import next_bist_session


def test_next_session_skips_weekends_and_official_2026_holidays():
    friday = next_bist_session(date(2026, 12, 4))
    holiday = next_bist_session(date(2026, 10, 28))

    assert friday["date"] == "2026-12-07"
    assert friday["calendar_confirmed"] is True
    assert holiday["date"] == "2026-10-30"


def test_next_session_warns_after_known_calendar_coverage():
    result = next_bist_session(date(2027, 1, 1))

    assert result["date"] == "2027-01-04"
    assert result["calendar_confirmed"] is False
    assert result["calendar_note"]
