import csv
from datetime import datetime
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import paper
from app.developments import COLUMNS, TZ, recent_developments


def test_development_window_filters_symbol_future_date_and_unsafe_links(tmp_path):
    path = tmp_path / "developments.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for ticker, date, link in [
            ("THYAO", "2026-12-01", "https://example.com/recent"),
            ("THYAO.IS", "2026-11-21", "https://example.com/boundary"),
            ("THYAO", "2026-11-20", "https://example.com/older"),
            ("THYAO", "2026-12-04T12:01", "https://example.com/future"),
            ("THYAO", "2026-12-02", "javascript:alert(1)"),
            ("ASELS", "2026-12-03", "https://example.com/other"),
        ]:
            writer.writerow((ticker, date, "KAP", "Title", "Source", link, "Fact", "Scenario"))
    now = datetime(2026, 12, 4, 12, tzinfo=TZ)
    result = recent_developments(path, "THYAO.IS", now=now)
    assert [item["url"].rsplit("/", 1)[-1] for item in result["items"]] == ["recent", "boundary"]
    assert len(recent_developments(path, "THYAO.IS", now=now, days=7)["items"]) == 1
    assert len(recent_developments(path, "THYAO.IS", now=now, days=30)["items"]) == 3


def test_developments_endpoint_validates_window_and_handles_missing_file(tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(paper.router)
    monkeypatch.setattr(paper, "get_settings", lambda: SimpleNamespace(market_data_dir=tmp_path))
    client = TestClient(app)
    route = "/api/paper/stocks/THYAO/developments"
    assert client.get(f"{route}?days=30").json()["state"] == "missing"
    assert client.get(f"{route}?days=15").status_code == 422
    assert client.get(route.replace("THYAO", "UNKNOWN")).status_code == 404
