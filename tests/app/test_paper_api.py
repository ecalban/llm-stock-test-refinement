from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import paper


class FakeService:
    def stocks(self):
        return {"as_of": "2026-12-04", "items": [{"symbol": "THYAO.IS"}]}

    def run_simulation(self, **kwargs):
        return {"id": "saved-1", **kwargs}


def make_client():
    app = FastAPI()
    app.include_router(paper.router)
    app.dependency_overrides[paper.get_paper_service] = FakeService
    return TestClient(app)


def test_catalog_and_model_choices_are_available_without_network():
    with make_client() as client:
        stocks = client.get("/api/paper/stocks")
        models = client.get("/api/paper/models")

    assert stocks.status_code == 200
    assert stocks.json()["items"][0]["symbol"] == "THYAO.IS"
    assert [item["id"] for item in models.json()["items"]] == [
        "logistic_signal", "random_forest", "hist_gradient_boosting"
    ]


def test_simulation_request_rejects_reversed_dates_and_unknown_fields():
    with make_client() as client:
        reversed_dates = client.post("/api/paper/simulations", json={
            "symbol": "THYAO", "model": "logistic_signal", "start": "2026-12-03",
            "end": "2026-12-02", "initial_cash": 100_000,
        })
        extra_field = client.post("/api/paper/simulations", json={
            "symbol": "THYAO", "model": "random_forest", "start": "2026-01-01",
            "end": "2026-12-02", "initial_cash": 100_000, "leverage": 4,
        })

    assert reversed_dates.status_code == 422
    assert extra_field.status_code == 422
