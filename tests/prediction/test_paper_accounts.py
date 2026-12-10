import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import paper_accounts
from app.api import paper, paper_auth
from app.paper_service import PaperPortfolioService
from app.paper_store import PaperStore


@pytest.fixture
def configured_app(tmp_path, monkeypatch):
    path = tmp_path / "accounts.db"
    monkeypatch.setenv("APP_DB_PATH", str(path))
    monkeypatch.setenv("APP_SESSION_SECURE", "false")
    app = FastAPI()
    app.include_router(paper_auth.router)
    app.include_router(paper.router)

    def stub_simulate(service, *, symbol, model, **kwargs):
        return service.store.save({
            "symbol": symbol, "model": model, "name": "Test şirketi", "model_name": model,
            "start": "2025-01-01", "end": "2025-06-01",
            "backtest": {"metrics": {"total_return": .03}},
        }, owner_id=service.owner_id)

    monkeypatch.setattr(PaperPortfolioService, "run_simulation", stub_simulate)
    return app, path


def csrf(client):
    response = client.get("/api/auth/csrf")
    return {paper_auth.CSRF_HEADER: response.json()["csrf_token"]}


def register(client, email, password="example-pass"):
    return client.post("/api/auth/register", json={"email": email, "password": password},
                       headers=csrf(client))


def test_registration_session_expiry_logout_and_hashed_credentials(configured_app, monkeypatch):
    app, database = configured_app
    monkeypatch.setattr(paper_accounts.time, "time", lambda: 100_000)
    with TestClient(app) as client:
        response = register(client, "TEST@example.com")
        assert response.status_code == 201
        assert response.json()["email"] == "test@example.com"
        set_cookie = response.headers["set-cookie"]
        assert "HttpOnly" in set_cookie and "SameSite=lax" in set_cookie and "Secure" not in set_cookie
        token = client.cookies[paper_auth.SESSION_COOKIE]
        assert client.get("/api/auth/me").status_code == 200

        with sqlite3.connect(database) as db:
            salt, hashed = db.execute("SELECT salt, password_hash FROM paper_users").fetchone()
            stored_token = db.execute("SELECT token_hash FROM paper_sessions").fetchone()[0]
        assert len(salt) == 16 and hashed != b"example-pass"
        assert hashed == paper_accounts._password_key("example-pass", salt)
        assert stored_token != token

        assert client.post("/api/auth/logout").status_code == 403
        assert client.post("/api/auth/logout", headers=csrf(client)).status_code == 200
        client.cookies.set(paper_auth.SESSION_COOKIE, token)
        assert client.get("/api/auth/me").status_code == 401
        client.cookies.clear()

        logged_in = client.post("/api/auth/login", headers=csrf(client),
                                json={"email": "test@example.com", "password": "example-pass"})
        assert logged_in.status_code == 200
        monkeypatch.setattr(paper_accounts.time, "time", lambda: 100_000 + paper_accounts.SESSION_SECONDS)
        assert client.get("/api/auth/me").status_code == 401


def test_login_rate_limit_and_invalid_password_redaction(configured_app):
    app, _ = configured_app
    with TestClient(app) as client:
        headers = csrf(client)
        payload = {"email": "test@example.com", "password": "secret"}
        invalid = client.post("/api/auth/register", headers=headers, json=payload)
        assert invalid.status_code == 422
        assert "secret" not in invalid.text

        payload["password"] = "incorrect-password"
        for _ in range(paper_accounts.LOGIN_ATTEMPTS):
            assert client.post("/api/auth/login", headers=headers, json=payload).status_code == 401
        assert client.post("/api/auth/login", headers=headers, json=payload).status_code == 429


def test_accounts_can_only_read_their_own_simulations(configured_app):
    app, database = configured_app
    with sqlite3.connect(database) as db:
        db.execute("""CREATE TABLE paper_simulations(
            id TEXT PRIMARY KEY, symbol TEXT, model_id TEXT, created_at TEXT, snapshot_json TEXT)""")
        db.execute("INSERT INTO paper_simulations VALUES ('old-id', 'THYAO', 'logistic_signal', '2025-01-01', '{}')")
    data = {"symbol": "THYAO.IS", "model": "logistic_signal",
            "start": "2025-01-01", "end": "2025-06-01", "initial_cash": 1000}
    with TestClient(app) as first, TestClient(app) as other:
        assert first.get("/api/paper/simulations").status_code == 401
        assert first.post("/api/paper/simulations", json=data).status_code == 401
        assert register(first, "first@example.com").status_code == 201
        assert register(other, "other@example.com").status_code == 201
        assert first.post("/api/paper/simulations", json=data).status_code == 403

        created = first.post("/api/paper/simulations", json=data, headers=csrf(first))
        assert created.status_code == 201
        simulation = f"/api/paper/simulations/{created.json()['id']}?refresh_quote=false"
        assert first.get(simulation).status_code == 200
        assert other.get(simulation).status_code == 404
        assert len(first.get("/api/paper/simulations").json()["items"]) == 1
        assert other.get("/api/paper/simulations").json()["items"] == []
        assert first.get("/api/paper/simulations/old-id?refresh_quote=false").status_code == 404
        assert PaperStore(database).get("old-id") == {}
