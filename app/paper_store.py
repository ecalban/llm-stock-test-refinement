"""Small SQLite store for local, virtual portfolio simulations."""

from contextlib import contextmanager, closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from uuid import uuid4


class PaperStore:
    """Persist simulation snapshots without using the project's PostgreSQL DB."""

    def __init__(self, path: Path):
        self.path = Path(path)

    @contextmanager
    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as connection, connection:
            connection.row_factory = sqlite3.Row
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS paper_simulations (
                    id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    owner_id INTEGER REFERENCES paper_users(id)
                )
            """)
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(paper_simulations)")}
            if "owner_id" not in columns:
                connection.execute("ALTER TABLE paper_simulations ADD COLUMN owner_id INTEGER REFERENCES paper_users(id)")
            connection.execute("""
                CREATE INDEX IF NOT EXISTS paper_simulations_owner_date
                ON paper_simulations(owner_id, created_at)
            """)
            connection.commit()
            yield connection

    def save(self, snapshot: dict, *, owner_id: int | None = None) -> dict:
        """Write one complete simulation atomically and return its identifier."""
        saved = dict(snapshot)
        identifier = str(uuid4())
        saved["id"] = identifier
        saved["created_at"] = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(saved, ensure_ascii=False, allow_nan=False)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO paper_simulations(id, symbol, model_id, created_at, snapshot_json, owner_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (identifier, saved["symbol"], saved["model"], saved["created_at"], payload, owner_id),
            )
        return saved

    def list(self, limit: int = 50, *, owner_id: int | None = None) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT snapshot_json FROM paper_simulations WHERE owner_id IS ? ORDER BY created_at DESC LIMIT ?",
                (owner_id, limit),
            ).fetchall()
        return [json.loads(row["snapshot_json"]) for row in rows]

    def get(self, identifier: str, *, owner_id: int | None = None) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT snapshot_json FROM paper_simulations WHERE id = ? AND owner_id IS ?", (identifier, owner_id)
            ).fetchone()
        return json.loads(row["snapshot_json"]) if row else None


def default_store_path() -> Path:
    """Resolve the local database path from APP_DB_PATH or the default data dir."""
    import os

    return Path(os.environ.get("APP_DB_PATH", "data/app.db"))
