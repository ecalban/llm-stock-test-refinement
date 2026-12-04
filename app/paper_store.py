"""Small SQLite store for local, virtual portfolio simulations."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from uuid import uuid4


class PaperStore:
    """Persist simulation snapshots without using the project's PostgreSQL DB."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("""
            CREATE TABLE IF NOT EXISTS paper_simulations (
                id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                model_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                snapshot_json TEXT NOT NULL
            )
        """)
        return connection

    def save(self, snapshot: dict) -> dict:
        """Write one complete simulation atomically and return its identifier."""
        saved = dict(snapshot)
        identifier = str(uuid4())
        saved["id"] = identifier
        saved["created_at"] = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(saved, ensure_ascii=False, allow_nan=False)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO paper_simulations(id, symbol, model_id, created_at, snapshot_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (identifier, saved["symbol"], saved["model"], saved["created_at"], payload),
            )
        return saved

    def list(self, limit: int = 50) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT snapshot_json FROM paper_simulations ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(row["snapshot_json"]) for row in rows]

    def get(self, identifier: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT snapshot_json FROM paper_simulations WHERE id = ?", (identifier,)
            ).fetchone()
        return json.loads(row["snapshot_json"]) if row else None


def default_store_path() -> Path:
    """Resolve the local database path from APP_DB_PATH or the default data dir."""
    import os

    return Path(os.environ.get("APP_DB_PATH", "data/app.db"))
