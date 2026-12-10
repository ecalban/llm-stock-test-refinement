"""Password, session and rate limit storage for local portfolio accounts."""

from contextlib import closing, contextmanager
import hashlib
import hmac
from pathlib import Path
import secrets
import sqlite3
import time

SESSION_SECONDS = 12 * 60 * 60
LOGIN_WINDOW_SECONDS = 15 * 60
LOGIN_ATTEMPTS = 5


class LoginLimited(Exception):
    """The caller attempted too many sign-ins in the current window."""


def _password_key(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Accounts:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as connection, connection:
            connection.row_factory = sqlite3.Row
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS paper_users (
                    id INTEGER PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE,
                    salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS paper_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES paper_users(id),
                    expires_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS paper_login_attempts (
                    key TEXT PRIMARY KEY,
                    started_at INTEGER NOT NULL,
                    count INTEGER NOT NULL
                );
            """)
            yield connection

    def register(self, email: str, password: str) -> dict:
        salt = secrets.token_bytes(16)
        password_hash = _password_key(password, salt)
        try:
            with self._connection() as db:
                cursor = db.execute(
                    "INSERT INTO paper_users(email, salt, password_hash) VALUES (?, ?, ?)",
                    (email, salt, password_hash),
                )
                return {"id": cursor.lastrowid, "email": email}
        except sqlite3.IntegrityError as exc:
            raise ValueError("Bu e-posta adresiyle bir hesap zaten var.") from exc

    def verify_login(self, email: str, password: str, client_ip: str) -> dict | None:
        now = int(time.time())
        identity = _digest(f"account:{client_ip}:{email}")
        keys = [(identity, LOGIN_ATTEMPTS), (_digest(f"ip:{client_ip}"), 30)]
        with self._connection() as db:
            db.execute("DELETE FROM paper_login_attempts WHERE started_at <= ?",
                       (now - LOGIN_WINDOW_SECONDS,))
            for key, limit in keys:
                attempt = db.execute("SELECT count FROM paper_login_attempts WHERE key = ?", (key,)).fetchone()
                if attempt and attempt["count"] >= limit:
                    raise LoginLimited
                db.execute("""
                    INSERT INTO paper_login_attempts(key, started_at, count) VALUES (?, ?, 1)
                    ON CONFLICT(key) DO UPDATE SET count = count + 1
                """, (key, now))
            user = db.execute("SELECT * FROM paper_users WHERE email = ?", (email,)).fetchone()
        calculated = _password_key(password, user["salt"] if user else bytes(16))
        if user is None or not hmac.compare_digest(calculated, user["password_hash"]):
            return None
        with self._connection() as db:
            db.execute("DELETE FROM paper_login_attempts WHERE key = ?", (identity,))
        return {"id": user["id"], "email": user["email"]}

    def session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        now = int(time.time())
        with self._connection() as db:
            db.execute("DELETE FROM paper_sessions WHERE expires_at <= ?", (now,))
            db.execute("INSERT INTO paper_sessions VALUES (?, ?, ?)",
                       (_digest(token), user_id, now + SESSION_SECONDS))
        return token

    def user_for_session(self, token: str | None) -> dict | None:
        if not token:
            return None
        with self._connection() as db:
            user = db.execute("""
                SELECT u.id, u.email FROM paper_users AS u
                JOIN paper_sessions AS s ON s.user_id = u.id
                WHERE s.token_hash = ? AND s.expires_at > ?
            """, (_digest(token), int(time.time()))).fetchone()
        return dict(user) if user is not None else None

    def revoke(self, token: str | None) -> None:
        if token:
            with self._connection() as db:
                db.execute("DELETE FROM paper_sessions WHERE token_hash = ?", (_digest(token),))
