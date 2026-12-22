"""One SQLite database for all durable state."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

_VERSION = 2
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS jobs(
        id TEXT PRIMARY KEY, kind TEXT NOT NULL, state TEXT NOT NULL, payload TEXT NOT NULL,
        priority INTEGER NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
        cancel_requested INTEGER NOT NULL DEFAULT 0, owner TEXT, lease_until REAL,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL, result TEXT, error TEXT)""",
    """CREATE TABLE IF NOT EXISTS checkpoints(
        id TEXT PRIMARY KEY, sha256 TEXT NOT NULL, model TEXT NOT NULL,
        version TEXT NOT NULL, created_at TEXT NOT NULL)""",
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, path) -> None:
        file = Path(path).expanduser().resolve()
        file.parent.mkdir(parents=True, exist_ok=True)
        self.path = str(file)
        with self.transaction() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            tables = db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if version != _VERSION and (version or tables):
                raise RuntimeError(f"{file} has an incompatible schema; use a new database file")
            for statement in _SCHEMA:
                db.execute(statement)
            db.execute(f"PRAGMA user_version={_VERSION}")

    @contextmanager
    def transaction(self):
        """A write transaction that commits or rolls back, then closes."""
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")
        finally:
            db.close()
