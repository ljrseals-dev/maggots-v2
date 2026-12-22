"""Content-addressed checkpoints: files are named by hash, metadata lives in SQLite."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .backend import Backend
from .errors import Conflict, IntegrityError, NotFound
from .store import Store, now


@dataclass(frozen=True)
class Checkpoint:
    id: str
    sha256: str
    model: str
    version: str
    created_at: str


class CheckpointStore:
    def __init__(self, store: Store, root) -> None:
        self.store = store
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, checkpoint_id: str, model, backend: Backend, *, name: str, version="0"):
        if not checkpoint_id.strip():
            raise ValueError("checkpoint id must be non-empty")
        fd, temp_name = tempfile.mkstemp(prefix=".tmp-", dir=self.root)
        os.close(fd)
        temp = Path(temp_name)
        try:
            backend.save_state(model, temp)
            with temp.open("rb+") as stream:
                os.fsync(stream.fileno())
            digest = hashlib.sha256(temp.read_bytes()).hexdigest()
            os.replace(temp, self.root / f"{digest}.pt")
            record = Checkpoint(checkpoint_id, digest, name, version, now())
            try:
                with self.store.transaction() as db:
                    db.execute(
                        "INSERT INTO checkpoints VALUES(?,?,?,?,?)",
                        (record.id, digest, name, version, record.created_at),
                    )
            except sqlite3.IntegrityError:
                raise Conflict(f"checkpoint already exists: {checkpoint_id}") from None
            return record
        finally:
            temp.unlink(missing_ok=True)

    def get(self, checkpoint_id: str) -> Checkpoint:
        with self.store.transaction() as db:
            row = db.execute("SELECT * FROM checkpoints WHERE id=?", (checkpoint_id,)).fetchone()
        if row is None:
            raise NotFound(f"unknown checkpoint: {checkpoint_id}")
        return Checkpoint(*row)

    def load(self, checkpoint_id: str, model, backend: Backend) -> None:
        record = self.get(checkpoint_id)
        path = self.root / f"{record.sha256}.pt"
        data = path.read_bytes() if path.is_file() else None
        if data is None or hashlib.sha256(data).hexdigest() != record.sha256:
            raise IntegrityError(f"checkpoint failed verification: {checkpoint_id}")
        backend.load_state(model, data)

    def list(self) -> tuple[Checkpoint, ...]:
        with self.store.transaction() as db:
            rows = db.execute("SELECT * FROM checkpoints ORDER BY id").fetchall()
        return tuple(Checkpoint(*row) for row in rows)
