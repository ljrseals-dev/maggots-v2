"""Durable job queue and worker.

QUEUED -> RUNNING -> SUCCEEDED | FAILED | CANCELLED
A worker holds a time-limited lease. Only expired leases are recovered, so starting
a second process does not fail the first one's jobs. Nothing is replayed unless
retry() is called.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .errors import Cancelled, Conflict, NotFound
from .store import Store, now


@dataclass(frozen=True)
class Job:
    id: str
    kind: str
    state: str
    payload: dict
    priority: int
    attempts: int
    cancel_requested: bool
    result: Any
    error: str | None
    created_at: str


def _job(row) -> Job:
    return Job(
        row["id"], row["kind"], row["state"], json.loads(row["payload"]), row["priority"],
        row["attempts"], bool(row["cancel_requested"]),
        None if row["result"] is None else json.loads(row["result"]),
        row["error"], row["created_at"],
    )


class JobQueue:
    def __init__(self, store: Store) -> None:
        self.store = store

    def submit(self, kind: str, payload: dict | None = None, priority: int = 0) -> Job:
        if not kind.strip():
            raise ValueError("job kind must be non-empty")
        payload = {} if payload is None else payload
        if not isinstance(payload, dict):
            raise TypeError("job payload must be a dictionary")
        job_id, stamp = str(uuid.uuid4()), now()
        with self.store.transaction() as db:
            db.execute(
                "INSERT INTO jobs(id,kind,state,payload,priority,created_at,updated_at)"
                " VALUES(?,?,'QUEUED',?,?,?,?)",
                (job_id, kind, json.dumps(payload), priority, stamp, stamp),
            )
        return self.get(job_id)

    def get(self, job_id: str) -> Job:
        with self.store.transaction() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise NotFound(f"unknown job: {job_id}")
        return _job(row)

    def list(self) -> tuple[Job, ...]:
        with self.store.transaction() as db:
            rows = db.execute("SELECT * FROM jobs ORDER BY priority DESC, created_at").fetchall()
        return tuple(_job(row) for row in rows)

    def cancel(self, job_id: str) -> Job:
        """Queued jobs cancel at once; running jobs are asked to stop."""
        with self.store.transaction() as db:
            queued = db.execute(
                "UPDATE jobs SET state='CANCELLED',updated_at=? WHERE id=? AND state='QUEUED'",
                (now(), job_id),
            ).rowcount
            running = db.execute(
                "UPDATE jobs SET cancel_requested=1,updated_at=? WHERE id=? AND state='RUNNING'",
                (now(), job_id),
            ).rowcount
        job = self.get(job_id)
        if not queued and not running:
            raise Conflict(f"cannot cancel a job that is {job.state}")
        return job

    def retry(self, job_id: str) -> Job:
        with self.store.transaction() as db:
            changed = db.execute(
                "UPDATE jobs SET state='QUEUED',cancel_requested=0,error=NULL,updated_at=?"
                " WHERE id=? AND state IN ('FAILED','CANCELLED')",
                (now(), job_id),
            ).rowcount
        job = self.get(job_id)
        if not changed:
            raise Conflict(f"cannot retry a job that is {job.state}")
        return job

    def recover_expired(self) -> int:
        with self.store.transaction() as db:
            return db.execute(
                "UPDATE jobs SET state='FAILED',owner=NULL,error='worker lease expired',"
                "updated_at=? WHERE state='RUNNING' AND lease_until<?",
                (now(), time.time()),
            ).rowcount

    def claim(self, kinds, owner: str, lease: float) -> Job | None:
        marks = ",".join("?" for _ in kinds)
        if not marks:
            return None
        with self.store.transaction() as db:
            row = db.execute(
                f"SELECT id FROM jobs WHERE state='QUEUED' AND kind IN ({marks})"
                " ORDER BY priority DESC, created_at LIMIT 1",
                tuple(kinds),
            ).fetchone()
            if row is None:
                return None
            db.execute(
                "UPDATE jobs SET state='RUNNING',owner=?,lease_until=?,attempts=attempts+1,"
                "updated_at=? WHERE id=?",
                (owner, time.time() + lease, now(), row["id"]),
            )
        return self.get(row["id"])

    def heartbeat(self, job_id: str, owner: str, lease: float) -> None:
        with self.store.transaction() as db:
            db.execute(
                "UPDATE jobs SET lease_until=? WHERE id=? AND owner=? AND state='RUNNING'",
                (time.time() + lease, job_id, owner),
            )

    def should_stop(self, job_id: str, owner: str) -> bool:
        with self.store.transaction() as db:
            row = db.execute(
                "SELECT state,owner,cancel_requested FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
        lost = row is None or row["state"] != "RUNNING" or row["owner"] != owner
        return lost or bool(row["cancel_requested"])

    def finish(self, job_id: str, owner: str, state: str, result=None, error=None) -> None:
        encoded = None if result is None else json.dumps(result)
        with self.store.transaction() as db:
            db.execute(
                "UPDATE jobs SET state=?,result=?,error=?,owner=NULL,updated_at=?"
                " WHERE id=? AND owner=? AND state='RUNNING'",
                (state, encoded, error, now(), job_id, owner),
            )


class Worker:
    """Runs handlers: handler(payload, check) -> JSON-serializable result.

    Long handlers should call check() regularly; it raises Cancelled.
    """

    def __init__(self, queue: JobQueue, handlers: dict[str, Callable], lease: float = 30.0) -> None:
        if lease <= 0:
            raise ValueError("lease must be positive")
        self.queue, self.handlers, self.lease = queue, dict(handlers), lease
        self.id = str(uuid.uuid4())

    def run_once(self) -> Job | None:
        self.queue.recover_expired()
        job = self.queue.claim(tuple(self.handlers), self.id, self.lease)
        if job is None:
            return None
        done = threading.Event()

        def beat() -> None:
            while not done.wait(self.lease / 3):
                self.queue.heartbeat(job.id, self.id, self.lease)

        def check() -> None:
            if self.queue.should_stop(job.id, self.id):
                raise Cancelled(job.id)

        thread = threading.Thread(target=beat, daemon=True)
        thread.start()
        try:
            check()
            result = self.handlers[job.kind](job.payload, check)
            self.queue.finish(job.id, self.id, "SUCCEEDED", result=result)
        except Cancelled:
            self.queue.finish(job.id, self.id, "CANCELLED")
        except Exception as exc:
            self.queue.finish(job.id, self.id, "FAILED", error=f"{type(exc).__name__}: {exc}")
        except BaseException:
            self.queue.finish(job.id, self.id, "FAILED", error="worker interrupted")
            raise
        finally:
            done.set()
            thread.join()
        return self.queue.get(job.id)

    def drain(self) -> int:
        count = 0
        while self.run_once() is not None:
            count += 1
        return count
