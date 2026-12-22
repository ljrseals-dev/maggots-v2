"""Write-once JSON run manifests with a self-check hash."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from .store import now


def write_manifest(directory, payload: dict) -> Path:
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dictionary")
    record = json.loads(json.dumps(payload, default=str))
    record.pop("manifest_sha256", None)
    record.setdefault("created_at", now())
    run_id = record.get("run_id", "run")
    if not isinstance(run_id, str) or run_id in {"", ".", ".."} or Path(run_id).name != run_id:
        raise ValueError("run_id must be a safe filename component")
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    record["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    fd, temp = tempfile.mkstemp(prefix=".manifest-", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, sort_keys=True, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        target = root / f"{run_id}.json"
        os.link(temp, target)  # fails rather than overwriting
    finally:
        os.unlink(temp)
    return target
