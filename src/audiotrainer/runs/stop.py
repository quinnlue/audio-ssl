"""File-based cooperative stop requests for training workers."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from audiotrainer.runs.files import write_json_atomic

STOP_FILENAME = "stop_requested.json"


@dataclass(frozen=True)
class StopRequest:
    id: str
    reason: str | None


@contextmanager
def _request_lock(run_dir: Path) -> Iterator[None]:
    # Independent of run.lock, which the worker holds throughout training.
    fd = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def request_stop(run_dir: Path, reason: str | None = None) -> None:
    """Atomically request a stop without waiting for the training worker."""
    with _request_lock(run_dir):
        write_json_atomic(run_dir / STOP_FILENAME, {
            "schema_version": 1,
            "id": uuid4().hex,
            "reason": reason,
            "requested_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        })


def read_stop_request(run_dir: Path) -> StopRequest | None:
    """Read a stop request atomically. Presence alone is enough to stop."""
    try:
        raw = (run_dir / STOP_FILENAME).read_bytes()
    except FileNotFoundError:
        return None
    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    request_id = payload.get("id")
    reason = payload.get("reason")
    return StopRequest(
        request_id if isinstance(request_id, str) and request_id else hashlib.sha256(raw).hexdigest(),
        reason if isinstance(reason, str) else None,
    )


def clear_stop_request(run_dir: Path, request_id: str) -> None:
    """Acknowledge the specific request that the operator chose to resume."""
    with _request_lock(run_dir):
        current = read_stop_request(run_dir)
        if current is not None and current.id == request_id:
            (run_dir / STOP_FILENAME).unlink()
