"""Atomic run-folder I/O, locking, metrics repair, and attempt records."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from audiotrainer.plugins import PluginRecord
from audiotrainer.provenance import collect_provenance

_PATCH_SIZE_LIMIT = 5 * 1024 * 1024


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON via a tempfile, fsync, and ``os.replace``."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(payload, indent=2, sort_keys=True, default=str)
    with open(tmp, "w", encoding="utf-8") as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


class RunLock:
    """Exclusive non-blocking ``flock`` on ``run.lock`` for the worker lifetime."""

    def __init__(self, run_dir: str | Path) -> None:
        self._run_dir = Path(run_dir)
        self._path = self._run_dir / "run.lock"
        self._fp = None

    @staticmethod
    def is_held(run_dir: str | Path, *, holder: RunLock | None = None) -> bool:
        """Return whether a *different* process holds ``run.lock``.

        When ``holder`` is this worker's acquired lock, returns false.
        """

        if holder is not None and holder._fp is not None:
            return False
        path = Path(run_dir) / "run.lock"
        try:
            lock_file = path.open("rb")
        except FileNotFoundError:
            return False
        with lock_file as fp:
            try:
                fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
            return False

    def acquire(self) -> None:
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._fp = open(self._path, "a+", encoding="utf-8")
        try:
            fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._fp.close()
            self._fp = None
            raise RuntimeError(f"run lock held: {self._path}") from exc

    def release(self) -> None:
        if self._fp is None:
            return
        try:
            fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
        finally:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> RunLock:
        self.acquire()
        return self

    def __exit__(self, *args: object) -> None:
        self.release()


def ensure_stdout_log(run_dir: Path) -> None:
    """Create ``stdout.log`` only when absent (do not update mtimes on refused runs)."""

    path = Path(run_dir) / "stdout.log"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def reset_metrics(path: Path) -> None:
    """Remove all prior metric rows (train and step-0 validation) before a fresh training start."""

    path = Path(path)
    if path.exists():
        path.unlink()


def truncate_metrics(path: Path, optimizer_step: int) -> None:
    """Drop metric rows after ``optimizer_step`` and any partial trailing line."""

    path = Path(path)
    if not path.exists():
        return
    lines: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        step = row.get("optimizer_step")
        if step is None:
            lines.append(line)
            continue
        if int(step) <= optimizer_step:
            lines.append(line)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = ("\n".join(lines) + "\n") if lines else ""
    with open(tmp, "w", encoding="utf-8") as fp:
        fp.write(payload)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def _git_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_untracked(root: Path) -> list[dict[str, str]]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    records: list[dict[str, str]] = []
    for rel in out.splitlines():
        rel = rel.strip()
        if not rel:
            continue
        path = root / rel
        if path.is_file():
            records.append({"path": rel, "sha256": _file_sha256(path)})
    return records


def write_attempt_record(
    run_dir: Path,
    attempt: int,
    *,
    applied_runtime,
    plugins: tuple[PluginRecord, ...],
    resumed_from_step: int | None,
    init_checkpoint_sha256: str | None = None,
) -> None:
    """Write ``attempts/NNNN.json`` and optional ``attempts/NNNN.patch``."""

    attempts_dir = run_dir / "attempts"
    attempts_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    record: dict[str, Any] = {
        "attempt": attempt,
        "started_at": stamp,
        "resumed_from_optimizer_step": resumed_from_step,
        "provenance": collect_provenance(applied_runtime),
        "plugins": [asdict(plugin) for plugin in plugins],
    }
    if init_checkpoint_sha256 is not None:
        record["init_checkpoint_sha256"] = init_checkpoint_sha256
    write_json_atomic(attempts_dir / f"{attempt:04d}.json", record)
    write_json_atomic(run_dir / "provenance.json", record["provenance"])

    root = _git_root()
    try:
        diff = subprocess.run(
            ["git", "diff", "HEAD", "--binary"],
            cwd=root,
            capture_output=True,
            timeout=60,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        diff = b""
    untracked = _collect_untracked(root)
    if diff or untracked:
        patch_meta: dict[str, Any] = {"untracked_files": untracked}
        if len(diff) > _PATCH_SIZE_LIMIT:
            patch_meta["patch_too_large"] = True
            patch_meta["patch_sha256"] = hashlib.sha256(diff).hexdigest()
        else:
            patch_path = attempts_dir / f"{attempt:04d}.patch"
            patch_path.write_bytes(diff)
        if untracked or len(diff) > _PATCH_SIZE_LIMIT:
            write_json_atomic(attempts_dir / f"{attempt:04d}.patch.meta.json", patch_meta)



def write_invalid_config_failure(run_dir: Path, name: str, message: str) -> None:
    """Write invalid-config ``status.json`` only when the folder is unset or still pending.

    Acquires ``RunLock`` so concurrent workers are not clobbered. Leaves any existing
    non-pending status (and its attempt field) untouched.
    """

    run_dir = Path(run_dir)
    lock = RunLock(run_dir)
    try:
        lock.acquire()
    except RuntimeError:
        return
    try:
        status_path = run_dir / "status.json"
        if status_path.exists():
            try:
                prior = json.loads(status_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                prior = None
            if prior is not None and prior.get("state") not in {None, "pending"}:
                return
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "name": name,
            "state": "failed",
            "attempt": 0,
            "devices": 1,
            "pid": None,
            "started_at": None,
            "updated_at": None,
            "optimizer_step": 0,
            "total_optimizer_steps": None,
            "current_eval": None,
            "error": {
                "type": "RunSpecValidationError",
                "message": message,
                "traceback_tail": "",
                "log": "stdout.log",
            },
        }
        write_json_atomic(status_path, payload)
    finally:
        lock.release()


def may_write_run_artifacts(run_dir: Path, *, expected_identity: str | None = None) -> bool:
    """Whether it is safe to create or mutate failure status in ``run_dir``."""

    run_dir = Path(run_dir)
    if RunLock.is_held(run_dir):
        return False
    status = None
    status_path = run_dir / "status.json"
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    if status and status.get("state") == "completed":
        return False
    config_path = run_dir / "config.json"
    if config_path.exists() and expected_identity is not None:
        try:
            stored = json.loads(config_path.read_text(encoding="utf-8")).get("identity")
        except (OSError, json.JSONDecodeError):
            stored = None
        if stored is not None and str(stored) != expected_identity:
            return False
    return True

__all__ = [
    "may_write_run_artifacts",
    "write_invalid_config_failure",
    "RunLock",
    "ensure_stdout_log",
    "reset_metrics",
    "truncate_metrics",
    "write_attempt_record",
    "write_json_atomic",
]
