"""What a run is doing, per-rank files, stack dumps, and data-worker sidecars.

Only the training thread writes these files. A helper thread would keep them
fresh while training is stuck, which would hide the hang they exist to show.
Writes never raise: a full disk or a read-only folder must not end training.
"""

from __future__ import annotations

import faulthandler
import os
import signal
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from audiossl.distributed import is_main
from audiossl.distributed import rank as dist_rank
from audiotrainer.runs.files import write_json_atomic

ACTIVITIES = frozenset(
    {"startup", "train", "validate", "eval", "save", "upload", "finish"}
)
STACK_SIGNAL = "SIGUSR1"
RANK_WRITE_INTERVAL_SEC = 10.0
WORKERS_DIR = "workers"
RANKS_DIR = "ranks"
STACKS_DIR = "stacks"
RUN_DIR_ENV = "REALSSL_RUN_DIR"

_CURRENT: RunActivity | None = None
_STACK_FILES: list[Any] = []
_STACKS_REGISTERED = False


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def process_start_time(pid: int | None = None) -> int | None:
    """Linux ``/proc/<pid>/stat`` field 22 (starttime), or None if unreadable."""

    target = os.getpid() if pid is None else int(pid)
    try:
        raw = Path(f"/proc/{target}/stat").read_text(encoding="utf-8")
    except OSError:
        return None
    close = raw.rfind(")")
    if close < 0:
        return None
    fields = raw[close + 2 :].split()
    # After ``comm``, index 0 is field 3; starttime is field 22.
    try:
        return int(fields[19])
    except (IndexError, ValueError):
        return None


def current_rank_label() -> str:
    raw = os.environ.get("RANK")
    if raw is not None:
        try:
            return str(int(raw))
        except ValueError:
            pass
    try:
        return str(int(dist_rank()))
    except Exception:  # noqa: BLE001 — rank is 0 before a process group exists
        return "0"


def bind_run_dir(run_dir: str | Path) -> None:
    os.environ[RUN_DIR_ENV] = str(Path(run_dir).resolve())


def bound_run_dir() -> Path | None:
    raw = os.environ.get(RUN_DIR_ENV)
    if not raw:
        return None
    return Path(raw)


def stacks_registered() -> bool:
    return _STACKS_REGISTERED


def register_stack_dump(run_dir: str | Path | None = None, *, rank: str | None = None) -> bool:
    """Dump all thread stacks to ``stacks/<rank>-<pid>.txt`` on SIGUSR1.

    Returns True only after the handler is registered. A process without this
    handler is killed by SIGUSR1, so callers must not advertise ``stack_signal``
    until this returns True.
    """

    global _STACKS_REGISTERED
    folder = Path(run_dir) if run_dir is not None else bound_run_dir()
    pid = os.getpid()
    label = rank if rank is not None else current_rank_label()
    handle = None
    if folder is not None:
        try:
            stacks = folder / STACKS_DIR
            stacks.mkdir(parents=True, exist_ok=True)
            handle = (stacks / f"{label}-{pid}.txt").open("a", encoding="utf-8")
        except OSError:
            handle = None
    try:
        faulthandler.register(
            signal.SIGUSR1,
            file=handle if handle is not None else True,
            all_threads=True,
            chain=False,
        )
    except (OSError, RuntimeError, ValueError, AttributeError):
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
        return False
    if handle is not None:
        _STACK_FILES.append(handle)
    _STACKS_REGISTERED = True
    return True


def write_worker_sidecar(*, ready: bool) -> None:
    """Record this DataLoader worker so a stop can find it by pid and start time."""

    folder = bound_run_dir()
    if folder is None:
        return
    pid = os.getpid()
    rank_label = current_rank_label()
    payload: dict[str, Any] = {
        "pid": pid,
        "start_time": process_start_time(pid),
        "role": "data",
        "rank": int(rank_label) if str(rank_label).isdigit() else rank_label,
        "parent_pid": os.getppid(),
        "updated_at": utc_now(),
    }
    if ready and stacks_registered():
        payload["stack_signal"] = STACK_SIGNAL
    _write_json(folder / WORKERS_DIR / f"{pid}.json", payload)


def prepare_data_worker() -> None:
    """Register stacks in a DataLoader worker and publish its sidecar."""

    write_worker_sidecar(ready=False)
    register_stack_dump()
    write_worker_sidecar(ready=True)


def wrap_worker_init(existing):
    """Call ``prepare_data_worker`` before the loader's own worker init."""

    def wrapped(worker_id: int) -> None:
        prepare_data_worker()
        if existing is not None:
            existing(worker_id)

    return wrapped


def loader_timeout_error(
    exc: BaseException, timeout_seconds: float, num_workers: int,
) -> RuntimeError | None:
    if num_workers <= 0 or not timeout_seconds:
        return None
    text = str(exc).lower()
    if "timed out" not in text and "timeout" not in text:
        return None
    return RuntimeError(
        f"run.loader.timeout_seconds={timeout_seconds:g}: a data worker did not "
        f"answer in time (num_workers={num_workers})"
    )


def bind(activity: RunActivity | None) -> None:
    global _CURRENT
    _CURRENT = activity


def current() -> RunActivity | None:
    return _CURRENT


def report(name: str, *, done: int | None = None, total: int | None = None) -> None:
    activity = _CURRENT
    if activity is not None:
        activity.activity(name, done=done, total=total)


@contextmanager
def holding(name: str, *, done: int | None = None, total: int | None = None) -> Iterator[None]:
    activity = _CURRENT
    if activity is None:
        yield
        return
    with activity.holding(name, done=done, total=total):
        yield


def _write_json(path: Path, payload: Any) -> None:
    try:
        write_json_atomic(path, payload)
    except OSError:
        return
    except Exception:  # noqa: BLE001 — status files must never end training
        return


class RunActivity:
    """Live activity for one process of a run.

    ``status`` is the rank-0 ``status.json`` dict when this process owns it.
    Every rank writes ``ranks/<rank>.json``. ``activity()`` writes at once.
    """

    def __init__(
        self,
        run_dir: str | Path,
        status: dict[str, Any] | None = None,
        *,
        rank: str | None = None,
        owns_status: bool | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.status = status
        self.rank = rank if rank is not None else current_rank_label()
        self.owns_status = is_main() if owns_status is None else owns_status
        self.name: str | None = None
        self.since: str | None = None
        self.done: int | None = None
        self.total: int | None = None
        self.optimizer_step = int((status or {}).get("optimizer_step") or 0)
        self._stack: list[tuple[str | None, int | None, int | None]] = []
        self._last_rank_write = 0.0
        self._save_started: float | None = None
        bind_run_dir(self.run_dir)
        bind(self)

    def activity(
        self, name: str, *, done: int | None = None, total: int | None = None,
    ) -> None:
        """Set the current activity. Same name keeps ``activity_since``."""

        if name not in ACTIVITIES:
            name = "train"
        now = utc_now()
        changed = name != self.name
        if changed:
            self.name = name
            self.since = now
            if name == "save":
                self._save_started = time.monotonic()
        self.done = done
        self.total = total
        self._publish(force=True)

    @contextmanager
    def holding(
        self, name: str, *, done: int | None = None, total: int | None = None,
    ) -> Iterator[RunActivity]:
        previous = (self.name, self.done, self.total)
        self._stack.append(previous)
        self.activity(name, done=done, total=total)
        try:
            yield self
        finally:
            restored = self._stack.pop() if self._stack else previous
            if restored[0] is not None:
                self.activity(restored[0], done=restored[1], total=restored[2])

    def note_step(self, optimizer_step: int, *, force: bool = False) -> None:
        self.optimizer_step = int(optimizer_step)
        if self.name is None:
            self.activity("train")
            return
        self._publish(force=force)

    def note_checkpoint(self, path: Path, optimizer_step: int) -> None:
        seconds = 0.0
        if self._save_started is not None:
            seconds = max(time.monotonic() - self._save_started, 0.0)
        try:
            relative = str(path.resolve().relative_to(self.run_dir.resolve()))
        except ValueError:
            relative = path.name
        record = {
            "optimizer_step": int(optimizer_step),
            "path": relative,
            "saved_at": utc_now(),
            "seconds": round(seconds, 3),
        }
        if self.status is not None and self.owns_status:
            self.status["last_checkpoint"] = record
        self._publish(force=True)

    def adopt_status(self, status: dict[str, Any]) -> None:
        """Take ownership of a status dict written by another process of this run.

        Used by the DDP parent after ranks exit. Copies ``optimizer_step`` so a
        later ``activity()`` write cannot rewind rank 0's progress or drop
        ``last_checkpoint``.
        """
        self.status = status
        self.optimizer_step = int(status.get("optimizer_step") or 0)
        if status.get("activity"):
            self.name = str(status["activity"])
            self.since = status.get("activity_since")
            self.done = status.get("activity_done")
            self.total = status.get("activity_total")

    def mark_stacks_ready(self) -> None:
        if not stacks_registered():
            return
        if self.status is not None and self.owns_status:
            self.status["stack_signal"] = STACK_SIGNAL
            pid = self.status.get("pid") or os.getpid()
            self.status["start_time"] = process_start_time(int(pid) if pid else None)
        self._publish(force=True)

    def _publish(self, *, force: bool) -> None:
        now = time.monotonic()
        if not force and now - self._last_rank_write < RANK_WRITE_INTERVAL_SEC:
            if self.status is not None and self.owns_status:
                self._fill_status()
            return
        self._last_rank_write = now
        self._write_rank()
        if self.status is not None and self.owns_status:
            self._fill_status()
            self.status["updated_at"] = utc_now()
            disk_step = int(self.status.get("optimizer_step") or 0)
            # Never rewind a step another rank already published.
            self.status["optimizer_step"] = max(self.optimizer_step, disk_step)
            _write_json(self.run_dir / "status.json", self.status)

    def _fill_status(self) -> None:
        assert self.status is not None
        if self.name is not None:
            self.status["activity"] = self.name
            self.status["activity_since"] = self.since
            self.status["activity_done"] = self.done
            self.status["activity_total"] = self.total
        if stacks_registered():
            self.status["stack_signal"] = STACK_SIGNAL

    def _write_rank(self) -> None:
        pid = os.getpid()
        payload: dict[str, Any] = {
            "rank": int(self.rank) if str(self.rank).isdigit() else self.rank,
            "role": "rank" if str(self.rank).isdigit() else str(self.rank),
            "pid": pid,
            "start_time": process_start_time(pid),
            "activity": self.name,
            "activity_since": self.since,
            "optimizer_step": self.optimizer_step,
            "updated_at": utc_now(),
        }
        if stacks_registered():
            payload["stack_signal"] = STACK_SIGNAL
        _write_json(self.run_dir / RANKS_DIR / f"{self.rank}.json", payload)


__all__ = [
    "ACTIVITIES",
    "STACK_SIGNAL",
    "RunActivity",
    "bind",
    "bind_run_dir",
    "current",
    "holding",
    "loader_timeout_error",
    "prepare_data_worker",
    "process_start_time",
    "register_stack_dump",
    "report",
    "stacks_registered",
    "wrap_worker_init",
    "write_worker_sidecar",
]
