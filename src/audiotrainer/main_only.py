"""Long work on rank 0 while the other ranks wait outside any collective."""

from __future__ import annotations

import fcntl
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from audiossl.distributed import all_reduce_any, broadcast_object, is_main, world_size

_POLL_SECONDS = 0.1


def _never() -> bool:
    return False


def _held(path: Path) -> bool:
    """Whether another process still holds the lock. The kernel drops it at exit."""
    with path.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def _wait_for_main(folder: Path, stop_requested: Callable[[], bool]) -> None:
    done, lock, stop = folder / "done", folder / "lock", folder / "stop"
    told = False
    while not done.exists():
        if not told and stop_requested():
            stop.touch()
            told = True
        if not _held(lock) and not done.exists():
            raise RuntimeError("rank 0 exited while the other ranks waited for it")
        time.sleep(_POLL_SECONDS)


def run_on_main(
    work: Callable[[Callable[[], bool]], Any],
    *,
    directory: str | Path,
    stop_requested: Callable[[], bool] = _never,
) -> Any:
    """Run ``work(should_stop)`` on rank 0 and return its result on every rank.

    A collective has a time limit, so ranks other than 0 poll for a file in
    ``directory`` instead. They notice when rank 0 dies, and pass a stop that only
    they saw on to ``should_stop``. An exception in ``work`` is raised on all ranks.
    """
    if world_size() == 1:
        return work(stop_requested)

    folder = None
    lock = None
    outcome: dict[str, Any] = {}
    failure: Exception | None = None
    if is_main():
        try:
            folder = Path(tempfile.mkdtemp(prefix=".wait-", dir=directory))
            lock = (folder / "lock").open("wb")
            fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError as exc:
            failure = exc
            outcome = {"error": f"{type(exc).__name__}: {exc}"}
    shared = broadcast_object(None if outcome else folder)
    try:
        if shared is not None:
            if is_main():
                try:
                    outcome = {
                        "value": work(lambda: stop_requested() or (shared / "stop").exists())
                    }
                except Exception as exc:  # noqa: BLE001 — every rank has to fail together
                    failure = exc
                    outcome = {"error": f"{type(exc).__name__}: {exc}"}
                finally:
                    (shared / "done").touch()
            else:
                _wait_for_main(shared, stop_requested)
        outcome = broadcast_object(outcome)
        all_reduce_any(False)  # Every rank has now left the folder.
    finally:
        if lock is not None:
            lock.close()
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)
    if failure is not None:
        raise failure
    if "error" in outcome:
        raise RuntimeError(f"rank 0 failed: {outcome['error']}")
    return outcome["value"]


__all__ = ["run_on_main"]
