"""Force-stop a hung run after a cooperative wait (``realssl stop --kill-after``)."""

from __future__ import annotations

import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

from audiotrainer.runs.files import RunLock
from audiotrainer.runs.processes import (
    collect_run_processes,
    live_identities,
    refresh_run_processes,
    signal_if_same,
    stack_signal_targets,
)
from audiotrainer.runs.stop import read_stop_request, request_stop

STACK_WAIT_SECONDS = 2.0
KILL_WAIT_SECONDS = 30.0
_POLL_SECONDS = 0.1
_ENDED_STATES = frozenset({"completed", "failed", "evals_failed", "stopped"})
_ACTIVE_STATES = frozenset({"pending", "running", "evaluating", "interrupted"})


def _read_status(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "status.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _state(run_dir: Path) -> str:
    return str(_read_status(run_dir).get("state") or "")


def _already_over(run_dir: Path) -> bool:
    state = _state(run_dir)
    if state in _ENDED_STATES and not RunLock.is_held(run_dir):
        return True
    return False


def _wait_until(deadline: float, predicate) -> bool:
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(_POLL_SECONDS)
    return predicate()


def _request_stacks(run_dir: Path, processes) -> None:
    signum = getattr(signal, "SIGUSR1", None)
    if signum is None:
        return
    for ident in stack_signal_targets(run_dir, processes):
        signal_if_same(ident, signum)


def _kill_run_processes(run_dir: Path) -> list:
    processes = collect_run_processes(run_dir)
    _request_stacks(run_dir, processes)
    time.sleep(STACK_WAIT_SECONDS)
    processes = refresh_run_processes(run_dir, processes)
    deadline = time.monotonic() + KILL_WAIT_SECONDS
    while True:
        processes = refresh_run_processes(run_dir, processes)
        live = live_identities(processes)
        if not live:
            return []
        for ident in live:
            signal_if_same(ident, signal.SIGKILL)
        if time.monotonic() >= deadline:
            processes = refresh_run_processes(run_dir, processes)
            return live_identities(processes)
        time.sleep(_POLL_SECONDS)


def _finalize_if_needed(run_dir: Path) -> None:
    from audiotrainer.runs.execute import persist_killed_stop

    status = _read_status(run_dir)
    state = str(status.get("state") or "")
    if state in {"completed", "evals_failed", "stopped"}:
        return
    if state == "failed" and status.get("ended") != "killed":
        # A run that failed on its own keeps that outcome.
        request = read_stop_request(run_dir)
        if request is None:
            return
        # Queue reconciliation may have marked a signal death as failed before
        # this command writes. A stop request means the operator ended it.
        persist_killed_stop(run_dir)
        return
    if state in _ACTIVE_STATES or state in {"", "failed"}:
        persist_killed_stop(run_dir)


def force_stop_run(run_dir: Path, *, kill_after: float, reason: str | None) -> int:
    """Request a stop, wait, then kill this run's processes if it is still alive.

    Returns 0 when the run is stopped or already over, 1 when processes remain.
    """

    run_dir = Path(run_dir)
    request_stop(run_dir, reason)
    print(f"{run_dir}: stop requested", flush=True)

    if _already_over(run_dir):
        print(f"{run_dir}: already {_state(run_dir)}", flush=True)
        return 0

    deadline = time.monotonic() + max(float(kill_after), 0.0)
    if _wait_until(deadline, lambda: _already_over(run_dir) or (
        _state(run_dir) == "stopped" and not RunLock.is_held(run_dir)
    )):
        state = _state(run_dir)
        print(f"{run_dir}: {state}", flush=True)
        return 0 if state in _ENDED_STATES or state == "stopped" else 0

    leftover = _kill_run_processes(run_dir)
    if leftover:
        pids = ", ".join(str(ident.pid) for ident in leftover)
        print(
            f"{run_dir}: processes still alive after {KILL_WAIT_SECONDS:g}s ({pids}); "
            "not marking the run stopped",
            file=sys.stderr,
            flush=True,
        )
        return 1

    # Give a live queue a moment to reconcile, then write the final state if needed.
    settle = time.monotonic() + 2.0
    _wait_until(settle, lambda: _state(run_dir) in _ENDED_STATES and not RunLock.is_held(run_dir))
    if RunLock.is_held(run_dir):
        print(
            f"{run_dir}: run lock is still held after the processes ended; "
            "not marking the run stopped",
            file=sys.stderr,
            flush=True,
        )
        return 1
    _finalize_if_needed(run_dir)
    state = _state(run_dir)
    print(f"{run_dir}: {state}", flush=True)
    return 0 if state == "stopped" or state in {"completed", "evals_failed"} else 1
