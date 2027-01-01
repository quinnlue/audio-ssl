"""Per-run process identity: PID plus Linux start time, so a reused PID is left alone."""

from __future__ import annotations

import json
import os
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audiotrainer.runs.files import write_json_atomic

PROCESSES_DIR = "processes"
RANKS_DIR = "ranks"
WORKERS_DIR = "workers"
STACK_SIGNAL_NAME = "SIGUSR1"
_RUN_DIR_ENV = "REALSSL_RUN_DIR"


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    start_time: int
    role: str = "process"
    rank: int | None = None
    stack_signal: str | None = None


def linux_start_time(pid: int) -> int | None:
    """Return ``/proc/<pid>/stat`` field 22 (starttime), or None if the PID is gone."""

    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    fields = raw[rparen + 2 :].split()
    # After ``comm``, field 3 is index 0; starttime is field 22, index 19.
    if len(fields) < 20:
        return None
    try:
        return int(fields[19])
    except ValueError:
        return None


def linux_process_state(pid: int) -> str | None:
    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    fields = raw[rparen + 2 :].split()
    return fields[0] if fields else None


def linux_ppid(pid: int) -> int | None:
    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    fields = raw[rparen + 2 :].split()
    if len(fields) < 2:
        return None
    try:
        return int(fields[1])
    except ValueError:
        return None


def process_is_live(pid: int, start_time: int | None) -> bool:
    """True when ``pid`` is still the same live process (not a zombie, not reused).

    ``start_time`` must be the value recorded for this run. A missing start time
    is never treated as a match.
    """

    if start_time is None:
        return False
    current = linux_start_time(pid)
    if current is None or current != int(start_time):
        return False
    state = linux_process_state(pid)
    return state is not None and state != "Z"


def run_dir_from_env() -> Path | None:
    raw = os.environ.get(_RUN_DIR_ENV)
    if not raw:
        return None
    return Path(raw)


def bind_run_dir(run_dir: Path) -> None:
    os.environ[_RUN_DIR_ENV] = str(Path(run_dir).resolve())


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, str) and value.strip():
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _identity_from_payload(payload: dict[str, Any], *, role: str) -> ProcessIdentity | None:
    """Build an identity only from stored pid and start_time. Never infer start_time."""

    pid = _as_int(payload.get("pid"))
    start_time = _as_int(payload.get("start_time"))
    if pid is None or pid <= 1 or start_time is None:
        return None
    rank = payload.get("rank")
    rank_i = _as_int(rank) if rank is not None else None
    stack = payload.get("stack_signal")
    return ProcessIdentity(
        pid=pid,
        start_time=start_time,
        role=str(payload.get("role") or role),
        rank=rank_i,
        stack_signal=stack if isinstance(stack, str) and stack else None,
    )


def register_run_process(
    run_dir: str | Path | None = None,
    *,
    role: str,
    rank: int | None = None,
    stack_signal: str | None = None,
) -> ProcessIdentity | None:
    """Record this process's PID and start time under the run folder.

    Writing must never fail a run: a full disk is ignored.
    """

    folder = Path(run_dir) if run_dir is not None else run_dir_from_env()
    if folder is None:
        return None
    pid = os.getpid()
    start_time = linux_start_time(pid)
    if start_time is None:
        return None
    ident = ProcessIdentity(
        pid=pid, start_time=start_time, role=role, rank=rank, stack_signal=stack_signal,
    )
    name = role if rank is None else f"{role}-{rank}"
    if role == "data":
        name = f"data-{pid}"
    path = folder / PROCESSES_DIR / f"{name}.json"
    payload: dict[str, Any] = {
        "pid": pid,
        "start_time": start_time,
        "role": role,
    }
    if rank is not None:
        payload["rank"] = rank
    if stack_signal:
        payload["stack_signal"] = stack_signal
    try:
        write_json_atomic(path, payload)
    except OSError:
        return ident
    return ident


def announce_stack_signal(
    run_dir: str | Path | None = None,
    *,
    role: str,
    rank: int | None = None,
    stack_signal: str = STACK_SIGNAL_NAME,
) -> None:
    """Mark this process as safe to receive ``stack_signal``. Call only after the handler exists."""

    register_run_process(run_dir, role=role, rank=rank, stack_signal=stack_signal)


def register_data_worker(worker_id: int) -> None:  # noqa: ARG001
    """Identify a DataLoader worker. Does not announce ``stack_signal``."""

    register_run_process(role="data")


def _load_dir(folder: Path, *, role: str) -> list[ProcessIdentity]:
    found: list[ProcessIdentity] = []
    if not folder.is_dir():
        return found
    for path in sorted(folder.glob("*.json")):
        payload = _read_json(path)
        if payload is None:
            continue
        ident = _identity_from_payload(payload, role=role)
        if ident is not None:
            found.append(ident)
    return found


def _iter_registered(run_dir: Path) -> list[ProcessIdentity]:
    found: list[ProcessIdentity] = []
    status = _read_json(run_dir / "status.json") or {}
    ident = _identity_from_payload(status, role="worker")
    if ident is not None:
        found.append(ident)
    found.extend(_load_dir(run_dir / PROCESSES_DIR, role="process"))
    found.extend(_load_dir(run_dir / RANKS_DIR, role="rank"))
    # Activity sidecars from issue #33: workers/<pid>.json with pid and start_time.
    found.extend(_load_dir(run_dir / WORKERS_DIR, role="data"))
    return found


def _child_map() -> dict[int, list[int]]:
    children: dict[int, list[int]] = {}
    proc = Path("/proc")
    try:
        entries = list(proc.iterdir())
    except OSError:
        return children
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        ppid = linux_ppid(pid)
        if ppid is None:
            continue
        children.setdefault(ppid, []).append(pid)
    return children


def _descendants(root: int, children: dict[int, list[int]]) -> list[int]:
    ordered: list[int] = []
    stack = list(children.get(root, ()))
    seen = {root}
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        ordered.append(pid)
        stack.extend(children.get(pid, ()))
    return ordered


def collect_run_processes(run_dir: str | Path) -> list[ProcessIdentity]:
    """Live processes that belong to this run, including descendants.

    A registered PID is kept only when its stored start time still matches.
    Descendants of a verified process are included with the start time observed
    now, which covers DataLoader workers, the DDP launcher and ranks, eval
    children, and Hub upload processes. Process groups are not used.
    """

    run_dir = Path(run_dir)
    self_pid = os.getpid()
    verified: dict[int, ProcessIdentity] = {}
    for ident in _iter_registered(run_dir):
        if ident.pid == self_pid:
            continue
        if process_is_live(ident.pid, ident.start_time):
            verified[ident.pid] = ident
    children = _child_map()
    for ident in list(verified.values()):
        for pid in _descendants(ident.pid, children):
            if pid == self_pid or pid in verified:
                continue
            start_time = linux_start_time(pid)
            if start_time is None or not process_is_live(pid, start_time):
                continue
            verified[pid] = ProcessIdentity(pid=pid, start_time=start_time, role="descendant")
    return list(verified.values())


def stack_signal_targets(run_dir: str | Path, processes: list[ProcessIdentity]) -> list[ProcessIdentity]:
    """Processes that announced ``stack_signal``. Data workers are never guessed."""

    run_dir = Path(run_dir)
    announced: dict[tuple[int, int], str] = {}
    status = _read_json(run_dir / "status.json") or {}
    status_ident = _identity_from_payload(status, role="worker")
    status_stack = status.get("stack_signal")
    if (
        status_ident is not None
        and isinstance(status_stack, str)
        and status_stack
        and process_is_live(status_ident.pid, status_ident.start_time)
    ):
        announced[(status_ident.pid, status_ident.start_time)] = status_stack
    for ident in _iter_registered(run_dir):
        if ident.stack_signal and process_is_live(ident.pid, ident.start_time):
            announced[(ident.pid, ident.start_time)] = ident.stack_signal
    targets: list[ProcessIdentity] = []
    seen: set[tuple[int, int]] = set()
    for proc in processes:
        key = (proc.pid, proc.start_time)
        if key in seen:
            continue
        signal_name = announced.get(key)
        if signal_name == STACK_SIGNAL_NAME and process_is_live(proc.pid, proc.start_time):
            seen.add(key)
            targets.append(proc)
    return targets


def _open_pidfd(pid: int) -> int | None:
    opener = getattr(os, "pidfd_open", None)
    if opener is None:
        return None
    try:
        return int(opener(pid))
    except (ProcessLookupError, PermissionError, OSError):
        return None


def signal_if_same(ident: ProcessIdentity, signum: int) -> bool:
    """Send ``signum`` only when PID and stored start time still identify this process.

    On Linux, open a pidfd first, then re-check start time, then
    ``pidfd_send_signal``. That closes the reuse race between check and kill.
    """

    if ident.pid == os.getpid() or ident.start_time is None:
        return False
    sender = getattr(signal, "pidfd_send_signal", None)
    fd = _open_pidfd(ident.pid)
    if fd is not None and sender is not None:
        try:
            if not process_is_live(ident.pid, ident.start_time):
                return False
            sender(fd, signum)
            return True
        except (ProcessLookupError, PermissionError, OSError):
            return False
        finally:
            os.close(fd)
    if not process_is_live(ident.pid, ident.start_time):
        return False
    try:
        os.kill(ident.pid, signum)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def live_identities(processes: list[ProcessIdentity]) -> list[ProcessIdentity]:
    return [ident for ident in processes if process_is_live(ident.pid, ident.start_time)]


def refresh_run_processes(
    run_dir: str | Path, previous: list[ProcessIdentity],
) -> list[ProcessIdentity]:
    """Re-collect, keeping earlier identities that are still the same live process."""

    current = {(ident.pid, ident.start_time): ident for ident in collect_run_processes(run_dir)}
    for ident in previous:
        if process_is_live(ident.pid, ident.start_time):
            current[(ident.pid, ident.start_time)] = ident
    return list(current.values())


__all__ = [
    "PROCESSES_DIR",
    "RANKS_DIR",
    "WORKERS_DIR",
    "STACK_SIGNAL_NAME",
    "ProcessIdentity",
    "announce_stack_signal",
    "bind_run_dir",
    "collect_run_processes",
    "linux_start_time",
    "live_identities",
    "process_is_live",
    "refresh_run_processes",
    "register_data_worker",
    "register_run_process",
    "run_dir_from_env",
    "signal_if_same",
    "stack_signal_targets",
]
