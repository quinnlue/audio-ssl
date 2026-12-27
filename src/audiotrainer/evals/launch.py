"""Run evals in their own process, one at a time, and collect their results."""

from __future__ import annotations

import gc
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from audiotrainer.runs.files import write_json_atomic

WORK_PREFIX = ".evals-"
_POLL_SECONDS = 0.05
_WAIT_CALLBACK_SECONDS = 10.0
# An eval about to finish keeps its result when a stop arrives. A longer one is killed.
_STOP_GRACE_SECONDS = 2.0
_EXIT_GRACE_SECONDS = 10.0
_LOG_TAIL_LINES = 40
_LAUNCHER_VARIABLES = frozenset({
    "WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "GROUP_WORLD_SIZE",
    "ROLE_RANK", "ROLE_NAME", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
})
_LAUNCHER_PREFIXES = ("TORCHELASTIC_", "PET_", "REALSSL_DDP_")

# Bound to the parent before the slow imports, so no orphan is left at any point.
_BOOTSTRAP = """\
import ctypes, os, sys
if sys.platform == "linux":
    ctypes.CDLL(None).prctl(1, 9, 0, 0, 0)  # PR_SET_PDEATHSIG, SIGKILL
if os.getppid() != int(sys.argv[1]):
    sys.exit("the process that started this eval has exited")
from audiotrainer.evals.child import main
main(sys.argv[2])
"""


def eval_environment(device: torch.device) -> dict[str, str]:
    """This process's environment with one GPU, or none for a CPU run, and no launcher."""
    env = {
        key: value for key, value in os.environ.items()
        if key not in _LAUNCHER_VARIABLES and not key.startswith(_LAUNCHER_PREFIXES)
    }
    if device.type != "cuda":
        env["CUDA_VISIBLE_DEVICES"] = ""
        return env
    index = device.index
    if index is None:
        index = torch.cuda.current_device() if torch.cuda.is_initialized() else 0
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        env["CUDA_VISIBLE_DEVICES"] = str(index)
    else:
        entries = [entry.strip() for entry in visible.split(",") if entry.strip()]
        if index >= len(entries):
            raise RuntimeError(f"cuda:{index} is not in CUDA_VISIBLE_DEVICES={visible!r}")
        env["CUDA_VISIBLE_DEVICES"] = entries[index]
    return env


def clear_work_folders(run_dir: Path) -> None:
    """Remove what a killed worker left. The caller holds the run lock."""
    for prefix in (WORK_PREFIX, ".wait-"):
        for folder in run_dir.glob(f"{prefix}*"):
            shutil.rmtree(folder, ignore_errors=True)


def _exit_code(process: subprocess.Popen) -> int | None:
    """The exit code, without reaping: until then the process group id cannot be reused."""
    if not hasattr(os, "waitid"):
        return process.poll()
    info = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    if info is None:
        return None
    return info.si_status if info.si_code == os.CLD_EXITED else -info.si_status


def _end(process: subprocess.Popen) -> None:
    """Kill the eval process and everything it started."""
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()
    process.wait()


def _tail(log: Path, start: int) -> str:
    try:
        with log.open("rb") as stream:
            stream.seek(max(start, log.stat().st_size - 16_000))
            text = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-_LOG_TAIL_LINES:])


def _died(code: int | None, log: Path, start: int) -> dict[str, Any]:
    if code is not None and code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = f"signal {-code}"
        message = f"the eval process was killed by {name}"
        if -code == signal.SIGKILL:
            message += " (often the machine running out of memory)"
    else:
        message = f"the eval process exited with code {code} before it returned a result"
    return {"type": "EvalProcessDied", "message": message, "traceback_tail": _tail(log, start)}


def run_eval_processes(
    entries: Sequence[dict[str, Any]],
    *,
    job: dict[str, Any],
    run_dir: Path,
    device: torch.device,
    on_start: Callable[[int], None],
    on_record: Callable[[int, dict[str, Any]], None],
    on_death: Callable[[int, dict[str, Any]], None],
    should_stop: Callable[[], bool],
    on_wait: Callable[[], None] | None = None,
) -> bool:
    """Run ``entries`` in order and report each result as it arrives.

    One process runs them all, to pay its startup once. When an eval takes the
    process down, only that eval is reported to ``on_death`` and a new process runs
    the rest. Returns false when ``should_stop`` ended the work early.
    """
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    work = Path(tempfile.mkdtemp(prefix=WORK_PREFIX, dir=run_dir))
    try:
        first = 0
        while first < len(entries):
            if should_stop():
                return False
            pending = first
            first = _run_process(
                entries, first, work=work, job=job, run_dir=run_dir, device=device,
                on_start=on_start, on_record=on_record, on_death=on_death,
                should_stop=should_stop, on_wait=on_wait,
            )
            if first < 0:
                return False
            assert first > pending, "an eval process made no progress"
        return True
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _run_process(
    entries, first, *, work, job, run_dir, device, on_start, on_record, on_death, should_stop, on_wait,
) -> int:
    """Run one process and return the next entry to run, or -1 after a stop."""
    evals_dir = run_dir / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)
    logs = [evals_dir / f"{entry['name']}.log" for entry in entries]
    starts = [log.stat().st_size if log.exists() else 0 for log in logs]
    stop_file = work / "stop"
    job_path = work / f"job-{first}.json"
    write_json_atomic(job_path, {
        **job, "work": str(work), "first": first,
        "evals": [{**entry, "log": str(log)} for entry, log in zip(entries, logs, strict=True)],
    })
    on_start(first)
    try:
        with logs[first].open("ab") as stream:
            process = subprocess.Popen(
                [sys.executable, "-c", _BOOTSTRAP, str(os.getpid()), str(job_path)],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                env=eval_environment(device), start_new_session=True,
            )
    except (OSError, RuntimeError) as exc:
        on_death(first, {
            "type": type(exc).__name__, "message": f"could not start the eval process: {exc}",
            "traceback_tail": "",
        })
        return first + 1

    current = first
    deadline: float | None = None
    stopping = False
    last_wait = time.monotonic()
    try:
        while True:
            code = _exit_code(process)  # Before the results: they are complete once it is set.
            restart = False
            while current < len(entries) and (work / f"{current}.json").exists():
                result = json.loads((work / f"{current}.json").read_text(encoding="utf-8"))
                on_record(current, result["record"])
                restart = result["restart"]
                current += 1
                if current < len(entries) and not restart and not stopping:
                    on_start(current)
            finished = current == len(entries) or restart
            if code is not None:
                break
            now = time.monotonic()
            if finished and deadline is None:
                deadline = now + _EXIT_GRACE_SECONDS
            if not finished and not stopping and should_stop():
                stopping = True
                stop_file.touch()
                deadline = now + _STOP_GRACE_SECONDS
            if deadline is not None and now >= deadline:
                break
            if on_wait is not None and now - last_wait >= _WAIT_CALLBACK_SECONDS:
                on_wait()
                last_wait = now
            time.sleep(_POLL_SECONDS)
    finally:
        _end(process)

    if finished:
        return current
    if code is not None and code < 0 and not stopping:
        # A signal sent to all processes can reach the eval just before this one.
        limit = time.monotonic() + 1.0
        while not (stopping := should_stop()) and time.monotonic() < limit:
            time.sleep(_POLL_SECONDS)
    if stopping:
        return -1
    if current == first or (work / f"{current}.started").exists():
        on_death(current, _died(code, logs[current], starts[current]))
        return current + 1
    return current  # It left between two evals: no one to blame, and one is done.


__all__ = ["clear_work_folders", "eval_environment", "run_eval_processes"]
