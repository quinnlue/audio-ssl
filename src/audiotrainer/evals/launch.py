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
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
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

# The group leader watches a pipe held only by the trainer. It can kill the group
# even while the eval is blocked in Python or native code.
_WATCH_PARENT = """\
import os, signal, sys
os.read(int(sys.argv[1]), 1)
os.killpg(os.getpgrp(), signal.SIGKILL)
"""
_BOOTSTRAP = """\
import os, sys
if os.getppid() != int(sys.argv[1]):
    sys.exit("the process that started this eval has exited")
from audiotrainer.evals.child import main
main(sys.argv[2])
"""


@contextmanager
def _eval_group() -> Iterator[int]:
    reader, writer = os.pipe()
    try:
        guard = subprocess.Popen(
            [sys.executable, "-c", _WATCH_PARENT, str(reader)],
            stdin=subprocess.DEVNULL, pass_fds=(reader,), process_group=0,
        )
        try:
            yield guard.pid
        finally:
            try:
                os.killpg(guard.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            guard.wait()
    finally:
        os.close(reader)
        os.close(writer)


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
    """Run each entry in a fresh process, in order. Return false after a stop."""
    gc.collect()
    evals_dir = run_dir / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=WORK_PREFIX, dir=run_dir) as directory:
        work = Path(directory)
        for index, entry in enumerate(entries):
            if should_stop():
                return False
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            result_path = work / "result.json"
            result_path.unlink(missing_ok=True)
            log = evals_dir / f"{entry['name']}.log"
            start = log.stat().st_size if log.exists() else 0
            job_path = work / "job.json"
            write_json_atomic(job_path, {**job, "eval": entry["eval"], "result": str(result_path)})
            on_start(index)
            code = _run_process(job_path, result_path, log, device, should_stop, on_wait)
            if result_path.exists():
                on_record(index, json.loads(result_path.read_text(encoding="utf-8")))
            elif should_stop():
                return False
            else:
                on_death(index, code if isinstance(code, dict) else _died(code, log, start))
    return True


def _run_process(job_path, result_path, log, device, should_stop, on_wait) -> int | dict | None:
    process = None
    try:
        with _eval_group() as group, log.open("ab") as stream:
            process = subprocess.Popen(
                [sys.executable, "-c", _BOOTSTRAP, str(os.getpid()), str(job_path)],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                env=eval_environment(device), process_group=group,
            )
            code = _wait_for_process(process, result_path, should_stop, on_wait)
    except (OSError, RuntimeError) as exc:
        if process is not None:
            raise
        return {
            "type": type(exc).__name__, "message": f"could not start the eval process: {exc}",
            "traceback_tail": "",
        }
    finally:
        if process is not None:
            process.wait()
    if code is not None and code < 0 and not result_path.exists():
        # A signal sent to all processes can reach the eval just before this one.
        limit = time.monotonic() + 1.0
        while not should_stop() and time.monotonic() < limit:
            time.sleep(_POLL_SECONDS)
    return code


def _wait_for_process(process, result_path, should_stop, on_wait) -> int | None:
    deadline = None
    last_wait = time.monotonic()
    while (code := _exit_code(process)) is None:
        now = time.monotonic()
        if deadline is None:
            if result_path.exists():
                deadline = now + _EXIT_GRACE_SECONDS
            elif should_stop():
                deadline = now + _STOP_GRACE_SECONDS
        if deadline is not None and now >= deadline:
            break
        if on_wait is not None and now - last_wait >= _WAIT_CALLBACK_SECONDS:
            on_wait()
            last_wait = now
        time.sleep(_POLL_SECONDS)
    return code


__all__ = ["clear_work_folders", "eval_environment", "run_eval_processes"]
