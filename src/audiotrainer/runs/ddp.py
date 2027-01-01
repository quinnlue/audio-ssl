"""Launch and process-group setup for one DDP training run."""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

PROCESS_GROUP_TIMEOUT = timedelta(minutes=60)
_LAUNCHER_PARENT = "REALSSL_DDP_WORKER_PID"
_RANK_PARENT = "REALSSL_DDP_LAUNCHER_PID"


def is_torchrun_rank() -> bool:
    """Whether this process was started by ``torch.distributed.run`` for DDP."""
    raw = os.environ.get("WORLD_SIZE")
    if raw is None:
        return False
    try:
        return int(raw) > 1
    except ValueError:
        return False


def rank_device(requested: str | torch.device) -> torch.device:
    """Map the worker device onto this rank's local GPU when using CUDA."""
    device = torch.device(requested)
    if device.type != "cuda":
        return torch.device("cpu") if device.type == "cpu" else device
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


def collective_timeout(minutes: float | None = None) -> timedelta:
    """Process-group timeout. ``minutes`` defaults to the historical 60."""
    if minutes is None:
        return PROCESS_GROUP_TIMEOUT
    return timedelta(minutes=float(minutes))


def init_rank_process_group(
    device: torch.device, *, timeout: timedelta | None = None,
) -> None:
    """Initialize the rank process group with the configured collective timeout."""
    if dist.is_initialized():
        return
    backend = "nccl" if device.type == "cuda" else "gloo"
    dist.init_process_group(backend=backend, timeout=timeout or PROCESS_GROUP_TIMEOUT)


def destroy_rank_process_group() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def visible_gpu_count() -> int:
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.device_count())


def assert_devices_available(devices: int, device: torch.device) -> None:
    """Reject ``devices`` larger than the visible GPU count before launch."""
    if devices <= 1 or device.type != "cuda":
        return
    visible = visible_gpu_count()
    if devices > visible:
        raise ValueError(
            f"devices={devices} exceeds visible GPU count {visible}"
        )


def _bind_to_parent(expected_pid: int) -> None:
    """On Linux, terminate the child if its owner exits unexpectedly."""

    if sys.platform != "linux":
        return
    pr_set_pdeathsig = 1
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(pr_set_pdeathsig, int(signal.SIGKILL), 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    if os.getppid() != expected_pid:
        raise RuntimeError("distributed process owner exited during startup")


def bind_rank_to_launcher() -> None:
    expected_pid = os.environ.get(_RANK_PARENT)
    if expected_pid is not None:
        _bind_to_parent(int(expected_pid))


def launch_training_ranks(
    config: Path,
    run_dir: Path,
    *,
    device: str,
    retry_failed: bool,
    nproc: int,
    stop_requested,
    smoke_steps: int | None = None,
) -> int:
    """Start ``torch.distributed.run`` and wait, forwarding stop signals."""

    cmd = [
        sys.executable,
        "-m",
        "audiotrainer.runs.ddp",
        "--standalone",
        f"--nproc-per-node={nproc}",
        "--max-restarts",
        "0",
        "--run-path",
        str(Path(__file__).with_name("worker.py").resolve()),
        str(config),
        str(run_dir),
        "--device",
        device,
    ]
    if retry_failed:
        cmd.append("--retry-failed")
    if smoke_steps is not None:
        cmd.extend(("--smoke-steps", str(smoke_steps)))
    # Torchrun's callable workers inherit the launcher group, so a queue-wide
    # forced stop also reaches ranks and their DataLoader children.
    owns_group = os.getpid() == os.getpgrp()
    env = {**os.environ, _LAUNCHER_PARENT: str(os.getpid()), "REALSSL_RUN_DIR": str(run_dir)}
    proc = subprocess.Popen(cmd, start_new_session=not owns_group, env=env)
    try:
        while proc.poll() is None:
            if stop_requested():
                _stop_launcher(proc)
                break
            time.sleep(0.05)
        return proc.wait()
    except BaseException:
        _stop_launcher(proc)
        raise


def _stop_launcher(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        # Torchrun has its own grace period for stopping ranks. Let it reap
        # them first. Killing the whole group here would kill this worker too.
        proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)

def _launch() -> None:
    from torch.distributed.run import main

    _bind_to_parent(int(os.environ[_LAUNCHER_PARENT]))
    os.environ[_RANK_PARENT] = str(os.getpid())
    run_dir = os.environ.get("REALSSL_RUN_DIR")
    if run_dir:
        from audiotrainer.runs.processes import register_run_process

        register_run_process(run_dir, role="launcher")
    main()


if __name__ == "__main__":
    _launch()
