"""Launch and process-group setup for one DDP training run."""

from __future__ import annotations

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


def init_rank_process_group(device: torch.device) -> None:
    """Initialize the rank process group with a 60-minute collective timeout."""
    if dist.is_initialized():
        return
    backend = "nccl" if device.type == "cuda" else "gloo"
    dist.init_process_group(backend=backend, timeout=PROCESS_GROUP_TIMEOUT)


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
        "torch.distributed.run",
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
    proc = subprocess.Popen(cmd, start_new_session=not owns_group)
    group = os.getpgrp() if owns_group else proc.pid
    try:
        while proc.poll() is None:
            if stop_requested():
                _stop_launcher(proc, group)
                break
            time.sleep(0.05)
        return proc.wait()
    except BaseException:
        _stop_launcher(proc, group)
        raise


def _stop_launcher(proc: subprocess.Popen, group: int) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
