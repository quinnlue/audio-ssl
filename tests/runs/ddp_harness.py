"""Spawn 2 CPU ranks with gloo and a hard timeout."""

from __future__ import annotations

import os
import socket
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

DEFAULT_TIMEOUT_SEC = 90


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _rank_entry(
    rank: int,
    world_size: int,
    port: int,
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    out_dir: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["OMP_NUM_THREADS"] = "1"
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        result = fn(rank, world_size, *args)
        torch.save(result, Path(out_dir) / f"rank{rank}.pt")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_ranks(
    fn: Callable[..., Any],
    *,
    args: tuple[Any, ...] = (),
    world_size: int = 2,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    out_dir: str | Path,
) -> list[Any]:
    """Run ``fn(rank, world_size, *args)`` on ``world_size`` processes.

    Fails the test if any rank is still alive after ``timeout`` seconds.
    """

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(
            target=_rank_entry,
            args=(rank, world_size, port, fn, args, str(out_path)),
        )
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    alive = []
    for proc in procs:
        proc.join(timeout)
        if proc.is_alive():
            alive.append(proc)
    if alive:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
                proc.join(5)
        raise TimeoutError(f"DDP ranks exceeded {timeout}s; possible deadlock")
    failed = [proc.exitcode for proc in procs if proc.exitcode != 0]
    if failed:
        raise RuntimeError(f"DDP ranks exited with codes {[proc.exitcode for proc in procs]}")
    return [
        torch.load(out_path / f"rank{rank}.pt", map_location="cpu", weights_only=False)
        for rank in range(world_size)
    ]
