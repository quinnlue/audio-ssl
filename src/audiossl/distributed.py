"""Process-group helpers that no-op in single-process runs.

Objectives and the trainer call these without branching on ``if distributed``.
``audiossl`` must not import ``audiotrainer``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist


def _initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    """This process's rank, or ``0`` without a process group."""
    if not _initialized():
        return 0
    return int(dist.get_rank())


def world_size() -> int:
    """Process-group size, or ``1`` without a process group."""
    if not _initialized():
        return 1
    return int(dist.get_world_size())


def is_main() -> bool:
    """Whether this process is rank 0 (always true without a process group)."""
    return rank() == 0


def barrier() -> None:
    """Synchronize ranks. No-op without a process group."""
    if not _initialized():
        return
    dist.barrier()


def _all_reduce_sum_inplace(tensor: torch.Tensor) -> None:
    """SUM-reduce ``tensor`` in place, moving CPU tensors to CUDA for NCCL."""
    if dist.get_backend() == "nccl" and tensor.device.type != "cuda" and torch.cuda.is_available():
        work = tensor.to(device=torch.device("cuda", torch.cuda.current_device()))
        dist.all_reduce(work, op=dist.ReduceOp.SUM)
        tensor.copy_(work.to(device=tensor.device))
        return
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)


def all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """Average ``tensor`` across ranks in place and return it."""
    if not _initialized():
        return tensor
    _all_reduce_sum_inplace(tensor)
    tensor.div_(world_size())
    return tensor


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    """Sum ``tensor`` across ranks in place and return it."""
    if not _initialized():
        return tensor
    _all_reduce_sum_inplace(tensor)
    return tensor


def all_reduce_any(flag: bool) -> bool:
    """Return whether ``flag`` is true on any rank."""
    if not _initialized():
        return bool(flag)
    device = torch.device("cpu")
    if dist.get_backend() == "nccl" and torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    tensor = torch.tensor(1 if flag else 0, dtype=torch.int32, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return bool(tensor.item())


def gather_objects(value: Any) -> list[Any]:
    """Gather picklable ``value`` from every rank. Rank order is preserved."""
    if not _initialized():
        return [value]
    gathered: list[Any] = [None] * world_size()
    dist.all_gather_object(gathered, value)
    return gathered


def broadcast_object(value: Any, src: int = 0) -> Any:
    """Broadcast a picklable object from ``src`` to every rank."""
    if not _initialized():
        return value
    payload = [value]
    dist.broadcast_object_list(payload, src=src)
    return payload[0]


__all__ = [
    "all_reduce_any",
    "all_reduce_mean",
    "all_reduce_sum",
    "barrier",
    "broadcast_object",
    "gather_objects",
    "is_main",
    "rank",
    "world_size",
]
