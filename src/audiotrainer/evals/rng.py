"""Save and restore process-wide random state around evals and validation."""

from __future__ import annotations

import random
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch


def capture_random_state() -> dict[str, Any]:
    """Snapshot Python, optional NumPy, and torch CPU/CUDA generators."""

    numpy_state = None
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        numpy_state = numpy.random.get_state()
    cuda_states = None
    if torch.cuda.is_available():
        cuda_states = torch.cuda.get_rng_state_all()
    return {
        "python": random.getstate(),
        "numpy": numpy_state,
        "torch": torch.get_rng_state(),
        "cuda": cuda_states,
    }


def restore_random_state(state: dict[str, Any]) -> None:
    """Restore a snapshot from :func:`capture_random_state`."""

    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    cuda_states = state.get("cuda")
    if cuda_states is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in cuda_states])
    numpy_state = state.get("numpy")
    numpy = sys.modules.get("numpy")
    if numpy_state is not None and numpy is not None:
        numpy.random.set_state(numpy_state)


def seed_all(seed: int) -> None:
    """Seed Python, optional NumPy, and torch CPU/CUDA generators from ``seed``."""

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        numpy.random.seed(seed % (2**32))


@contextmanager
def isolate_random_state(*, seed: int | None = None) -> Iterator[None]:
    """Keep evals and custom validators from changing training RNG streams.

    Restores Python's ``random``, NumPy if it is imported, and torch's CPU and
    all CUDA states even when the wrapped block raises. When ``seed`` is given,
    those generators are reseeded after the snapshot so eval order cannot
    change results.
    """

    snapshot = capture_random_state()
    try:
        if seed is not None:
            seed_all(seed)
        yield
    finally:
        restore_random_state(snapshot)


__all__ = [
    "capture_random_state",
    "isolate_random_state",
    "restore_random_state",
    "seed_all",
]
