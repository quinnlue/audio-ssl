"""Validate and normalize metrics returned by :meth:`Eval.run`."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

import torch

_METRIC_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]*$")


class EvalResultError(ValueError):
    """The eval returned a value the library cannot store as a score."""


def normalize_eval_metrics(result: Any) -> dict[str, float]:
    """Return finite float metrics, converting one-element tensors.

    Raises :class:`EvalResultError` when the mapping is empty, a name is
    illegal, a value is not a finite number, or a tensor is not scalar.
    """

    if not isinstance(result, Mapping):
        raise EvalResultError(
            f"eval.run must return a dict of metrics, got {type(result).__name__}"
        )
    if not result:
        raise EvalResultError("eval.run must return a non-empty dict of metrics")

    metrics: dict[str, float] = {}
    for key, value in result.items():
        if not isinstance(key, str) or not _METRIC_NAME.fullmatch(key):
            raise EvalResultError(
                "eval metric names must match "
                f"{_METRIC_NAME.pattern!r}, got {key!r}"
            )
        metrics[key] = _as_finite_float(key, value)
    return metrics


def _as_finite_float(name: str, value: Any) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise EvalResultError(
                f"eval metric {name!r} tensor must have one element, "
                f"got shape {tuple(value.shape)}"
            )
        value = value.detach().cpu().item()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvalResultError(
            f"eval metric {name!r} must be a finite number, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise EvalResultError(
            f"eval metric {name!r} is not finite ({number}); refusing to store it as a score"
        )
    return number


__all__ = ["EvalResultError", "normalize_eval_metrics"]
