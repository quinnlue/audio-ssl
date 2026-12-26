"""Eval plugins: one class scores a trained model and returns metrics."""

from audiotrainer.evals.context import EvalContext
from audiotrainer.evals.rng import isolate_random_state
from audiotrainer.plugins import Eval, register_eval

__all__ = [
    "Eval",
    "EvalContext",
    "isolate_random_state",
    "register_eval",
]
