"""Eval plugins: one class scores a trained model and returns metrics."""

from audiotrainer.evals.context import EvalContext
from audiotrainer.evals.rng import isolate_random_state
from audiotrainer.plugins import Eval, register_eval

# Register the built-in probe after Eval/register_eval are available.
from audiotrainer.evals.linear_probe import LinearProbe

__all__ = [
    "Eval",
    "EvalContext",
    "LinearProbe",
    "isolate_random_state",
    "register_eval",
]
