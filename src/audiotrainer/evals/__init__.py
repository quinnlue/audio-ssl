"""Eval plugins: one class scores a trained model and returns metrics."""

from audiotrainer.evals.context import EvalContext
from audiotrainer.evals.rng import isolate_random_state
from audiotrainer.plugins import Eval, register_eval

# Register the built-in evals after Eval/register_eval are available.
from audiotrainer.evals.linear_probe import LinearProbe
from audiotrainer.evals.sft import SupervisedFineTuning

__all__ = [
    "Eval",
    "EvalContext",
    "LinearProbe",
    "SupervisedFineTuning",
    "isolate_random_state",
    "register_eval",
]
