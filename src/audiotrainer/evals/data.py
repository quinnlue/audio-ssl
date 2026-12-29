"""Data source entries inside evals: the same JSON as ``data`` in a run config."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from audiossl.config.json_loader import _build_dataclass

from audiotrainer.audio_data import LocalAudioSource
from audiotrainer.data import DataSource
from audiotrainer.evals.context import EvalContext
from audiotrainer.plugins import DATA_SOURCES


def build_data_source(
    payload: Mapping[str, Any], field: str, processor: Any = None, *, uses_labels: bool = False
) -> DataSource:
    """Build and validate the data source that ``payload`` describes."""
    type_name = payload.get("type")
    if not isinstance(type_name, str):
        raise ValueError(f"{field}.type must be str, got {type_name!r}")
    try:
        cls = DATA_SOURCES[type_name]
    except KeyError as exc:
        available = ", ".join(sorted(DATA_SOURCES))
        raise ValueError(
            f"{field}.type={type_name!r} is not registered; available: {available}"
        ) from exc
    fields = {key: value for key, value in payload.items() if key != "type"}
    source = _build_dataclass(cls, fields, field, strict_scalars=True)
    source.validate()
    if isinstance(source, LocalAudioSource):
        if processor is not None:
            source.check_processor(processor)
        if uses_labels:
            source.check_label_names()
    return source


def eval_data_source(
    payload: Mapping[str, Any] | None, field: str, ctx: EvalContext, *, uses_labels: bool = False
) -> DataSource:
    """The data source of an eval's ``data`` field, or the run's own when it is left out."""
    if payload is None:
        source = ctx.run_spec.data
        if uses_labels and isinstance(source, LocalAudioSource):
            source.check_label_names()
        return source
    return build_data_source(
        payload, field, ctx.run_spec.train.model.processor, uses_labels=uses_labels,
    )


__all__ = ["build_data_source", "eval_data_source"]
