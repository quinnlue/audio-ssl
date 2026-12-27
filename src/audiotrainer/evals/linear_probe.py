"""Built-in linear probe: ridge regression on frozen embeddings."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from audiossl.config.json_loader import _build_dataclass
from audiossl.config.run import LoaderConfig

from audiotrainer.audio_data import LocalAudioSource
from audiotrainer.evals.context import EvalContext
from audiotrainer.plugins import DATA_SOURCES, Eval, register_eval


def _data_source(payload: dict[str, Any] | None, ctx: EvalContext):
    from audiotrainer.runs.spec import load_run_spec_from_run_folder

    if payload is None:
        spec = load_run_spec_from_run_folder(ctx.run_dir)
        return spec.data, spec.train.trainer.batch
    type_name = payload.get("type")
    if not isinstance(type_name, str):
        raise ValueError("linear_probe.data.type must be str")
    try:
        cls = DATA_SOURCES[type_name]
    except KeyError as exc:
        available = ", ".join(sorted(DATA_SOURCES))
        raise ValueError(
            f"linear_probe.data.type={type_name!r} is not registered; available: {available}"
        ) from exc
    fields = {key: value for key, value in payload.items() if key != "type"}
    source = _build_dataclass(cls, fields, "linear_probe.data", strict_scalars=True)
    validate = getattr(source, "validate", None)
    if callable(validate):
        validate()
    from audiotrainer.runs.spec import load_run_spec_from_run_folder

    spec = load_run_spec_from_run_folder(ctx.run_dir)
    if isinstance(source, LocalAudioSource):
        source.check_processor(spec.train.model.processor)
    return source, spec.train.trainer.batch


def _ridge_weights(features: torch.Tensor, labels: torch.Tensor, l2: float) -> torch.Tensor:
    classes = int(labels.max().item()) + 1
    targets = torch.nn.functional.one_hot(labels.long(), num_classes=classes).to(features.dtype)
    ones = torch.ones(features.shape[0], 1, dtype=features.dtype)
    design = torch.cat([features, ones], dim=1)
    gram = design.T @ design
    penalty = torch.eye(gram.shape[0], dtype=features.dtype) * float(l2)
    penalty[-1, -1] = 0.0
    rhs = design.T @ targets
    return torch.linalg.solve(gram + penalty, rhs)


def _standardize(
    train_x: torch.Tensor, other_x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    mean = train_x.mean(dim=0)
    std = train_x.std(dim=0, unbiased=False).clamp_min(1e-6)
    return (train_x - mean) / std, (other_x - mean) / std


@register_eval("linear_probe")
class LinearProbe(Eval):
    """Closed-form ridge probe on pooled embeddings.

    ``data`` is a run-config data source entry and must provide labels. When
    omitted, the run's own data source is used. Features are standardized with
    training statistics; accuracy is measured on the validation loader.
    """

    data: dict[str, Any] | None = None
    pooling: str = "mean"
    l2: float = 1.0
    batch_size: int = 8

    def validate(self) -> None:
        if self.pooling not in {"mean", "cls", "model"}:
            raise ValueError(
                f"linear_probe.pooling must be 'mean', 'cls', or 'model', got {self.pooling!r}"
            )
        if isinstance(self.l2, bool) or not isinstance(self.l2, (int, float)) or self.l2 < 0:
            raise ValueError(f"linear_probe.l2 must be a number >= 0, got {self.l2!r}")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError(
                f"linear_probe.batch_size must be int >= 1, got {self.batch_size!r}"
            )
        if self.data is not None and not isinstance(self.data, dict):
            raise ValueError("linear_probe.data must be a mapping or omitted")

    def run(self, model, ctx: EvalContext) -> dict[str, float]:
        source, batch = _data_source(self.data, ctx)
        batch = replace(
            batch,
            per_device_batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
        )
        loader_cfg = LoaderConfig(num_workers=0)
        generator = torch.Generator().manual_seed(ctx.seed)
        train_loader = source.make_train_loader(
            batch, loader_cfg, generator=generator
        )
        val_loader = source.make_val_loader(
            batch, loader_cfg, generator=torch.Generator().manual_seed(ctx.seed + 1)
        )
        if val_loader is None:
            raise ValueError(
                "linear_probe needs a validation split; set data.num_val_examples "
                "or provide a data source with validation examples"
            )
        train_x, train_y = ctx.embed(model, train_loader, pooling=self.pooling)
        val_x, val_y = ctx.embed(model, val_loader, pooling=self.pooling)
        if train_y is None or val_y is None:
            raise ValueError("linear_probe data source must provide labels")
        train_x, val_x = _standardize(train_x.float(), val_x.float())
        weights = _ridge_weights(train_x, train_y, float(self.l2))
        ones = torch.ones(val_x.shape[0], 1, dtype=val_x.dtype)
        logits = torch.cat([val_x, ones], dim=1) @ weights
        pred = logits.argmax(dim=1)
        accuracy = float((pred == val_y.long()).float().mean().item())
        return {"accuracy": accuracy}


__all__ = ["LinearProbe"]
