"""EvalContext passed to every :meth:`Eval.run`."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import islice
from pathlib import Path
from typing import Any, Literal

import torch
from torch.utils.data import DataLoader

from audiossl.config.batch_dataclasses import AudioBatch
from audiossl.modelling.model import AudioModel
from audiossl.modelling.utils.pooling import masked_mean_pool

Pooling = Literal["mean", "cls", "model"]
_SMOKE_MAX_BATCHES = 2


class EvalContext:
    """Runtime helpers for one eval invocation.

    ``out_dir`` is created on first use. ``load_objective`` builds the trained
    objective only when called. ``embed`` returns CPU tensors.
    """

    def __init__(
        self,
        *,
        device: torch.device | str,
        seed: int,
        out_dir: str | Path,
        run_dir: str | Path,
        optimizer_step: int,
        smoke: bool = False,
        max_batches: int | None = None,
        checkpoint_path: str | Path | None = None,
        train_config: Any = None,
        objective_state: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.seed = int(seed)
        self._out_dir = Path(out_dir)
        self.run_dir = Path(run_dir)
        self.optimizer_step = int(optimizer_step)
        self.smoke = bool(smoke)
        if max_batches is None and self.smoke:
            max_batches = _SMOKE_MAX_BATCHES
        self.max_batches = max_batches
        self._checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self._train_config = train_config
        self._objective_state = objective_state
        self._objective = None

    @property
    def out_dir(self) -> Path:
        """Directory ``evals/<name>/`` for predictions and other eval files."""

        self._out_dir.mkdir(parents=True, exist_ok=True)
        return self._out_dir

    def embed(
        self,
        model: AudioModel,
        loader: DataLoader | Iterable[Any],
        *,
        pooling: Pooling = "mean",
        max_batches: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``(embeddings, labels)`` on CPU.

        ``labels`` is ``None`` when batches have none. The model is put in eval
        mode with gradients disabled; the previous training mode is restored.
        """

        if pooling not in {"mean", "cls", "model"}:
            raise ValueError(
                f"embed pooling must be 'mean', 'cls', or 'model', got {pooling!r}"
            )
        limit = _combine_batch_limits(max_batches, self.max_batches)
        was_training = model.training
        embeddings: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        saw_labels = False
        missing_labels = False
        try:
            model.eval()
            iterator: Iterable[Any] = loader
            if limit is not None:
                iterator = islice(iterator, limit)
            with torch.no_grad():
                for batch in iterator:
                    audio, batch_labels = _split_batch(batch)
                    audio = audio.to(self.device, non_blocking=True)
                    output = model(audio)
                    pooled = _pool_output(model, output, pooling)
                    embeddings.append(pooled.detach().cpu())
                    if batch_labels is None:
                        missing_labels = True
                    else:
                        saw_labels = True
                        labels.append(batch_labels.detach().cpu())
        finally:
            model.train(was_training)

        if not embeddings:
            raise RuntimeError("embed: loader produced zero batches")
        features = torch.cat(embeddings, dim=0)
        if saw_labels and missing_labels:
            raise RuntimeError("embed: some batches had labels and some did not")
        targets = torch.cat(labels, dim=0) if saw_labels else None
        return features, targets

    def load_objective(self):
        """Build the trained objective, including heads, from the scored checkpoint."""

        if self._objective is not None:
            return self._objective
        if self._train_config is None or self._objective_state is None:
            raise RuntimeError("load_objective is unavailable: checkpoint objective state was not provided")

        from audiossl.modelling.objectives import build_objective
        from audiossl.rng import new_manual_seed_generator
        from audiossl.runtime import derive_seed

        from audiotrainer.augment import AugmentationPipeline

        model = AudioModel(self._train_config.model)
        model.to(self.device)
        seed = model.applied_runtime.seed
        rng_device = model.applied_runtime.device
        augmentor = None
        if self._train_config.trainer.augmentor is not None:
            aug_gen = new_manual_seed_generator(derive_seed(seed, "augment"), rng_device)
            augmentor = AugmentationPipeline(
                self._train_config.trainer.augmentor, generator=aug_gen
            )
        generator = None
        from audiossl.modelling.registry import get_objective_registry

        try:
            objective_cls = get_objective_registry()[self._train_config.objective.type]
            uses_generator = bool(getattr(objective_cls, "uses_generator", False))
        except Exception:
            uses_generator = getattr(self._train_config.objective, "type", None) in {
                "jepa", "mae", "ufo", "wav2vec2", "hubert",
            }
        if uses_generator:
            generator = new_manual_seed_generator(
                derive_seed(seed, "objective/masking"), rng_device
            )
        objective = build_objective(
            model,
            self._train_config.objective,
            augmentor=augmentor,
            generator=generator,
        )
        objective.load_state_dict(self._objective_state, strict=True)
        objective.to(self.device)
        self._objective = objective
        return objective


def _combine_batch_limits(local: int | None, ctx_limit: int | None) -> int | None:
    values = [value for value in (local, ctx_limit) if value is not None]
    if not values:
        return None
    limit = min(values)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"max_batches must be a positive int or None, got {limit!r}")
    return limit


def _split_batch(batch: Any) -> tuple[AudioBatch, torch.Tensor | None]:
    if isinstance(batch, AudioBatch):
        return batch, batch.labels
    if isinstance(batch, Mapping) and "x" in batch:
        labels = batch.get("y", batch.get("labels"))
        audio = AudioBatch(
            x=batch["x"],
            mask=batch.get("mask")
            if batch.get("mask") is not None
            else torch.ones(batch["x"].shape[:2], dtype=torch.bool),
            labels=labels if isinstance(labels, torch.Tensor) else None,
        )
        return audio, audio.labels
    raise TypeError(
        f"embed loader must yield AudioBatch, got {type(batch).__name__}"
    )


def _pool_output(model: AudioModel, output: Any, pooling: Pooling) -> torch.Tensor:
    num_prefix = int(output.num_prefix_tokens)
    if pooling == "model":
        return model.get_cls(output)
    if pooling == "cls":
        if num_prefix < 1:
            raise ValueError(
                "embed pooling='cls' requires a prefix token, but the encoder "
                f"output has num_prefix_tokens={num_prefix}"
            )
        return output.z[:, 0]
    tokens = output.z[:, num_prefix:]
    mask = output.mask[:, num_prefix:]
    return masked_mean_pool(tokens, mask)


__all__ = ["EvalContext"]
