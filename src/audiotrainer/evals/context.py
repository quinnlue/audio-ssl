"""EvalContext passed to every :meth:`Eval.run`."""

from __future__ import annotations

import os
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
_SMOKE_FIT_STEPS = 2
PREDICTIONS_FILENAME = "predictions.parquet"


class EvalContext:
    """Runtime helpers for one eval invocation.

    ``out_dir`` is created on first use. ``load_objective`` builds the trained
    objective only when called. ``embed`` returns CPU tensors. ``fit`` trains, and
    ``save_predictions`` keeps one row per example.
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
        spec: Any = None,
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
        self._spec = spec
        self._fits = 0

    @property
    def out_dir(self) -> Path:
        """Directory ``evals/<name>/step_<N>/`` for predictions and other eval files."""

        self._out_dir.mkdir(parents=True, exist_ok=True)
        return self._out_dir

    def embed(
        self,
        model: AudioModel,
        loader: DataLoader | Iterable[Any],
        *,
        pooling: Pooling = "mean",
        max_batches: int | None = None,
        return_keys: bool = False,
    ) -> tuple[Any, ...]:
        """Return ``(embeddings, labels)`` on CPU.

        ``labels`` is ``None`` when batches have none. The model is put in eval
        mode with gradients disabled; the previous training mode is restored.
        With ``return_keys`` a third item lists each example's key, which is its
        position in the loader when the data has no keys.
        """

        if pooling not in {"mean", "cls", "model"}:
            raise ValueError(
                f"embed pooling must be 'mean', 'cls', or 'model', got {pooling!r}"
            )
        limit = _combine_batch_limits(max_batches, self.max_batches)
        was_training = model.training
        embeddings: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        keys: list[str] = []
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
                    keys.extend(batch_keys(audio, len(keys)))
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
        return (features, targets, keys) if return_keys else (features, targets)

    @property
    def run_spec(self):
        """The run's config: ``train``, ``data`` and so on."""

        if self._spec is None:
            from audiotrainer.runs.spec import load_run_spec_from_run_folder

            self._spec = load_run_spec_from_run_folder(self.run_dir)
        return self._spec

    def loader_config(self):
        """The run's DataLoader settings (``run.loader``): workers, pinning and so on."""

        from audiossl.config.run import LoaderConfig

        return LoaderConfig() if self._spec is None else self._spec.run_config(self.run_dir).loader

    def fit(
        self,
        model: AudioModel,
        *,
        objective: Any,
        trainer: Any,
        data: Any,
        loader: Any = None,
    ):
        """Train ``model`` in place on ``data`` and return the trained objective.

        ``objective`` and ``trainer`` are config objects, or mappings as under
        ``train`` in a run config. ``data`` is a data source, or a mapping as under
        ``data``. ``loader`` defaults to the run's ``run.loader``. The logs go to
        ``out_dir/fit``, and to ``fit-2`` and so on for later calls. Nothing is added
        to the run's metrics, checkpoints or W&B. One device only. Under
        ``realssl check`` it stops after 2 steps.
        """
        from audiotrainer.evals.fit import fit_model

        if self._train_config is None:
            raise RuntimeError("ctx.fit is unavailable: the run's training config was not provided")
        self._fits += 1
        return fit_model(
            model,
            self._train_config,
            objective=objective,
            trainer=trainer,
            data=data,
            loader=self.loader_config() if loader is None else loader,
            run_dir=self.out_dir / ("fit" if self._fits == 1 else f"fit-{self._fits}"),
            stop_after=_SMOKE_FIT_STEPS if self.smoke else None,
        )

    def save_predictions(self, rows: Iterable[Mapping[str, Any]]) -> Path:
        """Write ``rows`` to ``out_dir/predictions.parquet`` and return its path.

        Every row has the same string column names, including ``key`` with the
        example's key as text. Tensors become numbers or lists.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = [{name: _plain(value) for name, value in row.items()} for row in rows]
        if not table:
            raise ValueError("save_predictions needs at least one row")
        columns = set(table[0])
        for index, row in enumerate(table):
            for name in row:
                if not isinstance(name, str):
                    raise ValueError(
                        f"save_predictions: row {index} has column {name!r}, expected text"
                    )
            if not isinstance(row.get("key"), str):
                raise ValueError(
                    f"save_predictions: row {index} has key={row.get('key')!r}, expected text"
                )
            if set(row) != columns:
                raise ValueError(
                    f"save_predictions: row {index} has columns {sorted(row)}, "
                    f"but row 0 has {sorted(columns)}"
                )
        path = self.out_dir / PREDICTIONS_FILENAME
        temporary = path.with_name(path.name + ".tmp")
        pq.write_table(pa.Table.from_pylist(table), temporary)
        os.replace(temporary, path)
        return path

    def load_objective(self):
        """Build the trained objective, including heads, from the scored checkpoint."""

        if self._objective is not None:
            return self._objective
        if self._train_config is None or self._objective_state is None:
            raise RuntimeError("load_objective is unavailable: checkpoint objective state was not provided")

        from audiossl.modelling.objectives.objective import build_objective, resolve_objective_class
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
        objective_cls = resolve_objective_class(self._train_config.objective)
        generator = None
        if objective_cls.uses_generator:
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


def _plain(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):  # NumPy
        return value.tolist()
    return value


def batch_keys(batch: AudioBatch, seen: int) -> list[str]:
    """The keys of ``batch``, or the positions of its examples after ``seen`` others."""
    if batch.keys is not None:
        return list(batch.keys)
    return [str(seen + index) for index in range(batch.x.shape[0])]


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
