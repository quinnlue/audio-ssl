"""Built-in fine-tuning eval: train a classifier on the checkpoint and score it."""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from typing import Any

import torch

from audiossl.config import SFTHeadConfig, SFTObjectiveConfig, TrainerConfig, validate_config
from audiossl.config.json_loader import _build_value
from audiossl.config.validation_paths import validate_child, validation_message

from audiotrainer.evals.context import EvalContext, batch_keys
from audiotrainer.evals.data import build_data_source, eval_data_source
from audiotrainer.plugins import Eval, register_eval

_AUTOCAST = {"bfloat16": torch.bfloat16, "float16": torch.float16}


def _count_classes(source: Any, loader: Any) -> int | None:
    """How many classes the training split has, read without decoding any audio."""
    count = getattr(source, "num_classes", None)
    if type(count) is int:
        return count
    dataset = loader.dataset
    names = getattr(dataset, "label_names", None) or getattr(
        getattr(dataset, "manifest", None), "label_names", None
    )
    if names:
        return len(names)
    rows = getattr(dataset, "rows", None)
    if "label" in (getattr(rows, "column_names", None) or ()):
        return max(rows["label"]) + 1
    return None


@register_eval("sft")
class SupervisedFineTuning(Eval):
    """Fine-tune the checkpoint on labeled data and report validation accuracy.

    ``data`` is a run-config data source entry with labels and a validation split,
    by default the run's own. ``trainer`` is a trainer config, as under ``train.trainer``. With
    ``freeze_backbone`` only the classification head is trained. ``head`` defaults
    to one linear layer.
    """

    resolve_data = True
    _uses_labels = True

    trainer: dict[str, Any]
    data: dict[str, Any] | None = None
    freeze_backbone: bool = False
    backbone_lr_scale: float = 1.0
    label_smoothing: float = 0.0
    head: dict[str, Any] | None = None
    num_classes: int | None = None

    def _objective(self, num_classes: int) -> SFTObjectiveConfig:
        head = {"depth": 1, "hidden_dim": 1} if self.head is None else {"hidden_dim": 1, **self.head}
        if "hidden_dim" not in (self.head or {}) and head.get("depth") != 1:
            raise ValueError("sft.head.hidden_dim must be set when sft.head.depth is above 1")
        return SFTObjectiveConfig(
            num_classes=num_classes,
            head=_build_value(SFTHeadConfig, head, "sft.head", strict_scalars=True),
            freeze_backbone=self.freeze_backbone,
            backbone_lr_scale=self.backbone_lr_scale,
            label_smoothing=self.label_smoothing,
        )

    def validate(self) -> None:
        unknown = set(self.trainer) - {field.name for field in dataclass_fields(TrainerConfig)}
        if "devices" in unknown:
            raise ValueError("sft.trainer.devices is not a field: an eval trains on one device")
        trainer = _build_value(TrainerConfig, self.trainer, "sft.trainer", strict_scalars=True)
        validate_child("trainer", trainer, validate_config)
        objective = self._objective(2 if self.num_classes is None else self.num_classes)
        try:
            validate_config(objective)
        except (TypeError, ValueError) as exc:
            raise type(exc)(validation_message(objective, "sft", exc)) from exc

    def fingerprint(self) -> str:
        if self.data is None:
            return ""  # The library adds the run's own data.
        return build_data_source(self.data, "sft.data", uses_labels=True).fingerprint()

    def run(self, model, ctx: EvalContext) -> dict[str, float]:
        source = eval_data_source(self.data, "sft.data", ctx, uses_labels=True)
        trainer = _build_value(TrainerConfig, self.trainer, "sft.trainer", strict_scalars=True)
        loader = ctx.loader_config()
        val = source.make_val_loader(
            trainer.batch, loader, generator=torch.Generator().manual_seed(ctx.seed)
        )
        if val is None:
            raise ValueError("sft.data has no validation split; for type 'audio' set sft.data.val")
        train = source.make_train_loader(
            trainer.batch, loader, generator=torch.Generator().manual_seed(ctx.seed)
        )
        found = _count_classes(source, train)
        num_classes = found if self.num_classes is None else self.num_classes
        if num_classes is None or num_classes < 2:
            raise ValueError(
                f"sft.data (type {source.type_name!r}) has {num_classes or 'no known'} classes, but "
                "fine-tuning needs labels of at least 2. Set sft.num_classes, or use labeled data."
            )
        if found is not None and found > num_classes:
            raise ValueError(f"sft.num_classes={num_classes}, but sft.data has {found} classes")
        objective = ctx.fit(
            model, objective=self._objective(num_classes), trainer=trainer, data=source, loader=loader,
        )
        return self._validate_split(objective, val, trainer, num_classes, ctx)

    def _validate_split(self, objective, loader, trainer, num_classes, ctx) -> dict[str, float]:
        precision = trainer.mixed_precision
        rows: list[dict[str, Any]] = []
        loss = 0.0
        objective.eval()
        with torch.no_grad():
            for index, batch in enumerate(loader):
                if ctx.max_batches is not None and index >= ctx.max_batches:
                    break
                if batch.labels is None:
                    raise ValueError("sft.data must have labels, but the validation split has none")
                if int(batch.labels.max()) >= num_classes:
                    raise ValueError(
                        f"sft.data: the validation split has label {int(batch.labels.max())}, but "
                        f"the model was trained on {num_classes} classes. Set sft.num_classes."
                    )
                with torch.autocast(
                    ctx.device.type,
                    dtype=None if precision is None else _AUTOCAST[precision.dtype],
                    enabled=precision is not None,
                ):
                    output = objective(batch.to(ctx.device))
                logits = output.logits.float().cpu()
                loss += float(torch.nn.functional.cross_entropy(logits, batch.labels, reduction="sum"))
                scores = logits.softmax(dim=1)
                for key, label, row in zip(
                    batch_keys(batch, len(rows)), batch.labels.tolist(), scores, strict=True
                ):
                    prediction = int(row.argmax())
                    rows.append({
                        "key": key, "label": label, "prediction": prediction,
                        "score": float(row[prediction]),
                    })
        if not rows:
            raise ValueError("sft.data: the validation split is empty")
        ctx.save_predictions(rows)
        correct = sum(row["prediction"] == row["label"] for row in rows)
        return {"accuracy": correct / len(rows), "loss": loss / len(rows)}


__all__ = ["SupervisedFineTuning"]
