"""Load student or teacher weights into a fresh AudioModel."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch
from safetensors.torch import load_file

from audiossl.config import AudioSSLTrainingConfig
from audiossl.modelling.model import AudioModel

_TEACHER_PREFIX = "teacher_model.module."


def build_model(train_config: AudioSSLTrainingConfig, device: torch.device) -> AudioModel:
    """Construct a fresh model on ``device`` from the run training config."""

    model = AudioModel(train_config.model)
    model.to(device)
    return model


def load_checkpoint_payload(path: Path) -> dict[str, Any]:
    """Load a trainer checkpoint or a bare safetensors student export."""

    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    if path.suffix == ".safetensors":
        return {"model_state": load_file(str(path)), "optimizer_step": 0}
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"checkpoint {path} is not a mapping")
    return payload


def load_eval_weights(
    model: AudioModel,
    payload: dict[str, Any],
    *,
    weights: Literal["student", "teacher"],
    checkpoint_path: Path,
) -> None:
    """Load ``weights`` into ``model`` strictly."""

    if weights == "student":
        state = payload.get("model_state")
        if not state:
            raise ValueError(f"checkpoint missing model_state: {checkpoint_path}")
        model.load_state_dict(state, strict=True)
        return
    if weights != "teacher":
        raise ValueError(f"weights must be 'student' or 'teacher', got {weights!r}")

    objective_state = payload.get("objective_state") or {}
    teacher_state = {
        key[len(_TEACHER_PREFIX) :]: value
        for key, value in objective_state.items()
        if key.startswith(_TEACHER_PREFIX)
    }
    if not teacher_state:
        raise ValueError(
            f"this objective has no teacher; cannot load weights='teacher' from {checkpoint_path}"
        )
    model.load_state_dict(teacher_state, strict=True)


def checkpoint_step(payload: dict[str, Any]) -> int:
    try:
        return int(payload.get("optimizer_step") or 0)
    except (TypeError, ValueError):
        return 0


def read_checkpoint_step(path: Path) -> int:
    """The optimizer step of a checkpoint, without reading its tensors into memory."""

    if path.suffix == ".safetensors":
        return 0
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError:  # Not a zip file, so it cannot be mapped.
        payload = load_checkpoint_payload(path)
    return checkpoint_step(payload)


__all__ = [
    "build_model",
    "checkpoint_step",
    "load_checkpoint_payload",
    "load_eval_weights",
    "read_checkpoint_step",
]
