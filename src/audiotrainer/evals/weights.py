"""Load student or teacher weights into a fresh AudioModel."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from audiossl.config import AudioSSLTrainingConfig
from audiossl.modelling.model import AudioModel

_OBJECTIVE_FORMAT = "realssl-objective-v1"
_TEACHER_PREFIX = "teacher_model.module."


def build_model(train_config: AudioSSLTrainingConfig, device: torch.device) -> AudioModel:
    """Construct a fresh model on ``device`` from the run training config."""

    model = AudioModel(train_config.model)
    model.to(device)
    return model


def export_objective(path: Path, payload: dict[str, Any]) -> None:
    """Write every objective tensor, including aliases and strided views, by value."""
    state = payload.get("objective_state")
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint is missing objective_state")
    tensors = {}
    for key, value in state.items():
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise ValueError("objective_state must contain only dense tensors")
        tensors[key] = value.detach().cpu().resolve_conj().resolve_neg().clone(
            memory_format=torch.contiguous_format
        )
    versions = {key: value["version"] for key, value in getattr(state, "_metadata", {}).items()}
    metadata = {
        "format": _OBJECTIVE_FORMAT,
        "optimizer_step": str(checkpoint_step(payload)),
        "versions": json.dumps(versions),
    }
    save_file(tensors, str(path), metadata=metadata)
    _sort_metadata(path)


def _sort_metadata(path: Path) -> None:
    """Give equal weights equal bytes: safetensors writes its metadata in a random order."""
    with path.open("r+b") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(size))
        header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
        encoded = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
        if len(encoded) > size:  # Reordering keeps the length; offsets must not move.
            raise ValueError("cannot write the safetensors header in a stable order")
        stream.seek(8)
        stream.write(encoded.ljust(size))


def _safe_metadata(path: Path) -> dict[str, str]:
    with safe_open(str(path), framework="pt") as reader:
        return reader.metadata() or {}


def load_checkpoint_payload(path: Path) -> dict[str, Any]:
    """Load a trainer checkpoint or a bare safetensors student export."""

    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    if path.suffix == ".safetensors":
        metadata = _safe_metadata(path)
        state = load_file(str(path))
        if metadata.get("format") != _OBJECTIVE_FORMAT:
            return {"model_state": state, "optimizer_step": 0}
        from collections import OrderedDict

        objective = OrderedDict(state)
        versions = json.loads(metadata.get("versions", "{}"))
        objective._metadata = {name: {"version": value} for name, value in versions.items()}
        return {
            "objective_state": objective,
            "model_state": {
                key.removeprefix("model."): value for key, value in state.items()
                if key.startswith("model.")
            },
            "optimizer_step": checkpoint_step(metadata),
        }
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
        metadata = _safe_metadata(path)
        return checkpoint_step(metadata) if metadata.get("format") == _OBJECTIVE_FORMAT else 0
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
