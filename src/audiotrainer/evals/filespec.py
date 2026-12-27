"""Load a standalone eval JSON file used by ``realssl eval``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from audiotrainer.audio_data import resolve_eval_data
from audiotrainer.plugins import load_plugins
from audiotrainer.runs.spec import (
    EvalRequest,
    RunSpecValidationError,
    _build_eval_request,
    _normalize_plugin_entries,
    _validate_evals_json,
)


def load_eval_file(path: str | Path) -> tuple[EvalRequest, tuple[str, ...]]:
    """Load one eval entry, plus optional ``plugins``, from ``path``."""

    eval_path = Path(path).expanduser().resolve()
    try:
        raw = json.loads(eval_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RunSpecValidationError([f"{eval_path}: eval file not found"]) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise RunSpecValidationError([f"{eval_path}: {exc}"]) from exc
    if not isinstance(raw, Mapping):
        raise RunSpecValidationError([f"{eval_path}: eval file must be a JSON object"])

    payload = dict(raw)
    plugins_raw = payload.pop("plugins", [])
    errors: list[str] = []
    file_label = str(eval_path)
    if not isinstance(plugins_raw, list):
        errors.append(f"{file_label}: plugins must be a list")
        plugins_raw = []
    plugin_entries = _normalize_plugin_entries(
        plugins_raw, eval_path.parent, file_label, errors
    )
    plugin_records = ()
    if plugin_entries and len(plugin_entries) == len(plugins_raw):
        try:
            plugin_records = tuple(load_plugins(list(plugin_entries), eval_path.parent))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{file_label}: {exc}")

    errors.extend(_validate_evals_json([payload], file_label))
    request = _build_eval_request(
        payload, file_label, "eval", errors, plugin_records
    )
    if request is not None:
        validate = getattr(request.eval, "validate", None)
        if callable(validate):
            try:
                validate()
                resolve_eval_data(request.eval, eval_path.parent)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{file_label}: eval {request.name!r}: {exc}")
    if errors or request is None:
        raise RunSpecValidationError(errors or [f"{file_label}: eval file failed validation"])
    return request, plugin_entries


__all__ = ["load_eval_file"]
