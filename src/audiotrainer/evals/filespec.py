"""Load a standalone eval JSON file used by ``realssl eval``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from audiotrainer.plugins import PluginRecord, load_plugins
from audiotrainer.runs.spec import (
    EvalRequest,
    RunSpecValidationError,
    _normalize_plugin_entries,
    build_eval_requests,
)


def load_eval_file(
    path: str | Path, *, run_plugins: tuple[PluginRecord, ...] = (),
) -> tuple[EvalRequest, tuple[str, ...]]:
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

    try:
        requests = build_eval_requests(
            [payload], file_label, (*run_plugins, *plugin_records), base_dir=eval_path.parent
        )
    except RunSpecValidationError as exc:
        errors.extend(exc.messages)
    if errors:
        raise RunSpecValidationError(errors)
    return requests[0], plugin_entries


__all__ = ["load_eval_file"]
