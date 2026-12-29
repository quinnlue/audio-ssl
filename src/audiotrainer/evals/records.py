"""Stored eval results: how they are written, compared and reused."""

from __future__ import annotations

import hashlib
import json
import os
import traceback
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from audiotrainer.audio_data import LocalAudioSource
from audiotrainer.evals.rng import isolate_random_state
from audiotrainer.evals.source import eval_source_record
from audiotrainer.provenance import git_state
from audiotrainer.runs.files import write_json_atomic, write_text_atomic
from audiotrainer.runs.spec import EvalRequest, RunSpec, resolved_eval_params

SCHEMA_VERSION = 1


def eval_params(eval_obj: Any) -> dict[str, Any]:
    if not is_dataclass(eval_obj):
        return {}
    payload = asdict(eval_obj)
    payload.pop("type", None)
    return json.loads(json.dumps(payload, default=str))


def compute_fingerprint(eval_obj: Any, spec: RunSpec) -> str:
    """``Eval.fingerprint()``, plus the run's data when the eval falls back to that.

    Raises what the eval or the data source raises.
    """
    method = getattr(eval_obj, "fingerprint", None)
    # A plugin from before this method may use the name for a field.
    value = method() if callable(method) else ""
    if not isinstance(value, str):
        raise TypeError(f"{type(eval_obj).__name__}.fingerprint() must return str, got {value!r}")
    if getattr(eval_obj, "resolve_data", False) and getattr(eval_obj, "data", None) is None:
        data = f"run:{spec.data.fingerprint()}"
        # Saved run specs skip split checks. Validate before reusing a score.
        if getattr(eval_obj, "_uses_labels", False) and isinstance(spec.data, LocalAudioSource):
            spec.data.check_label_names()
        value = f"{value}|{data}" if value else data
    return value


def eval_fingerprint(eval_obj: Any, spec: RunSpec) -> str | None:
    """The fingerprint, or ``None`` when it cannot be computed. ``None`` never matches."""
    try:
        with isolate_random_state():
            return compute_fingerprint(eval_obj, spec)
    except Exception:  # noqa: BLE001 — the eval process reports it
        return None


def describe(request: EvalRequest, fingerprint: str | None = None) -> dict[str, Any]:
    """Everything apart from the checkpoint that decides an eval's result."""
    return {
        "type": getattr(type(request.eval), "type_name", type(request.eval).__name__),
        "params": eval_params(request.eval),
        "weights": request.weights,
        "source": eval_source_record(request.eval),
        "fingerprint": fingerprint,
    }


def _comparison_params(type_name: str, params: Any) -> Any:
    if isinstance(params, dict):
        try:
            return resolved_eval_params(type_name, params)
        except (KeyError, TypeError, ValueError):
            # Older records may contain parameters the current config no longer accepts.
            pass
    return params


def result_key(description: dict[str, Any], *, legacy: bool = False) -> str:
    """One digest of :func:`describe`, or of a record, for a line in the step log."""
    fields = {key: description[key] for key in ("type", "params", "weights", "source", "fingerprint")}
    if not legacy:
        fields["params"] = _comparison_params(fields["type"], fields["params"])
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def new_record(request: EvalRequest, checkpoint: dict[str, Any]) -> dict[str, Any]:
    """The content of ``evals/<name>.json`` for an eval that has no result yet."""
    git = git_state()
    return {
        "schema_version": SCHEMA_VERSION,
        "name": request.name,
        **describe(request),
        "state": "failed",
        "metrics": {},
        "checkpoint": checkpoint,
        "git": {"commit": git.get("commit"), "dirty": bool(git.get("dirty"))},
        "seconds": 0.0,
        "finished_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "log": f"evals/{request.name}.log",
        "error": None,
    }


def error_payload(exc: BaseException) -> dict[str, Any]:
    tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
    return {
        "type": type(exc).__name__, "message": str(exc), "traceback_tail": "".join(tb)[-4000:],
    }


def step_folder(run_dir: Path, name: str, step: int) -> Path:
    return run_dir / "evals" / name / f"step_{step:08d}"


def result_path(run_dir: Path, name: str) -> Path:
    return run_dir / "evals" / f"{name}.json"


def stored_record(
    run_dir: Path,
    request: EvalRequest,
    checkpoint: dict[str, Any],
    fingerprint: Callable[[], str | None],
    *,
    reuse_failed: bool = False,
) -> dict[str, Any] | None:
    """The stored result, if it is still the result of this eval on this checkpoint.

    Legacy records without checkpoint hashes can only match an empty fingerprint.
    """
    try:
        record = json.loads(result_path(run_dir, request.name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    if record.get("state") != "completed" and not (reuse_failed and record.get("state") == "failed"):
        return None
    saved_checkpoint = record.get("checkpoint")
    legacy = isinstance(saved_checkpoint, dict) and "sha256" not in saved_checkpoint
    expected = {key: value for key, value in checkpoint.items() if not legacy or key != "sha256"}
    if saved_checkpoint != expected or record.get("weights") != request.weights:
        return None
    params = eval_params(request.eval)
    stored_params = record.get("params")
    if stored_params != params:
        cls = type(request.eval)
        type_name = getattr(cls, "type_name", cls.__name__)
        if _comparison_params(type_name, stored_params) != _comparison_params(type_name, params):
            return None
    current = describe(request)
    source = record.get("source") or {}
    if (
        record.get("type") != current["type"]
        or source.get("sha256") != current["source"]["sha256"]
        or source.get("code", current["source"]["code"]) != current["source"]["code"]
    ):
        return None
    value = fingerprint()
    if (legacy or "fingerprint" not in record) and value != "":
        return None
    if "fingerprint" in record and record["fingerprint"] != value:
        return None
    if value is None and record["state"] == "completed":
        return None
    return record


def write_result(run_dir: Path, record: dict[str, Any]) -> None:
    """Write ``evals/<name>.json`` and move an older result to ``evals/history/``."""
    path = result_path(run_dir, record["name"])
    if path.exists():
        history = path.parent / "history"
        history.mkdir(parents=True, exist_ok=True)
        index = 1
        while (target := history / f"{record['name']}-{index}.json").exists():
            index += 1
        os.replace(path, target)
    write_json_atomic(path, record)


def summarize(record: dict[str, Any]) -> dict[str, Any]:
    """The entry for ``evals`` in ``result.json``."""
    detail = "metrics" if record["state"] == "completed" else "error"
    return {
        "state": record["state"], "path": f"evals/{record['name']}.json", detail: record[detail],
    }


def steps_path(run_dir: Path, name: str) -> Path:
    return run_dir / "evals" / f"{name}.steps.jsonl"


def step_row(record: dict[str, Any]) -> dict[str, Any]:
    checkpoint = record["checkpoint"]
    row = {
        "optimizer_step": checkpoint["optimizer_step"],
        "state": record["state"],
        "metrics": record["metrics"],
        "error": record["error"],
        "result_key": result_key(record),
    }
    if "sha256" in checkpoint:
        row["checkpoint_sha256"] = checkpoint["sha256"]
    return row


def read_step_row(run_dir: Path, name: str, step: int) -> dict[str, Any] | None:
    """The last line for ``step`` in ``evals/<name>.steps.jsonl``."""
    try:
        lines = steps_path(run_dir, name).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("optimizer_step") == step:
            return row
    return None


def write_step_row(run_dir: Path, name: str, row: dict[str, Any]) -> None:
    """Add ``row`` to the step log. It replaces a line for the same step."""
    path = steps_path(run_dir, name)
    lines: list[str] = []
    previous = path.read_text(encoding="utf-8") if path.exists() else ""
    for line in previous.splitlines():
        try:
            if json.loads(line).get("optimizer_step") != row["optimizer_step"]:
                lines.append(line)
        except (ValueError, AttributeError):
            continue  # A line cut short by a crash.
    lines.append(json.dumps(row, sort_keys=True, default=str))
    text = "\n".join(lines) + "\n"
    if text != previous:
        write_text_atomic(path, text)


__all__ = [
    "compute_fingerprint",
    "describe",
    "error_payload",
    "eval_params",
    "new_record",
    "read_step_row",
    "result_key",
    "step_folder",
    "step_row",
    "stored_record",
    "summarize",
    "write_result",
    "write_step_row",
]
