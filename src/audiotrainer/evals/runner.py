"""Run registered evals against a finished run folder."""

from __future__ import annotations

import gc
import json
from collections.abc import Callable
import logging
import os
import time
import traceback
from dataclasses import asdict, is_dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import torch

import audiotrainer.synthetic_data  # noqa: F401
from audiossl.runtime import derive_seed
from audiotrainer.evals.context import EvalContext
from audiotrainer.evals.metrics import EvalResultError, normalize_eval_metrics
from audiotrainer.evals.rng import isolate_random_state
from audiotrainer.evals.source import eval_source_record
from audiotrainer.evals.weights import (
    build_model,
    checkpoint_step,
    load_checkpoint_payload,
    load_eval_weights,
)
from audiotrainer.provenance import collect_provenance
from audiotrainer.runs.files import write_json_atomic
from audiotrainer.runs.spec import EvalRequest, RunSpec, load_run_spec_from_run_folder

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
CheckpointChoice = Literal["last", "best"]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _with_device(train, device: torch.device):
    model = replace(train.model, runtime=replace(train.model.runtime, device=str(device)))
    return replace(train, model=model)


def eval_params(eval_obj: Any) -> dict[str, Any]:
    if not is_dataclass(eval_obj):
        return {}
    payload = asdict(eval_obj)
    payload.pop("type", None)
    return json.loads(json.dumps(payload, default=str))


def checkpoint_relpath(choice: CheckpointChoice) -> str:
    if choice == "best":
        return "checkpoints/best.pt"
    return "checkpoints/last.pt"


def resolve_checkpoint(run_dir: Path, choice: CheckpointChoice) -> Path | None:
    path = run_dir / checkpoint_relpath(choice)
    if path.is_file():
        return path
    if choice == "last":
        export = run_dir / "checkpoints" / "model.safetensors"
        if export.is_file():
            return export
    return None


def load_run_spec_from_folder(run_dir: Path) -> RunSpec:
    return load_run_spec_from_run_folder(run_dir)


def _archive_existing(path: Path, name: str) -> None:
    if not path.exists():
        return
    history = path.parent / "history"
    history.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        dest = history / f"{name}-{index}.json"
        if not dest.exists():
            os.replace(path, dest)
            return
        index += 1


def _error_payload(exc: BaseException) -> dict[str, Any]:
    tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
    tail = "".join(tb)[-4000:]
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback_tail": tail,
    }


def existing_eval_matches(
    path: Path,
    *,
    params: dict[str, Any],
    source_sha256: str,
    weights: str,
    checkpoint: dict[str, Any],
) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if payload.get("state") != "completed":
        return False
    source = payload.get("source") or {}
    return (
        payload.get("params") == params
        and source.get("sha256") == source_sha256
        and payload.get("weights") == weights
        and payload.get("checkpoint") == checkpoint
    )


def _git_info(train_config) -> dict[str, Any]:
    from audiossl.runtime import configure_runtime

    runtime = configure_runtime(train_config.model.runtime, apply_global=False)
    git = collect_provenance(runtime).get("git") or {}
    return {"commit": git.get("commit"), "dirty": bool(git.get("dirty"))}


def _free_model(model: Any) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_one_eval(
    request: EvalRequest,
    *,
    run_dir: Path,
    train_config,
    payload: dict[str, Any],
    checkpoint_path: Path,
    checkpoint_meta: dict[str, Any],
    device: torch.device,
    smoke: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Score one eval and write ``evals/<name>.json``. Returns the result summary."""

    evals_dir = run_dir / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)
    result_path = evals_dir / f"{request.name}.json"
    params = eval_params(request.eval)
    source = eval_source_record(request.eval)
    weights = request.weights

    if not force and existing_eval_matches(
        result_path,
        params=params,
        source_sha256=source["sha256"],
        weights=weights,
        checkpoint=checkpoint_meta,
    ):
        stored = json.loads(result_path.read_text(encoding="utf-8"))
        return {
            "state": "completed",
            "metrics": dict(stored.get("metrics") or {}),
            "path": f"evals/{request.name}.json",
        }

    _archive_existing(result_path, request.name)
    seed = derive_seed(train_config.model.runtime.seed, request.name)
    started = time.monotonic()
    model = None
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "name": request.name,
        "type": getattr(type(request.eval), "type_name", type(request.eval).__name__),
        "state": "failed",
        "params": params,
        "metrics": {},
        "weights": weights,
        "checkpoint": checkpoint_meta,
        "source": source,
        "git": _git_info(train_config),
        "seconds": 0.0,
        "finished_at": _utc_now(),
        "error": None,
    }
    try:
        model = build_model(train_config, device)
        load_eval_weights(
            model, payload, weights=weights, checkpoint_path=checkpoint_path
        )
        ctx = EvalContext(
            device=device,
            seed=seed,
            out_dir=evals_dir / request.name,
            run_dir=run_dir,
            optimizer_step=int(checkpoint_meta["optimizer_step"]),
            smoke=smoke,
            checkpoint_path=checkpoint_path,
            train_config=train_config,
            objective_state=payload.get("objective_state"),
        )
        with isolate_random_state(seed=seed):
            raw = request.eval.run(model, ctx)
        metrics = normalize_eval_metrics(raw)
        record["state"] = "completed"
        record["metrics"] = metrics
        record["error"] = None
    except (Exception, SystemExit) as exc:  # noqa: BLE001 — failing evals must not stop the rest
        logger.exception("eval %s failed", request.name)
        record["state"] = "failed"
        record["metrics"] = {}
        record["error"] = _error_payload(exc)
        if isinstance(exc, EvalResultError):
            record["error"]["message"] = str(exc)
    finally:
        record["seconds"] = time.monotonic() - started
        record["finished_at"] = _utc_now()
        write_json_atomic(result_path, record)
        if model is not None:
            _free_model(model)
        else:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = {
        "state": record["state"],
        "path": f"evals/{request.name}.json",
    }
    if record["state"] == "completed":
        summary["metrics"] = record["metrics"]
    else:
        summary["error"] = record["error"]
    return summary


def run_evals_on_folder(
    run_dir: str | Path,
    requests: tuple[EvalRequest, ...] | list[EvalRequest],
    *,
    device: str | torch.device,
    checkpoint: CheckpointChoice = "last",
    smoke: bool = False,
    spec: RunSpec | None = None,
    status: dict[str, Any] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run ``requests`` against one run folder, one model at a time.

    Returns the ``evals`` mapping for ``result.json``. Does not take the run
    lock; callers that share a folder with other workers must hold it.
    """

    run_dir = Path(run_dir)
    device_obj = torch.device(device)
    spec = spec or load_run_spec_from_folder(run_dir)
    train_config = _with_device(spec.train, device_obj)
    ckpt_path = resolve_checkpoint(run_dir, checkpoint)
    if ckpt_path is None:
        raise FileNotFoundError(
            f"run {run_dir} has no usable {checkpoint} checkpoint"
        )
    payload = load_checkpoint_payload(ckpt_path)
    checkpoint_meta = {
        "path": (
            checkpoint_relpath(checkpoint)
            if (run_dir / checkpoint_relpath(checkpoint)).is_file()
            else str(ckpt_path.relative_to(run_dir))
        ),
        "optimizer_step": checkpoint_step(payload),
    }

    summaries: dict[str, Any] = {}
    result_path = run_dir / "result.json"
    if result_path.exists():
        try:
            prior = json.loads(result_path.read_text(encoding="utf-8"))
            summaries.update(dict(prior.get("evals") or {}))
        except (OSError, json.JSONDecodeError):
            pass

    for request in requests:
        if should_stop is not None and should_stop():
            break
        if status is not None:
            status["current_eval"] = request.name
            status["updated_at"] = _utc_now()
            write_json_atomic(run_dir / "status.json", status)
        print(f"eval {request.name}", flush=True)
        summaries[request.name] = run_one_eval(
            request,
            run_dir=run_dir,
            train_config=train_config,
            payload=payload,
            checkpoint_path=ckpt_path,
            checkpoint_meta=checkpoint_meta,
            device=device_obj,
            smoke=smoke,
        )
    if status is not None:
        status["current_eval"] = None
        status["updated_at"] = _utc_now()
        write_json_atomic(run_dir / "status.json", status)
    return summaries


def evals_failed(summaries: dict[str, Any], requests: tuple[EvalRequest, ...] | list[EvalRequest]) -> bool:
    for request in requests:
        entry = summaries.get(request.name) or {}
        if entry.get("state") != "completed":
            return True
    return False


__all__ = [
    "checkpoint_relpath",
    "eval_params",
    "evals_failed",
    "existing_eval_matches",
    "load_run_spec_from_folder",
    "resolve_checkpoint",
    "run_evals_on_folder",
    "run_one_eval",
]
