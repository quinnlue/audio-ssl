"""Score one saved checkpoint in a fresh process. Started by ``evals.launch``."""

from __future__ import annotations

import faulthandler
import json
import logging
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

import audiotrainer.synthetic_data  # noqa: F401
from audiossl.runtime import apply_global_runtime, derive_seed
from audiotrainer.evals.context import PREDICTIONS_FILENAME, EvalContext
from audiotrainer.evals.metrics import normalize_eval_metrics
from audiotrainer.evals.records import (
    compute_fingerprint,
    error_payload,
    eval_fingerprint,
    new_record,
    step_folder,
)
from audiotrainer.evals.rng import isolate_random_state
from audiotrainer.evals.weights import build_model, load_checkpoint_payload, load_eval_weights
from audiotrainer.hub.trust import trust_folder
from audiotrainer.plugins import load_plugins
from audiotrainer.runs.files import write_json_atomic
from audiotrainer.runs.spec import (
    EvalRequest,
    RunSpec,
    build_eval_requests,
    load_run_spec_from_mapping,
    with_device,
)

logger = logging.getLogger(__name__)


def _clear_outputs(out_dir: Path) -> None:
    """Remove library-written files of an earlier attempt at this step."""
    (out_dir / PREDICTIONS_FILENAME).unlink(missing_ok=True)
    for folder in out_dir.glob("fit*"):
        if folder.name == "fit" or folder.name[4:].isdigit():
            shutil.rmtree(folder)


def _score(request: EvalRequest, job: dict[str, Any], spec: RunSpec, train_config, payload) -> dict:
    checkpoint = job["checkpoint"]
    device = torch.device(job["device"])
    run_dir = Path(job["run_dir"])
    seed = derive_seed(train_config.model.runtime.seed, request.name)
    record = new_record(request, checkpoint)
    started = time.monotonic()
    try:
        try:
            with isolate_random_state():
                record["fingerprint"] = compute_fingerprint(request.eval, spec)
        except NotImplementedError:
            # A plugin data source used only by an eval never needed one before.
            print("the eval's data has no fingerprint(), so this result is never reused")
        out_dir = step_folder(run_dir, request.name, checkpoint["optimizer_step"])
        _clear_outputs(out_dir)
        apply_global_runtime(train_config.model.runtime)
        model = build_model(train_config, device)
        load_eval_weights(
            model, payload, weights=request.weights, checkpoint_path=Path(job["checkpoint_path"]),
        )
        context = EvalContext(
            device=device,
            seed=seed,
            out_dir=out_dir,
            run_dir=run_dir,
            optimizer_step=checkpoint["optimizer_step"],
            smoke=job["smoke"],
            checkpoint_path=job["checkpoint_path"],
            train_config=train_config,
            objective_state=payload.get("objective_state"),
            spec=spec,
        )
        with isolate_random_state(seed=seed):
            raw = request.eval.run(model, context)
        record["metrics"] = normalize_eval_metrics(raw)
        record["state"] = "completed"
        record["error"] = None
    except BaseException as exc:  # noqa: BLE001 — recorded; the caller goes on with the next eval
        logger.exception("eval %s failed", request.name)
        record["error"] = error_payload(exc)
    record["seconds"] = time.monotonic() - started
    record["finished_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    return record


def main(job_path: str) -> None:
    faulthandler.enable()
    sys.stdout.reconfigure(line_buffering=True)
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    for folder in job.get("trusted", ()):
        trust_folder(folder)
    # The run's own data may be gone; an eval that reads it fails with its own message.
    records = load_plugins(job["plugins"], "/")
    spec = load_run_spec_from_mapping(
        job["spec"], job["run_dir"], source_label="run config", data_must_exist=False
    )
    request, = build_eval_requests([job["eval"]], "eval", records)
    if job.get("fingerprint_only"):
        write_json_atomic(Path(job["result"]), {"fingerprint": eval_fingerprint(request.eval, spec)})
        return
    step = job["checkpoint"]["optimizer_step"]
    print(f"=== {request.name}: step {step}, {datetime.now(UTC):%Y-%m-%d %H:%M:%S} UTC")
    train_config = with_device(spec.train, torch.device(job["device"]))
    payload = load_checkpoint_payload(Path(job["checkpoint_path"]))
    write_json_atomic(Path(job["result"]), _score(request, job, spec, train_config, payload))


__all__ = ["main"]
