"""Static config checks, miniature smoke runs, and read-only queue status."""

from __future__ import annotations

import gc
import json
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from audiossl.distributed import gather_objects, is_main
from audiossl.modelling.model import AudioModel
from audiotrainer.callbacks import Callback, Checkpoint
from audiotrainer.data import run_positions
from audiotrainer.runs.execute import (
    _StopController,
    _apply_init_weights,
    _build_trainer,
    _with_device,
    _write_config,
    check_publishable,
)
from audiotrainer.runs.ddp import (
    assert_devices_available,
    destroy_rank_process_group,
    init_rank_process_group,
    is_torchrun_rank,
    launch_training_ranks,
    rank_device,
)
from audiotrainer.runs.files import RunLock, write_json_atomic
from audiotrainer.runs.queue import (
    QueueInputError,
    ScheduledJob,
    check_gpu_mode,
    collect_config_paths,
    run_jobs,
    select_run_slots,
)
from audiotrainer.runs.spec import (
    RunSpec,
    RunSpecValidationError,
    load_run_spec,
    load_run_specs,
)
from audiotrainer.state import TrainerState
from audiotrainer.step import StepContext
from audiotrainer.trainer import CooperativeTrainingStop


class SmokeStop(CooperativeTrainingStop):
    """Internal stop after the requested number of smoke optimizer steps."""


@dataclass
class CheckReport:
    name: str
    ok: bool
    error: str | None = None
    parameter_count: int | None = None
    seconds_per_step: float | None = None
    peak_gpu_memory_bytes: int | None = None
    estimated_training_hours: float | None = None
    smoke_dir: str | None = None
    lr_step_1: float | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "error": self.error,
            "parameter_count": self.parameter_count,
            "seconds_per_step": self.seconds_per_step,
            "peak_gpu_memory_bytes": self.peak_gpu_memory_bytes,
            "estimated_training_hours": self.estimated_training_hours,
            "estimated_training_hours_note": (
                "estimate excludes evals and checkpointing"
            ),
            "smoke_dir": self.smoke_dir,
            "lr_step_1": self.lr_step_1,
        }


class _StopAfterSteps(Callback):
    phase = "observe"
    name = "SmokeStopAfterSteps"

    def __init__(self, steps: int) -> None:
        super().__init__()
        self._steps = steps

    def on_optimizer_step(self, state: TrainerState, ctx: StepContext) -> None:  # noqa: ARG002
        if state.optimizer_step >= self._steps:
            raise SmokeStop(f"smoke stop after {state.optimizer_step} optimizer steps")


class _StepTimer(Callback):
    phase = "log"
    name = "SmokeStepTimer"

    def __init__(self) -> None:
        super().__init__()
        self._last: float | None = None
        self.step_seconds: list[float] = []
        self.lr_step_1: float | None = None

    def on_optimizer_step(self, state: TrainerState, ctx: StepContext) -> None:  # noqa: ARG002
        now = time.perf_counter()
        if self._last is not None:
            self.step_seconds.append(now - self._last)
        self._last = now
        if state.optimizer_step == 1 and state.current_lr is not None:
            self.lr_step_1 = float(state.current_lr)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def execute_worker_smoke(
    spec: RunSpec, config: Path, run_dir: Path, *, device: str, steps: int,
) -> None:
    """Run a smoke job locally or across the requested ranks."""

    if spec.devices == 1:
        execute_smoke(spec, run_dir, device=device, steps=steps)
        return
    if is_torchrun_rank():
        selected = rank_device(device)
        from audiotrainer.runs.ddp import collective_timeout

        timeout = collective_timeout(spec.run_config(str(run_dir)).collective_timeout_minutes)
        init_rank_process_group(selected, timeout=timeout)
        try:
            execute_smoke(spec, run_dir, device=selected, steps=steps, evaluate=False)
        finally:
            destroy_rank_process_group()
        return

    selected = torch.device(device)
    assert_devices_available(spec.devices, selected)
    spec.data.prepare_training_run(run_dir, spec.train, spec.devices)
    stop = _StopController()
    stop.install()
    try:
        code = launch_training_ranks(
            config, run_dir, device=device, retry_failed=False,
            nproc=spec.devices, stop_requested=lambda: stop.requested, smoke_steps=steps,
        )
    finally:
        stop.restore()
    if code != 0 or not (run_dir / "smoke.json").is_file():
        raise RuntimeError(f"distributed smoke did not complete (launcher exit {code})")
    _smoke_evals(spec, run_dir, selected)


def execute_smoke(
    spec: RunSpec,
    run_dir: str | Path,
    *,
    device: str | torch.device,
    steps: int,
    evaluate: bool = True,
) -> dict[str, Any]:
    """Train ``steps`` optimizer steps with the original horizon, then save and load.

    Does not lower ``max_steps``: schedulers are built from the full horizon.
    After save/load, runs each config eval with ``ctx.smoke=True`` (max 2 batches).
    """

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if is_main():
        _write_config(spec, run_dir)
    if steps < 1:
        raise ValueError(f"smoke steps must be >= 1, got {steps}")
    device_obj = torch.device(device)
    train_config = _with_device(spec.train, device_obj)
    if device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_obj)

    model: AudioModel | None = None
    if spec.init_from is not None:
        model = AudioModel(train_config.model)
        _apply_init_weights(model, spec.init_from, device=device_obj)

    num_positions = run_positions(train_config, spec.devices)
    if is_torchrun_rank():
        spec.data.use_run(run_dir, num_positions=num_positions)
    else:
        spec.data.prepare_training_run(run_dir, train_config, spec.devices)

    timer = _StepTimer()
    stopper = _StopAfterSteps(steps)
    run_config = spec.run_config(str(run_dir))
    trainer = _build_trainer(
        spec,
        train_config,
        run_config,
        model=model,
        resume_from=None,
        extra_callbacks=[timer, stopper],
    )
    parameter_count = int(sum(param.numel() for param in trainer.model.parameters()))
    total_steps = int(trainer._total_optimizer_steps)
    stopped = False
    try:
        trainer.fit()
    except SmokeStop:
        stopped = True
    if not stopped and trainer.state.optimizer_step < steps:
        raise RuntimeError(
            f"smoke run ended at optimizer step {trainer.state.optimizer_step} "
            f"before reaching {steps}"
        )

    checkpoint_cb = next((cb for cb in trainer.callbacks if isinstance(cb, Checkpoint)), None)
    if checkpoint_cb is None:
        raise RuntimeError("smoke run expected Checkpoint callback to be attached")
    last_path = checkpoint_cb.write_last(trainer.state)
    peak = torch.cuda.max_memory_allocated(device_obj) if device_obj.type == "cuda" else 0
    peak_mem = max(gather_objects(int(peak)))
    if not is_main():
        return {}
    payload = torch.load(last_path, map_location="cpu", weights_only=False)
    model_state = payload.get("model_state")
    if not isinstance(model_state, dict):
        raise RuntimeError(f"smoke checkpoint missing model_state: {last_path}")
    trainer.model.load_state_dict(model_state, strict=True)

    timed = timer.step_seconds[0:]  # first optimizer step already excluded
    seconds_per_step = float(sum(timed) / len(timed)) if timed else None
    estimated_hours = None
    if seconds_per_step is not None:
        estimated_hours = seconds_per_step * float(total_steps) / 3600.0
    report = {
        "ok": True,
        "name": spec.name,
        "parameter_count": parameter_count,
        "seconds_per_step": seconds_per_step,
        "peak_gpu_memory_bytes": peak_mem,
        "total_optimizer_steps": total_steps,
        "estimated_training_hours": estimated_hours,
        "estimated_training_hours_note": "estimate excludes evals and checkpointing",
        "optimizer_steps": int(trainer.state.optimizer_step),
        "lr_step_1": timer.lr_step_1,
        "checkpoint": "checkpoints/last.pt",
        "updated_at": _utc_now(),
    }
    if evaluate:
        del trainer, model, checkpoint_cb, timer, stopper, payload, model_state
        gc.collect()
        _smoke_evals(spec, run_dir, device_obj)
    write_json_atomic(run_dir / "smoke.json", report)
    return report


def _smoke_evals(spec: RunSpec, run_dir: Path, device: torch.device) -> None:
    """Run each configured eval in smoke mode against the latest checkpoint."""

    if not spec.evals:
        return
    from audiotrainer.evals.runner import evals_failed, run_evals_on_folder

    summaries, _ = run_evals_on_folder(run_dir, spec.evals, device=device, smoke=True, spec=spec)
    if evals_failed(summaries, spec.evals):
        problems = [
            f"{name} ({entry['error']['type']}: {entry['error']['message']})"
            for name, entry in summaries.items() if entry["state"] != "completed"
        ]
        raise RuntimeError(f"smoke eval failed: {', '.join(problems)}")


def _print_check(reports: Sequence[CheckReport], *, json_output: bool) -> None:
    if json_output:
        for report in reports:
            print(json.dumps(report.to_json(), sort_keys=True), flush=True)
        return
    for report in reports:
        if report.ok:
            hours = report.estimated_training_hours
            hours_txt = f"{hours:.4f}h" if hours is not None else "n/a"
            print(
                f"{report.name}: ok  params={report.parameter_count}  "
                f"s/step={report.seconds_per_step}  "
                f"peak_gpu_mem={report.peak_gpu_memory_bytes}  "
                f"est_train_hours={hours_txt} (excludes evals and checkpointing)",
                flush=True,
            )
        else:
            print(f"{report.name}: failed: {report.error}", flush=True)
            if report.smoke_dir:
                print(f"  kept {report.smoke_dir}", flush=True)


def check_runs(
    paths: Sequence[str | Path],
    *,
    smoke: str = "all",
    steps: int = 3,
    cpu: bool = False,
    cpu_slots: int | None = None,
    gpus: Sequence[int] | str | None = None,
    json_output: bool = False,
    physical_count: int | None = None,
) -> tuple[list[CheckReport], int]:
    """Validate configs, then optionally run miniature worker smoke jobs."""

    if smoke not in {"all", "first", "none"}:
        raise QueueInputError([f"--smoke must be all, first, or none; got {smoke!r}"])
    if steps < 1:
        raise QueueInputError([f"--steps must be >= 1, got {steps}"])

    try:
        specs = load_run_specs(paths)
        check_gpu_mode(specs)
    except RunSpecValidationError as exc:
        raise QueueInputError(list(exc.messages)) from exc
    unpublishable = []
    # load_run_specs keeps the order of the files and refused any it could not load.
    for spec, config_path in zip(specs, collect_config_paths(paths), strict=True):
        try:
            check_publishable(spec, str(config_path))
        except (OSError, ValueError) as exc:
            unpublishable.append(f"{config_path}: {exc}")
    if unpublishable:
        raise QueueInputError(unpublishable)

    device, slots = select_run_slots(
        specs,
        cpu=cpu,
        cpu_slots=cpu_slots,
        gpus=gpus,
        physical_count=physical_count,
    )
    reports = [CheckReport(name=spec.name, ok=True) for spec in specs]
    if smoke == "none":
        _print_check(reports, json_output=json_output)
        return reports, 0

    smoke_specs = specs[:1] if smoke == "first" else list(specs)
    path_by_name: dict[str, Path] = {}
    for config_path in collect_config_paths(paths):
        loaded = load_run_spec(config_path)
        path_by_name[loaded.name] = config_path

    temp_root = Path(tempfile.mkdtemp(prefix="realssl-check-"))
    jobs: list[ScheduledJob] = []
    job_dirs: dict[str, Path] = {}
    for spec in smoke_specs:
        report = next(item for item in reports if item.name == spec.name)
        report.ok = False
        report.error = "smoke did not run"
        run_dir = temp_root / spec.name
        run_dir.mkdir(parents=True, exist_ok=True)
        job_dirs[spec.name] = run_dir
        config_path = path_by_name[spec.name]
        jobs.append(
            ScheduledJob(
                name=spec.name,
                command=[
                    sys.executable,
                    "-m",
                    "audiotrainer.runs.worker",
                    str(config_path),
                    str(run_dir),
                    "--device",
                    device,
                    "--smoke-steps",
                    str(steps),
                ],
                run_dir=run_dir,
                log_path=run_dir / "stdout.log",
            )
        )

    def on_finish(job: ScheduledJob, outcome: Any) -> None:
        report = next(item for item in reports if item.name == job.name)
        smoke_path = job.run_dir / "smoke.json"
        if outcome.returncode == 0 and smoke_path.exists():
            payload = json.loads(smoke_path.read_text(encoding="utf-8"))
            report.ok = True
            report.error = None
            report.parameter_count = payload.get("parameter_count")
            report.seconds_per_step = payload.get("seconds_per_step")
            report.peak_gpu_memory_bytes = payload.get("peak_gpu_memory_bytes")
            report.estimated_training_hours = payload.get("estimated_training_hours")
            report.lr_step_1 = payload.get("lr_step_1")
            return
        report.ok = False
        log_text = ""
        if job.log_path.exists():
            log_text = job.log_path.read_text(encoding="utf-8")[-2000:]
        report.error = (
            f"smoke worker exited {outcome.returncode}"
            + (f": {log_text.strip().splitlines()[-1]}" if log_text.strip() else "")
        )
        report.smoke_dir = str(job.run_dir)

    outcomes, stop_signum = run_jobs(jobs, slots, device=device, on_finish=on_finish)
    outcome_by_name = {item.name: item for item in outcomes}
    for job in jobs:
        report = next(item for item in reports if item.name == job.name)
        outcome = outcome_by_name[job.name]
        if report.ok:
            continue
        if not outcome.started:
            report.ok = False
            report.error = "smoke did not start"
            report.smoke_dir = str(job.run_dir)
        elif report.error in {None, "smoke did not run"}:
            report.ok = False
            report.error = "smoke did not finish"
            report.smoke_dir = str(job.run_dir)

    failed = [report for report in reports if report.name in job_dirs and not report.ok]
    incomplete = bool(failed) or stop_signum is not None
    if not incomplete:
        shutil.rmtree(temp_root, ignore_errors=True)
    else:
        for report in failed:
            report.smoke_dir = str(job_dirs[report.name])
        # Keep the whole temp root so sibling logs remain available.
        if not json_output:
            print(f"kept smoke folder {temp_root}", flush=True)

    _print_check(reports, json_output=json_output)
    if stop_signum is not None:
        return reports, 128 + int(stop_signum)
    exit_code = 0 if all(report.ok for report in reports) else 1
    return reports, exit_code


def _parse_updated_at(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    text = value.replace("Z", "+00:00")
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return stamp


def read_status_rows(out_dir: str | Path) -> list[dict[str, Any]]:
    """Read run folders under ``out_dir``. Never reads ``queue.json`` and never writes."""

    out = Path(out_dir).expanduser().resolve()
    if not out.is_dir():
        raise QueueInputError([f"{out}: not a directory"])
    rows: list[dict[str, Any]] = []
    now = datetime.now(UTC)
    for child in sorted(out.iterdir()):
        if not child.is_dir():
            continue
        status_path = child / "status.json"
        if not status_path.exists():
            continue
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            rows.append(
                {
                    "name": child.name,
                    "state": "unknown",
                    "optimizer_step": None,
                    "total_optimizer_steps": None,
                    "seconds_since_update": None,
                    "error": str(exc),
                }
            )
            continue
        state = str(status.get("state") or "unknown")
        if state in {"running", "evaluating"} and not RunLock.is_held(child):
            state = "interrupted"
        updated = _parse_updated_at(status.get("updated_at"))
        age = (now - updated).total_seconds() if updated is not None else None
        error = status.get("error")
        error_line = None
        if isinstance(error, dict):
            error_line = error.get("message") or error.get("type")
        elif error:
            error_line = str(error)
        activity_name = status.get("activity")
        activity_age = None
        activity_since = _parse_updated_at(status.get("activity_since"))
        if activity_since is not None:
            activity_age = (now - activity_since).total_seconds()
        rows.append(
            {
                "name": status.get("name") or child.name,
                "state": state,
                "optimizer_step": status.get("optimizer_step"),
                "total_optimizer_steps": status.get("total_optimizer_steps"),
                "seconds_since_update": age,
                "error": error_line,
                "activity": activity_name,
                "activity_seconds": activity_age,
                "activity_done": status.get("activity_done"),
                "activity_total": status.get("activity_total"),
                **({"stop_reason": status.get("stop_reason")} if state == "stopped" else {}),
            }
        )
    return rows


def print_status(out_dir: str | Path, *, json_output: bool = False) -> int:
    rows = read_status_rows(out_dir)
    if json_output:
        for row in rows:
            print(json.dumps(row, sort_keys=True), flush=True)
        return 0
    if not rows:
        print("no runs", flush=True)
        return 0
    for row in rows:
        age = row["seconds_since_update"]
        age_txt = f"{age:.0f}s" if isinstance(age, (int, float)) else "?"
        step = row["optimizer_step"]
        total = row["total_optimizer_steps"]
        line = (
            f"{row['name']}: {row['state']}  step {step}/{total}  updated {age_txt} ago"
        )
        activity_name = row.get("activity")
        if activity_name:
            held = row.get("activity_seconds")
            held_txt = f"{held:.0f}s" if isinstance(held, (int, float)) else "?"
            line += f"  {activity_name} {held_txt}"
            done, all_n = row.get("activity_done"), row.get("activity_total")
            if isinstance(done, int) and isinstance(all_n, int):
                line += f" {done}/{all_n}"
        if row.get("error"):
            line += f"  error: {row['error']}"
        if row.get("stop_reason"):
            line += f"  reason: {row['stop_reason']}"
        print(line, flush=True)
    return 0


__all__ = [
    "CheckReport",
    "SmokeStop",
    "check_runs",
    "execute_smoke",
    "print_status",
    "read_status_rows",
]
