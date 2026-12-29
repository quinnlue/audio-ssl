"""Multi-run queue, GPU/CPU slots, and a training-independent job scheduler."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from audiotrainer.runs.execute import (
    WORKER_REFUSED_EXIT,
    Action,
    IdentityMismatchError,
    RunPlan,
    RunResult,
    _assert_identity,
    _write_config,
    check_publishable,
    inspect_run,
    persist_killed_stop,
    stop_queued_run,
    update_hub_settings,
)
from audiotrainer.runs.files import RunLock, write_json_atomic
from audiotrainer.runs.inputs import INPUTS_FILENAME
from audiotrainer.runs.spec import (
    RunSpec,
    RunSpecValidationError,
    load_run_spec,
    load_run_specs,
    run_identity,
)
from audiotrainer.runs.stop import read_stop_request

SCHEMA_VERSION = 1
WORKER_BUSY_EXIT = 5
TWO_MODE_ERROR = (
    "GPU mode error: either every run has devices: 1 (swarm: many runs, each on one GPU), "
    "or there is exactly one run with devices > 1 (DDP: one run across several GPUs). "
    "A queue cannot mix these modes or run several multi-GPU jobs."
)



class QueueInputError(Exception):
    """Invalid queue input; nothing was started."""

    def __init__(self, messages: Sequence[str]) -> None:
        self.messages = tuple(messages)
        super().__init__("\n".join(self.messages))


class QueueStopped(Exception):
    """Queue stopped by SIGINT or SIGTERM after signalling workers."""

    def __init__(self, signum: int, results: list[RunResult]) -> None:
        self.signum = signum
        self.results = results
        super().__init__(f"queue stopped by signal {signum}")


class QueueBusyError(Exception):
    """Another queue already holds ``<out>/.queue.lock``."""


@dataclass
class ScheduledJob:
    """One scheduler job: a command, a run folder, and a log file."""

    name: str
    command: list[str]
    run_dir: Path
    log_path: Path
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class JobOutcome:
    name: str
    returncode: int | None
    slot: str | None
    started: bool


class QueueLock:
    """Exclusive non-blocking flock on ``<out>/.queue.lock``."""

    def __init__(self, out_dir: str | Path) -> None:
        self._out_dir = Path(out_dir)
        self._path = self._out_dir / ".queue.lock"
        self._fp = None

    def acquire(self) -> None:
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._fp = open(self._path, "a+", encoding="utf-8")
        try:
            fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._fp.close()
            self._fp = None
            raise QueueBusyError(
                f"another queue holds {self._path}; two queues cannot share an output folder"
            ) from exc

    def release(self) -> None:
        if self._fp is None:
            return
        try:
            fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
        finally:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> QueueLock:
        self.acquire()
        return self

    def __exit__(self, *args: object) -> None:
        self.release()


def physical_gpu_count() -> int:
    """Count NVIDIA GPUs without initializing CUDA in this process."""

    proc = Path("/proc/driver/nvidia/gpus")
    if proc.is_dir():
        found = [entry for entry in proc.iterdir() if entry.is_dir()]
        if found:
            return len(found)
    try:
        completed = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        completed = None
    if completed is not None and completed.returncode == 0:
        lines = [line for line in completed.stdout.splitlines() if line.startswith("GPU ")]
        if lines:
            return len(lines)
    nvidia_devs = [
        path
        for path in Path("/dev").glob("nvidia[0-9]*")
        if path.name[6:].isdigit()
    ]
    return len(nvidia_devs)


def visible_cuda_devices(*, physical_count: int | None = None) -> list[str]:
    """Visible GPU entries, honouring ``CUDA_VISIBLE_DEVICES`` when set.

    ``--gpus`` positions index this list. Entries may be ordinal strings or UUIDs.
    """

    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is not None:
        text = raw.strip()
        if text == "" or text == "-1":
            return []
        return [part.strip() for part in text.split(",") if part.strip() != ""]
    count = physical_gpu_count() if physical_count is None else int(physical_count)
    if count < 0:
        raise QueueInputError([f"GPU count must be >= 0, got {count}"])
    return [str(index) for index in range(count)]


def resolve_gpu_slots(
    gpus: Sequence[int] | str | None,
    visible: Sequence[str],
) -> list[str]:
    """Map ``--gpus`` positions onto visible CUDA entries."""

    if not visible:
        raise QueueInputError(["no visible GPUs; pass --cpu or --cpu-slots for CPU slots"])
    if gpus is None:
        positions = list(range(len(visible)))
    elif isinstance(gpus, str):
        positions = parse_gpu_positions(gpus)
    else:
        positions = [int(item) for item in gpus]
        _validate_gpu_positions(positions, len(visible))
    selected: list[str] = []
    for position in positions:
        selected.append(visible[position])
    return selected


def parse_gpu_positions(text: str) -> list[int]:
    raw = text.strip()
    if not raw:
        raise QueueInputError(["--gpus must list at least one GPU position"])
    positions: list[int] = []
    for part in raw.split(","):
        item = part.strip()
        if not item:
            raise QueueInputError([f"--gpus has an empty entry in {text!r}"])
        try:
            positions.append(int(item))
        except ValueError as exc:
            raise QueueInputError(
                [f"--gpus entries must be integer positions, got {item!r}"]
            ) from exc
    return positions


def _validate_gpu_positions(positions: Sequence[int], visible_count: int) -> None:
    errors: list[str] = []
    if not positions:
        errors.append("--gpus must list at least one GPU position")
    seen: set[int] = set()
    for position in positions:
        if position in seen:
            errors.append(f"duplicate GPU position {position} in --gpus")
        seen.add(position)
        if position < 0 or position >= visible_count:
            allowed = (
                f"0..{visible_count - 1}" if visible_count else "(none visible)"
            )
            errors.append(
                f"unknown GPU position {position}; visible positions are {allowed}"
            )
    if errors:
        raise QueueInputError(errors)


def collect_config_paths(paths: Sequence[str | Path]) -> list[Path]:
    """Collect JSON config paths in the same order as :func:`load_run_specs`."""

    collected: list[Path] = []
    for entry in paths:
        path = Path(entry).expanduser()
        if path.is_dir():
            collected.extend(sorted(path.glob("*.json")))
        elif path.is_file():
            collected.append(path)
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in collected:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def check_gpu_mode(specs: Sequence[RunSpec]) -> None:
    """Reject queues that mix swarm jobs with a distributed run."""

    multi = [spec for spec in specs if spec.devices != 1]
    if not multi:
        return
    if len(specs) == 1:
        return
    names = ", ".join(f"{spec.name} (devices={spec.devices})" for spec in specs)
    raise QueueInputError([f"{TWO_MODE_ERROR} Got: {names}"])


def select_slots(
    *,
    cpu: bool = False,
    cpu_slots: int | None = None,
    gpus: Sequence[int] | str | None = None,
    physical_count: int | None = None,
) -> tuple[str, list[str]]:
    """Return ``(device, slot_ids)``. Slot ids are CPU labels or CUDA entries."""

    if cpu_slots is not None:
        if cpu_slots < 1:
            raise QueueInputError([f"--cpu-slots must be >= 1, got {cpu_slots}"])
        if gpus is not None:
            raise QueueInputError(["--gpus cannot be combined with --cpu or --cpu-slots"])
        return "cpu", [f"cpu:{index}" for index in range(cpu_slots)]
    if cpu:
        if gpus is not None:
            raise QueueInputError(["--gpus cannot be combined with --cpu or --cpu-slots"])
        return "cpu", ["cpu:0"]
    visible = visible_cuda_devices(physical_count=physical_count)
    if gpus is not None:
        if isinstance(gpus, str):
            positions = parse_gpu_positions(gpus)
        else:
            positions = [int(item) for item in gpus]
        _validate_gpu_positions(positions, len(visible))
        return "cuda", resolve_gpu_slots(positions, visible)
    if not visible:
        raise QueueInputError(
            ["No CUDA device available; pass --cpu or --cpu-slots to use CPU slots"]
        )
    return "cuda", resolve_gpu_slots(None, visible)


def select_run_slots(
    specs: Sequence[RunSpec],
    *,
    cpu: bool = False,
    cpu_slots: int | None = None,
    gpus: Sequence[int] | str | None = None,
    physical_count: int | None = None,
) -> tuple[str, list[str]]:
    """Allocate a single scheduler slot containing all GPUs for a DDP run."""

    device, slots = select_slots(
        cpu=cpu, cpu_slots=cpu_slots, gpus=gpus, physical_count=physical_count
    )
    if len(specs) != 1 or specs[0].devices == 1:
        return device, slots
    if device == "cpu":
        return device, slots[:1]
    requested = specs[0].devices
    if requested > len(slots):
        raise QueueInputError([f"devices={requested} exceeds selected GPU count {len(slots)}"])
    return device, [",".join(slots[:requested])]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _write_pending_run(spec: RunSpec, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_config(spec, run_dir)
    write_json_atomic(
        run_dir / "status.json",
        {
            "schema_version": SCHEMA_VERSION,
            "name": spec.name,
            "state": "pending",
            "attempt": 0,
            "devices": spec.devices,
            "pid": None,
            "started_at": None,
            "updated_at": _utc_now(),
            "optimizer_step": 0,
            "total_optimizer_steps": spec.train.trainer.loop.max_steps,
            "current_eval": None,
            "error": None,
        },
    )


def _result_from_run(spec: RunSpec, run_dir: Path) -> RunResult:
    result_path = run_dir / "result.json"
    if result_path.exists():
        try:
            return RunResult.load(run_dir)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
    status = _read_json(run_dir / "status.json") or {}
    return RunResult(
        schema_version=SCHEMA_VERSION,
        name=spec.name,
        state=str(status.get("state") or "pending"),
        identity=run_identity(spec),
        config_fingerprint="",
        data_fingerprint="",
        optimizer_steps=int(status.get("optimizer_step") or 0),
        train_seconds=0.0,
        final_train_metrics={},
        final_val_metrics={},
        best=None,
        evals={},
        checkpoints={},
        error=status.get("error"),
    )


def _mark_failed(run_dir: Path, spec: RunSpec, *, message: str, error_type: str) -> None:
    status = _read_json(run_dir / "status.json") or {
        "schema_version": SCHEMA_VERSION,
        "name": spec.name,
        "attempt": 0,
        "devices": spec.devices,
        "pid": None,
        "started_at": None,
        "optimizer_step": 0,
        "total_optimizer_steps": spec.train.trainer.loop.max_steps,
        "current_eval": None,
    }
    err = {
        "type": error_type,
        "message": message,
        "traceback_tail": "",
        "log": "stdout.log",
    }
    status["state"] = "failed"
    status["error"] = err
    status["updated_at"] = _utc_now()
    write_json_atomic(run_dir / "status.json", status)
    result_path = run_dir / "result.json"
    result = _read_json(result_path)
    if result is None:
        result = {
            "schema_version": SCHEMA_VERSION,
            "name": spec.name,
            "identity": run_identity(spec),
            "config_fingerprint": "",
            "data_fingerprint": "",
            "optimizer_steps": int(status.get("optimizer_step") or 0),
            "train_seconds": 0.0,
            "final_train_metrics": {},
            "final_val_metrics": {},
            "best": None,
            "evals": {},
            "checkpoints": {},
        }
    result["state"] = "failed"
    result["error"] = err
    write_json_atomic(result_path, result)


def _worker_command(
    config: Path,
    run_dir: Path,
    *,
    device: str,
    retry_failed: bool,
    accept_stale: bool,
    resume_stopped: bool,
    resume_request_id: str | None,
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "audiotrainer.runs.worker",
        str(config),
        str(run_dir),
        "--device",
        device,
        "--from-queue",
    ]
    if retry_failed:
        cmd.append("--retry-failed")
    if accept_stale:
        cmd.append("--accept-stale")
    if resume_stopped:
        cmd.append("--resume-stopped")
        if resume_request_id is not None:
            cmd.extend(("--resume-request-id", resume_request_id))
    return cmd


def _slot_env(device: str, slot: str) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env["CUDA_VISIBLE_DEVICES"] = slot
    return env


class _QueuePrinter:
    def __init__(self, *, json_output: bool) -> None:
        self.json_output = json_output

    def emit(self, event: str, **payload: Any) -> None:
        if self.json_output:
            row = {"event": event, **payload}
            print(json.dumps(row, sort_keys=True), flush=True)
            return
        if event == "summary_plan":
            print(payload["line"], flush=True)
        elif event == "start":
            print(f"starting {payload['name']} on {payload['slot']}", flush=True)
        elif event == "state":
            print(f"{payload['name']}: {payload['state']}", flush=True)
            error = payload.get("error")
            log = payload.get("log")
            if error:
                print(f"  error: {error}", flush=True)
            if log and payload.get("state") in {"failed", "evals_failed"}:
                print(f"  log: {log}", flush=True)
        elif event == "final":
            print(payload["line"], flush=True)
        elif event == "error":
            print(payload["message"], file=sys.stderr, flush=True)


def _plan_line(counts: dict[str, int], total: int) -> str:
    parts = [
        f"{counts.get('start', 0)} to start",
        f"{counts.get('resume', 0)} to resume",
        f"{counts.get('done', 0)} done",
    ]
    failed = counts.get("failed", 0)
    busy = counts.get("busy", 0)
    line = f"{total} runs: " + ", ".join(parts)
    if failed:
        line += f", {failed} failed earlier (use --retry-failed)"
    if busy:
        line += f", {busy} already running"
    if counts.get("stale"):
        line += f", {counts['stale']} stale"
    if counts.get("stopped"):
        line += f", {counts['stopped']} stopped"
    if counts.get("invalid"):
        line += f", {counts['invalid']} invalid run states"
    return line


def _identity_errors(specs: Sequence[RunSpec], out: Path) -> list[str]:
    errors: list[str] = []
    for spec in specs:
        run_dir = out / spec.name
        try:
            _assert_identity(spec, run_dir)
        except IdentityMismatchError as exc:
            errors.append(str(exc))
    return errors


def _plan_counts(plans: Sequence[RunPlan]) -> dict[str, int]:
    labels = {
        Action.SKIP: "done",
        Action.EVALS_ONLY: "resume",
        Action.NEEDS_RETRY_FLAG: "failed",
    }
    counts: dict[str, int] = {}
    for plan in plans:
        label = labels.get(plan.action, plan.action.value)
        counts[label] = counts.get(label, 0) + 1
    return counts


def _should_launch(plan: RunPlan) -> bool:
    return plan.action in {Action.START, Action.RESUME, Action.EVALS_ONLY} or (
        plan.action == Action.SKIP and bool(plan.changes or plan.stop_request)
    )


def _signal_job(pid: int, signum: int) -> None:
    try:
        if signum == signal.SIGTERM:
            # The worker coordinates its checkpoint. Signalling the group here
            # would kill live DataLoader workers before that checkpoint.
            os.kill(pid, signum)
        else:
            os.killpg(pid, signum)
    except ProcessLookupError:
        try:
            os.kill(pid, signum)
        except ProcessLookupError:
            pass


def run_jobs(
    jobs: Sequence[ScheduledJob],
    slots: Sequence[str],
    *,
    device: str,
    grace: float = 120.0,
    on_start: Callable[[ScheduledJob, str], None] | None = None,
    on_finish: Callable[[ScheduledJob, JobOutcome], None] | None = None,
    before_start: Callable[[ScheduledJob], bool] | None = None,
    stop_state: dict[str, Any] | None = None,
) -> tuple[list[JobOutcome], int | None]:
    """Run jobs on free slots. Independent of training internals.

    Returns outcomes in job order and the stop signal, if any.
    """

    if not slots:
        raise QueueInputError(["no execution slots available"])
    pending = list(jobs)
    outcomes: dict[str, JobOutcome] = {
        job.name: JobOutcome(name=job.name, returncode=None, slot=None, started=False)
        for job in jobs
    }
    running: dict[str, tuple[ScheduledJob, subprocess.Popen[bytes], str, Any]] = {}
    free_slots = list(slots)
    stop_signum: int | None = None
    second_signal = False
    grace_deadline: float | None = None
    state = stop_state if stop_state is not None else {}

    def handle(signum: int, _frame: object) -> None:
        nonlocal stop_signum, second_signal, grace_deadline
        if stop_signum is None:
            stop_signum = signum
            state["stop_signum"] = signum
            for _job, proc, _slot, _fp in running.values():
                _signal_job(proc.pid, signal.SIGTERM)
            grace_deadline = time.monotonic() + max(float(grace), 0.0)
        else:
            second_signal = True
            state["second_signal"] = True
            for _job, proc, _slot, _fp in running.values():
                _signal_job(proc.pid, signal.SIGKILL)

    previous = {
        sig: signal.signal(sig, handle) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        while pending or running:
            finished_names: list[str] = []
            for name, (job, proc, slot, log_fp) in list(running.items()):
                code = proc.poll()
                if code is None:
                    continue
                log_fp.close()
                outcome = JobOutcome(
                    name=name, returncode=code, slot=slot, started=True
                )
                outcomes[name] = outcome
                if on_finish is not None:
                    on_finish(job, outcome)
                free_slots.append(slot)
                finished_names.append(name)
            for name in finished_names:
                running.pop(name, None)

            if stop_signum is not None:
                pending.clear()
                if running and (
                    second_signal
                    or (grace_deadline is not None and time.monotonic() >= grace_deadline)
                ):
                    for _job, proc, _slot, _fp in running.values():
                        _signal_job(proc.pid, signal.SIGKILL)
                if not running:
                    break
            else:
                while pending and free_slots and stop_signum is None:
                    job = pending.pop(0)
                    if before_start is not None and not before_start(job):
                        continue
                    slot = free_slots.pop(0)
                    job.run_dir.mkdir(parents=True, exist_ok=True)
                    job.log_path.parent.mkdir(parents=True, exist_ok=True)
                    log_fp = job.log_path.open("ab")
                    env = _slot_env(device, slot)
                    env.update(job.env)
                    proc = subprocess.Popen(
                        job.command,
                        stdout=log_fp,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        env=env,
                    )
                    running[job.name] = (job, proc, slot, log_fp)
                    outcomes[job.name] = JobOutcome(
                        name=job.name, returncode=None, slot=slot, started=True
                    )
                    if on_start is not None:
                        on_start(job, slot)
                    if stop_signum is not None:
                        signum = signal.SIGKILL if second_signal else signal.SIGTERM
                        _signal_job(proc.pid, signum)
                        break

            if not pending and not running:
                break
            time.sleep(0.05)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        for _job, proc, _slot, log_fp in running.values():
            if proc.poll() is None:
                _signal_job(proc.pid, signal.SIGKILL)
                proc.wait()
            log_fp.close()
    ordered = [outcomes[job.name] for job in jobs]
    return ordered, stop_signum


def _refusal_fields(plan: RunPlan) -> dict[str, Any]:
    fields = {
        "state": "stale" if plan.action == Action.STALE else "failed",
        "error": plan.error,
    }
    if plan.changes:
        fields["changes"] = list(plan.changes)
    return fields


def _write_queue_summary(
    out: Path,
    specs: Sequence[RunSpec],
    slot_by_name: dict[str, str | None],
    refusals: dict[str, RunPlan],
) -> None:
    rows = []
    for spec in specs:
        run_dir = out / spec.name
        status = _read_json(run_dir / "status.json") or {}
        row = {
            "name": spec.name,
            "state": status.get("state"),
            "gpu": slot_by_name.get(spec.name),
            "run_dir": spec.name,
        }
        if (plan := refusals.get(spec.name)) is not None:
            row.update(_refusal_fields(plan))
        rows.append(row)
    write_json_atomic(out / "queue.json", {"schema_version": SCHEMA_VERSION, "runs": rows})


def _reconcile_finished_run(
    spec: RunSpec,
    run_dir: Path,
    outcome: JobOutcome,
) -> str:
    status = _read_json(run_dir / "status.json") or {}
    state = str(status.get("state") or "pending")
    held = RunLock.is_held(run_dir)
    code = outcome.returncode
    if state in {"completed", "failed", "evals_failed", "interrupted", "stopped"}:
        return state
    if held:
        return state
    if code is None:
        return state
    if code == 0 and state == "pending":
        _mark_failed(
            run_dir,
            spec,
            message="worker exited 0 without starting the run",
            error_type="WorkerStartError",
        )
        return "failed"
    if code < 0:
        if read_stop_request(run_dir) is not None:
            persist_killed_stop(run_dir)
            status = _read_json(run_dir / "status.json") or {}
            if status.get("state") == "stopped":
                return "stopped"
        signum = -code
        _mark_failed(
            run_dir,
            spec,
            message=f"worker died from signal {signum}",
            error_type="WorkerSignal",
        )
        return "failed"
    if code == WORKER_BUSY_EXIT:
        _mark_failed(
            run_dir,
            spec,
            message="worker could not take the run lock",
            error_type="WorkerBusy",
        )
        return "failed"
    if read_stop_request(run_dir) is not None and state in {"running", "evaluating", "pending", "interrupted"}:
        persist_killed_stop(run_dir)
        status = _read_json(run_dir / "status.json") or {}
        if status.get("state") == "stopped":
            return "stopped"
    _mark_failed(
        run_dir,
        spec,
        message=f"worker exited {code} without a final state",
        error_type="WorkerExit",
    )
    return "failed"


def run_queue(
    paths: Sequence[str | Path],
    *,
    out: str | Path,
    gpus: Sequence[int] | str | None = None,
    cpu: bool = False,
    cpu_slots: int | None = None,
    retry_failed: bool = False,
    accept_stale: bool = False,
    resume_stopped: bool = False,
    grace: float = 120.0,
    json_output: bool = False,
    physical_count: int | None = None,
) -> list[RunResult]:
    """Validate every config, then run one worker per free slot.

    A single config takes this same path as a queue of one. CUDA is not
    initialized in this process.
    """

    printer = _QueuePrinter(json_output=json_output)
    out_dir = Path(out).expanduser().resolve()
    try:
        specs = load_run_specs(paths)
        config_paths = collect_config_paths(paths)
        if len(config_paths) != len(specs):
            # Names uniquely identify specs; rebuild the path list from files.
            by_name = {}
            for config_path in config_paths:
                spec = load_run_spec(config_path)
                by_name[spec.name] = config_path
            config_paths = [by_name[spec.name] for spec in specs]
        identity_errors = _identity_errors(specs, out_dir)
        if identity_errors:
            raise QueueInputError(identity_errors)
        check_gpu_mode(specs)
        device, slots = select_run_slots(
            specs,
            cpu=cpu,
            cpu_slots=cpu_slots,
            gpus=gpus,
            physical_count=physical_count,
        )
    except RunSpecValidationError as exc:
        raise QueueInputError(list(exc.messages)) from exc

    path_by_name = {}
    for config_path in collect_config_paths(paths):
        try:
            loaded = load_run_spec(config_path)
        except RunSpecValidationError:
            continue
        path_by_name[loaded.name] = config_path

    lock = QueueLock(out_dir)
    try:
        lock.acquire()
    except QueueBusyError as exc:
        raise QueueInputError([str(exc)]) from exc

    results: list[RunResult] = []
    try:
        options = dict(retry_failed=retry_failed, accept_stale=accept_stale, resume_stopped=resume_stopped)
        plans = {spec.name: inspect_run(spec, out_dir / spec.name, **options) for spec in specs}
        unpublishable = []
        for spec, config_path in ((spec, path_by_name[spec.name]) for spec in specs):
            if plans[spec.name].action in {Action.START, Action.RESUME}:
                try:
                    check_publishable(spec, str(config_path))
                except (OSError, ValueError) as exc:
                    unpublishable.append(f"{config_path}: {exc}")
        if unpublishable:
            raise QueueInputError(unpublishable)
        for spec in specs:
            if plans[spec.name].action not in {Action.STALE, Action.INVALID, Action.BUSY}:
                update_hub_settings(spec, out_dir / spec.name)
        refusals = {
            name: plan for name, plan in plans.items() if plan.action in {Action.STALE, Action.INVALID}
        }
        for spec in specs:
            run_dir = out_dir / spec.name
            action = plans[spec.name].action
            if action == Action.START and (
                not (run_dir / "status.json").exists() or not (run_dir / "config.json").exists()
            ):
                _write_pending_run(spec, run_dir)
            elif action == Action.STOPPED:
                stop_queued_run(spec, run_dir, retry_failed=retry_failed)
        printer.emit("summary_plan", line=_plan_line(_plan_counts(tuple(plans.values())), len(specs)))

        jobs: list[ScheduledJob] = []
        spec_by_name = {spec.name: spec for spec in specs}
        last_state: dict[str, str] = {}
        slot_by_name: dict[str, str | None] = {spec.name: None for spec in specs}
        for spec in specs:
            run_dir = out_dir / spec.name
            plan = plans[spec.name]
            status = _read_json(run_dir / "status.json") or {}
            last_state[spec.name] = str(status.get("state") or plan.action.value)
            if spec.name in refusals:
                printer.emit("state", name=spec.name, **_refusal_fields(plan))
            elif plan.action == Action.STOPPED:
                printer.emit("state", name=spec.name, state="stopped", reason=status.get("stop_reason"))
            if not _should_launch(plan):
                continue
            config_path = path_by_name.get(spec.name)
            if config_path is None:
                raise QueueInputError([f"cannot find config file for run {spec.name!r}"])
            jobs.append(
                ScheduledJob(
                    name=spec.name,
                    command=_worker_command(
                        config_path,
                        run_dir,
                        device=device,
                        retry_failed=retry_failed,
                        accept_stale=accept_stale,
                        resume_stopped=resume_stopped,
                        resume_request_id=plan.stop_request.id if plan.stop_request else None,
                    ),
                    run_dir=run_dir,
                    log_path=run_dir / "stdout.log",
                )
            )

        _write_queue_summary(out_dir, specs, slot_by_name, refusals)

        def on_start(job: ScheduledJob, slot: str) -> None:
            slot_by_name[job.name] = slot
            printer.emit("start", name=job.name, slot=slot)
            _write_queue_summary(out_dir, specs, slot_by_name, refusals)

        def before_start(job: ScheduledJob) -> bool:
            if (job.run_dir / INPUTS_FILENAME).is_file():
                latest = inspect_run(spec_by_name[job.name], job.run_dir, **options)
                if latest.action in {Action.STALE, Action.INVALID}:
                    refusals[job.name] = latest
                    printer.emit("state", name=job.name, **_refusal_fields(latest))
                    _write_queue_summary(out_dir, specs, slot_by_name, refusals)
                    return False
            planned_request = plans[job.name].stop_request
            resumed_id = planned_request.id if resume_stopped and planned_request else None
            request = read_stop_request(job.run_dir)
            if request is None or request.id == resumed_id:
                return True
            stop_queued_run(
                spec_by_name[job.name], job.run_dir,
                resume_request_id=resumed_id, retry_failed=retry_failed,
            )
            status = _read_json(job.run_dir / "status.json") or {}
            if status.get("state") != "stopped":
                return True  # The run has ended, or a live worker will handle the request.
            last_state[job.name] = "stopped"
            printer.emit("state", name=job.name, state="stopped", reason=status.get("stop_reason"))
            _write_queue_summary(out_dir, specs, slot_by_name, refusals)
            return False

        def on_finish(job: ScheduledJob, outcome: JobOutcome) -> None:
            spec = spec_by_name[job.name]
            slot_by_name[job.name] = outcome.slot
            if outcome.returncode == WORKER_REFUSED_EXIT:
                plan = inspect_run(spec, job.run_dir, **options)
                if plan.action not in {Action.STALE, Action.INVALID}:
                    plan = RunPlan(Action.INVALID, error=f"{job.run_dir}: run inputs or state changed at launch")
                refusals[job.name] = plan
                printer.emit("state", name=job.name, **_refusal_fields(plan))
            else:
                state = _reconcile_finished_run(spec, job.run_dir, outcome)
                last_state[job.name] = state
                status = _read_json(job.run_dir / "status.json") or {}
                error = None
                if isinstance(status.get("error"), dict):
                    error = status["error"].get("message")
                printer.emit(
                    "state", name=job.name, state=state, error=error, log=str(job.log_path),
                    **({"reason": status.get("stop_reason")} if state == "stopped" else {}),
                )
            _write_queue_summary(out_dir, specs, slot_by_name, refusals)

        _outcomes, stop_signum = run_jobs(
            jobs,
            slots,
            device=device,
            grace=grace,
            on_start=on_start,
            on_finish=on_finish,
            before_start=before_start,
        )

        for spec in specs:
            run_dir = out_dir / spec.name
            if (plan := refusals.get(spec.name)) is not None:
                state = _refusal_fields(plan)["state"]
                results.append(replace(_result_from_run(spec, run_dir), state=state, error={
                    "type": "StaleInputs" if state == "stale" else "InvalidRunState",
                    "message": plan.error,
                }))
                continue
            if not _should_launch(plans[spec.name]) and plans[spec.name].action != Action.BUSY:
                stop_queued_run(spec, run_dir, retry_failed=retry_failed)
            result = _result_from_run(spec, run_dir)
            if result.state != last_state[spec.name]:
                printer.emit("state", name=spec.name, state=result.state)
            results.append(result)

        completed = sum(1 for item in results if item.state == "completed")
        failed = sum(1 for item in results if item.state in {"failed", "evals_failed"})
        stopped = sum(1 for item in results if item.state == "stopped")
        stale = sum(1 for item in results if item.state == "stale")
        other = len(results) - completed - failed - stopped - stale
        summary = f"{completed} completed, {failed} failed"
        if stopped:
            summary += f", {stopped} stopped"
        if stale:
            summary += f", {stale} stale"
        printer.emit(
            "final",
            line=f"{summary}, {other} other",
            completed=completed,
            failed=failed,
            stopped=stopped,
            stale=stale,
            total=len(results),
        )
        _write_queue_summary(out_dir, specs, slot_by_name, refusals)
        if stop_signum is not None:
            raise QueueStopped(stop_signum, results)
        return results
    finally:
        lock.release()


def queue_exit_code(results: Sequence[RunResult]) -> int:
    return int(any(item.state not in {"completed", "stopped"} for item in results))


__all__ = [
    "JobOutcome",
    "QueueBusyError",
    "QueueInputError",
    "QueueLock",
    "QueueStopped",
    "ScheduledJob",
    "TWO_MODE_ERROR",
    "WORKER_BUSY_EXIT",
    "check_gpu_mode",
    "collect_config_paths",
    "parse_gpu_positions",
    "physical_gpu_count",
    "queue_exit_code",
    "resolve_gpu_slots",
    "run_jobs",
    "run_queue",
    "select_run_slots",
    "select_slots",
    "visible_cuda_devices",
]
