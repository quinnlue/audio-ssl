"""Start the background publisher in training and route explicit push requests."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from audiossl.config.json_loader import _build_dataclass
from audiossl.config.run import HubConfig
from audiotrainer.hub.format import CONFIG, HubError, json_object, step_name
from audiotrainer.hub.queue import UploadQueue, utc_now
from audiotrainer.runs.files import write_json_atomic

POLL_SECONDS = 0.1
MAX_RESTARTS = 3


def load_hub_config(run: Path) -> HubConfig:
    raw = json_object(run / CONFIG).get("run", {}).get("hub")
    if raw is None:
        raise HubError("config.json run.hub is missing; set it to an object with repo_id")
    cfg = _build_dataclass(HubConfig, raw, "run.hub", strict_scalars=True)
    cfg.validate()
    return cfg


def recovery_command(run: Path) -> str:
    return f"realssl push {shlex.quote(str(run))}"


class BackgroundUploads:
    """Handle only short file operations in the training process."""

    def __init__(self, run: Path, cfg: HubConfig, attempt: int) -> None:
        self.queue = UploadQueue(run, cfg)
        self.attempt = attempt
        self.process: subprocess.Popen | None = None
        self.starts = 0
        self.disabled = False
        self.final_job: str | None = None
        self.final_step: str | None = None
        self.cfg = cfg
        self.run = run
        try:
            self.queue.begin_training(attempt)
        except OSError as exc:
            self._disable(f"could not prepare uploads ({type(exc).__name__})")
        self.check()

    def _disable(self, reason: str) -> None:
        self.disabled = True
        try:
            with self.queue.edit() as ledger:
                ledger["uploader"] = {
                    "state": "stopped", "error": reason, "updated_at": utc_now(),
                }
        except OSError:
            pass
        self._report(reason)

    def _report(self, reason: str) -> None:
        print(f"Hub: {reason}. Publish later with: {recovery_command(self.run)}",
              file=sys.stderr, flush=True)

    def check(self) -> None:
        if self.disabled or (self.process is not None and self.process.poll() is None):
            return
        if self.starts > MAX_RESTARTS:
            self._disable("uploader exited after three restarts")
            return
        self.starts += 1
        try:
            self.process = subprocess.Popen(
                [
                    sys.executable, "-m", "audiotrainer.hub.publisher",
                    str(self.run), str(os.getpid()),
                ],
                stdin=subprocess.DEVNULL,
                env={
                    **os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1",
                    "HF_XET_NUM_CONCURRENT_RANGE_GETS": "2", "HF_XET_HIGH_PERFORMANCE": "0",
                },
            )
        except OSError:
            if self.starts > MAX_RESTARTS:
                self._disable("could not start the uploader after three restarts")

    def enqueue(
        self, path: Path, step: int, stop: Callable[[], bool], *, final: bool = False,
        on_wait: Callable[[], None] | None = None, on_resume: Callable[[], None] | None = None,
    ) -> None:
        waited = None
        if final:
            self.final_step = step_name(step)
        try:
            while True:
                self.check()
                waiting = self.cfg.when_behind == "wait" and not self.disabled and not stop()
                token, _ = self.queue.put(path, step, self.attempt, final=final, wait=waiting)
                if token is not None:
                    if final:
                        self.final_job = token
                    break
                if waited is None:
                    waited = time.monotonic()
                    if on_wait is not None:
                        on_wait()
                time.sleep(POLL_SECONDS)
            if waited is not None:
                with self.queue.edit() as ledger:
                    ledger["training_waited_seconds"] += time.monotonic() - waited
        except OSError as exc:
            self._report(f"could not hand over {step_name(step)} ({type(exc).__name__})")
        finally:
            if waited is not None and on_resume is not None:
                on_resume()

    def retain(self, paths: list[Path]) -> set[Path]:
        return self.queue.pin_paths(paths)

    def finish(self, stop: Callable[[], bool]) -> None:
        """Allow the final checkpoint time to publish once the training result exists."""
        deadline = time.monotonic() + self.cfg.final_timeout_seconds
        try:
            write_json_atomic(self.queue.folder / "finish.json", {
                "deadline": time.time() + self.cfg.final_timeout_seconds,
            })
        except OSError:
            pass
        while self.final_job is not None and not self.disabled and not stop():
            self.check()
            ledger = self.queue.read()
            jobs = list(ledger.get("_jobs", {}).values())
            final_pending = any(job["id"] == self.final_job for job in jobs)
            pending = any(
                not job["manual"] and (
                    self.cfg.when_behind == "wait" or job["retry_at"] <= time.time()
                )
                for job in jobs
            )
            final_row = ledger["steps"].get(self.final_step, {})
            if (not final_pending and not pending) or final_row.get("state") == "refused":
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(remaining, POLL_SECONDS))
        self.close()
        ledger = self.queue.read()
        missing = [label for label, row in ledger["steps"].items() if row["state"] != "completed"]
        if self.final_step is not None and self.final_step not in ledger["steps"]:
            missing.append(self.final_step)
        if missing:
            self._report("unpublished steps: " + ", ".join(sorted(missing)))

    def close(self) -> None:
        process, self.process = self.process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=0.6)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=0.4)
            except subprocess.TimeoutExpired:
                self._report("uploader did not exit when killed")


def push_run(run: Path, should_stop: Callable[[], bool]) -> bool:
    """Request publication from the live uploader or perform it under the same lock."""
    from audiotrainer.hub.publisher import Publisher

    queue = UploadQueue(run, load_hub_config(run))
    queue.folder.mkdir(exist_ok=True)
    request = queue.folder / f"push-{uuid4().hex}.json"
    write_json_atomic(request, {"state": "pending"})
    try:
        while not should_stop():
            outcome = json_object(request)
            if outcome["state"] == "done":
                for label in outcome["steps"]:
                    print(f"{run}: uploading {label}", flush=True)
                if outcome.get("error"):
                    print(f"{run}: {outcome['error']}", file=sys.stderr)
                return outcome["ok"]
            try:
                with queue.lock("publish.lock", blocking=False) as lock:
                    publisher = Publisher(queue, lock, should_stop)
                    publisher.recover()
                    try:
                        publisher.push(request, background=False)
                    finally:
                        publisher.stopped()
            except BlockingIOError:
                time.sleep(POLL_SECONDS)
        return False
    finally:
        request.unlink(missing_ok=True)
