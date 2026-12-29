"""CPU-only publisher. Each attempt runs in a child that can be killed at its deadline."""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from audiotrainer.evals.weights import read_checkpoint_step
from audiotrainer.hub.format import json_object
from audiotrainer.hub.queue import UploadQueue, file_key, utc_now
from audiotrainer.hub.uploads import POLL_SECONDS, load_hub_config, recovery_command
from audiotrainer.runs.ddp import _bind_to_parent
from audiotrainer.runs.files import write_json_atomic

_SNAPSHOT = re.compile(r"(?:step|epoch)_[0-9]+\.pt")


class Publisher:
    def __init__(self, queue: UploadQueue, lock: int, should_stop: Callable[[], bool]) -> None:
        self.queue = queue
        self.lock = lock
        self.should_stop = should_stop

    def recover(self) -> None:
        self.queue.recover()
        for path in self.queue.run.glob(".hub-*"):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)

    def stopped(self) -> None:
        with self.queue.edit() as ledger:
            ledger["uploader"] = {
                **ledger["uploader"], "state": "stopped", "pid": None, "updated_at": utc_now(),
            }

    def _attempt(
        self, job: dict, stopped: Callable[[], bool], *, background: bool,
    ) -> tuple[str, str | None]:
        cfg, run = self.queue.cfg, self.queue.run
        checkpoint = run / (job["spool"] or job["source"])
        if not checkpoint.is_file() or file_key(checkpoint) != job["file_key"]:
            return "refused", "the saved file is no longer available"
        limit = cfg.timeout_seconds if background else math.inf
        deadline = time.monotonic() + limit
        with tempfile.TemporaryDirectory(prefix=".hub-", dir=run) as directory:
            command = [
                sys.executable, "-m", "audiotrainer.hub.upload_child",
                str(run), str(checkpoint), directory, job["step"], str(os.getpid()), cfg.repo_id,
                "--snapshot", job["snapshot"],
                "--file-key", *(str(part) for part in job["file_key"]),
            ]
            if job.get("trained"):
                command.extend(("--trained-attempt", job["trained"]))
            if not cfg.private:
                command.append("--allow-public")
            process = subprocess.Popen(
                command, pass_fds=(self.lock,),
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            progress = Path(directory) / "progress.json"
            announced = False
            try:
                while process.poll() is None:
                    if stopped():
                        return "interrupted", "stop requested during checkpoint upload"
                    if time.monotonic() >= deadline:
                        return "failed", f"checkpoint upload exceeded {limit:g} seconds"
                    if background and not job["final"] and self._final_needs_time(job):
                        return "failed", "yielded to the final checkpoint"
                    if not announced and progress.is_file():
                        self.queue.prepared(json_object(progress)["bytes_total"])
                        announced = True
                    time.sleep(min(POLL_SECONDS, max(deadline - time.monotonic(), 0)))
                outcome = Path(directory) / "outcome.json"
                if process.returncode or not outcome.is_file():
                    return "failed", "checkpoint upload process exited without a result"
                report = json_object(outcome)
                return report["state"], report["error"]
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=0.4)

    def _final_needs_time(self, job: dict) -> bool:
        try:
            deadline = json_object(self.queue.folder / "finish.json")["deadline"]
        except FileNotFoundError:
            return False
        reserve = min(self.queue.cfg.timeout_seconds, self.queue.cfg.final_timeout_seconds / 2)
        return deadline - time.time() <= reserve and any(
            pending["final"] and pending["id"] != job["id"]
            for pending in self.queue.read().get("_jobs", {}).values()
        )

    def publish(
        self, job: dict, *, background: bool, request: Path | None = None,
    ) -> tuple[str, str | None]:
        def stopped() -> bool:
            return self.should_stop() or (request is not None and not request.exists())

        refusal = None
        try:
            if background and request is None:
                refusal = self.queue.read().get("_repo_refusal")
            state, error = (
                ("interrupted", "stop requested before upload") if stopped()
                else ("refused", refusal) if refusal
                else self._attempt(job, stopped, background=background)
            )
        except subprocess.TimeoutExpired:
            # The attempt still holds the publish lock. Exit so nobody can take
            # another job until the kernel releases that child's descriptor.
            raise
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            state, error = "failed", f"checkpoint upload process failed ({type(exc).__name__})"
        repository_refused = state == "repo_refused"
        if repository_refused:
            state = "refused"
        self.queue.outcome(
            job, state, error, repository_refused=repository_refused, attempted=not refusal,
        )
        if state in {"failed", "refused"} and not refusal:
            print(
                f"Hub: {job['step']} {state}: {error}. "
                f"Publish later with: {recovery_command(self.queue.run)}",
                file=sys.stderr, flush=True,
            )
        return state, error

    def push(self, request: Path, *, background: bool) -> None:
        if not request.exists() or json_object(request).get("state") != "pending":
            return
        run = self.queue.run
        paths = sorted(path for path in (run / "checkpoints").glob("*.pt")
                       if _SNAPSHOT.fullmatch(path.name))
        if (last := run / "checkpoints" / "last.pt").is_file():
            paths.append(last)
        jobs = self.queue.read().get("_jobs", {}).values()
        spooled = {run / (job["spool"] or job["source"]): job for job in jobs}
        steps, seen, errors = [], set(), []
        for path in [*paths, *spooled]:
            if self.should_stop() or not request.exists():
                return
            saved_job = spooled.get(path)
            try:
                if saved_job is not None and not saved_job["manual"]:
                    token = saved_job["id"]
                    step = int(saved_job["step"].removeprefix("step_"))
                    if step in seen:
                        continue
                else:
                    step = read_checkpoint_step(path)
                    if step in seen:
                        continue
                    token, _ = self.queue.put(path, step, None, manual=True)
            except (OSError, RuntimeError, ValueError) as exc:
                errors.append(f"could not read {path.name} ({type(exc).__name__})")
                continue
            while not self.should_stop() and request.exists():
                job = self.queue.take(background=background, manual=token)
                if job is None:
                    break
                state, error = self.publish(job, request=request if job["id"] == token else None,
                                            background=background)
                if job["id"] == token:
                    seen.add(step)
                    steps.append(job["step"])
                    if state != "completed":
                        errors.append(f"{job['step']}: {error}")
                    break
        if request.exists() and not self.should_stop():
            if not steps and not errors:
                errors.append("checkpoints/ has no saved step, epoch or last checkpoint")
            write_json_atomic(request, {
                "state": "done", "ok": not errors, "error": "; ".join(errors), "steps": steps,
            })

    def run(self) -> None:
        self.recover()
        try:
            while not self.should_stop():
                requests = sorted(self.queue.folder.glob("push-*.json"))
                for path in requests:
                    try:
                        self.push(path, background=True)
                    except FileNotFoundError:
                        continue  # The caller cancelled its own request.
                job = self.queue.take(background=True)
                if job is None:
                    time.sleep(POLL_SECONDS)
                else:
                    self.publish(job, background=True)
        finally:
            self.stopped()


def _lower_priority() -> None:
    try:
        os.nice(3)
    except OSError:
        pass
    if sys.platform == "linux":
        # Best-effort class, lowest I/O priority. Some containers block ioprio_set.
        libc = ctypes.CDLL(None)
        if hasattr(libc, "ioprio_set"):
            libc.ioprio_set(1, 0, (2 << 13) | 7)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("parent", type=int)
    args = parser.parse_args()
    _bind_to_parent(args.parent)
    _lower_priority()
    stopped = False

    def stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    queue = UploadQueue(args.run, load_hub_config(args.run))
    while not stopped:
        try:
            with queue.lock("publish.lock", blocking=False) as lock:
                Publisher(queue, lock, lambda: stopped).run()
                return
        except BlockingIOError:
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
