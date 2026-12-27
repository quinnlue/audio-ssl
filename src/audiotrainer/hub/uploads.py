"""Manage upload attempts and retain a bounded number of unpublished snapshots."""

from __future__ import annotations

import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from audiossl.config.json_loader import _build_dataclass
from audiossl.config.run import HubConfig
from audiotrainer.evals.weights import read_checkpoint_step
from audiotrainer.hub.format import CONFIG, HubError, json_object, step_name
from audiotrainer.main_only import run_on_main
from audiotrainer.runs.files import write_json_atomic

ATTEMPTS = 2
POLL_SECONDS = 0.1
KEEP_PENDING = 2
_SNAPSHOT = re.compile(r"(?:step|epoch)_[0-9]+\.pt")


def _attempt(
    cfg: HubConfig, run: Path, path: Path, step: str, should_stop: Callable[[], bool],
    deadline: float,
) -> tuple[str, str | None]:
    with tempfile.TemporaryDirectory(prefix=".hub-", dir=run) as name:
        work = Path(name)
        command = [
            sys.executable, "-m", "audiotrainer.hub.upload_child",
            str(run), str(path), name, step, str(os.getpid()), cfg.repo_id,
        ]
        if not cfg.private:
            command.append("--allow-public")
        process = subprocess.Popen(
            command,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            while process.poll() is None:
                if should_stop():
                    return "interrupted", "stop requested during checkpoint upload"
                if time.monotonic() >= deadline:
                    limit = cfg.timeout_seconds
                    return "timed out", f"checkpoint upload exceeded {limit:g} seconds"
                time.sleep(POLL_SECONDS)
            if process.returncode != 0 or not (work / "outcome.json").is_file():
                return "failed", "checkpoint upload process exited without a result"
            error = json_object(work / "outcome.json").get("error")
            return ("failed", error) if error else ("completed", None)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)


def _complete_ledger(ledger: object, repo_id: str) -> bool:
    return (
        isinstance(ledger, dict) and ledger.get("repo_id") == repo_id
        and isinstance(steps := ledger.get("steps"), dict)
        and all(
            isinstance(entry, dict) and type(entry.get("attempts")) is int
            and isinstance(entry.get("state"), str)
            for entry in steps.values()
        )
        and isinstance(snapshots := ledger.get("snapshots"), dict)
        and all(isinstance(label, str) for label in snapshots.values())
    )


class HubUploads:
    def __init__(self, run: Path, cfg: HubConfig) -> None:
        self.run = run
        self.cfg = cfg
        # What this process published and gave up on. An earlier process's entries are
        # checked against the Hub again: a resumed run can reach a step with other weights.
        self._done: set[str] = set()
        self._failed: set[str] = set()

    def _read(self) -> dict:
        """``hub.json``. One that is unreadable or incomplete counts as empty."""
        try:
            ledger = json_object(self.run / "hub.json")
        except Exception:  # noqa: BLE001 — the Hub holds the truth; this is rebuilt
            ledger = None
        if _complete_ledger(ledger, self.cfg.repo_id):
            return ledger
        return {"schema_version": 1, "repo_id": self.cfg.repo_id, "steps": {}, "snapshots": {}}

    def _write(self, ledger: dict) -> None:
        try:
            write_json_atomic(self.run / "hub.json", ledger)
        except OSError as exc:
            print(f"Hub upload could not write hub.json ({type(exc).__name__})", file=sys.stderr)

    def upload(
        self, path: Path, step: int, should_stop: Callable[[], bool], *, push: bool = False,
    ) -> tuple[bool, bool]:
        """Publish ``path``; return whether it is published and whether to stop.

        No upload problem is raised: it must not end training. With ``push`` there is no
        time limit, and a step is tried even if it was published or failed before.
        """
        def work(stop: Callable[[], bool]) -> tuple[bool, bool]:
            try:
                return self._upload(path, step, stop, push=push)
            except Exception as exc:  # noqa: BLE001
                self._report(step_name(step), type(exc).__name__, push)
                return False, stop()

        try:
            return run_on_main(work, directory=self.run, stop_requested=should_stop)
        except Exception as exc:  # noqa: BLE001
            self._report(step_name(step), type(exc).__name__, push)
            return False, False  # Every rank has to agree; the next step asks again.

    def _report(self, label: str, error: str | None, push: bool) -> None:
        then = "" if push else (
            f" Training continues; publish it later with: realssl push {shlex.quote(str(self.run))}"
        )
        print(f"Hub upload of {label} failed: {error}.{then}", file=sys.stderr, flush=True)

    def _upload(
        self, path: Path, step: int, should_stop: Callable[[], bool], *, push: bool,
    ) -> tuple[bool, bool]:
        label = step_name(step)
        ledger = self._read()
        ledger["snapshots"][path.name] = label
        entry = ledger["steps"].setdefault(label, {"state": "pending", "attempts": 0})
        if not push and (label in self._done or label in self._failed):
            entry["state"] = "completed" if label in self._done else "failed"
            self._write(ledger)
            return label in self._done, should_stop()
        if push:
            print(f"{self.run}: uploading {label}", flush=True)
        # One limit for all attempts: training waits no longer for one snapshot.
        deadline = math.inf if push else time.monotonic() + self.cfg.timeout_seconds
        for _ in range(ATTEMPTS):
            if should_stop():
                state, error = "interrupted", "stop requested before checkpoint upload"
            else:
                entry.update(state="uploading", error=None, attempts=entry["attempts"] + 1)
                self._write(ledger)
                try:
                    state, error = _attempt(self.cfg, self.run, path, label, should_stop, deadline)
                except subprocess.TimeoutExpired:  # Killing it took too long: no more.
                    state, error = "timed out", "the upload process did not exit when killed"
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    state, error = "failed", f"checkpoint upload process failed ({type(exc).__name__})"
            timed_out = state == "timed out"
            state = "failed" if timed_out else state
            entry.update(state=state, error=error)
            self._write(ledger)
            if state != "failed" or timed_out or time.monotonic() >= deadline:
                break
        if state == "completed":
            self._done.add(label)
        elif state == "failed":
            self._failed.add(label)
            self._report(label, error, push)
        return state == "completed", state == "interrupted" or should_stop()

    def retain_pending(self, excess: list[Path]) -> set[Path]:
        ledger = self._read()
        pending = [
            path for path in excess
            if ledger["steps"].get(ledger["snapshots"].get(path.name), {}).get("state") != "completed"
        ]
        return set(pending[-KEEP_PENDING:])


def push_run(run: Path, should_stop: Callable[[], bool]) -> bool:
    raw = json_object(run / CONFIG).get("run", {}).get("hub")
    if raw is None:
        raise HubError("config.json run.hub is missing; set it to an object with repo_id")
    cfg = _build_dataclass(HubConfig, raw, "run.hub", strict_scalars=True)
    cfg.validate()
    manager = HubUploads(run, cfg)
    folder = run / "checkpoints"
    snapshots = sorted(path for path in folder.glob("*.pt") if _SNAPSHOT.fullmatch(path.name))
    if (last := folder / "last.pt").is_file():
        snapshots.append(last)
    if not snapshots:
        raise HubError("checkpoints/ has no saved step, epoch or last checkpoint")
    ok = True
    seen = set()
    for checkpoint in snapshots:
        step = read_checkpoint_step(checkpoint)
        if step in seen:
            continue
        seen.add(step)
        uploaded, stopped = manager.upload(checkpoint, step, should_stop, push=True)
        ok = ok and uploaded
        if stopped:
            return False
    return ok
