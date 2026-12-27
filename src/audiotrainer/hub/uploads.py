"""Manage upload attempts and retain a bounded number of unpublished snapshots."""

from __future__ import annotations

import os
import re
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
TIMEOUT = 300.0
POLL_SECONDS = 0.1
KEEP_PENDING = 2
_SNAPSHOT = re.compile(r"(?:step|epoch)_[0-9]+\.pt")


def _attempt(
    cfg: HubConfig, run: Path, path: Path, step: str, should_stop: Callable[[], bool],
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
        deadline = time.monotonic() + TIMEOUT
        try:
            while process.poll() is None:
                if should_stop():
                    return "interrupted", "stop requested during checkpoint upload"
                if time.monotonic() >= deadline:
                    return "failed", f"checkpoint upload exceeded {TIMEOUT:g} seconds"
                time.sleep(POLL_SECONDS)
            if process.returncode != 0 or not (work / "outcome.json").is_file():
                return "failed", "checkpoint upload process exited without a result"
            error = json_object(work / "outcome.json").get("error")
            return ("failed", error) if error else ("completed", None)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)


class HubUploads:
    def __init__(self, run: Path, cfg: HubConfig) -> None:
        self.run = run
        self.cfg = cfg
        # What this process published. An earlier process's entries are checked against
        # the Hub again: a resumed run can reach the same step with other weights.
        self._done: set[str] = set()

    def _read(self) -> dict:
        path = self.run / "hub.json"
        if path.is_file():
            payload = json_object(path)
            if payload.get("repo_id") == self.cfg.repo_id:
                return payload
        return {"schema_version": 1, "repo_id": self.cfg.repo_id, "steps": {}, "snapshots": {}}

    def upload(
        self, path: Path, step: int, should_stop: Callable[[], bool], *, verify: bool = False,
    ) -> tuple[bool, bool]:
        def work(stop: Callable[[], bool]) -> tuple[bool, bool]:
            try:
                return self._upload(path, step, stop, verify=verify)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"Hub upload could not update hub.json ({type(exc).__name__})", file=sys.stderr)
                return False, stop()

        return run_on_main(work, directory=self.run, stop_requested=should_stop)

    def _upload(
        self, path: Path, step: int, should_stop: Callable[[], bool], *, verify: bool,
    ) -> tuple[bool, bool]:
        label = step_name(step)
        ledger = self._read()
        ledger["snapshots"][path.name] = label
        entry = ledger["steps"].setdefault(label, {"attempts": 0})
        ledger_path = self.run / "hub.json"
        if not verify and label in self._done:
            write_json_atomic(ledger_path, ledger)
            return True, should_stop()
        for _ in range(ATTEMPTS):
            if should_stop():
                state, error = "interrupted", "stop requested before checkpoint upload"
            else:
                entry.update(state="uploading", error=None, attempts=entry["attempts"] + 1)
                write_json_atomic(ledger_path, ledger)
                try:
                    state, error = _attempt(self.cfg, self.run, path, label, should_stop)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    state, error = "failed", f"checkpoint upload process failed ({type(exc).__name__})"
            entry.update(state=state, error=error)
            write_json_atomic(ledger_path, ledger)
            if state != "failed":
                break
        if state == "completed":
            self._done.add(label)
        return state == "completed", state == "interrupted" or should_stop()

    def retain_pending(self, excess: list[Path]) -> set[Path]:
        try:
            ledger = self._read()
        except (OSError, ValueError):
            return set(excess[-KEEP_PENDING:])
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
        uploaded, stopped = manager.upload(checkpoint, step, should_stop, verify=True)
        ok = ok and uploaded
        if stopped:
            return False
    return ok
