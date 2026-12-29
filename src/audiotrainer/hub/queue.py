"""Durable handover between the checkpoint writer and the Hub publisher."""

from __future__ import annotations

import fcntl
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from audiossl.config.run import HubConfig
from audiotrainer.hub.format import _recorded_attempt, json_object, step_name
from audiotrainer.runs.files import write_json_atomic

RETRY_DELAYS = (30, 120, 600)


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def stat_key(stat: os.stat_result) -> list[int]:
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def file_key(path: Path) -> list[int]:
    return stat_key(path.stat())


class UploadQueue:
    def __init__(self, run: Path, cfg: HubConfig) -> None:
        self.run = run
        self.cfg = cfg
        self.folder = run / "uploads"
        self.path = run / "hub.json"

    @contextmanager
    def lock(self, name: str, *, blocking: bool = True) -> Iterator[int]:
        self.folder.mkdir(exist_ok=True)
        with (self.folder / name).open("ab") as handle:
            flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(handle, flags)
            yield handle.fileno()

    def read(self) -> dict:
        try:
            ledger = json_object(self.path)
        except (OSError, ValueError):
            ledger = {}
        if (
            ledger.get("repo_id") != self.cfg.repo_id
            or not isinstance(ledger.get("steps"), dict)
            or not all(
                isinstance(row, dict) and type(row.get("attempts")) is int
                and isinstance(row.get("state"), str)
                for row in ledger["steps"].values()
            )
            or not isinstance(ledger.get("snapshots"), dict)
            or not all(isinstance(label, str) for label in ledger["snapshots"].values())
        ):
            ledger = {}
        return {
            "schema_version": 1, "repo_id": self.cfg.repo_id, "steps": {}, "snapshots": {},
            "uploader": {"state": "stopped", "updated_at": utc_now()}, "last_ok": None,
            "waiting": [], "skipped": [], "failed_in_a_row": 0, "training_waited_seconds": 0.0,
            **ledger,
        }

    @contextmanager
    def edit(self) -> Iterator[dict]:
        with self.lock("queue.lock"):
            ledger = self.read()
            yield ledger
            ledger["waiting"] = [
                job["step"] for job in sorted(
                    ledger.get("_jobs", {}).values(), key=lambda job: job["sequence"],
                    reverse=True,
                )
                if job["id"] != ledger.get("_active") and not job["manual"]
            ]
            write_json_atomic(self.path, ledger)

    def begin_training(self, attempt: int) -> None:
        with self.edit() as ledger:
            for job in ledger.get("_jobs", {}).values():
                if job.get("attempt") != attempt:
                    job["final"] = False
            ledger["training_waited_seconds"] = 0.0
            (self.folder / "finish.json").unlink(missing_ok=True)
            ledger.pop("_repo_refusal", None)

    def put(
        self, path: Path, step: int, attempt: int | None, *, final: bool = False,
        wait: bool = False, manual: bool = False,
    ) -> tuple[str | None, dict | None]:
        """Record a save. Return (job ID, job), or (None, None) if the writer must wait."""
        discarded = []
        with self.edit() as ledger:
            label = step_name(step)
            jobs = ledger.setdefault("_jobs", {})
            entry = ledger["steps"].get(label, {})
            existing = jobs.get(entry.get("job"))
            if not manual and entry.get("attempt") == attempt and (
                existing is not None or entry.get("state") in {"completed", "refused"}
            ):
                if existing is not None:
                    existing["final"] |= final
                ledger["snapshots"][path.name] = label
                return entry["job"], existing

            waiting = sorted((
                job for job in jobs.values()
                if job["id"] != ledger.get("_active") and not job["final"] and not job["manual"]
            ), key=lambda job: job["sequence"])
            if wait and not final and len(waiting) >= self.cfg.max_waiting:
                return None, None

            token = uuid4().hex
            spool = self.folder / f"checkpoint-{token}.pt"
            source = str(path.relative_to(self.run))
            identity = file_key(path)
            trained = _recorded_attempt(self.run, path.name, step)
            try:
                os.link(path, spool)
            except OSError:
                # Rotation consults the queue under the same lock; the source remains pinned.
                spool_path = None
            else:
                spool_path = str(spool.relative_to(self.run))
            sequence = ledger.get("_sequence", 0) + 1
            ledger["_sequence"] = sequence
            job = {
                "id": token, "step": label, "snapshot": path.name, "source": source,
                "spool": spool_path, "file_key": identity, "attempt": attempt,
                "final": final, "manual": manual, "failures": 0, "retry_at": 0,
                "trained": trained.stem if trained is not None else None, "sequence": sequence,
            }
            if not manual and existing is not None and existing["id"] != ledger.get("_active"):
                discarded.append(jobs.pop(existing["id"]))
                ledger["skipped"].append({
                    "step": label, "at": utc_now(), "why": "replaced by a save from another attempt",
                })
            jobs[token] = job
            ledger["steps"][label] = {
                "job": token, "attempt": attempt, "state": "pending",
                "attempts": entry.get("attempts", 0), "error": None,
            }
            ledger["snapshots"][path.name] = label
            if not manual:
                ledger["snapshots"]["last.pt"] = label
            if not (wait or manual):
                waiting = [item for item in waiting if item["id"] in jobs]
                waiting.append(job)
                for old in waiting[:-self.cfg.max_waiting]:
                    discarded.append(jobs.pop(old["id"]))
                    why = f"{self.cfg.max_waiting} newer checkpoints were waiting"
                    ledger["skipped"].append({"step": old["step"], "at": utc_now(), "why": why})
                    if (row := ledger["steps"][old["step"]]).get("job") == old["id"]:
                        row.update(state="skipped", error=why)
        for old in discarded:
            self.remove_spool(old)
        return token, job

    def pin_paths(self, excess: list[Path]) -> set[Path]:
        """Keep unlinked in-flight checkpoints and a small local repair window."""
        ledger = self.read()
        pinned = {
            self.run / job["source"] for job in ledger.get("_jobs", {}).values()
            if job["spool"] is None
        }
        failed = [
            path for path in excess
            if ledger["steps"].get(ledger["snapshots"].get(path.name), {}).get("state")
            in {"failed", "refused", "interrupted"}
        ]
        return pinned | set(failed[-2:])

    def remove_spool(self, job: dict) -> None:
        if job["spool"] is not None:
            (self.run / job["spool"]).unlink(missing_ok=True)

    def recover(self) -> None:
        """Called with the publish lock held after the previous producer is gone."""
        with self.edit() as ledger:
            jobs = ledger.setdefault("_jobs", {})
            previous = jobs.get(ledger.pop("_active", None))
            if previous is not None:
                entry = ledger["steps"][previous["step"]]
                if entry.get("job") == previous["id"]:
                    entry.update(state="pending", error="previous uploader exited")
            # A handover interrupted before its ledger write can leave a link behind.
            referenced = {job["spool"] for job in jobs.values()}
            for path in self.folder.glob("checkpoint-*.pt"):
                if str(path.relative_to(self.run)) not in referenced:
                    path.unlink(missing_ok=True)
            ledger["uploader"] = {"state": "idle", "pid": os.getpid(), "updated_at": utc_now()}

    def take(self, *, background: bool, manual: str | None = None) -> dict | None:
        ledger = self.read()
        now = time.time()
        if not any(
            job["id"] == manual or (not job["manual"] and job["retry_at"] <= now)
            for job in ledger.get("_jobs", {}).values()
        ) and background:
            return None
        with self.edit() as ledger:
            eligible = [
                job for job in ledger.get("_jobs", {}).values()
                if job["id"] == manual or (
                    background and not job["manual"] and job["retry_at"] <= now
                )
            ]
            if not eligible:
                return None
            # A final save takes priority. Otherwise pick the newest handover.
            job = max(eligible, key=lambda item: (
                item["final"], item["id"] == manual, item["sequence"],
            ))
            ledger["_active"] = job["id"]
            if (row := ledger["steps"][job["step"]]).get("job") == job["id"]:
                if not ledger.get("_repo_refusal") or job["id"] == manual:
                    row.update(state="uploading", error=None, attempts=row["attempts"] + 1)
            ledger["uploader"] = {
                "state": "uploading", "pid": os.getpid(), "step": job["step"],
                "started_at": utc_now(), "updated_at": utc_now(),
            }
            return job

    def prepared(self, bytes_total: int) -> None:
        with self.edit() as ledger:
            ledger["uploader"].update(bytes_total=bytes_total, updated_at=utc_now())

    def outcome(
        self, job: dict, state: str, error: str | None, *, repository_refused: bool = False,
        attempted: bool = True,
    ) -> None:
        discarded = []
        with self.edit() as ledger:
            jobs = ledger["_jobs"]
            job = jobs[job["id"]]  # The writer may have promoted an active save to final.
            ledger.pop("_active", None)
            newer = any(
                other["step"] > job["step"] and not other["manual"]
                for other in jobs.values()
            ) or (ledger.get("last_ok") or {}).get("step", "") > job["step"]
            retry = not job["manual"] and (
                state == "interrupted" or (
                    state == "failed" and (job["final"] or self.cfg.when_behind == "wait" or not newer)
                )
            )
            if retry:
                if state == "interrupted":
                    job["retry_at"] = 0
                else:
                    delay = RETRY_DELAYS[min(job["failures"], len(RETRY_DELAYS) - 1)]
                    job.update(retry_at=time.time() + delay, failures=job["failures"] + 1)
                jobs[job["id"]] = job
            else:
                jobs.pop(job["id"], None)
            if (row := ledger["steps"][job["step"]]).get("job") == job["id"]:
                row.update(state=state, error=error)
            if state == "completed":
                if job["step"] >= (ledger.get("last_ok") or {}).get("step", ""):
                    ledger["last_ok"] = {"step": job["step"], "at": utc_now()}
                if self.cfg.when_behind == "skip":
                    discarded = [
                        other for other in jobs.values()
                        if other["step"] < job["step"] and other["failures"] > 0
                        and not (other["final"] or other["manual"])
                    ]
                    for older in discarded:
                        jobs.pop(older["id"])
                ledger["failed_in_a_row"] = 0
                ledger.pop("_repo_refusal", None)
            elif attempted and state != "interrupted":
                ledger["failed_in_a_row"] += 1
            if repository_refused:
                ledger["_repo_refusal"] = error
            activity = {
                "completed": "idle", "failed": "retrying" if retry else "idle",
                "refused": "refused", "interrupted": "stopped",
            }[state]
            ledger["uploader"] = {
                "state": activity, "pid": os.getpid(), "step": job["step"], "updated_at": utc_now(),
            }
        if not retry:
            self.remove_spool(job)
        for older in discarded:
            self.remove_spool(older)
