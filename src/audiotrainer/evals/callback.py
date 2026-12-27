"""Run evals during training, each in its own process on ``last.pt``."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import torch

from audiotrainer.callbacks.callback import Callback
from audiotrainer.callbacks.checkpoint import Checkpoint
from audiotrainer.evals.records import (
    describe,
    read_step_row,
    result_key,
    step_row,
    summarize,
    write_result,
    write_step_row,
)
from audiotrainer.evals.runner import checkpoint_meta, probe_fingerprint, score_requests, stored_record
from audiotrainer.main_only import run_on_main
from audiotrainer.runs.spec import EvalRequest, RunSpec
from audiotrainer.state import TrainerState


class InTrainingEvals(Callback):
    """Run every eval with ``every_n_steps`` when it is due, and once when training ends.

    Training pauses at a point that ``last.pt`` describes completely: after the
    optimizer step's callbacks, or after the epoch's hooks when the step ends an
    epoch. Rank 0 runs the evals while the other ranks wait outside any collective.
    A line in ``evals/<name>.steps.jsonl`` marks an eval as done for its step, so a
    resumed run knows what is missing. At the last step the same result is also
    the final one, ``evals/<name>.json``.
    """

    phase: ClassVar = "eval"
    name: ClassVar[str] = "InTrainingEvals"

    def __init__(
        self,
        requests: Sequence[EvalRequest],
        *,
        spec: RunSpec,
        run_dir: str | Path,
        device: torch.device | str,
        retry_failed: bool = False,
    ) -> None:
        super().__init__()
        self._requests = list(requests)
        self._retry_failed = retry_failed
        self.final_summaries: dict[str, dict[str, Any]] = {}
        self._spec = spec
        self._run_dir = Path(run_dir).resolve()
        self._device = torch.device(device)
        self._due: list[EvalRequest] = []
        self._records: dict[str, dict[str, Any]] = {}
        self._first_epoch = True

    def bind(
        self,
        *,
        checkpoint: Checkpoint,
        batches_per_epoch: int,
        stop_requested: Callable[[], bool],
        stop: Callable[[TrainerState, bool], None],
        on_status: Callable[[TrainerState, str | None], None],
    ) -> None:
        """Connect the parts of the run that exist only once the trainer is built.

        ``stop_requested`` looks for a stop on this rank. ``stop(state, save)`` ends
        the run on all of them.
        """
        self._checkpoint = checkpoint
        self._batches_per_epoch = batches_per_epoch
        self._stop_requested = stop_requested
        self._stop = stop
        self._on_status = on_status

    def on_train_epoch_start(self, state: TrainerState) -> None:
        first, self._first_epoch = self._first_epoch, False
        if not first or state.optimizer_step == 0:
            return
        self._run_resumed(state, self._due_at(state.optimizer_step))

    def _run_resumed(
        self, state: TrainerState, requests: Sequence[EvalRequest], *, final: bool = False,
    ) -> None:
        epoch = state.epoch
        if self._ends_epoch(state):
            state.epoch -= 1  # The loop has moved on to the epoch after the checkpoint's.
        try:
            self._run(state, requests, final=final, resumed=True)
        finally:
            state.epoch = epoch

    def on_optimizer_step(self, state: TrainerState, ctx) -> None:
        del ctx
        self._due = self._due_at(state.optimizer_step)

    def on_train_batch_end(self, state: TrainerState, batch, output) -> None:
        del batch, output
        # The last step's evals wait for on_train_end, to run once.
        if self._due and not self._ends_epoch(state) and not self._reached_max_steps(state):
            self._run_due(state)

    def on_train_epoch_end(self, state: TrainerState) -> None:
        max_epochs = state.train_config.trainer.loop.max_epochs
        last_epoch = max_epochs is not None and state.epoch + 1 >= max_epochs
        if self._due and not last_epoch and not self._reached_max_steps(state):
            self._run_due(state)

    def on_train_end(self, state: TrainerState) -> None:
        self._due = []
        if state.optimizer_step == 0:
            return
        if self._first_epoch:
            self._run_resumed(state, self._requests, final=True)
        else:
            self._run(state, self._requests, final=True)

    def _due_at(self, step: int) -> list[EvalRequest]:
        return [
            request for request in self._requests
            if request.every_n_steps is not None and step % request.every_n_steps == 0
        ]

    def _ends_epoch(self, state: TrainerState) -> bool:
        return state.global_step % self._batches_per_epoch == 0

    @staticmethod
    def _reached_max_steps(state: TrainerState) -> bool:
        max_steps = state.train_config.trainer.loop.max_steps
        return max_steps is not None and state.optimizer_step >= max_steps

    def _run_due(self, state: TrainerState) -> None:
        due, self._due = self._due, []
        self._run(state, due)

    def _run(
        self,
        state: TrainerState,
        requests: Sequence[EvalRequest],
        *,
        final: bool = False,
        resumed: bool = False,
    ) -> None:
        if not requests:
            return
        if not resumed:
            self._checkpoint.ensure_last(state)
        outcome = run_on_main(
            lambda should_stop: self._evaluate(state, requests, final, resumed, should_stop),
            directory=self._run_dir,
            stop_requested=self._stop_requested,
        )
        for name, metrics, logged in outcome["results"]:
            self.emit("validation_start")
            produced = {f"val/{name}/{key}": value for key, value in metrics.items()}
            state.last_produced_val_metrics = produced
            state.last_val_metrics = {**state.last_val_metrics, **produced}
            if logged:
                # Logged before the restart, but best.pt's bookkeeping came after last.pt.
                self._checkpoint.on_validation_end(state)
            else:
                self.emit("validation_end")
        if outcome["stopped"]:
            self._stop(state, False)  # last.pt is already the checkpoint the eval scored.

    def _evaluate(
        self,
        state: TrainerState,
        requests: Sequence[EvalRequest],
        final: bool,
        resumed: bool,
        should_stop: Callable[[], bool],
    ) -> dict[str, Any]:
        """Rank 0: get a step-log line for every request, running the evals that lack one."""
        step = state.optimizer_step
        path = self._run_dir / "checkpoints" / "last.pt"
        checkpoint = checkpoint_meta(self._run_dir, path, step)
        rows: dict[str, dict[str, Any]] = {}
        todo = []
        for request in requests:
            row = self._finished_row(request, checkpoint, final, resumed, should_stop)
            if row is None:
                todo.append(request)
            else:
                rows[request.name] = row
        already_logged = self._logged_names(step) if resumed else set()

        def save(request: EvalRequest, record: dict[str, Any]) -> None:
            if final:
                write_result(self._run_dir, record)
                self.final_summaries[request.name] = summarize(record)
            rows[request.name] = step_row(record)
            if request.every_n_steps is not None:
                write_step_row(self._run_dir, request.name, rows[request.name])
            already_logged.discard(request.name)
            self._records[request.name] = record

        current: list[str | None] = [None]

        def start(request: EvalRequest) -> None:
            current[0] = request.name
            self._on_status(state, request.name)

        try:
            done = score_requests(
                todo, spec=self._spec, plugins=self._spec.plugin_entries, run_dir=self._run_dir,
                checkpoint_path=path, checkpoint=checkpoint, device=self._device, on_record=save,
                on_start=start, on_wait=lambda: self._on_status(state, current[0]),
                should_stop=should_stop,
            )
        finally:
            if todo:
                self._on_status(state, None)
        return {
            "results": [
                (request.name, rows[request.name]["metrics"], request.name in already_logged)
                for request in requests if request.every_n_steps is not None and request.name in rows
            ],
            # After the last step there is nothing left to stop, only evals to finish.
            "stopped": not done or (not final and should_stop()),
        }

    def _finished_row(
        self, request: EvalRequest, checkpoint: dict[str, Any], final: bool, resumed: bool,
        should_stop: Callable[[], bool],
    ) -> dict[str, Any] | None:
        """This step's line, if the eval has already run at it and nothing has changed since."""
        record = self._records.get(request.name)
        if record is not None and record["checkpoint"] == checkpoint:
            if final:
                write_result(self._run_dir, record)
                self.final_summaries[request.name] = summarize(record)
            return step_row(record)
        if not resumed:
            return None
        if final:
            record = stored_record(
                self._run_dir, request, checkpoint, self._spec, reuse_failed=not self._retry_failed,
                should_stop=should_stop,
            )
            if record is None:
                return None
            self.final_summaries[request.name] = summarize(record)
            row = step_row(record)
            if request.every_n_steps is not None:
                write_step_row(self._run_dir, request.name, row)
            return row
        row = read_step_row(self._run_dir, request.name, checkpoint["optimizer_step"])
        if row is None or row.get("state") not in {"completed", "failed"}:
            return None
        saved_hash = row.get("checkpoint_sha256")
        if saved_hash is not None and saved_hash != checkpoint["sha256"]:
            return None
        fingerprint = probe_fingerprint(request, self._spec, should_stop=should_stop)
        if saved_hash is None and fingerprint != "":
            return None
        if "result_key" in row:
            description = describe(request, fingerprint)
            key = row["result_key"]
            if key != result_key(description) and key != result_key(description, legacy=True):
                return None
        return row

    def _logged_names(self, step: int) -> set[str]:
        """Evals whose metrics for ``step`` are already in ``metrics.jsonl``."""
        names = set()
        try:
            lines = (self._run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return names
        for line in lines:
            if '"validation"' not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("event") == "validation" and row.get("optimizer_step") == step:
                names.update(key.split("/")[1] for key in row if key.count("/") >= 2)
        return names


__all__ = ["InTrainingEvals"]
