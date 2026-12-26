"""Test-only pause callbacks for subprocess signal harness."""

from __future__ import annotations

import os
import time
from pathlib import Path

from audiotrainer.callbacks import Callback
from audiotrainer.state import TrainerState
from audiotrainer.step import StepContext


class PauseAtOptimizerStep(Callback):
    phase = "log"
    name = "PauseAtOptimizerStep"

    def __init__(
        self,
        marker: Path,
        release: Path,
        pause_at: int,
        *,
        timeout_s: float = 120.0,
    ) -> None:
        super().__init__()
        self._marker = marker
        self._release = release
        self._pause_at = pause_at
        self._timeout_s = timeout_s
        self._paused = False

    def on_optimizer_step(self, state: TrainerState, ctx: StepContext) -> None:  # noqa: ARG002
        if self._paused or state.optimizer_step < self._pause_at:
            return
        self._paused = True
        self._marker.parent.mkdir(parents=True, exist_ok=True)
        self._marker.write_text(str(state.optimizer_step), encoding="utf-8")
        deadline = time.monotonic() + self._timeout_s
        while not self._release.is_file():
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"PauseAtOptimizerStep timed out waiting for {self._release}"
                )
            time.sleep(0.02)


def pause_callbacks() -> list[Callback]:
    if "RENDEZVOUS_MARKER" not in os.environ:
        return []
    return [
        PauseAtOptimizerStep(
            Path(os.environ["RENDEZVOUS_MARKER"]),
            Path(os.environ["RENDEZVOUS_RELEASE"]),
            int(os.environ["RENDEZVOUS_STEP"]),
            timeout_s=float(os.environ.get("RENDEZVOUS_TIMEOUT", "120")),
        )
    ]
