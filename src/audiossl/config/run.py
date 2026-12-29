"""Operational run configuration.

Everything here controls *how a run is operated* (where artifacts go, how
often to checkpoint, validate, and log, how many loader workers to use)
without changing the trained model. None of it enters ``config_fingerprint``,
so it may change freely between a run and its resume.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Literal

from .logging import LoggerConfig


@dataclass(kw_only=True, frozen=True)
class LoaderConfig:
    """DataLoader worker settings used by ``audiotrainer.build_trainer``."""

    num_workers: int = 0
    pin_memory: bool = False
    prefetch_factor: int | None = None
    persistent_workers: bool = False
    #: Seconds a data worker may take to answer. 0 waits forever, as before.
    #: Used only when ``num_workers`` is above 0.
    timeout_seconds: float = 0.0


@dataclass(kw_only=True, frozen=True)
class EvaluationConfig:
    """When validation runs. Validation is RNG-isolated, so cadence never changes training."""

    every_n_epochs: int | None = None
    every_n_steps: int | None = None
    before_train: bool = False
    at_train_end: bool = True


@dataclass(kw_only=True, frozen=True)
class CheckpointConfig:
    """Checkpoint directory layout and save/monitor policy.

    ``monitor`` names a logged metric: ``"val/<name>"`` metrics are read after
    each validation, ``"train/<name>"`` metrics at each epoch end.
    """

    save_dir: str
    save_every_n_epochs: int | None = 1
    save_every_n_steps: int | None = None
    keep_last_n: int = 1
    save_best: bool = False
    monitor: str = "val/loss"
    mode: Literal["min", "max"] = "min"


@dataclass(kw_only=True, frozen=True)
class HubConfig:
    """Publish portable checkpoints to a Hugging Face model repository."""

    repo_id: str
    private: bool = True
    #: Limit for one upload attempt. An offline ``realssl push`` has none.
    timeout_seconds: float = 300.0
    max_waiting: int = 2
    when_behind: Literal["skip", "wait"] = "skip"
    final_timeout_seconds: float = 1800.0

    def validate(self) -> None:
        part = r"[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?"
        value = self.repo_id
        if (
            not isinstance(value, str)
            or re.fullmatch(f"{part}/{part}", value) is None
            or any(text in value for text in ("--", ".."))
            or value.endswith(".git")
        ):
            raise ValueError(f"hub.repo_id={value!r}; expected 'owner/name' on Hugging Face")
        if type(self.private) is not bool:
            raise TypeError(f"hub.private={self.private!r}; expected true or false")
        for field_name in ("timeout_seconds", "final_timeout_seconds"):
            limit = getattr(self, field_name)
            if type(limit) not in (int, float) or not 0 < limit < math.inf:
                raise ValueError(f"hub.{field_name}={limit!r}; expected a number of seconds above 0")
        if type(self.max_waiting) is not int or self.max_waiting < 1:
            raise ValueError(f"hub.max_waiting={self.max_waiting!r}; expected an integer above 0")
        if self.when_behind not in ("skip", "wait"):
            raise ValueError(f'hub.when_behind={self.when_behind!r}; expected "skip" or "wait"')


@dataclass(kw_only=True, frozen=True)
class RunConfig:
    """Operational settings for one training run.

    ``run_dir`` enables the run record: ``config.json``, ``provenance.json``,
    ``metrics.jsonl``, and ``train.log``. ``require_clean_git`` refuses to
    start from a dirty or untracked source tree. ``provenance_mismatch``
    decides whether resuming in a different software/hardware environment
    warns or raises.
    """

    run_dir: str | None = None
    checkpoint: CheckpointConfig | None = None
    evaluation: EvaluationConfig | None = None
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    stdout_logging: bool = True
    log_every_n_steps: int = 1
    loggers: tuple[LoggerConfig, ...] = ()
    require_clean_git: bool = False
    provenance_mismatch: Literal["warn", "raise"] = "warn"
    hub: HubConfig | None = None
    #: How long a rank waits in a collective for the others. Default matches today.
    collective_timeout_minutes: float = 60.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "loggers", tuple(self.loggers))


__all__ = ["CheckpointConfig", "EvaluationConfig", "HubConfig", "LoaderConfig", "RunConfig"]
