"""Offline-mode end-to-end tests for the WandB logger callback."""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import wandb

from audiossl.config import CheckpointConfig, WandBConfig
from audiotrainer import Callback, WandBLogger

from harness import CONTRASTIVE


def _reset_wandb_module_state() -> None:
    """Force-finish any active wandb run and tear down the module singleton.

    Without this, state from a prior test (settings cache, internal subprocess
    handle, run id) leaks into the next test and the new ``wandb.init`` call
    silently no-ops or files end up in the wrong directory.
    """
    try:
        if wandb.run is not None:
            wandb.finish()
    except Exception:
        pass
    teardown = getattr(wandb, "teardown", None)
    if teardown is not None:
        try:
            teardown()
        except Exception:
            pass


class _OfflineWandBFixture:
    """Context manager that isolates wandb state inside a temp dir.

    Wandb keeps module-level state across `init`/`finish`; we run each test in
    a fresh temp dir with ``WANDB_MODE=offline`` so nothing reaches the
    network and the offline run files are scoped to one test. Cleanup uses
    ``ignore_cleanup_errors=True`` because wandb's background subprocess may
    still hold a log file open on Windows when the test body returns.
    """

    def __init__(self) -> None:
        self._tmpdir: tempfile.TemporaryDirectory | None = None
        self._env: dict[str, str | None] = {}

    def __enter__(self) -> Path:
        _reset_wandb_module_state()
        self._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        path = Path(self._tmpdir.name)
        for key, value in {
            "WANDB_MODE": "offline",
            "WANDB_DIR": str(path),
            "WANDB_SILENT": "true",
            "WANDB_CONSOLE": "off",
            "WANDB_DISABLE_GIT": "true",
        }.items():
            self._env[key] = os.environ.get(key)
            os.environ[key] = value
        return path

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        _reset_wandb_module_state()
        for key, value in self._env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


class WandBLoggerConstructionTests(unittest.TestCase):
    def test_rejects_non_wandb_config(self) -> None:
        cfg = CONTRASTIVE.training_config()
        with self.assertRaisesRegex(TypeError, "WandBConfig"):
            WandBLogger(config=object(), train_config=cfg)  # type: ignore[arg-type]

    def test_rejects_non_training_config(self) -> None:
        with self.assertRaisesRegex(TypeError, "AudioSSLTrainingConfig"):
            WandBLogger(
                config=WandBConfig(project="x", mode="disabled"),
                train_config=object(),  # type: ignore[arg-type]
            )

    def test_resume_enabled_allocates_a_fresh_run_id(self) -> None:
        logger = WandBLogger(
            config=WandBConfig(project="x", mode="disabled"),
            train_config=CONTRASTIVE.training_config(),
        )
        state = SimpleNamespace(
            config_fingerprint="abcdef123456", data_fingerprint="harness/waveforms"
        )

        with patch("wandb.init") as init:
            logger.on_train_start(state)

        run_id = init.call_args.kwargs["id"]
        self.assertIsInstance(run_id, str)
        self.assertEqual(len(run_id), 32)
        self.assertNotIn("resume", init.call_args.kwargs)

    def test_resume_disabled_lets_wandb_create_fresh_run(self) -> None:
        logger = WandBLogger(
            config=WandBConfig(project="x", mode="disabled", resume=False),
            train_config=CONTRASTIVE.training_config(),
        )
        state = SimpleNamespace(
            config_fingerprint="abcdef123456",
            data_fingerprint="harness/waveforms",
        )

        with patch("wandb.init") as init:
            logger.on_train_start(state)

        run_id = init.call_args.kwargs["id"]
        self.assertIsInstance(run_id, str)
        self.assertEqual(len(run_id), 32)


class _RunCapture(Callback):
    """Observe the handle created by the managed logger on train start."""

    def __init__(self) -> None:
        self.run_id_at_train_start: str | None = None
        self.log_calls: list[tuple[dict, int | None]] = []
        self.artifact_calls: list = []
        self._run = None
        self._original_log = None
        self._original_log_artifact = None

    def on_train_start(self, state) -> None:
        self._run = wandb.run
        assert self._run is not None
        self.run_id_at_train_start = self._run.id
        self._original_log = self._run.log
        captured_log = self.log_calls

        def _capture_log(*args, **kwargs):
            data = args[0] if args else kwargs.get("data")
            step = kwargs.get("step")
            captured_log.append((dict(data), step))
            return self._original_log(*args, **kwargs)

        self._run.log = _capture_log

        self._original_log_artifact = self._run.log_artifact
        captured_artifact = self.artifact_calls

        def _capture_artifact(artifact, *args, **kwargs):
            captured_artifact.append((artifact, args, kwargs))
            return None

        self._run.log_artifact = _capture_artifact

    def on_train_end(self, state) -> None:
        if self._original_log is not None:
            self._run.log = self._original_log
            self._original_log = None
        if self._original_log_artifact is not None:
            self._run.log_artifact = self._original_log_artifact
            self._original_log_artifact = None


class WandBLoggerOfflineEndToEndTests(unittest.TestCase):
    def test_run_initializes_with_fresh_uuid_id(self) -> None:
        with _OfflineWandBFixture():
            capture = _RunCapture()
            run = CONTRASTIVE.run(num_batches=2)
            run.run_config = replace(
                run.run_config,
                loggers=(WandBConfig(project="audiossl-test", mode="offline"),),
            )
            trainer = run.trainer(capture)
            trainer.fit()

            self.assertIsNotNone(capture.run_id_at_train_start)
            self.assertEqual(len(capture.run_id_at_train_start), 32)

    def test_aggregate_over_steps_emits_one_log_per_window(self) -> None:
        with _OfflineWandBFixture():
            capture = _RunCapture()
            run = CONTRASTIVE.run(num_batches=4)
            run.run_config = replace(
                run.run_config,
                loggers=(
                    WandBConfig(
                        project="audiossl-test",
                        mode="offline",
                        log_every_n_steps=2,
                        aggregate_over_steps=True,
                    ),
                ),
            )
            # 4 batches -> 4 optimizer steps -> 2 log emissions at steps 2 and 4.
            run.trainer(capture).fit()

            steps = [payload["train/optimizer_step"] for payload, _ in capture.log_calls]
            self.assertEqual(steps, [2, 4])
            for payload, _ in capture.log_calls:
                self.assertIn("train/loss", payload)
                self.assertIn("train/contrastive/positive_loss", payload)


class WandBLoggerCheckpointUploadTests(unittest.TestCase):
    def _fit_with_checkpoints(self, checkpoint_dir: Path, *, upload: bool) -> _RunCapture:
        capture = _RunCapture()
        run = CONTRASTIVE.run(
            num_batches=2,
            checkpoint=CheckpointConfig(save_dir=str(checkpoint_dir), save_every_n_epochs=1),
        )
        run.run_config = replace(
            run.run_config,
            loggers=(
                WandBConfig(
                    project="audiossl-test",
                    mode="offline",
                    upload_checkpoints=upload,
                ),
            ),
        )
        run.trainer(capture).fit()
        return capture

    def test_upload_checkpoints_invokes_artifact_log(self) -> None:
        with _OfflineWandBFixture() as tmp:
            checkpoint_dir = tmp / "ckpt"
            capture = self._fit_with_checkpoints(checkpoint_dir, upload=True)

            # One artifact per save: the epoch snapshot, not last.pt as well.
            self.assertEqual(len(capture.artifact_calls), 1)
            artifact, _args, kwargs = capture.artifact_calls[0]
            aliases = kwargs.get("aliases") or (_args[0] if _args else None)
            self.assertEqual(aliases, ["epoch_0001", "step-2"])
            for name in ("last.pt", "epoch_0001.pt"):
                self.assertTrue((checkpoint_dir / name).exists(), msg=name)

    def test_no_upload_when_flag_is_off(self) -> None:
        with _OfflineWandBFixture() as tmp:
            capture = self._fit_with_checkpoints(tmp / "ckpt", upload=False)

            self.assertEqual(capture.artifact_calls, [])

    def test_step_schedule_logs_snapshots_not_last(self) -> None:
        with _OfflineWandBFixture() as tmp:
            capture = _RunCapture()
            checkpoint_dir = tmp / "ckpt"
            run = CONTRASTIVE.run(
                num_batches=2,
                checkpoint=CheckpointConfig(
                    save_dir=str(checkpoint_dir),
                    save_every_n_epochs=None,
                    save_every_n_steps=1,
                    keep_last_n=2,
                ),
            )
            run.run_config = replace(
                run.run_config,
                loggers=(
                    WandBConfig(
                        project="audiossl-test",
                        mode="offline",
                        upload_checkpoints=True,
                    ),
                ),
            )
            run.trainer(capture).fit()
            aliases = [
                (call[2].get("aliases") or (call[1][0] if call[1] else None))
                for call in capture.artifact_calls
            ]
            self.assertEqual(aliases, [["step_00000001", "step-1"], ["step_00000002", "step-2"]])

    def test_last_checkpoint_logged_when_no_snapshot_this_save(self) -> None:
        with _OfflineWandBFixture() as tmp:
            capture = _RunCapture()
            checkpoint_dir = tmp / "ckpt"
            run = CONTRASTIVE.run(
                num_batches=2,
                checkpoint=CheckpointConfig(
                    save_dir=str(checkpoint_dir),
                    save_every_n_epochs=None,
                    save_every_n_steps=100,
                ),
            )
            run.run_config = replace(
                run.run_config,
                loggers=(
                    WandBConfig(
                        project="audiossl-test",
                        mode="offline",
                        upload_checkpoints=True,
                    ),
                ),
            )
            run.trainer(capture).fit()
            self.assertEqual(len(capture.artifact_calls), 1)
            _artifact, args, kwargs = capture.artifact_calls[0]
            aliases = kwargs.get("aliases") or (args[0] if args else None)
            self.assertEqual(aliases, ["last", "step-2"])
            self.assertTrue((checkpoint_dir / "last.pt").exists())


class _SaveHandle:
    def __init__(self, *, ready: bool = False) -> None:
        self._response = object() if ready else None
        self._abandoned = False


class _MappedHandle:
    """Stand-in for wandb's ``_MailboxMappedHandle``: no public check()."""

    def __init__(self, inner: _SaveHandle) -> None:
        self._handle = inner


class _DraftArtifact:
    def __init__(self, *, ready: bool = False) -> None:
        self._inner = _SaveHandle(ready=ready)
        self._save_handle = _MappedHandle(self._inner)
        self.wait_calls = 0

    def is_draft(self) -> bool:
        # Online artifacts stay drafts until wait() even after the upload finishes.
        return True

    def wait(self) -> _DraftArtifact:
        self.wait_calls += 1
        return self

    def mark_ready(self) -> None:
        self._inner._response = object()


class WandBLoggerSkipAndFinishTests(unittest.TestCase):
    def test_skips_when_previous_artifact_still_sending(self) -> None:
        handle = type("Run", (), {})()
        handle.id = "existing-run"
        logged: list = []
        inflight = _DraftArtifact()

        def log_artifact(artifact, *args, **kwargs):
            logged.append((artifact, args, kwargs))
            return inflight

        handle.log = lambda *args, **kwargs: None
        handle.log_artifact = log_artifact
        handle.define_metric = lambda *args, **kwargs: None
        handle.finish = lambda *args, **kwargs: None

        logger = WandBLogger(
            config=WandBConfig(project="x", mode="disabled", upload_checkpoints=True),
            train_config=CONTRASTIVE.training_config(),
            run=handle,
        )
        state = type(
            "S",
            (),
            {
                "config_fingerprint": "abcdef123456",
                "optimizer_step": 1,
                "last_metrics": {},
                "last_produced_val_metrics": {},
            },
        )()
        logger.on_train_start(state)
        first = Path("/tmp/step_00000001.pt")
        second = Path("/tmp/step_00000002.pt")
        # Paths need not exist: Artifact is constructed by wandb, so stub it.
        with patch("wandb.Artifact") as artifact_cls:
            artifact_cls.return_value.add_file = lambda *args, **kwargs: None
            logger.on_checkpoint_written(state, first)
            state.optimizer_step = 2
            logger.on_checkpoint_written(state, second)
            logger.on_train_end(state)

        self.assertEqual(len(logged), 1)
        self.assertEqual(logger.skipped_checkpoints, ["step_00000002.pt"])
        self.assertEqual(inflight.wait_calls, 0)

    def test_ready_handle_is_consumed_even_if_still_draft(self) -> None:
        handle = type("Run", (), {})()
        handle.id = "existing-run"
        logged: list = []
        inflight = _DraftArtifact()

        def log_artifact(artifact, *args, **kwargs):
            logged.append((artifact, args, kwargs))
            return inflight if len(logged) == 1 else _DraftArtifact()

        handle.log = lambda *args, **kwargs: None
        handle.log_artifact = log_artifact
        handle.define_metric = lambda *args, **kwargs: None
        handle.finish = lambda *args, **kwargs: None

        logger = WandBLogger(
            config=WandBConfig(project="x", mode="disabled", upload_checkpoints=True),
            train_config=CONTRASTIVE.training_config(),
            run=handle,
        )
        state = type(
            "S",
            (),
            {
                "config_fingerprint": "abcdef123456",
                "optimizer_step": 1,
                "last_metrics": {},
                "last_produced_val_metrics": {},
            },
        )()
        logger.on_train_start(state)
        with patch("wandb.Artifact") as artifact_cls:
            artifact_cls.return_value.add_file = lambda *args, **kwargs: None
            logger.on_checkpoint_written(state, Path("/tmp/step_00000001.pt"))
            inflight.mark_ready()
            state.optimizer_step = 2
            logger.on_checkpoint_written(state, Path("/tmp/step_00000002.pt"))
            logger.on_train_end(state)

        self.assertEqual(len(logged), 2)
        self.assertEqual(logger.skipped_checkpoints, [])
        self.assertGreaterEqual(inflight.wait_calls, 1)

    def test_skip_report_omits_sdk_exception_text(self) -> None:
        handle = type("Run", (), {})()
        handle.id = "existing-run"
        secret = "https://api.wandb.ai/upload?token=secret-token"

        def log_artifact(*args, **kwargs):
            raise RuntimeError(secret)

        handle.log = lambda *args, **kwargs: None
        handle.log_artifact = log_artifact
        handle.define_metric = lambda *args, **kwargs: None
        handle.finish = lambda *args, **kwargs: None
        logger = WandBLogger(
            config=WandBConfig(project="x", mode="disabled", upload_checkpoints=True),
            train_config=CONTRASTIVE.training_config(),
            run=handle,
        )
        state = type(
            "S",
            (),
            {
                "config_fingerprint": "abcdef123456",
                "optimizer_step": 1,
                "last_metrics": {},
                "last_produced_val_metrics": {},
            },
        )()
        logger.on_train_start(state)
        with patch("wandb.Artifact") as artifact_cls, patch("sys.stderr") as err:
            artifact_cls.return_value.add_file = lambda *args, **kwargs: None
            logger.on_checkpoint_written(state, Path("/tmp/step_00000001.pt"))
        printed = "".join(str(call.args[0]) for call in err.write.call_args_list)
        self.assertIn("RuntimeError", printed)
        self.assertNotIn(secret, printed)
        self.assertNotIn("token=", printed)

    def test_managed_run_sets_finish_timeout(self) -> None:
        logger = WandBLogger(
            config=WandBConfig(project="x", mode="disabled"),
            train_config=CONTRASTIVE.training_config(),
        )
        state = type(
            "S",
            (),
            {"config_fingerprint": "abcdef123456", "data_fingerprint": "data"},
        )()
        with patch("wandb.init") as init:
            init.return_value.define_metric = lambda *args, **kwargs: None
            logger.on_train_start(state)
        settings = init.call_args.kwargs["settings"]
        self.assertEqual(settings.finish_timeout, 1800.0)

    def test_provided_run_is_not_finished(self) -> None:
        handle = type("Run", (), {})()
        handle.id = "existing-run"
        handle.log = lambda *args, **kwargs: None
        handle.define_metric = lambda *args, **kwargs: None
        finished = {"n": 0}

        def finish(*args, **kwargs):
            finished["n"] += 1

        handle.finish = finish
        logger = WandBLogger(
            config=WandBConfig(project="x", mode="disabled"),
            train_config=CONTRASTIVE.training_config(),
            run=handle,
        )
        state = type("S", (), {"config_fingerprint": "fp", "data_fingerprint": "data"})()
        logger.on_train_start(state)
        logger.on_train_end(state)
        self.assertEqual(finished["n"], 0)


if __name__ == "__main__":
    unittest.main()
