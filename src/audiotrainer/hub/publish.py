"""Publish a complete step in one Hub commit."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import torch

from audiossl.config.run import HubConfig
from audiotrainer.evals.weights import checkpoint_step, export_objective
from audiotrainer.hub.format import (
    CONFIG,
    META,
    WEIGHTS,
    HubError,
    build_bundle,
    json_object,
    plugin_file,
    read_manifest,
    sha256,
    step_name,
)
from audiotrainer.hub.transport import Hub, Revision
from audiotrainer.hub.queue import stat_key


class HubRefused(HubError):
    """The uploader needs different input or permission before retrying."""

class HubRepositoryRefused(HubRefused):
    """The uploader needs a repository setting or permission to change."""



def _visible(revision: Revision | None, config: HubConfig) -> Revision:
    if revision is None or type(revision.private) is not bool or not revision.commit:
        raise HubError("could not verify the Hub repository visibility and revision")
    if config.private and not revision.private:
        raise HubRepositoryRefused(
            'the Hub repository is public; set run.hub.private to false to allow it'
        )
    return revision


def checked_files(hub: Hub, repo: str, commit: str, step: str) -> set[str]:
    paths = hub.files(repo, commit, step)
    prefix = f"{step}/"
    names = {path.removeprefix(prefix) for path in paths}
    if any(not path.startswith(prefix) for path in paths) or any(
        name not in {CONFIG, META, WEIGHTS} and not plugin_file(name) for name in names
    ):
        raise HubError("the checkpoint folder contains unexpected or unsafe file paths")
    return names


def _load_checkpoint(path: Path, expected: list[int] | None) -> dict:
    with path.open("rb") as stream:
        if expected is not None and stat_key(os.fstat(stream.fileno())) != expected:
            raise HubRefused("the saved file changed before it could be read")
        pinned = Path("/proc/self/fd") / str(stream.fileno())
        if pinned.exists():
            try:
                return torch.load(pinned, map_location="cpu", weights_only=False, mmap=True)
            except RuntimeError:
                pass  # Legacy checkpoints cannot be mapped.
        return torch.load(stream, map_location="cpu", weights_only=False)


def publish(
    hub: Hub, cfg: HubConfig, run: Path, checkpoint: Path, target: Path, step: str,
    *, snapshot: str | None = None, trained_attempt: str | None = None,
    expected_file: list[int] | None = None,
    on_prepared: Callable[[int], None] | None = None,
) -> None:
    cfg.validate()
    revision = hub.revision(cfg.repo_id)
    if revision is None:
        hub.create(cfg.repo_id, private=cfg.private)
        revision = hub.revision(cfg.repo_id)
    revision = _visible(revision, cfg)
    files = checked_files(hub, cfg.repo_id, revision.commit, step)
    manifest = None
    if META in files:
        # A download that fails says nothing about the step, so only bad contents count.
        meta_path = hub.download(cfg.repo_id, revision.commit, f"{step}/{META}")
        try:
            manifest = read_manifest(meta_path, step)
        except ValueError:
            pass
    complete = False
    if manifest is not None:
        if manifest["identity"] != json_object(run / CONFIG).get("identity"):
            raise HubRefused(f"{step} already belongs to another run in this repository")
        complete = set(manifest["files"]) <= files

    payload = _load_checkpoint(checkpoint, expected_file)
    if step_name(checkpoint_step(payload)) != step:
        raise HubError("the local checkpoint step changed before it could be uploaded")
    if complete:
        # A published step is never replaced, and only equal weights count as published.
        weights = target / WEIGHTS
        export_objective(weights, payload)
        if sha256(weights) != manifest["files"][WEIGHTS]:
            raise HubRefused(
                f"{step} is already published with different weights and is not replaced; "
                "set run.hub.repo_id to use another repository"
            )
        return
    bundle = build_bundle(
        run, payload, target, snapshot=snapshot or checkpoint.name, trained_attempt=trained_attempt,
    )
    if on_prepared is not None:
        on_prepared(sum(path.stat().st_size for path in bundle.values()))
    # Check again at the write boundary. Parent matching protects against a concurrent
    # writer creating/replacing the same step while this process was preparing files.
    current = _visible(hub.revision(cfg.repo_id), cfg)
    if current.commit != revision.commit:
        raise HubError("the Hub repository changed during upload preparation; retry")
    hub.publish(
        cfg.repo_id, current.commit, step, bundle,
        {f"{step}/{name}" for name in files - bundle.keys()},
    )
