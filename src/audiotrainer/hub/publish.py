"""Publish a complete step in one Hub commit."""

from __future__ import annotations

from pathlib import Path

import torch

from audiossl.config.run import HubConfig
from audiotrainer.evals.weights import checkpoint_step
from audiotrainer.hub.format import (
    CONFIG,
    META,
    HubError,
    build_bundle,
    json_object,
    plugin_file,
    read_manifest,
    step_name,
)
from audiotrainer.hub.transport import Hub, Revision


def _visible(revision: Revision | None, config: HubConfig) -> Revision:
    if revision is None or type(revision.private) is not bool or not revision.commit:
        raise HubError("could not verify the Hub repository visibility and revision")
    if config.private and not revision.private:
        raise HubError('the Hub repository is public; set run.hub.private to false to allow it')
    return revision


def checked_files(hub: Hub, repo: str, commit: str, step: str) -> set[str]:
    paths = hub.files(repo, commit, step)
    names = {path.removeprefix(f"{step}/") for path in paths}
    from audiotrainer.hub.format import WEIGHTS

    if any(
        path not in {f"{step}/{name}" for name in names}
        for path in paths
    ) or any(name not in {CONFIG, META, WEIGHTS} and not plugin_file(name) for name in names):
        raise HubError("the checkpoint folder contains unexpected or unsafe file paths")
    return names


def publish(hub: Hub, cfg: HubConfig, run: Path, checkpoint: Path, target: Path, step: str) -> None:
    cfg.validate()
    revision = hub.revision(cfg.repo_id)
    if revision is None:
        hub.create(cfg.repo_id, private=cfg.private)
        revision = hub.revision(cfg.repo_id)
    revision = _visible(revision, cfg)
    files = checked_files(hub, cfg.repo_id, revision.commit, step)
    try:
        manifest = (
            read_manifest(hub.download(cfg.repo_id, revision.commit, f"{step}/{META}"), step)
            if META in files else None
        )
    except (HubError, OSError, ValueError):
        manifest = None
    if manifest is not None:
        if manifest["identity"] != json_object(run / CONFIG).get("identity"):
            raise HubError(f"{step} already belongs to another run in this repository")
        if set(manifest["files"]) | {META} == files:
            return

    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if step_name(checkpoint_step(payload)) != step:
        raise HubError("the local checkpoint step changed before it could be uploaded")
    bundle = build_bundle(run, payload, target)
    # Check again at the write boundary. Parent matching protects against a concurrent
    # writer creating/replacing the same step while this process was preparing files.
    current = _visible(hub.revision(cfg.repo_id), cfg)
    if current.commit != revision.commit:
        raise HubError("the Hub repository changed during upload preparation; retry")
    hub.publish(
        cfg.repo_id, current.commit, step, bundle,
        {f"{step}/{name}" for name in files - bundle.keys()},
    )
