"""Validate and materialize one pinned Hub checkpoint for the normal eval worker."""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

from audiossl.config.run import HubConfig
from audiotrainer.evals.weights import read_checkpoint_step
from audiotrainer.hub.format import (
    CONFIG,
    META,
    WEIGHTS,
    HubError,
    is_step,
    json_object,
    plugin_file,
    read_manifest,
    safe_parts,
    sha256,
    validate_config,
)
from audiotrainer.hub.publish import checked_files
from audiotrainer.hub.transport import Hub
from audiotrainer.hub.trust import MARKER, is_trusted, trust_folder
from audiotrainer.runs.files import write_json_atomic


def _reference(uri: str) -> tuple[str, str, str]:
    match = re.fullmatch(r"hf://([^/@]+/[^/@]+)(?:@([^@]+))?/(step_[0-9]+)", uri)
    if match is None:
        raise HubError("expected hf://owner/name@REVISION/step_XXXXXXXX")
    repo, revision, step = match.groups()
    HubConfig(repo_id=repo).validate()
    revision = revision or "main"
    if not safe_parts(revision) or not is_step(step):
        raise HubError("the Hub revision or checkpoint step is invalid")
    return repo, revision, step


def _check_trust(files: set[str], trust_code: bool) -> None:
    code = sorted(name for name in files if plugin_file(name))
    if code and not trust_code:
        raise HubError("Hub checkpoint would import Python code. Review these files before "
                       "passing --trust-code: " + ", ".join(code))


def _local_file(run: Path, name: str) -> Path:
    path = run / ("checkpoints/model.safetensors" if name == WEIGHTS else name)
    if path.resolve() != path or not path.is_file():
        raise HubError(f"checkpoint file {name} is missing or is a symlink")
    return path


def _verify(run: Path, manifest: dict, *, trust_code: bool) -> None:
    _check_trust(set(manifest["files"]), trust_code)
    for name, digest in manifest["files"].items():
        if sha256(_local_file(run, name)) != digest:
            raise HubError(f"checkpoint file {name} does not match meta.json")
    config = json_object(_local_file(run, CONFIG))
    validate_config(config, set(manifest["files"]))
    if config.get("identity") != manifest["identity"]:
        raise HubError("config.json identity does not match meta.json")
    if read_checkpoint_step(_local_file(run, WEIGHTS)) != manifest["step"]:
        raise HubError("weights.safetensors step does not match meta.json")
    # The plugin import root must not acquire additional executable source from
    # an older extraction or from a symlink in an existing output folder.
    actual = {path.relative_to(run).as_posix() for path in (run / "plugins").rglob("*")
              if path.is_file() or path.is_symlink()}
    expected = {name for name in manifest["files"] if plugin_file(name)}
    # Python may cache source from an earlier trusted eval.
    actual = {name for name in actual if not (
        "/__pycache__/" in name and name.endswith(".pyc") and not (run / name).is_symlink()
    )}
    if actual != expected or (run / "plugins").is_symlink():
        raise HubError("downloaded plugin folder does not match meta.json")


def verify_downloaded_run(run: Path, *, trust_code: bool) -> bool:
    if not (run / MARKER).is_file():
        return False
    marker = json_object(run / MARKER)
    manifest = read_manifest(_local_file(run, META), marker.get("step", ""))
    trust_code = trust_code or is_trusted(run)
    _verify(run, manifest, trust_code=trust_code)
    if trust_code:
        trust_folder(run)
    return True


def download_step(hub: Hub, uri: str, out: Path, *, trust_code: bool) -> Path:
    repo, revision, step = _reference(uri)
    pinned = hub.revision(repo, revision)
    commit = pinned.commit if pinned is not None else ""
    if re.fullmatch(r"[a-f0-9]{40,64}", commit) is None:
        raise HubError("could not resolve the Hub revision to a commit")
    files = checked_files(hub, repo, commit, step)
    if META not in files:
        raise HubError(f"{step} is missing meta.json and is incomplete")
    meta_path = hub.download(repo, commit, f"{step}/{META}")
    manifest = read_manifest(meta_path, step)
    if files != set(manifest["files"]) | {META}:
        raise HubError(f"{step} is incomplete or has files not listed in meta.json")
    _check_trust(files, trust_code)

    # Validate the config before downloading any executable file or constructing a RunSpec.
    config_path = hub.download(repo, commit, f"{step}/{CONFIG}")
    if sha256(config_path) != manifest["files"][CONFIG]:
        raise HubError("config.json does not match meta.json")
    validate_config(json_object(config_path), files)

    parent = out.resolve() / repo / commit
    if parent.resolve() != parent:
        raise HubError("the Hub checkpoint output path crosses a symlink")
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / step
    if not dest.exists():
        with tempfile.TemporaryDirectory(prefix=".download-", dir=parent) as name:
            run = Path(name) / step
            (run / "checkpoints").mkdir(parents=True)
            shutil.copyfile(meta_path, run / META)
            shutil.copyfile(config_path, run / CONFIG)
            for item in sorted(files - {CONFIG, META}):
                path = run / ("checkpoints/model.safetensors" if item == WEIGHTS else item)
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(hub.download(repo, commit, f"{step}/{item}"), path)
            _verify(run, manifest, trust_code=trust_code)
            write_json_atomic(run / MARKER, {"repo_id": repo, "commit": commit, "step": step})
            try:
                run.rename(dest)
            except OSError:
                if not (dest / MARKER).is_file():
                    raise
    if dest.resolve() != dest or not (dest / MARKER).is_file():
        raise HubError("the Hub checkpoint output folder already exists")
    if sha256(_local_file(dest, META)) != sha256(meta_path):
        raise HubError("the Hub checkpoint output folder has different metadata")
    _verify(dest, manifest, trust_code=trust_code)
    return dest
