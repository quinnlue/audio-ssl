"""Input fingerprints for a run, independent of its configuration identity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from audiotrainer.plugins import plugin_code_hashes
from audiotrainer.runs.spec import InitFromCheckpoint, RunSpec

INPUTS_FILENAME = "inputs.json"


def checkpoint_sha256(path: Path) -> str:
    """Hash the contents of an initialization checkpoint with bounded memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture_data_fingerprint(spec: RunSpec) -> str:
    try:
        value = spec.data.fingerprint()
    except Exception:
        return ""
    return value if isinstance(value, str) else ""


def capture_inputs(spec: RunSpec) -> dict[str, Any]:
    """Capture current inputs. Empty fingerprints are treated as unavailable."""
    # Keyed by plugin module and the path beside it, not by where the checkout is.
    code = {
        f"{record.module}:{path.relative_to(Path(record.path).parent).as_posix()}": digest
        for record in spec.plugins
        for path, digest in plugin_code_hashes((record,), training_only=True).items()
    }
    init = spec.init_from
    checkpoint = None
    if isinstance(init, InitFromCheckpoint):
        try:
            checkpoint = checkpoint_sha256(init.path)
        except (OSError, ValueError):
            checkpoint = ""
    return {
        "schema_version": 1,
        "code": code,
        "data_fingerprint": capture_data_fingerprint(spec),
        "init_checkpoint_sha256": checkpoint,
    }


def input_changes(path: Path, current: dict[str, Any]) -> tuple[str, ...]:
    """Describe changes since the last recorded inputs."""
    previous = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(previous, dict)
        or previous.get("schema_version") != 1
        or not isinstance(previous.get("code"), dict)
    ):
        raise ValueError(f"{path}: expected a version 1 inputs manifest")
    before, after = previous["code"], current["code"]
    changes = [
        f"plugin {name}" for name in sorted(before.keys() | after.keys())
        if before.get(name) != after.get(name)
    ]
    if not current["data_fingerprint"] or previous.get("data_fingerprint") != current["data_fingerprint"]:
        changes.append("data fingerprint")
    # "" means unreadable. It is only ever recorded when the operator accepts that,
    # so it then matches; a run that needs the file is refused separately.
    if previous.get("init_checkpoint_sha256") != current["init_checkpoint_sha256"]:
        changes.append("init_from.checkpoint")
    return tuple(changes)
