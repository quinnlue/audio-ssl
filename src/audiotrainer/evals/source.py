"""Identify the source file that defined an eval class."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from typing import Any

from audiotrainer.plugins import _PLUGIN_REGISTRATIONS


def eval_source_record(eval_obj: Any) -> dict[str, str]:
    """Return ``{"file": basename, "sha256": digest}`` for the eval's source.

    The digest is computed from the file on disk at call time so a changed
    plugin reruns even when this process still holds the old import.
    """

    cls = type(eval_obj)
    path = _source_path(cls)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"file": path.name, "sha256": digest}


def _source_path(cls: type) -> Path:
    registered = _PLUGIN_REGISTRATIONS.get(cls)
    if registered:
        return Path(registered).resolve()
    try:
        filename = inspect.getfile(cls)
    except TypeError as exc:
        raise RuntimeError(f"cannot locate source file for eval {cls!r}") from exc
    return Path(filename).resolve()


__all__ = ["eval_source_record"]
