"""Identify the code that defined an eval class."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from typing import Any

from audiotrainer.plugins import _LOADED_RECORDS, _PLUGIN_REGISTRATIONS, plugin_code_hashes


def eval_source_record(eval_obj: Any) -> dict[str, Any]:
    """Return the eval's plugin file, its digest, and the digests of its local imports.

    ``code`` maps each local module that the plugin imports, by its path beside the
    plugin, to its digest. The files are read at call time, so a changed plugin
    reruns even when this process still holds the old import.
    """

    cls = type(eval_obj)
    path = _source_path(cls)
    code: dict[str, str] = {}
    record = next((item for item in _LOADED_RECORDS.values() if Path(item.path) == path), None)
    if cls in _PLUGIN_REGISTRATIONS and record is not None:
        code = {
            source.relative_to(path.parent).as_posix(): digest
            for source, digest in plugin_code_hashes((record,)).items()
            if source != path
        }
    return {
        "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "code": code,
    }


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
