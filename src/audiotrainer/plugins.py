"""Plugin registries for run data sources and evals."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from typing import ClassVar, Iterator

from audiossl.modelling.registry import ComponentRegistry

from .data import DataSource

DATA_SOURCES: ComponentRegistry = ComponentRegistry("data source")
EVALS: ComponentRegistry = ComponentRegistry("eval")

# Maps load key -> source record fingerprinted at successful import time.
_LOADED_RECORDS: dict[str, PluginRecord] = {}
_PLUGIN_REGISTRATIONS: dict[type, str] = {}


@dataclass(frozen=True, kw_only=True)
class PluginRecord:
    """Source file successfully imported for a plugin entry."""

    path: str
    sha256: str


class Eval:
    """One eval: dataclass fields plus :meth:`run`.

    The library loads weights, isolates random state, checks the returned
    metrics, and writes ``evals/<name>.json``. Authors implement fields and
    :meth:`run` only. ``run`` may train or otherwise mutate ``model``; it
    always receives its own copy.
    """

    operational_fields: ClassVar[frozenset[str]] = frozenset()

    def validate(self) -> None:
        return None

    def run(self, model, ctx):
        """Score ``model`` and return a non-empty metric mapping."""

        raise NotImplementedError


def register_data(name: str, *, overwrite: bool = False):
    """Register a :class:`DataSource` subclass under ``name``."""

    def decorator(cls: type) -> type:
        if not isinstance(name, str) or not name:
            raise ValueError("register_data name must be a non-empty string")
        if not isinstance(cls, type) or not issubclass(cls, DataSource):
            raise TypeError(
                f"register_data expected a DataSource subclass, got {cls!r}"
            )
        wrapped = dataclass(kw_only=True)(cls)
        options = _check_option_fields(wrapped, {"type"})
        unknown = wrapped.operational_fields - options
        if unknown:
            raise ValueError(f"{cls.__name__}.operational_fields has unknown fields {sorted(unknown)}")
        wrapped.type_name = name
        DATA_SOURCES.register(name, wrapped, overwrite=overwrite)
        return wrapped

    return decorator


def register_eval(name: str, *, overwrite: bool = False):
    """Register an :class:`Eval` subclass under ``name``."""

    def decorator(cls: type) -> type:
        if not isinstance(name, str) or not name:
            raise ValueError("register_eval name must be a non-empty string")
        if not isinstance(cls, type) or not issubclass(cls, Eval):
            raise TypeError(f"register_eval expected an Eval subclass, got {cls!r}")
        wrapped = dataclass(kw_only=True)(cls)
        _check_option_fields(wrapped, {"type", "name", "every_n_steps", "weights"})
        wrapped.type_name = name
        EVALS.register(name, wrapped, overwrite=overwrite)
        return wrapped

    return decorator


def _check_option_fields(cls: type, reserved: set[str]) -> set[str]:
    options = {field.name for field in fields(cls)}
    invalid = options & reserved
    if invalid:
        raise ValueError(f"{cls.__name__} uses reserved plugin fields {sorted(invalid)}")
    return options


def _record_for_path(path: Path) -> PluginRecord:
    resolved = path.resolve()
    return PluginRecord(path=str(resolved), sha256=hashlib.sha256(resolved.read_bytes()).hexdigest())


@contextmanager
def _track_registrations() -> Iterator[set[type]]:
    registries = (DATA_SOURCES, EVALS)
    snapshots = [registry.snapshot() for registry in registries]
    previous = {component for registry in registries for component in registry.values()}
    registered: set[type] = set()
    try:
        yield registered
    except Exception:
        for registry, snapshot in zip(registries, snapshots, strict=True):
            registry.restore(snapshot)
        raise
    registered.update(
        component
        for registry in registries
        for component in registry.values()
        if component not in previous
    )


def required_plugin_source(cls: type, records: tuple[PluginRecord, ...]) -> str | None:
    """Return the source to declare when a config relies on another config's plugin."""
    source = _PLUGIN_REGISTRATIONS.get(cls)
    if source is None:
        return None
    definition = _module_path(cls.__module__)
    if any(record.path == source or Path(record.path) == definition for record in records):
        return None
    return str(definition) if definition is not None else source


def _spec_origin_path(spec: importlib.machinery.ModuleSpec) -> Path | None:
    origin = spec.origin
    if origin is None or origin in {"built-in", "frozen"}:
        return None
    return Path(origin).resolve()


def _ensure_plugin_file_origin(path: Path, module_name: str) -> None:
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return
    origin_path = _spec_origin_path(spec)
    if origin_path is None:
        raise ImportError(
            f"Cannot load plugin {path}: module name {module_name!r} would resolve to a "
            f"built-in or namespace package. Rename the plugin file."
        )
    if origin_path != path.resolve():
        raise ImportError(
            f"Cannot load plugin {path}: module name {module_name!r} is already "
            f"provided by {origin_path}. Rename the plugin file."
        )


def _module_path(module_name: str) -> Path | None:
    module = sys.modules.get(module_name)
    if module is None:
        return None
    module_file = getattr(module, "__file__", None)
    if not module_file:
        return None
    return Path(module_file).resolve()


def _import_plugin_file(path: Path) -> PluginRecord:
    """Import a plugin file once; return the record from that successful import."""

    resolved = path.resolve()
    key = str(resolved)
    cached = _LOADED_RECORDS.get(key)
    if cached is not None:
        return cached

    module_name = path.stem
    if "." in module_name:
        raise ImportError(f"Cannot load plugin {path}: rename it to remove dots from its module name")
    existing_path = _module_path(module_name)
    if existing_path is not None:
        if existing_path == resolved:
            record = _record_for_path(resolved)
            _LOADED_RECORDS[key] = record
            return record
        raise ImportError(
            f"Cannot load plugin {path}: module name {module_name!r} is already "
            f"imported from {existing_path}. Rename the plugin file."
        )

    parent = str(resolved.parent)
    if parent not in sys.path:
        sys.path.append(parent)

    _ensure_plugin_file_origin(resolved, module_name)

    with _track_registrations() as registered:
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            sys.modules.pop(module_name, None)
            raise ImportError(f"Failed to import plugin file {path}") from exc
        loaded_path = _module_path(module_name)
        if loaded_path != resolved:
            sys.modules.pop(module_name, None)
            raise ImportError(
                f"Plugin file {path} did not import as module {module_name!r} "
                f"(loaded from {loaded_path})."
            )
        record = _record_for_path(resolved)
    _PLUGIN_REGISTRATIONS.update(dict.fromkeys(registered, record.path))
    _LOADED_RECORDS[key] = record
    return record


def _import_plugin_module(module_name: str) -> PluginRecord:
    key = f"module:{module_name}"
    cached = _LOADED_RECORDS.get(key)
    if cached is not None:
        return cached

    had_module = module_name in sys.modules
    with _track_registrations() as registered:
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            if not had_module:
                sys.modules.pop(module_name, None)
            raise ImportError(f"Failed to import plugin module {module_name!r}") from exc

        loaded_path = _module_path(module_name)
        if loaded_path is None:
            raise ImportError(
                f"Plugin module {module_name!r} has no filesystem source to fingerprint."
            )
        record = _record_for_path(loaded_path)
    _PLUGIN_REGISTRATIONS.update(dict.fromkeys(registered, record.path))
    _LOADED_RECORDS[key] = record
    return record


def load_plugins(entries: tuple[str, ...] | list[str], base_dir: str | Path) -> tuple[PluginRecord, ...]:
    """Load plugin modules and return a source record for each entry.

    Each record's ``sha256`` is computed when that source is first imported
    successfully in this process. Re-loading the same entry does not re-import
    or refresh the digest; on-disk edits afterward are visible only after a
    fresh worker process loads the plugin again.
    """

    base = Path(base_dir).resolve()
    records: list[PluginRecord] = []

    for entry in entries:
        if entry.endswith(".py"):
            path = (base / entry).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Plugin file not found: {path}")
            records.append(_import_plugin_file(path))
        else:
            records.append(_import_plugin_module(entry))

    return tuple(records)


__all__ = [
    "DATA_SOURCES",
    "EVALS",
    "Eval",
    "PluginRecord",
    "load_plugins",
    "register_data",
    "register_eval",
    "required_plugin_source",
]
