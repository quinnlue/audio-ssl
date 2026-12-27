"""Plugin registries for run data sources and evals."""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from typing import ClassVar, Iterator

from audiossl.config import registry as config_registry
from audiossl.modelling import registry as modelling_registry
from audiossl.modelling.registry import ComponentRegistry

from . import registry as trainer_registry

from .data import DataSource
from .hub.trust import check_code_origin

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
    eval_only: bool = False
    module: str = ""
    source_path: str | None = None  # Lexical module path when the source is a symlink.


class Eval:
    """One eval: dataclass fields plus :meth:`run`.

    Each eval runs in its own process on a saved checkpoint, also during
    training. The library loads weights, seeds random state, checks the returned
    metrics, and writes ``evals/<name>.json``. Authors implement fields and
    :meth:`run` only. ``run`` may train or otherwise mutate ``model``; it
    always receives its own copy.

    Set ``resolve_data`` when the ``data`` field holds a data source entry: its
    relative paths are then read from the config file's folder, and without it the
    fingerprint covers the run's own data.
    """

    operational_fields: ClassVar[frozenset[str]] = frozenset()
    resolve_data: ClassVar[bool] = False

    def validate(self) -> None:
        return None

    def fingerprint(self) -> str:
        """Identify the data this eval reads. A stored result is reused only if it is equal."""

        return ""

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


_LIBRARY_ROOTS = (
    Path(config_registry.__file__).resolve().parents[1],
    Path(__file__).resolve().parent,
)
_COMPONENT_REGISTRIES = tuple(
    registry
    for module in (modelling_registry, trainer_registry)
    for registry in vars(module).values()
    if isinstance(registry, ComponentRegistry)
)
_TRAINING_MAPS = (
    modelling_registry.ACTIVATION_REGISTRY,
    modelling_registry.INITIALIZATION_REGISTRY,
)


def _local_sources(
    path: Path, module: str, *, package_root: Path | None = None,
) -> tuple[Path, ...]:
    """Resolve static imports under the entry's source directory without importing them."""
    root = package_root if package_root is not None else path.parent
    prefix = "" if package_root is not None else (
        module if path.name == "__init__.py" else module.rpartition(".")[0]
    )
    package_scope = path.relative_to(root).parts[0] if path.parent != root else None
    # Link target -> the name under ``root`` that reached it. A symlink may point
    # elsewhere, so names are checked unresolved and only contents are resolved.
    visited: dict[Path, Path] = {}
    aliases: set[Path] = set()

    def find(name: str) -> None:
        first = name.partition(".")[0]
        if first in {"audiossl", "audiotrainer"} or (
            package_scope is not None and first != package_scope
        ):
            return
        if prefix and (name == prefix or name.startswith(prefix + ".")):
            name = name[len(prefix):].lstrip(".")
        parts = name.split(".") if name else []
        base = root
        if not parts:
            visit(root / "__init__.py")
        for part in parts:
            base = base / part
            package = base / "__init__.py"
            if package.is_file():
                visit(package)
            elif base.with_suffix(".py").is_file():
                visit(base.with_suffix(".py"))
                break

    def visit(source: Path) -> None:
        target = source.resolve()
        if (
            not source.is_relative_to(root)
            or any(target.is_relative_to(library) for library in _LIBRARY_ROOTS)
            or not target.is_file()
        ):
            return
        if target in visited:
            if package_root is not None:
                aliases.add(source)
            return
        visited[target] = source
        relative = source.relative_to(root)
        parent = ".".join(filter(None, (prefix, *relative.parts[:-1])))
        if source.suffix != ".py":
            return
        try:
            tree = ast.parse(target.read_bytes(), filename=str(source))
        except (SyntaxError, ValueError):
            return  # Hashed all the same. If it were really imported, loading would fail.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    find(alias.name)
            elif isinstance(node, ast.ImportFrom):
                name = node.module or ""
                if node.level:
                    if not parent:
                        continue
                    try:
                        name = importlib.util.resolve_name("." * node.level + name, parent)
                    except ImportError:
                        continue
                if name:
                    find(name)
                    for alias in node.names:
                        if alias.name != "*":
                            find(f"{name}.{alias.name}")

    visit(path)
    if package_root is not None:
        for parent in path.parents:
            if parent == root:
                break
            visit(parent / "__init__.py")
    if prefix:
        visit(root / "__init__.py")
    return tuple(sorted(set(visited.values()) | aliases))


def plugin_code_files(records: tuple[PluginRecord, ...], *, training_only: bool = False) -> tuple[Path, ...]:
    """List unique absolute source paths for plugins and their static local imports.

    With ``training_only``, omit entries that registered only evals at load time.
    Sources are discovered on disk each time. Library code is excluded.
    """
    return tuple(sorted({
        path
        for record in records
        if not training_only or not record.eval_only
        for path in _local_sources(Path(record.path), record.module)
    }))


def plugin_code_hashes(records: tuple[PluginRecord, ...], *, training_only: bool = False) -> dict[Path, str]:
    """Return on-disk SHA-256 digests keyed by the paths from :func:`plugin_code_files`."""
    return {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in plugin_code_files(records, training_only=training_only)
    }


def plugin_bundle_layout(
    record: PluginRecord, *, module_entry: bool,
) -> tuple[Path, Path, tuple[Path, ...]]:
    """Return the import root, entry and source files needed to relocate a plugin."""
    path = Path(record.source_path or record.path)
    root = path.parent
    if module_entry:
        module_parts = record.module.split(".")
        if path.name != "__init__.py":
            module_parts.pop()
        for part in reversed(module_parts):
            if root.name != part:
                raise ValueError("module plugin source does not match its package layout")
            root = root.parent
    return root, path, _local_sources(path, record.module, package_root=root)


@dataclass
class _Registrations:
    evals: tuple[type, ...] = ()
    data: tuple[type, ...] = ()
    training: bool = False


@contextmanager
def _track_registrations() -> Iterator[_Registrations]:
    registries = (EVALS, DATA_SOURCES, *_COMPONENT_REGISTRIES)
    snapshots = [registry.snapshot() for registry in registries]
    config = config_registry.snapshot()
    maps = [dict(mapping) for mapping in _TRAINING_MAPS]
    registered = _Registrations()
    try:
        yield registered
    except Exception:
        for registry, snapshot in zip(registries, snapshots, strict=True):
            registry.restore(snapshot)
        for mapping, snapshot in zip(_TRAINING_MAPS, maps, strict=True):
            mapping.clear()
            mapping.update(snapshot)
        config_registry.restore(config)
        raise

    def added(index: int) -> tuple[type, ...]:
        before, _ = snapshots[index]
        after, values = registries[index].snapshot()
        return tuple(values[key] for key in values if after[key] is not before.get(key))

    registered.evals = added(0)
    registered.data = added(1)
    registered.training = (
        any(
            registry.snapshot()[0] != old[0]
            for registry, old in zip(registries[1:], snapshots[1:], strict=True)
        )
        or config_registry.snapshot() != config
        or list(_TRAINING_MAPS) != maps
    )


def _record_for_path(
    path: Path, module: str, registered: _Registrations, *, already_imported: bool = False,
) -> PluginRecord:
    resolved = path.resolve()
    sources = {source.resolve() for source in _local_sources(resolved, module)}
    configs, validators = config_registry.snapshot()
    # A preceding plugin can already have imported an entry or one of its helpers.
    training_components = (
        *DATA_SOURCES.snapshot()[1].values(),
        *(value for registry in _COMPONENT_REGISTRIES for value in registry.snapshot()[1].values()),
        *(value for category in configs.values() for value in category.values()),
        *validators.values(),
        *(value for mapping in _TRAINING_MAPS for value in mapping.values()),
    )
    has_local_training = any(
        _module_path(getattr(component, "__module__", "")) in sources
        for component in training_components
    )
    cached = next(
        (record for record in _LOADED_RECORDS.values() if record.path == str(resolved)), None,
    )
    # An entry whose evals another plugin already imported registers nothing new,
    # so also ask the registry. The answer must not depend on the plugins order.
    has_evals = bool(registered.evals) or any(
        _module_path(cls.__module__) in sources for cls in EVALS.values()
    )
    if already_imported and cached is not None:
        has_evals = cached.eval_only
    eval_only = has_evals and not registered.training and not has_local_training
    return PluginRecord(
        path=str(resolved), sha256=hashlib.sha256(resolved.read_bytes()).hexdigest(),
        module=module, eval_only=eval_only,
        source_path=str(path) if resolved != path else None,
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

    bundled = (
        resolved.parent.parent.name == "plugins"
        and re.fullmatch(r"file-[0-9]+", resolved.parent.name) is not None
    )
    module_name = path.stem
    if "." in module_name:
        raise ImportError(f"Cannot load plugin {path}: rename it to remove dots from its module name")
    existing_path = _module_path(module_name)
    spec = None
    if existing_path is not None:
        if existing_path == resolved:
            record = _record_for_path(resolved, module_name, _Registrations(), already_imported=True)
            _LOADED_RECORDS[key] = record
            return record
        if not any(record.path == str(existing_path) for record in _LOADED_RECORDS.values()):
            raise ImportError(
                f"Cannot load plugin {path}: module name {module_name!r} is already "
                f"imported from {existing_path}. Rename the plugin file."
            )
        # File plugins with the same basename still need separate module globals.
        unique = hashlib.sha256(os.fsencode(resolved)).hexdigest()[:16]
        module_name = f"_realssl_{module_name}_{unique}"
        spec = importlib.util.spec_from_file_location(module_name, resolved)

    parent = str(resolved.parent)
    if parent not in sys.path:
        if bundled:
            sys.path.insert(0, parent)
        else:
            sys.path.append(parent)

    if spec is None:
        _ensure_plugin_file_origin(resolved, module_name)

    with _track_registrations() as registered:
        try:
            if spec is None:
                importlib.import_module(module_name)
            else:
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)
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
    record = _record_for_path(resolved, module_name, registered)
    _PLUGIN_REGISTRATIONS.update(dict.fromkeys((*registered.evals, *registered.data), record.path))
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
    path = Path(sys.modules[module_name].__file__).absolute()
    record = _record_for_path(path, module_name, registered, already_imported=had_module)
    _PLUGIN_REGISTRATIONS.update(dict.fromkeys((*registered.evals, *registered.data), record.path))
    _LOADED_RECORDS[key] = record
    return record


def _bundled_module(path: Path) -> PluginRecord | None:
    # Module entries keep their original package tree in a dedicated import root.
    for root in path.parents:
        if root.parent.name != "plugins" or re.fullmatch(r"module-[0-9]+", root.name) is None:
            continue
        parts = list(path.relative_to(root).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        if not parts or not all(part.isidentifier() for part in parts):
            raise ImportError(f"Invalid bundled module path {path}")
        # Refuse to satisfy the bundle using an already-imported package elsewhere.
        for count in range(1, len(parts) + 1):
            name = ".".join(parts[:count])
            module = sys.modules.get(name)
            expected = root.joinpath(*parts[:count])
            if module is not None and (
                _module_path(name) not in (expected.with_suffix(".py"), expected / "__init__.py")
                and tuple(getattr(module, "__path__", ())) != (str(expected),)
            ):
                raise ImportError(f"Bundled plugin {path} conflicts with imported module {name}")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        record = _import_plugin_module(".".join(parts))
        if Path(record.path) != path:
            raise ImportError(f"Bundled plugin {path} did not load from its own source")
        return record
    return None


def load_plugins(entries: tuple[str, ...] | list[str], base_dir: str | Path) -> tuple[PluginRecord, ...]:
    """Load plugin modules and return a source record for each entry.

    Each record's ``sha256`` is computed when that source is first imported
    successfully in this process. Re-loading the same entry does not re-import
    or refresh the digest; on-disk edits afterward are visible only after a
    fresh worker process loads the plugin again.
    """

    base = Path(base_dir).resolve()
    records: list[PluginRecord] = []
    if entries:
        # Every way of loading a config or eval file imports its plugins through here.
        check_code_origin(
            [base, *((base / entry).resolve() for entry in entries if entry.endswith(".py"))]
        )

    for entry in entries:
        if entry.endswith(".py"):
            path = (base / entry).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Plugin file not found: {path}")
            records.append(_bundled_module(path) or _import_plugin_file(path))
        else:
            records.append(_import_plugin_module(entry))

    return tuple(records)


__all__ = [
    "DATA_SOURCES",
    "EVALS",
    "Eval",
    "PluginRecord",
    "load_plugins",
    "plugin_code_files",
    "plugin_code_hashes",
    "register_data",
    "register_eval",
    "required_plugin_source",
]
