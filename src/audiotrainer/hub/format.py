"""Create and validate the portable, allowlisted contents of one checkpoint step."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from audiotrainer.evals.weights import checkpoint_step, export_objective
from audiotrainer.hub.privacy import REMOVED, Scanner, is_secret_name
from audiotrainer.plugins import PluginRecord, plugin_bundle_layout
from audiotrainer.runs.files import write_json_atomic

WEIGHTS = "weights.safetensors"
CONFIG = "config.json"
META = "meta.json"
# In the run folder: which attempt trained the weights of each saved checkpoint.
SNAPSHOT_ATTEMPTS = "checkpoints/attempts.json"
_DIGEST = re.compile(r"[a-f0-9]{64}")
_STEP = re.compile(r"step_[0-9]{8,}")
_FILE_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")
# An absolute or home-relative path, as the start of a whole value.
_LOCAL_PATH = re.compile(r"/|file:|[A-Za-z]:[\\/]|\\\\|~[\w.-]*(?:[/\\]|$)")
_HOME_FOLDER = re.compile(r"(?:file:)?(?:/+(?:home|Users)/+[^\\/]+|/+root|[A-Za-z]:[\\/]+Users[\\/]+[^\\/]+)[\\/]*")


class HubError(ValueError):
    """An error safe to show without including library responses or local config values."""


def step_name(step: int) -> str:
    return f"step_{step:08d}"


def is_step(value: str) -> bool:
    return _STEP.fullmatch(value) is not None and step_name(int(value[5:])) == value


def safe_parts(value: str) -> bool:
    return all(_FILE_PART.fullmatch(part) for part in value.split("/"))


def plugin_file(value: str) -> bool:
    parts = value.split("/")
    return (
        len(parts) >= 3 and parts[0] == "plugins" and safe_parts(value)
        and re.fullmatch(r"(?:file|module)-[0-9]+", parts[1]) is not None
        and value.endswith(".py")
    )


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_object(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise HubError("expected a JSON object")
    return obj


def _write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def is_local_path(value: str) -> bool:
    """Whether a config value names a place outside the folder it is in."""
    if value in {"/", "\\"}:  # A separator.
        return False
    return (
        _LOCAL_PATH.match(value) is not None
        or ".." in re.split(r"[/\\]", value)
        or "\x00" in value
    )


def _walk(value: Any, field: str = ""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield f"a key in {field or 'the top level'}", key, True
            yield from _walk(item, f"{field}.{key}" if field else key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk(item, f"{field}[{index}]")
    elif isinstance(value, str):
        yield field, value, False


def validate_config(config: dict, files: set[str], label: str = CONFIG) -> list[str]:
    entries = config.get("plugins", [])
    if not isinstance(entries, list) or any(
        not isinstance(entry, str) or not plugin_file(entry) or entry not in files
        for entry in entries
    ):
        raise HubError(f"{label}: plugins must point to bundled Python files")
    for field, value, is_key in _walk(config):
        if is_local_path(value) or (is_key and value.startswith("resolved_")):
            raise HubError(f"{label}: {field} contains a local path; use a relative path")
    run = config.get("run") or {}
    if isinstance(run, dict) and {"hub", "loggers", "run_dir"} & run.keys():
        raise HubError(f"{label}: run contains local run settings")
    if "identity" in config and not _DIGEST.fullmatch(str(config["identity"])):
        raise HubError(f"{label}: identity must be a SHA-256 digest")
    return entries


def read_manifest(path: Path, step: str) -> dict:
    meta = json_object(path)
    files = meta.get("files")
    if (
        meta.get("schema_version") != 1
        or type(meta.get("step")) is not int
        or step_name(meta["step"]) != step
        or not isinstance(files, dict)
        or not {WEIGHTS, CONFIG} <= files.keys()
        or not _DIGEST.fullmatch(str(meta.get("identity", "")))
        or any(
            (name not in {WEIGHTS, CONFIG} and not plugin_file(name))
            or not _DIGEST.fullmatch(str(digest))
            for name, digest in files.items()
        )
    ):
        raise HubError("meta.json is not a complete realssl checkpoint manifest")
    return meta


def _strip_resolved(tree: Any) -> Any:
    if isinstance(tree, dict):
        return {key: _strip_resolved(value) for key, value in tree.items()
                if not key.startswith("resolved_")}
    if isinstance(tree, list):
        return [_strip_resolved(value) for value in tree]
    return tree


def _portable_path(value: str, fallback: str, scanner: Scanner) -> str:
    if safe_parts(value) and not scanner.refused(value):
        return value
    return fallback


def _data_paths(data: Any, prefix: str, scanner: Scanner) -> None:
    if not isinstance(data, dict):
        return

    def rewrite(source: dict, key: str, fallback: str) -> None:
        if isinstance(source.get(key), str):
            source[key] = _portable_path(source[key], fallback, scanner)

    def filters(source: dict, folder: str) -> None:
        for i, item in enumerate(source.get("filters") or []):
            suffix = Path(item).suffix
            extension = suffix if suffix in {".jsonl", ".parquet"} else ""
            source["filters"][i] = _portable_path(item, f"{folder}/filters/{i}{extension}", scanner)

    if data.get("type") in {"audio", "mixture"}:
        rewrite(data, "train", f"{prefix}/train")
        rewrite(data, "val", f"{prefix}/val")
        filters(data, prefix)
        for i, source in enumerate(data.get("sources") or []):
            folder = f"{prefix}/sources/{i}"
            rewrite(source, "path", f"{folder}/audio")
            filters(source, folder)


def _placeholder(path: str, scanner: Scanner) -> str:
    """``local-path/<last part>``, unless the last part would tell who or where this is."""
    parts = [part for part in re.split(r"[/\\]", path.removeprefix("file:")) if part]
    last = parts[-1] if parts else ""
    if (
        last in {"", ".", ".."} or last.startswith("~") or re.fullmatch("[A-Za-z]:", last)
        or "\x00" in last or scanner.refused(last)
        or last.casefold() in {scanner.user.casefold(), scanner.host.casefold()}
        or _HOME_FOLDER.fullmatch(path) or path.rstrip("/\\") == scanner.home
    ):
        return REMOVED
    return f"local-path/{last}"


def _hide_paths(value: Any, scanner: Scanner) -> Any:
    """Replace local paths in the fields this library does not know, also in custom ones."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            name = base = _placeholder(key, scanner) if is_local_path(key) else key
            count = 1
            while name in result:
                count += 1
                name = f"{base}-{count}"
            if isinstance(item, str) and is_local_path(item) and is_secret_name(key):
                result[name] = REMOVED
            else:
                result[name] = _hide_paths(item, scanner)
        return result
    if isinstance(value, list):
        return [_hide_paths(item, scanner) for item in value]
    if isinstance(value, str) and is_local_path(value):
        return _placeholder(value, scanner)
    return value


def _portable_config(raw: dict, plugins: list[str], scanner: Scanner, label: str) -> dict:
    """The config as it is published. Raises if a part of it may not leave this machine."""
    config = _strip_resolved(raw)
    config["plugins"] = plugins
    if isinstance(run := config.get("run"), dict):
        for key in ("loggers", "hub"):
            run.pop(key, None)
    init = config.get("init_from")
    if isinstance(init, dict) and "checkpoint" in init:
        init["checkpoint"] = _portable_path(init["checkpoint"], "inputs/checkpoint.pt", scanner)
    _data_paths(config.get("data"), "data", scanner)
    for index, ev in enumerate(config.get("evals") or []):
        if isinstance(ev, dict):
            _data_paths(ev.get("data"), f"data/evals/{index}", scanner)
    for key in ("data", "evals"):
        if key in config:
            config[key] = _hide_paths(config[key], scanner)
    if (found := scanner.config(config)) is not None:
        raise HubError(f"{label}: {found[0]} contains {found[1]}")
    validate_config(config, set(plugins), label)
    return config


# A bundle name, the file it came from (None for a copy in the run folder), its bytes and
# the name under which inputs.json records its hash.
Sources = dict[str, tuple[Path | None, bytes, str | None]]


def _read_sources(
    records: list[PluginRecord], entries: list[str], inputs: dict, scanner: Scanner,
) -> tuple[list[str], Sources]:
    """The files to bundle, read from where the plugins were loaded."""
    dirs: dict[tuple[bool, Path], str] = {}
    mains: list[str] = []
    files: Sources = {}
    for entry, record in zip(entries, records, strict=True):
        module_entry = not entry.endswith(".py")
        try:
            root, main, sources = plugin_bundle_layout(record, module_entry=module_entry)
        except ValueError as exc:
            raise HubError(f"plugin {entry if module_entry else Path(entry).name}: {exc}") from exc
        kind = "module" if module_entry else "file"
        group = dirs.setdefault((module_entry, root), f"{kind}-{len(dirs):04d}")
        folder = Path("plugins") / group
        main_name = (folder / main.relative_to(root)).as_posix()
        for source in sources:
            name = (folder / source.relative_to(root)).as_posix()
            if not plugin_file(name) or scanner.refused(name):
                raise HubError("a bundled plugin has an unsafe or identifying filename")
            content = source.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if source == main and digest != record.sha256:
                raise HubError(f"{name} changed since the run loaded it")
            key = None
            if source.is_relative_to(Path(record.path).parent):
                relative = source.relative_to(Path(record.path).parent).as_posix()
                key = f"{record.module}:{relative}"
                known = inputs.get("code", {}).get(key)
                if known and known != digest:
                    raise HubError(f"{name} changed since the run recorded its inputs")
            files[name] = (source, content, key)
        if main_name not in files:
            raise HubError("a plugin entry has no portable Python source")
        mains.append(main_name)
    return mains, files


def _check_sources(files: Sources, scanner: Scanner, *, local_names: bool = False) -> None:
    for name, (source, content, _) in files.items():
        label = str(source) if local_names else name
        try:
            found = scanner.source(content)
        except (SyntaxError, UnicodeError, ValueError) as exc:
            raise HubError(f"{label} is not a readable Python source file") from exc
        if found is not None:
            raise HubError(f"{label} line {found[0]}: contains {found[1]}")


def _inputs(run: Path) -> dict:
    path = run / "inputs.json"
    return json_object(path) if path.is_file() else {}


def snapshot_plugins(
    run: Path, attempt: int, records: tuple[PluginRecord, ...], entries: tuple[str, ...],
) -> None:
    """Keep the sources an attempt runs, so that editing them later stops no upload."""
    folder = run / "attempts" / f"{attempt:04d}.plugins"
    shutil.rmtree(folder, ignore_errors=True)
    if not entries:
        return
    mains, files = _read_sources(list(records), list(entries), _inputs(run), Scanner())
    hashes = {}
    keys = {}
    for name, (_, content, key) in files.items():
        keys[name] = key
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    # Written last: a copy without it is incomplete and not used.
    write_json_atomic(folder / "index.json", {"plugins": mains, "files": hashes, "keys": keys})


def _attempt_copy(folder: Path, count: int) -> tuple[list[str], Sources] | None:
    try:
        index = json_object(folder / "index.json")
        files: Sources = {}
        for name, digest in index["files"].items():
            content = (folder / name).read_bytes() if plugin_file(name) else b""
            if not plugin_file(name) or hashlib.sha256(content).hexdigest() != digest:
                return None
            files[name] = (None, content, index["keys"].get(name))
        mains = index["plugins"]
        if len(mains) != count or any(main not in files for main in mains):
            return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return mains, files


def snapshot_recorder(run: Path, attempt: int) -> Callable[[int, Path], None] | None:
    """Note for each checkpoint this attempt writes which attempt's code trained it."""
    try:
        record = json_object(run / "attempts" / f"{attempt:04d}.json")
        resumed = record.get("resumed_from_optimizer_step")
        if not record.get("plugins"):
            return None
    except (OSError, ValueError):
        return None

    def written(step: int, path: Path) -> None:
        try:
            try:
                known = json_object(run / SNAPSHOT_ATTEMPTS)
            except (OSError, ValueError):
                known = {}
            trained: int | None = attempt
            if resumed is not None and step <= resumed:  # Loaded here, trained before.
                trained = next((
                    entry["attempt"] for entry in known.values() if entry["step"] == step
                ), None)
            if trained is None:
                known.pop(path.name, None)
            else:
                known[path.name] = {"step": step, "attempt": trained}
            write_json_atomic(run / SNAPSHOT_ATTEMPTS, known)
        except Exception as exc:  # noqa: BLE001 — an upload problem never ends training
            print(f"Hub upload could not record the attempt ({type(exc).__name__})", file=sys.stderr)

    return written


def _recorded_attempt(run: Path, snapshot: str | None, step: int) -> Path | None:
    """The record of the attempt that trained this checkpoint, if it is known."""
    try:
        entry = json_object(run / SNAPSHOT_ATTEMPTS)[snapshot]
        if entry["step"] != step:
            return None
        path = run / "attempts" / f"{entry['attempt']:04d}.json"
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return path if path.is_file() else None


def _matching_copy(
    run: Path, attempts: list[Path], count: int,
) -> tuple[list[str], Sources] | None:
    """The latest copy with the hashes in inputs.json, else the latest copy."""
    copies = [
        copy for path in attempts
        if (copy := _attempt_copy(path.with_suffix(".plugins"), count)) is not None
    ]
    recorded = _inputs(run).get("code", {})
    matching = [
        (mains, files) for mains, files in copies
        if all(
            recorded.get(key, digest := hashlib.sha256(content).hexdigest()) == digest
            for _, content, key in files.values()
        )
    ]
    return (matching or copies or [None])[-1]


def _run_plugins(
    run: Path, entries: list, scanner: Scanner, snapshot: str | None, step: int,
    trained_attempt: str | None,
) -> tuple[list[str], Sources]:
    """The plugin sources of the attempt that trained the checkpoint.

    From that attempt's copy, else from the original files if they have not changed.
    """
    if not entries:
        return [], {}
    attempts = sorted((run / "attempts").glob("[0-9][0-9][0-9][0-9].json"))
    if not attempts:
        raise HubError("plugin records are missing from the run's attempts")
    attempt = (
        run / "attempts" / f"{trained_attempt}.json" if trained_attempt is not None
        else _recorded_attempt(run, snapshot, step)
    )
    if attempt is not None:
        copy = _attempt_copy(attempt.with_suffix(".plugins"), len(entries))
    else:
        attempt, copy = attempts[-1], _matching_copy(run, attempts, len(entries))
    if copy is not None:
        return copy
    records = [PluginRecord(**value) for value in json_object(attempt)["plugins"]]
    if len(entries) != len(records) or any(
        entry != record.module if not entry.endswith(".py")
        else (run / entry).resolve() != Path(record.path)
        for entry, record in zip(entries, records)
    ):
        raise HubError("config.json plugins do not match the recorded plugins")
    return _read_sources(records, entries, _inputs(run), scanner)


def preflight(spec: Any, label: str) -> None:
    """Everything about publishing that is known before there are weights. No network."""
    from audiotrainer.runs.spec import run_identity

    scanner = Scanner()
    mains, files = _read_sources(list(spec.plugins), list(spec.plugin_entries), {}, scanner)
    _check_sources(files, scanner, local_names=True)
    raw = {**spec.to_json(resolved=True), "identity": run_identity(spec)}
    _portable_config(raw, mains, scanner, label)


def _metrics(payload: dict, scanner: Scanner) -> dict:
    return {
        key: value for field in ("last_metrics", "last_val_metrics")
        for key, value in payload.get(field, {}).items()
        if isinstance(key, str) and safe_parts(key) and not scanner.refused(key)
        and type(value) in (int, float) and math.isfinite(value)
    }


def build_bundle(
    run: Path, payload: dict, target: Path, snapshot: str | None = None,
    *, trained_attempt: str | None = None,
) -> dict[str, Path]:
    """``snapshot`` is the file name of the checkpoint ``payload`` came from."""
    raw = json_object(run / CONFIG)
    inputs = _inputs(run)
    scanner = Scanner()
    plugins, sources = _run_plugins(
        run, raw.get("plugins", []), scanner, snapshot, checkpoint_step(payload), trained_attempt,
    )
    _check_sources(sources, scanner)
    config = _portable_config(raw, plugins, scanner, CONFIG)
    identity = config.get("identity")
    if not isinstance(identity, str) or not _DIGEST.fullmatch(identity):
        raise HubError("config.json is missing the recorded run identity")

    hashes = {}
    for name, (_, content, _) in sources.items():
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    _write(target / CONFIG, config)
    export_objective(target / WEIGHTS, payload)
    files = {name: target / name for name in (CONFIG, WEIGHTS, *hashes)}
    fingerprint = payload.get("data_fingerprint") or inputs.get("data_fingerprint", "")
    if fingerprint and not _DIGEST.fullmatch(str(fingerprint)):
        fingerprint = hashlib.sha256(str(fingerprint).encode()).hexdigest()
    commit = payload.get("provenance", {}).get("git", {}).get("commit")
    _write(target / META, {
        "schema_version": 1,
        "step": checkpoint_step(payload),
        "identity": identity,
        "code_hashes": hashes,
        "data_fingerprint": fingerprint,
        "git_commit": commit if re.fullmatch(r"[a-f0-9]{40,64}", str(commit)) else None,
        "metrics": _metrics(payload, scanner),
        "files": {name: hashes.get(name) or sha256(path) for name, path in files.items()},
    })
    return {**files, META: target / META}
