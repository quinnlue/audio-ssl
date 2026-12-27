"""Create and validate the portable, allowlisted contents of one checkpoint step."""

from __future__ import annotations

import ast
import getpass
import hashlib
import io
import json
import math
import platform
import re
import tokenize
from pathlib import Path, PureWindowsPath
from typing import Any

from audiotrainer.evals.weights import checkpoint_step, export_objective
from audiotrainer.plugins import PluginRecord, plugin_bundle_layout

WEIGHTS = "weights.safetensors"
CONFIG = "config.json"
META = "meta.json"
_DIGEST = re.compile(r"[a-f0-9]{64}")
_STEP = re.compile(r"step_[0-9]{8,}")
_FILE_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")
_CREDENTIAL = re.compile(r"hf_[A-Za-z0-9]{20,}|(?:password|api[_-]?key|access[_-]?token)\s*=", re.I)
_LOCAL_LITERAL = re.compile(r"(?<![\w:/.])/(?:[\w.-]+/)+[\w.-]+")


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


def _unsafe_path(value: str) -> bool:
    return (
        value.startswith(("/", "~", "file:"))
        or bool(PureWindowsPath(value).drive)
        or ".." in re.split(r"[/\\]", value)
        or "\x00" in value
        or "\\" in value
    )


def _walk(value: Any, field: str = "config.json"):
    if isinstance(value, dict):
        for key, item in value.items():
            yield f"{field} key", key
            yield from _walk(item, f"{field}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk(item, f"{field}[{index}]")
    elif isinstance(value, str):
        yield field, value


def validate_config(config: dict, files: set[str]) -> list[str]:
    entries = config.get("plugins", [])
    if not isinstance(entries, list) or any(
        not isinstance(entry, str) or not plugin_file(entry) or entry not in files
        for entry in entries
    ):
        raise HubError("config.json plugins must point to bundled Python files")
    for field, value in _walk(config):
        if (
            _unsafe_path(value)
            or _LOCAL_LITERAL.search(value)
            or (field.endswith(" key") and value.startswith("resolved_"))
            or (field.endswith(" key") and value.lower() in {"token", "password", "api_key", "secret"})
        ):
            raise HubError(f"{field} contains a local path or a credential field")
    run = config.get("run") or {}
    if isinstance(run, dict) and {"hub", "loggers", "run_dir"} & run.keys():
        raise HubError("config.json contains local run settings")
    if "identity" in config and not _DIGEST.fullmatch(str(config["identity"])):
        raise HubError("config.json identity must be a SHA-256 digest")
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


def _portable_path(value: str, fallback: str, private: re.Pattern) -> str:
    if safe_parts(value) and not private.search(value):
        return value
    return fallback


def _data_paths(data: Any, prefix: str, private: re.Pattern) -> None:
    if not isinstance(data, dict):
        return

    def rewrite(source: dict, key: str, fallback: str) -> None:
        if isinstance(source.get(key), str):
            source[key] = _portable_path(source[key], fallback, private)

    def filters(source: dict, folder: str) -> None:
        for i, item in enumerate(source.get("filters") or []):
            suffix = Path(item).suffix
            extension = suffix if suffix in {".jsonl", ".parquet"} else ""
            source["filters"][i] = _portable_path(item, f"{folder}/filters/{i}{extension}", private)

    if data.get("type") in {"audio", "mixture"}:
        rewrite(data, "train", f"{prefix}/train")
        rewrite(data, "val", f"{prefix}/val")
        filters(data, prefix)
        for i, source in enumerate(data.get("sources") or []):
            folder = f"{prefix}/sources/{i}"
            rewrite(source, "path", f"{folder}/audio")
            filters(source, folder)


def _private_text() -> re.Pattern:
    terms = {str(Path.home()), getpass.getuser(), platform.node(), platform.node().split(".")[0]}
    return re.compile(r"(?<![\w])(?:" + "|".join(re.escape(s) for s in sorted(terms) if s)
                      + r")(?![\w])")


def _check_source(content: bytes, name: str, private: re.Pattern) -> None:
    try:
        tree = ast.parse(content)
        encoding, _ = tokenize.detect_encoding(io.BytesIO(content).readline)
        text = content.decode(encoding)
    except (SyntaxError, UnicodeError, ValueError) as exc:
        raise HubError(f"{name} is not a readable Python source file") from exc
    if private.search(text) or _CREDENTIAL.search(text) or _LOCAL_LITERAL.search(text):
        raise HubError(f"{name} contains local identifying information or a credential")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            literal = node.value
            if literal not in {"/", "\\"} and (
                literal.startswith(("/", "~/", "file:")) or PureWindowsPath(literal).drive
            ):
                raise HubError(f"{name} embeds an absolute path")


def _plugins(
    run: Path, raw: dict, target: Path, private: re.Pattern, inputs: dict,
) -> tuple[list[str], dict[str, str]]:
    entries = raw.get("plugins", [])
    if not entries:
        return [], {}
    attempts = sorted((run / "attempts").glob("[0-9][0-9][0-9][0-9].json"))
    if not attempts:
        raise HubError("plugin records are missing from the run's attempts")
    records = [PluginRecord(**value) for value in json_object(attempts[-1])["plugins"]]
    if len(entries) != len(records):
        raise HubError("config.json plugins do not match the recorded plugins")
    dirs: dict[tuple[bool, Path], str] = {}
    paths: list[str] = []
    hashes: dict[str, str] = {}
    for entry, record in zip(entries, records, strict=True):
        module_entry = not entry.endswith(".py")
        if (module_entry and entry != record.module) or (
            not module_entry and (run / entry).resolve() != Path(record.path)
        ):
            raise HubError("config.json plugins do not match the recorded plugins")
        root, main, sources = plugin_bundle_layout(record, module_entry=module_entry)
        kind = "module" if module_entry else "file"
        group = dirs.setdefault((module_entry, root), f"{kind}-{len(dirs):04d}")
        folder = Path("plugins") / group
        main_name = (folder / main.relative_to(root)).as_posix()
        for source in sources:
            name = (folder / source.relative_to(root)).as_posix()
            if not plugin_file(name) or private.search(name):
                raise HubError("a bundled plugin has an unsafe or identifying filename")
            content = source.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if source == main and digest != record.sha256:
                raise HubError(f"{name} changed since the run loaded it")
            if source.is_relative_to(Path(record.path).parent):
                relative = source.relative_to(Path(record.path).parent).as_posix()
                known = inputs.get("code", {}).get(f"{record.module}:{relative}")
                if known and known != digest:
                    raise HubError(f"{name} changed since the run recorded its inputs")
            _check_source(content, name, private)
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            hashes[name] = digest
        if main_name not in hashes:
            raise HubError("a plugin entry has no portable Python source")
        paths.append(main_name)
    return paths, hashes


def _metrics(payload: dict, private: re.Pattern) -> dict:
    return {
        key: value for field in ("last_metrics", "last_val_metrics")
        for key, value in payload.get(field, {}).items()
        if isinstance(key, str) and safe_parts(key) and not private.search(key)
        and type(value) in (int, float) and math.isfinite(value)
    }


def build_bundle(run: Path, payload: dict, target: Path) -> dict[str, Path]:
    raw = json_object(run / CONFIG)
    inputs_path = run / "inputs.json"
    inputs = json_object(inputs_path) if inputs_path.is_file() else {}
    private = _private_text()
    plugins, hashes = _plugins(run, raw, target, private, inputs)
    config = _strip_resolved(raw)
    config["plugins"] = plugins
    for key in ("loggers", "hub"):
        config.get("run", {}).pop(key, None)
    init = config.get("init_from")
    if isinstance(init, dict) and "checkpoint" in init:
        init["checkpoint"] = _portable_path(init["checkpoint"], "inputs/checkpoint.pt", private)
    _data_paths(config.get("data"), "data", private)
    for index, ev in enumerate(config.get("evals", [])):
        _data_paths(ev.get("data"), f"data/evals/{index}", private)
    validate_config(config, set(plugins))
    for field, value in _walk(config):
        if private.search(value) or _CREDENTIAL.search(value):
            raise HubError(f"{field} contains local identifying information or a credential")
    identity = config.get("identity")
    if not isinstance(identity, str) or not _DIGEST.fullmatch(identity):
        raise HubError("config.json is missing the recorded run identity")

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
        "metrics": _metrics(payload, private),
        "files": {name: hashes.get(name) or sha256(path) for name, path in files.items()},
    })
    return {**files, META: target / META}
