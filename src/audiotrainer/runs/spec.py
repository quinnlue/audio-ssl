"""Load and validate whole-run JSON configs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, Field, asdict, dataclass, field, fields, is_dataclass, replace
from difflib import get_close_matches
from itertools import dropwhile
from pathlib import Path, PurePosixPath
from typing import Any, Literal, get_type_hints

from audiossl.config import AudioSSLTrainingConfig, TrainerConfig, load_config, validate_config
from audiossl.config.json_loader import _build_dataclass, _build_value, error_messages
from audiossl.config.run import CheckpointConfig, RunConfig
from audiossl.config.validation_paths import validation_message
from audiossl.data.dataset import validate_audio_teacher
from audiossl.pretrained.registry import get_pretrained_spec, list_pretrained

from audiotrainer.audio_data import LocalAudioSource
from audiotrainer.data import DataSource
from audiotrainer.fingerprint import experiment_payload
from audiotrainer.plugins import DATA_SOURCES, EVALS, Eval, PluginRecord, load_plugins
from audiotrainer.plugins import required_plugin_source

import audiotrainer.synthetic_data  # noqa: F401


_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_TOP_LEVEL_KEYS = frozenset(
    {"name", "train", "data", "evals", "run", "init_from", "devices", "plugins"}
)
_EVAL_JSON_KEYS = frozenset({"type", "name", "every_n_steps", "weights"})
_DATA_CLASS_RESERVED = frozenset({"type"})
_EVAL_CLASS_RESERVED = frozenset({"type", "name", "every_n_steps", "weights"})
_PLACEHOLDER_RUN_DIR = "<run-dir>"


class RunSpecValidationError(Exception):
    """One or more run configs failed validation."""

    def __init__(self, messages: Sequence[str]) -> None:
        self.messages = tuple(messages)
        super().__init__("\n".join(self.messages))


@dataclass(kw_only=True, frozen=True)
class InitFromPretrained:
    pretrained: str


@dataclass(kw_only=True, frozen=True)
class InitFromCheckpoint:
    checkpoint: str
    resolved_checkpoint: str | None = None
    resolved_checkpoint_from: str | None = field(default=None, compare=False)
    source_label: str = field(default="run config", compare=False, repr=False)

    @property
    def path(self) -> Path:
        """Resolve and validate the local path when initial weights are needed."""
        try:
            checkpoint = Path(self.checkpoint).expanduser()
        except RuntimeError as exc:
            raise ValueError(
                f"{self.source_label}: cannot expand init_from.checkpoint={self.checkpoint!r}. "
                "Set init_from.checkpoint to a path with a known home directory, "
                "or use an absolute path."
            ) from exc
        if self.resolved_checkpoint is None:
            return checkpoint

        resolved = Path(self.resolved_checkpoint)
        if not resolved.is_absolute():
            raise ValueError(
                f"{self.source_label}: init_from.resolved_checkpoint={self.resolved_checkpoint!r} "
                "is not an absolute path on this host. Delete init_from.resolved_checkpoint "
                "and set init_from.checkpoint to an existing file."
            )
        if self.checkpoint.startswith("~") and not _checkpoint_path_matches(
            str(checkpoint), self.resolved_checkpoint
        ):
            raise ValueError(
                _checkpoint_mismatch(self.source_label, self.checkpoint, self.resolved_checkpoint)
            )
        return resolved


InitFrom = InitFromPretrained | InitFromCheckpoint


@dataclass(kw_only=True, frozen=True)
class EvalRequest:
    name: str
    eval: Eval
    every_n_steps: int | None = None
    weights: Literal["student", "teacher"] = "student"


@dataclass(kw_only=True, frozen=True)
class RunSpec:
    """Resolved run description after JSON load and validation."""

    name: str
    train: AudioSSLTrainingConfig
    data: DataSource
    evals: tuple[EvalRequest, ...] = ()
    run: Mapping[str, Any]
    init_from: InitFrom | None = None
    devices: int = 1
    plugin_entries: tuple[str, ...] = ()
    plugins: tuple[PluginRecord, ...] = ()

    def run_config(self, run_dir: str | Path) -> RunConfig:
        """Build :class:`RunConfig` with runner-owned paths filled in."""

        return _build_run_config(self.run, os.fspath(run_dir))

    def to_json(self, *, resolved: bool = False) -> dict[str, Any]:
        """Resolved config for ``config.json`` (reloadable from another directory).

        File plugins are written as absolute source paths (normalized at load time).
        With ``resolved``, fill in the operational run and eval defaults too.
        Importable module names are unchanged. Checkpoint paths retain their original
        spelling for identity. Existing resolved locations are preserved. Paths
        relative to the config are recorded as absolute paths alongside the
        spelling they were resolved from. Home-relative paths are expanded during
        initialization.
        """

        return {
            "name": self.name,
            "train": _train_to_mapping(self.train),
            "data": _plugin_instance_to_mapping(self.data),
            "evals": [
                _eval_request_to_mapping(request, resolved=resolved) for request in self.evals
            ],
            "run": _resolved_run(self.run) if resolved else _mapping_to_plain(self.run),
            "init_from": _init_from_to_mapping(self.init_from),
            "devices": self.devices,
            "plugins": list(self.plugin_entries),
        }


def _resolved_run(run_raw: Mapping[str, Any]) -> dict[str, Any]:
    run = _json_config_tree(_build_run_config(run_raw, _PLACEHOLDER_RUN_DIR))
    del run["run_dir"]
    del run["checkpoint"]["save_dir"]
    return run


def run_identity(spec: RunSpec) -> str:
    """SHA-256 hex digest of fields that decide the trained model.

    Uses :func:`~audiotrainer.fingerprint.experiment_payload` for ``train``
    (device placement is excluded). A checkpoint path in ``init_from`` is hashed
    exactly as written in the config.
    """

    body: dict[str, Any] = {
        "train": experiment_payload(spec.train),
        "data": _data_identity_slice(spec.data),
        "init_from": _init_from_identity_slice(spec.init_from),
    }
    if spec.devices > 1:
        body["devices"] = spec.devices
    encoded = json.dumps(
        _json_safe_tree(body), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_run_spec(path: str | Path, *, allow_stored_identity: bool = False) -> RunSpec:
    """Load one run JSON file."""

    config_path = Path(path).expanduser().resolve()
    if config_path.name == "config.json":
        _check_downloaded_run(config_path.parent)
    raw, read_error = _read_json_object(config_path)
    if read_error is not None:
        raise RunSpecValidationError([read_error]) from None
    if allow_stored_identity:
        raw.pop("identity", None)
    return load_run_spec_from_mapping(raw, config_path.parent, source_label=config_path)


def load_run_spec_from_mapping(
    data: Mapping[str, Any],
    config_dir: str | Path,
    *,
    source_label: str | Path | None = None,
    data_must_exist: bool = True,
) -> RunSpec:
    """Load a run spec from parsed JSON (for ``config.json`` in a run folder).

    With ``data_must_exist=False`` local audio splits are not opened here, only
    when something loads them.
    """

    label = Path(source_label) if source_label is not None else Path(config_dir)
    spec, errors = _parse_run_spec(data, label, Path(config_dir), data_must_exist=data_must_exist)
    if errors:
        raise RunSpecValidationError(errors)
    if spec is None:
        raise RunSpecValidationError([f"{label}: run config failed validation"])
    return spec



def _check_downloaded_run(run_dir: Path, *, trust_code: bool = False) -> None:
    if (run_dir / "hub-source.json").is_file():
        from audiotrainer.hub.download import verify_downloaded_run

        try:
            verify_downloaded_run(run_dir.resolve(), trust_code=trust_code)
        except (OSError, ValueError) as exc:
            raise RunSpecValidationError([str(exc)]) from exc


def load_run_spec_from_run_folder(
    run_dir: str | Path, *, trust_code: bool = False,
) -> RunSpec:
    """Load ``config.json`` from a run folder, ignoring the stored identity hash."""

    run_dir = Path(run_dir)
    _check_downloaded_run(run_dir, trust_code=trust_code)
    config_path = run_dir / "config.json"
    raw, read_error = _read_json_object(config_path)
    if read_error is not None:
        raise RunSpecValidationError([read_error]) from None
    payload = dict(raw)
    payload.pop("identity", None)
    # Scoring a run does not need its training data, which may have moved.
    return load_run_spec_from_mapping(
        payload, run_dir, source_label=config_path, data_must_exist=False
    )


def load_run_specs(paths: Sequence[str | Path]) -> list[RunSpec]:
    """Load many JSON files and/or directories of ``*.json`` configs."""

    files, path_errors = _collect_json_paths(paths)
    errors: list[str] = list(path_errors)
    if not files:
        if not errors:
            errors.append("No run config JSON files found")

    specs: list[RunSpec] = []
    names: dict[str, Path] = {}

    for config_path in files:
        raw, read_error = _read_json_object(config_path)
        if read_error is not None:
            errors.append(read_error)
            continue
        spec, file_errors = _parse_run_spec(raw, config_path, config_path.parent)
        if file_errors:
            errors.extend(file_errors)
            continue
        if spec is None:
            continue
        prior = names.get(spec.name)
        if prior is not None:
            errors.append(
                f"{config_path}: duplicate run name {spec.name!r} "
                f"(already used in {prior})"
            )
            continue
        names[spec.name] = config_path
        specs.append(spec)

    if errors:
        raise RunSpecValidationError(errors)
    return specs


# ------------------------------------------------------------------ internals


def _parse_run_spec(
    raw: Mapping[str, Any],
    source_label: Path,
    config_dir: Path,
    *,
    data_must_exist: bool = True,
) -> tuple[RunSpec | None, list[str]]:
    file_label = str(source_label)
    errors: list[str] = []

    if not isinstance(raw, Mapping):
        return None, [f"{file_label}: run config must be a JSON object"]

    errors.extend(_unknown_keys(raw, _TOP_LEVEL_KEYS, file_label, ""))

    evals_raw = _section(raw, "evals", file_label, errors, default=[], expected=list)
    run_raw = _section(raw, "run", file_label, errors, default={}, expected=Mapping)
    init_from_raw = _section(
        raw,
        "init_from",
        file_label,
        errors,
        default=None,
        expected=(Mapping, type(None)),
        allow_null=True,
    )
    devices_raw = raw["devices"] if "devices" in raw else 1
    plugins_raw = _section(raw, "plugins", file_label, errors, default=[], expected=list)

    if "name" in raw:
        errors.extend(_validate_name_field(raw["name"], file_label, "name"))
    if isinstance(run_raw, Mapping):
        errors.extend(_validate_run_section(run_raw, file_label))
    if init_from_raw is not _UNSET:
        errors.extend(_validate_init_from(init_from_raw, file_label))
    errors.extend(_validate_devices(devices_raw, file_label))
    plugin_entries: tuple[str, ...] = ()
    if isinstance(plugins_raw, list):
        plugin_entries = _normalize_plugin_entries(
            plugins_raw, config_dir, file_label, errors
        )
    plugin_records: tuple[PluginRecord, ...] = ()
    if (
        isinstance(plugins_raw, list)
        and plugin_entries
        and len(plugin_entries) == len(plugins_raw)
    ):
        try:
            plugin_records = tuple(load_plugins(list(plugin_entries), config_dir))
        except Exception as exc:  # noqa: BLE001
            errors.append(_format_import_error(
                f"{file_label}: plugins={plugins_raw!r}", exc
            ))

    for required, expected in (
        ("name", f"a string matching {_NAME_PATTERN.pattern!r}"),
        ("train", "a JSON object with model, objective and trainer"),
        ("data", f"a JSON object with type in {sorted(DATA_SOURCES)}"),
    ):
        if required not in raw:
            errors.append(
                f"{file_label}: missing required field {required!r}, got <missing>; expected {expected}"
            )

    if isinstance(evals_raw, list):
        errors.extend(_validate_evals_json(evals_raw, file_label))

    train: AudioSSLTrainingConfig | None = None
    if "train" in raw:
        if not isinstance(raw["train"], Mapping):
            errors.append(f"{file_label}: train must be a mapping, got {raw['train']!r}")
        else:
            try:
                train = load_config(raw["train"], strict_scalars=True, field_path="train")
            except Exception as exc:  # noqa: BLE001
                errors.extend(f"{file_label}: {msg}" for msg in error_messages(exc))

    data: DataSource | None = None
    if "data" in raw:
        data = _build_plugin(
            DATA_SOURCES,
            raw["data"],
            file_label,
            "data",
            errors,
            plugin_records,
        )

    evals: list[EvalRequest] = []
    checked_evals: list[tuple[int, EvalRequest]] = []
    if isinstance(evals_raw, list):
        for index, item in enumerate(evals_raw):
            request = _build_eval_request(
                item, file_label, f"evals[{index}]", errors, plugin_records
            )
            if request is not None:
                evals.append(request)
                checked_evals.append((index, request))

    devices = (
        devices_raw
        if isinstance(devices_raw, int) and not isinstance(devices_raw, bool)
        else 1
    )

    if isinstance(run_raw, Mapping):
        try:
            run = _build_run_config(run_raw, _PLACEHOLDER_RUN_DIR)
        except Exception as exc:  # noqa: BLE001
            errors.extend(f"{file_label}: {msg}" for msg in error_messages(exc))
        else:
            try:
                validate_config(run)
            except (TypeError, ValueError) as exc:
                errors.append(f"{file_label}: {validation_message(run, 'run', exc)}")

    processor = None if train is None else train.model.processor
    for index, request in checked_evals:
        _check_eval(
            request.eval, file_label, f"evals[{index}]", errors, plugin_records,
            config_dir, processor, must_exist=data_must_exist,
        )

    def check_data() -> None:
        local = isinstance(data, LocalAudioSource)
        if local:
            data.prepare(config_dir, processor)
            if train is not None:
                validate_audio_teacher(train.objective, data.sample_rate)
        if data_must_exist or not local:
            _call_validate(data)
            if local and train is not None:
                data.check_objective(train.objective)

    if data is not None:
        _validate_plugin(data, file_label, "data", errors, check_data, source_path="data")

    if train is not None and getattr(data, "requires_max_steps", False):
        if train.trainer.loop.max_steps is None:
            errors.append(
                f"{file_label}: train.trainer.loop.max_steps=None, but data.type="
                f"{data.type_name!r} needs it set to a positive integer: it fixes the index length"
            )

    if errors:
        return None, errors
    if train is None or data is None:
        return None, [f"{file_label}: run config failed validation"]

    name = raw["name"]
    assert isinstance(name, str)

    return (
        RunSpec(
            name=name,
            train=train,
            data=data,
            evals=tuple(evals),
            run=dict(run_raw) if isinstance(run_raw, Mapping) else {},
            init_from=_init_from_from_mapping(init_from_raw, config_dir, file_label),
            devices=devices,
            plugin_entries=plugin_entries,
            plugins=plugin_records,
        ),
        [],
    )


_UNSET = object()


def _section(
    raw: Mapping[str, Any],
    key: str,
    file_label: str,
    errors: list[str],
    *,
    default: Any,
    expected: type | tuple[type, ...],
    allow_null: bool = False,
) -> Any:
    if key not in raw:
        return default
    value = raw[key]
    if value is None and allow_null:
        return None
    if not isinstance(value, expected):
        type_names = (
            expected.__name__
            if isinstance(expected, type)
            else " or ".join("null" if t is type(None) else t.__name__ for t in expected)
        )
        errors.append(f"{file_label}: {key} must be {type_names}, got {value!r}")
        return _UNSET
    return value


def _build_run_config(run_raw: Mapping[str, Any], run_dir: str) -> RunConfig:
    run_dir = os.fspath(run_dir)
    save_dir = f"{run_dir.rstrip('/')}/checkpoints"
    raw_run = dict(run_raw)
    checkpoint = raw_run.get("checkpoint")
    if checkpoint is None:
        checkpoint = {}
    if isinstance(checkpoint, Mapping):
        checkpoint = dict(checkpoint, save_dir=save_dir)
    raw_run["checkpoint"] = checkpoint
    raw_run["run_dir"] = run_dir
    return _build_dataclass(RunConfig, raw_run, "run", strict_scalars=True)


def _call_validate(instance: Any) -> None:
    validate = getattr(instance, "validate", None)
    if callable(validate):
        validate()


def _check_eval(
    instance: Eval,
    file_label: str,
    path: str,
    errors: list[str],
    plugin_records: tuple[PluginRecord, ...],
    config_dir: Path,
    processor: object | None = None,
    *,
    must_exist: bool = True,
) -> None:
    _validate_plugin(instance, file_label, path, errors, lambda: _call_validate(instance))
    if not getattr(instance, "resolve_data", False) or instance.data is None:
        return

    data = _build_plugin(
        DATA_SOURCES, instance.data, file_label, f"{path}.data", errors, plugin_records
    )
    if data is None:
        return

    def check_data() -> None:
        local = isinstance(data, LocalAudioSource)
        if local:
            data.prepare(config_dir, processor)
        if must_exist or not local:
            _call_validate(data)
        if local:
            resolved = {name: getattr(data, name) for name in sorted(data.operational_fields)}
            instance.data.update({key: value for key, value in resolved.items() if value})

    _validate_plugin(data, file_label, f"{path}.data", errors, check_data, source_path="data")


def _validate_plugin(
    instance: Any,
    file_label: str,
    path: str,
    errors: list[str],
    check: Callable[[], None],
    *,
    source_path: str | None = None,
) -> None:
    try:
        check()
    except Exception as exc:  # noqa: BLE001
        owner = source_path or instance.type_name
        for message in error_messages(exc):
            # Builders and local audio validators already identify the input field.
            prefix = "Unknown field " if message.startswith("Unknown field ") else ""
            field_message = message.removeprefix(prefix)
            if field_message.startswith(f"{owner}.") or field_message.startswith(f"{owner}="):
                message = f"{prefix}{path}{field_message[len(owner):]}"
            elif not field_message.startswith(f"{path}."):
                message = validation_message(instance, path, exc)
            errors.append(f"{file_label}: {message}")


def _unknown_keys(
    data: Mapping[str, Any],
    allowed: frozenset[str],
    file_label: str,
    path: str,
) -> list[str]:
    messages: list[str] = []
    for key in sorted(set(data) - allowed):
        field_path = f"{path}.{key}" if path else key
        suggestion = _suggest_key(key, allowed)
        hint = f"; did you mean {suggestion!r}?" if suggestion else ""
        messages.append(
            f"{file_label}: unknown field {field_path}={data[key]!r}; "
            f"allowed fields: {sorted(allowed)}{hint}"
        )
    return messages


def _suggest_key(key: str, allowed: frozenset[str]) -> str | None:
    matches = get_close_matches(key, sorted(allowed), n=1, cutoff=0.6)
    return matches[0] if matches else None


def _validate_name_field(value: Any, file_label: str, field: str) -> list[str]:
    if not isinstance(value, str):
        return [f"{file_label}: {field} must be str, got {type(value).__name__} ({value!r})"]
    if not _NAME_PATTERN.fullmatch(value):
        return [
            f"{file_label}: {field} must match {_NAME_PATTERN.pattern!r}, got {value!r}"
        ]
    return []


def _validate_run_section(run: Mapping[str, Any], file_label: str) -> list[str]:
    errors: list[str] = []
    if "run_dir" in run:
        errors.append(f"{file_label}: run.run_dir={run['run_dir']!r} is owned by the runner; remove it")
    checkpoint = run.get("checkpoint")
    if isinstance(checkpoint, Mapping):
        if "save_dir" in checkpoint:
            errors.append(
                f"{file_label}: run.checkpoint.save_dir={checkpoint['save_dir']!r} is owned by the runner; remove it"
            )
        if (
            "save_every_n_epochs" in checkpoint
            and "save_every_n_steps" in checkpoint
            and checkpoint.get("save_every_n_epochs") is None
            and checkpoint.get("save_every_n_steps") is None
        ):
            errors.append(f"{file_label}: run.checkpoint cannot disable checkpointing; "
                "save_every_n_epochs and save_every_n_steps are both null; "
                "set at least one to a positive integer")
    return errors


def _validate_init_from(value: Any, file_label: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, Mapping):
        return [f"{file_label}: init_from must be a mapping or null, got {value!r}"]
    keys = set(value)
    allowed = frozenset({
        "pretrained", "checkpoint", "resolved_checkpoint", "resolved_checkpoint_from",
    })
    if keys - allowed:
        return _unknown_keys(value, allowed, file_label, "init_from")
    has_pretrained = "pretrained" in value
    has_checkpoint = "checkpoint" in value
    if has_pretrained == has_checkpoint:
        return [
            f"{file_label}: init_from must set exactly one of pretrained and checkpoint, got {value!r}"
        ]
    for key in ("resolved_checkpoint", "resolved_checkpoint_from"):
        if key in value and not has_checkpoint:
            return [
                f"{file_label}: init_from.{key}={value[key]!r} requires init_from.checkpoint"
            ]
    if has_pretrained:
        name = value["pretrained"]
        try:
            get_pretrained_spec(name)
        except (KeyError, TypeError, ValueError):
            return [
                f"{file_label}: init_from.pretrained={name!r} must name one of "
                f"{sorted(list_pretrained())}"
            ]
    if has_checkpoint:
        checkpoint = value["checkpoint"]
        if not isinstance(checkpoint, str):
            return [
                f"{file_label}: init_from.checkpoint must be str, got {checkpoint!r}"
            ]
        if "resolved_checkpoint" in value:
            resolved = value["resolved_checkpoint"]
            if not isinstance(resolved, str) or not resolved:
                return [
                    f"{file_label}: init_from.resolved_checkpoint must be a non-empty string, "
                    f"got {resolved!r}"
                ]
            # Older configs only have the path suffix available for comparison.
            resolved_from = value.get("resolved_checkpoint_from", checkpoint)
            if not isinstance(resolved_from, str):
                return [
                    f"{file_label}: init_from.resolved_checkpoint_from must be str, "
                    f"got {resolved_from!r}"
                ]
            if checkpoint != resolved_from or not _checkpoint_path_matches(checkpoint, resolved):
                return [_checkpoint_mismatch(file_label, checkpoint, resolved)]
    return []


def _checkpoint_parts(path: str) -> tuple[str, ...]:
    normalized = os.path.normpath(path.replace("\\", "/")).replace("\\", "/")
    return PurePosixPath(normalized).parts


def _checkpoint_path_matches(checkpoint: str, resolved: str) -> bool:
    if checkpoint.startswith("~"):
        # Check the suffix below the home directory without looking up a local user.
        checkpoint = checkpoint.replace("\\", "/").partition("/")[2]
    suffix = tuple(dropwhile(lambda part: part == "..", _checkpoint_parts(checkpoint)))
    return not suffix or _checkpoint_parts(resolved)[-len(suffix):] == suffix


def _checkpoint_mismatch(file_label: str, checkpoint: str, resolved: str) -> str:
    return (
        f"{file_label}: init_from.resolved_checkpoint={resolved!r} does not match "
        f"init_from.checkpoint={checkpoint!r}. To resolve init_from.checkpoint again, "
        "delete init_from.resolved_checkpoint."
    )


def _init_from_from_mapping(
    value: Any, config_dir: Path, file_label: str
) -> InitFrom | None:
    if value is None or value is _UNSET:
        return None
    if not isinstance(value, Mapping):
        return None
    if "pretrained" in value:
        return InitFromPretrained(pretrained=value["pretrained"])
    if "checkpoint" in value:
        checkpoint = value["checkpoint"]
        resolved = value.get("resolved_checkpoint")
        resolved_from = value.get("resolved_checkpoint_from") if resolved is not None else None
        if resolved is None and not checkpoint.startswith("~"):
            absolute = str((config_dir / checkpoint).absolute())
            if absolute != checkpoint:
                resolved = absolute
                resolved_from = checkpoint
        return InitFromCheckpoint(
            checkpoint=checkpoint,
            resolved_checkpoint=resolved,
            resolved_checkpoint_from=resolved_from,
            source_label=file_label,
        )
    return None


def _validate_devices(value: Any, file_label: str) -> list[str]:
    if isinstance(value, bool) or not isinstance(value, int):
        return [f"{file_label}: devices must be int, got {type(value).__name__} ({value!r})"]
    if value < 1:
        return [f"{file_label}: devices must be >= 1, got {value}"]
    return []


def build_eval_requests(
    entries: Sequence[Mapping[str, Any]],
    file_label: str,
    plugin_records: tuple[PluginRecord, ...],
    *,
    base_dir: str | Path = "/",
) -> list[EvalRequest]:
    """Build and validate eval entries outside a run config, or raise every error at once."""

    errors = _validate_evals_json(list(entries), file_label)
    requests = []
    for entry in entries:
        request = _build_eval_request(entry, file_label, "eval", errors, plugin_records)
        if request is None:
            continue
        requests.append(request)
        _check_eval(
            request.eval, file_label, request.eval.type_name, errors, plugin_records, Path(base_dir)
        )
    if errors:
        raise RunSpecValidationError(errors)
    return requests


def eval_entry(request: EvalRequest) -> dict[str, Any]:
    """The JSON entry that builds ``request`` again."""

    return _eval_request_to_mapping(request, resolved=False)


def with_device(train: AudioSSLTrainingConfig, device: Any) -> AudioSSLTrainingConfig:
    """Return ``train`` with its model placed on ``device``."""

    runtime = replace(train.model.runtime, device=str(device))
    return replace(train, model=replace(train.model, runtime=runtime))


def _validate_evals_json(evals: list[Any], file_label: str) -> list[str]:
    errors: list[str] = []
    names: set[str] = set()
    for index, item in enumerate(evals):
        prefix = f"evals[{index}]"
        if not isinstance(item, Mapping):
            continue  # _build_eval_request reports the object error.
        type_name = item.get("type")
        if not isinstance(type_name, str):
            continue  # _build_eval_request reports the type error.
        name = item.get("name", type_name)
        name_errors = _validate_name_field(name, file_label, f"{prefix}.name")
        errors.extend(name_errors)
        if not name_errors and isinstance(name, str):
            if name in names:
                errors.append(f"{file_label}: {prefix}.name={name!r} is a duplicate; choose a unique name")
            names.add(name)
        weights = item.get("weights", "student")
        if weights not in ("student", "teacher"):
            errors.append(
                f"{file_label}: {prefix}.weights must be 'student' or 'teacher', got {weights!r}"
            )
        every = item.get("every_n_steps")
        if every is not None:
            if isinstance(every, bool) or not isinstance(every, int):
                errors.append(
                    f"{file_label}: {prefix}.every_n_steps must be int or null, got {every!r}"
                )
            elif every < 1:
                errors.append(
                    f"{file_label}: {prefix}.every_n_steps must be >= 1, got {every}"
                )
    return errors


def _build_eval_request(
    item: Any,
    file_label: str,
    field_prefix: str,
    errors: list[str],
    plugin_records: tuple[PluginRecord, ...],
) -> EvalRequest | None:
    if not isinstance(item, Mapping):
        errors.append(f"{file_label}: {field_prefix} must be a mapping, got {item!r}")
        return None
    type_name = item.get("type")
    plugin_payload = {
        key: value for key, value in item.items() if key not in _EVAL_JSON_KEYS
    }
    if "type" in item:
        plugin_payload["type"] = type_name
    eval_instance = _build_plugin(
        EVALS,
        plugin_payload,
        file_label,
        field_prefix,
        errors,
        plugin_records,
    )
    if eval_instance is None:
        return None
    name = item.get("name", type_name)
    return EvalRequest(
        name=name,
        eval=eval_instance,
        every_n_steps=item.get("every_n_steps"),
        weights=item.get("weights", "student"),
    )


def _build_plugin(
    registry: Any,
    payload: Any,
    file_label: str,
    field_prefix: str,
    errors: list[str],
    plugin_records: tuple[PluginRecord, ...],
) -> Any | None:
    if not isinstance(payload, Mapping):
        errors.append(f"{file_label}: {field_prefix} must be a mapping, got {payload!r}")
        return None

    type_name = payload.get("type")
    if not isinstance(type_name, str):
        got = repr(type_name) if "type" in payload else "<missing>"
        errors.append(
            f"{file_label}: {field_prefix}.type must be one of {sorted(registry)}, got {got}"
        )
        return None

    try:
        cls = registry[type_name]
    except KeyError:
        available = sorted(registry)
        errors.append(
            f"{file_label}: {field_prefix}.type={type_name!r} is not registered; "
            f"available: {available}"
        )
        return None

    missing_plugin = required_plugin_source(cls, plugin_records)
    if missing_plugin is not None:
        errors.append(
            f"{file_label}: {field_prefix}.type={type_name!r} requires "
            f"{missing_plugin!r} in plugins"
        )
        return None

    reserved = _DATA_CLASS_RESERVED if registry is DATA_SOURCES else _EVAL_CLASS_RESERVED
    for field in fields(cls):
        if field.name in reserved:
            errors.append(
                f"{file_label}: {cls.__name__} must not declare reserved field "
                f"{field.name!r}"
            )

    constructor_fields = frozenset(field.name for field in fields(cls) if field.init)
    allowed = constructor_fields | reserved
    errors.extend(_unknown_keys(payload, allowed, file_label, field_prefix))
    build_payload = {k: v for k, v in payload.items() if k in constructor_fields}
    try:
        return _build_dataclass(
            cls,
            build_payload,
            field_prefix,
            strict_scalars=True,
        )
    except Exception as exc:  # noqa: BLE001
        errors.extend(f"{file_label}: {msg}" for msg in error_messages(exc))
        return None



def _read_json_object(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        payload = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return None, f"{path}: {exc}"
    except OSError as exc:
        return None, f"{path}: {exc}"
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        return None, f"{path}: {exc}"
    if not isinstance(data, dict):
        return None, f"{path}: run config must be a JSON object, got {data!r}"
    return data, None


def _format_import_error(file_label: str, exc: BaseException) -> str:
    message = f"{file_label}: {exc}"
    cause = exc.__cause__
    if cause is not None:
        message += "\n" + "".join(traceback.format_exception(cause, limit=-2)).rstrip()
    return message


def _normalize_plugin_entries(
    entries: list[Any],
    config_dir: Path,
    file_label: str,
    errors: list[str],
) -> tuple[str, ...]:
    normalized: list[str] = []
    base = config_dir.resolve()
    for index, entry in enumerate(entries):
        if not isinstance(entry, str):
            errors.append(
                f"{file_label}: plugins[{index}] must be str, got {entry!r}"
            )
            continue
        if entry.endswith(".py"):
            normalized.append(str((base / entry).resolve()))
        else:
            normalized.append(entry)
    return tuple(normalized)


def _json_safe_tree(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return _json_safe_tree(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _json_safe_tree(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_json_safe_tree(v) for v in value]
    if isinstance(value, float):
        return float(value)
    return value


def _collect_json_paths(
    paths: Sequence[str | Path],
) -> tuple[list[Path], list[str]]:
    collected: list[Path] = []
    errors: list[str] = []
    for entry in paths:
        path = Path(entry).expanduser()
        if path.is_dir():
            json_files = sorted(path.glob("*.json"))
            if not json_files:
                errors.append(f"{path}: folder contains no *.json run configs")
            else:
                collected.extend(json_files)
        elif path.is_file():
            collected.append(path)
        else:
            errors.append(f"{path}: not a file or directory")
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in collected:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique, errors


def _data_identity_slice(data: DataSource) -> dict[str, Any]:
    cls = type(data)
    type_name = getattr(cls, "type_name", None)
    operational: frozenset[str] = getattr(cls, "operational_fields", frozenset())
    slice_data: dict[str, Any] = {"type": type_name}
    if not is_dataclass(data):
        return slice_data
    for field in fields(cls):
        if field.name in operational:
            continue
        if field.name in getattr(cls, "identity_omit_empty", ()) and not getattr(data, field.name):
            continue
        slice_data[field.name] = _json_safe_tree(getattr(data, field.name))
    return slice_data


def _init_from_identity_slice(init_from: InitFrom | None) -> Any:
    if init_from is None:
        return None
    if isinstance(init_from, InitFromPretrained):
        return {"pretrained": init_from.pretrained}
    return {"checkpoint": init_from.checkpoint}


def _init_from_to_mapping(init_from: InitFrom | None) -> Any:
    payload = _init_from_identity_slice(init_from)
    if isinstance(init_from, InitFromCheckpoint):
        resolved = init_from.resolved_checkpoint
        resolved_from = init_from.resolved_checkpoint_from
        if resolved is None and not init_from.checkpoint.startswith("~"):
            absolute = str(Path(init_from.checkpoint).absolute())
            if absolute != init_from.checkpoint:
                resolved = absolute
                resolved_from = init_from.checkpoint
        if resolved is not None:
            payload["resolved_checkpoint"] = resolved
            if resolved_from is not None:
                payload["resolved_checkpoint_from"] = resolved_from
    return payload


def _train_to_mapping(config: AudioSSLTrainingConfig) -> dict[str, Any]:
    return _json_config_tree(config)


def _plugin_instance_to_mapping(instance: Any) -> dict[str, Any]:
    if not is_dataclass(instance):
        raise TypeError(f"expected dataclass plugin instance, got {type(instance).__name__}")
    data = _json_config_tree(instance)
    cls = type(instance)
    data["type"] = getattr(cls, "type_name")
    return data


def _json_config_tree(value: Any) -> Any:
    """Encode only constructor inputs and preserve identity-bearing defaults."""
    if is_dataclass(value):
        hints = get_type_hints(type(value))
        result = {}
        for field in fields(value):
            if not field.init:
                continue
            item = getattr(value, field.name)
            if not _needs_implicit_default(field, hints[field.name], item):
                result[field.name] = _json_config_tree(item)
        return result
    if isinstance(value, Mapping):
        return {str(key): _json_config_tree(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_json_config_tree(item) for item in value]
    return _json_safe_tree(value)


def _needs_implicit_default(field: Field, annotation: Any, value: Any) -> bool:
    # Explicit JSON values undergo scalar conversion. Omission is the only way
    # to reproduce some defaults, such as the integer in a float-typed field.
    if is_dataclass(value) or (field.default is MISSING and field.default_factory is MISSING):
        return False
    encoded = json.dumps(_json_safe_tree(value), sort_keys=True)
    try:
        converted = _build_value(annotation, value, field.name, strict_scalars=True)
    except (TypeError, ValueError):
        pass
    else:
        if json.dumps(_json_safe_tree(converted), sort_keys=True) == encoded:
            return False
    default = field.default_factory() if field.default is MISSING else field.default
    return json.dumps(_json_safe_tree(default), sort_keys=True) == encoded


def resolved_eval_params(type_name: str, params: dict[str, Any]) -> dict[str, Any]:
    """Fill in the dataclass defaults inside built-in evals' JSON mappings."""
    if type_name not in {"sft", "linear_probe"}:
        return params

    resolved = dict(params)
    if type_name == "sft":
        trainer = _build_dataclass(TrainerConfig, params["trainer"], "trainer", strict_scalars=True)
        resolved["trainer"] = _json_config_tree(trainer)

    payload = params.get("data")
    if payload is not None:
        source_cls = DATA_SOURCES[payload["type"]]
        fields = {key: value for key, value in payload.items() if key != "type"}
        data = _build_dataclass(source_cls, fields, "data", strict_scalars=True)
        resolved["data"] = _plugin_instance_to_mapping(data)
    return resolved


def _eval_request_to_mapping(request: EvalRequest, *, resolved: bool) -> dict[str, Any]:
    mapping = _plugin_instance_to_mapping(request.eval)
    if resolved:
        mapping = resolved_eval_params(mapping["type"], mapping)
    mapping["name"] = request.name
    if resolved or request.every_n_steps is not None:
        mapping["every_n_steps"] = request.every_n_steps
    if resolved or request.weights != "student":
        mapping["weights"] = request.weights
    return mapping


def _mapping_to_plain(value: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(value))


__all__ = [
    "EvalRequest",
    "InitFrom",
    "InitFromCheckpoint",
    "InitFromPretrained",
    "RunSpec",
    "RunSpecValidationError",
    "build_eval_requests",
    "eval_entry",
    "load_run_spec",
    "load_run_spec_from_mapping",
    "load_run_spec_from_run_folder",
    "load_run_specs",
    "resolved_eval_params",
    "run_identity",
    "with_device",
]

import audiotrainer.evals.linear_probe  # noqa: E402,F401 — register built-in evals
import audiotrainer.evals.sft  # noqa: E402,F401
