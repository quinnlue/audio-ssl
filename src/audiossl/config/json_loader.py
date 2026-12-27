"""JSON loading helpers for :class:`~audiossl.config.AudioSSLTrainingConfig`."""

from __future__ import annotations

import json
import typing
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import MISSING, fields, is_dataclass
from difflib import get_close_matches
from pathlib import Path
from types import NoneType, UnionType
from typing import Any, Literal, cast, get_args, get_origin, get_type_hints

from .config import AudioSSLTrainingConfig
from .registry import config_choices
from .validate_config import validate_config
from .validation_paths import validation_message


def load_config(
    src: Any,
    validate: bool = True,
    *,
    strict_scalars: bool = False,
    field_path: str = "AudioSSLTrainingConfig",
) -> AudioSSLTrainingConfig:
    """Load an :class:`AudioSSLTrainingConfig` from JSON-like input.

    ``src`` may be a mapping, a JSON string/bytes payload, a path to a JSON
    file, a file-like object with ``read()``, or an existing
    ``AudioSSLTrainingConfig`` instance. Use ``field_path`` when the training
    config is nested in a larger config file.
    """
    source = _source_label(src)
    try:
        if isinstance(src, AudioSSLTrainingConfig):
            config = src
        else:
            config = _build_dataclass(
                AudioSSLTrainingConfig,
                _load_data(src),
                field_path,
                strict_scalars=strict_scalars,
            )
    except (TypeError, ValueError, OSError) as exc:
        if source is None:
            raise
        if isinstance(exc, _ConfigErrors):
            raise _ConfigErrors(f"{source}: {msg}" for msg in exc.messages) from exc
        if isinstance(exc, json.JSONDecodeError):
            raise ValueError(f"{source}: {exc}") from exc
        raise type(exc)(f"{source}: {exc}") from exc

    if validate:
        try:
            validate_config(config)
        except (TypeError, ValueError) as exc:
            if source is None and field_path == "AudioSSLTrainingConfig":
                raise
            message = validation_message(config, field_path, exc)
            raise type(exc)(f"{source}: {message}" if source else message) from exc
    return config


def _source_label(src: Any) -> str | None:
    if isinstance(src, Path):
        return str(src)
    if hasattr(src, "read"):
        name = getattr(src, "name", None)
        return str(name) if name is not None else None
    if isinstance(src, str):
        try:
            if Path(src).is_file():
                return src
        except OSError:
            pass
    return None


class _ConfigErrors(TypeError):
    def __init__(self, messages: Iterator[str] | list[str]):
        self.messages = tuple(messages)
        super().__init__("\n".join(self.messages))


def error_messages(exc: Exception) -> tuple[str, ...]:
    if isinstance(exc, _ConfigErrors):
        return exc.messages
    return (str(exc),)


class _BuildErrors:
    """Collect independent input errors without constructing incomplete configs."""

    def __init__(self) -> None:
        self.errors: list[TypeError | ValueError] = []

    @contextmanager
    def capture(self) -> Iterator[None]:
        try:
            yield
        except (TypeError, ValueError) as exc:
            self.errors.append(exc)

    def raise_if_any(self) -> None:
        if len(self.errors) == 1:
            raise self.errors[0]
        if self.errors:
            raise _ConfigErrors([msg for exc in self.errors for msg in error_messages(exc)])


def _load_data(src: Any) -> Any:
    if isinstance(src, Mapping):
        return dict(src)

    if hasattr(src, "read"):
        return _loads(src.read())

    if isinstance(src, Path):
        return _loads(src.read_text(encoding="utf-8"))

    if isinstance(src, str):
        path = Path(src)
        try:
            if path.exists():
                return _loads(path.read_text(encoding="utf-8"))
        except OSError:
            pass
        return _loads(src)

    if isinstance(src, bytes | bytearray):
        return _loads(bytes(src).decode("utf-8"))

    raise TypeError(
        "load_config expected mapping, JSON string/bytes, path, file-like object, "
        f"or AudioSSLTrainingConfig, got {type(src).__name__}"
    )


def _loads(payload: str | bytes) -> Any:
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")
    return json.loads(payload)


def _build_value(
    annotation: Any,
    value: Any,
    path: str,
    *,
    strict_scalars: bool = False,
) -> Any:
    if annotation is Any:
        return value

    origin = get_origin(annotation)

    if origin is Literal:
        allowed = get_args(annotation)
        matches = value in allowed
        if strict_scalars:
            matches = any(type(value) is type(item) and value == item for item in allowed)
        if not matches:
            raise ValueError(f"{path} must be one of {allowed!r}, got {value!r}")
        return value

    if _is_union(annotation):
        return _build_union(annotation, value, path, strict_scalars=strict_scalars)

    if is_dataclass(annotation):
        cls = cast(type, annotation)
        if isinstance(value, Mapping) and "type" in value:
            choices = config_discriminators(annotation)
            if choices:
                cls = _discriminated_class(choices, value["type"], path)
        return _build_dataclass(cls, value, path, strict_scalars=strict_scalars)

    if origin is tuple or (strict_scalars and annotation is tuple):
        return _build_tuple(annotation, value, path, strict_scalars=strict_scalars)

    if origin is list or (strict_scalars and annotation is list):
        (item_type,) = get_args(annotation) or (Any,)
        if not isinstance(value, list):
            raise TypeError(f"{path} must be list, got {value!r}")
        return _build_sequence(value, (item_type for _ in value), path, strict_scalars)

    if origin is dict or (strict_scalars and annotation is dict):
        key_type, value_type = get_args(annotation) or (Any, Any)
        if not isinstance(value, Mapping):
            raise TypeError(f"{path} must be mapping, got {value!r}")
        result = {}
        errors = _BuildErrors()
        for key, item in value.items():
            with errors.capture():
                parsed_key = _build_value(
                    key_type, key, f"{path}.<key>", strict_scalars=strict_scalars
                )
                result[parsed_key] = _build_value(
                    value_type, item, f"{path}.{key}", strict_scalars=strict_scalars
                )
        errors.raise_if_any()
        return result

    if strict_scalars:
        _check_strict_scalar(annotation, value, path)
        if annotation is float:
            return float(value)
        if annotation is Path:
            if isinstance(value, str | Path):
                return Path(value)
            raise TypeError(f"{path} must be a path string, got {value!r}")

    return value


def _check_strict_scalar(annotation: Any, value: Any, path: str) -> None:
    """Reject JSON values whose runtime type does not match a plain scalar annotation."""

    if annotation is bool:
        if not isinstance(value, bool):
            raise TypeError(
                f"{path} must be bool, got {type(value).__name__} ({value!r})"
            )
        return

    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"{path} must be int, got {type(value).__name__} ({value!r})"
            )
        return

    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(
                f"{path} must be float, got {type(value).__name__} ({value!r})"
            )
        return

    if annotation is str:
        if not isinstance(value, str):
            raise TypeError(
                f"{path} must be str, got {type(value).__name__} ({value!r})"
            )
        return


def _build_dataclass(cls: type, data: Any, path: str, *, strict_scalars: bool = False) -> Any:
    if isinstance(data, cls):
        return data
    if not isinstance(data, Mapping):
        raise TypeError(f"{path} must be mapping, got {data!r}")

    errors = _BuildErrors()
    constructor_fields = [field for field in fields(cls) if field.init]
    field_names = {field.name for field in constructor_fields}
    for extra in sorted(set(data) - field_names, key=str):
        matches = get_close_matches(str(extra), sorted(field_names), n=1, cutoff=0.6)
        hint = f"; did you mean {matches[0]!r}?" if strict_scalars and matches else ""
        errors.errors.append(TypeError(
            f"Unknown field {path}.{extra}={data[extra]!r}; "
            f"allowed fields: {sorted(field_names)}{hint}"
        ))

    hints = get_type_hints(cls)
    kwargs = {}
    for field in constructor_fields:
        field_path = f"{path}.{field.name}"
        annotation = hints[field.name]
        if field.name not in data:
            if field.default is MISSING and field.default_factory is MISSING:
                errors.errors.append(TypeError(
                    f"{field_path} is required, got <missing>; expected {annotation_label(annotation)}"
                ))
            continue
        with errors.capture():
            kwargs[field.name] = _build_value(
                annotation, data[field.name], field_path, strict_scalars=strict_scalars
            )
    errors.raise_if_any()
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"{path}={dict(data)!r}: {exc}") from exc


def annotation_label(annotation: Any) -> str:
    """Describe an annotation and its accepted JSON literals for diagnostics."""
    if annotation is NoneType:
        return "null"
    args = get_args(annotation)
    if get_origin(annotation) is Literal:
        return "one of " + repr(list(args))
    if _is_union(annotation):
        classes = tuple(arg for arg in args if is_dataclass(arg))
        choices = config_discriminators(annotation)
        if classes and choices:
            label = f"an object with type in {sorted(choices, key=str)}"
            return label + " or null" if NoneType in args else label
        return " or ".join(map(annotation_label, args))
    return getattr(annotation, "__name__", str(annotation)) if not args else str(annotation)


def _build_union(
    annotation: Any,
    value: Any,
    path: str,
    *,
    strict_scalars: bool = False,
) -> Any:
    args = get_args(annotation)
    if value is None and NoneType in args:
        return None

    non_none_args = tuple(arg for arg in args if arg is not NoneType)
    dataclass_args = tuple(
        cast(type, arg) for arg in non_none_args if is_dataclass(arg)
    )
    if dataclass_args:
        if isinstance(value, tuple(dataclass_args)):
            return value
        if not isinstance(value, Mapping):
            raise TypeError(f"{path} must be {annotation_label(annotation)}, got {value!r}")
        choices = config_discriminators(annotation)
        if len(dataclass_args) == 1 and not choices:
            return _build_dataclass(
                dataclass_args[0], value, path, strict_scalars=strict_scalars
            )
        if "type" not in value:
            raise ValueError(
                f"{path}.type is required, got <missing>; expected one of {sorted(choices, key=str)}"
            )
        candidate = _discriminated_class(choices, value["type"], path)
        return _build_dataclass(candidate, value, path, strict_scalars=strict_scalars)

    last_error: Exception | None = None
    for candidate in non_none_args:
        try:
            return _build_value(candidate, value, path, strict_scalars=strict_scalars)
        except (TypeError, ValueError) as exc:
            last_error = exc
    if last_error is not None:
        if len(non_none_args) == 1:
            raise last_error
        raise ValueError(
            f"{path} must be {annotation_label(annotation)}, got {value!r}"
        ) from last_error
    return value


def config_discriminators(annotation: Any) -> dict[Any, type]:
    """Return the registered and built-in discriminators the loader accepts."""
    if is_dataclass(annotation):
        return config_choices((annotation,), exact_categories=True)
    if _is_union(annotation):
        candidates = tuple(arg for arg in get_args(annotation) if is_dataclass(arg))
        return config_choices(candidates)
    return {}


def requires_discriminator(annotation: Any, cls: type) -> bool:
    """A variant requires a type when it cannot be inferred from the field."""
    return cls is not annotation and bool(config_discriminators(annotation))


def _discriminated_class(choices: dict[Any, type], value: Any, path: str) -> type:
    try:
        return choices[value]
    except (KeyError, TypeError):
        raise ValueError(
            f"{path}.type={value!r} must be one of {sorted(choices, key=str)}"
        ) from None


def _build_tuple(
    annotation: Any,
    value: Any,
    path: str,
    *,
    strict_scalars: bool = False,
) -> tuple[Any, ...]:
    if not isinstance(value, list | tuple):
        raise TypeError(f"{path} must be list or tuple, got {value!r}")

    args = get_args(annotation)
    if not args:
        return tuple(value)
    if len(args) == 2 and args[1] is Ellipsis:
        return tuple(_build_sequence(value, (args[0] for _ in value), path, strict_scalars))

    if len(value) != len(args):
        raise ValueError(f"{path} must contain exactly {len(args)} values, got {value!r}")
    return tuple(_build_sequence(value, iter(args), path, strict_scalars))


def _build_sequence(
    value: list | tuple, annotations: Iterator[Any], path: str, strict_scalars: bool
) -> list[Any]:
    items = []
    errors = _BuildErrors()
    for index, (item_type, item) in enumerate(zip(annotations, value, strict=True)):
        with errors.capture():
            items.append(_build_value(
                item_type, item, f"{path}[{index}]", strict_scalars=strict_scalars
            ))
    errors.raise_if_any()
    return items


def _is_union(annotation: Any) -> bool:
    origin = get_origin(annotation)
    return origin is typing.Union or origin is UnionType or isinstance(annotation, UnionType)


__all__ = ["load_config"]
