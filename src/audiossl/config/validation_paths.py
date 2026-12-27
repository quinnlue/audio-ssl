"""Attach JSON field paths to existing semantic validation errors."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from typing import Any

_FIELD_SUFFIX = r"(?:\.[a-zA-Z_]\w*|\[\d+\])*"


def field_values_error(message: str, locations: dict[str, Any]) -> ValueError:
    """Create a validation error with paths relative to the validated object."""
    error = ValueError(message)
    error._config_locations = tuple(locations.items())
    return error


@contextmanager
def width_field(path: str, value: int) -> Iterator[None]:
    """Name the parent's width in a child's error about not dividing it."""
    try:
        yield
    except ValueError as exc:
        if getattr(exc, "_needs_parent_width", False):
            exc._config_locations = ((path, value), *exc._config_locations)
        raise


def validate_child(
    path: str, config: Any, validator: Callable[..., None], **context: Any
) -> None:
    """Preserve the validated child's location without changing the exception text."""
    try:
        validator(config, **context)
    except (TypeError, ValueError) as exc:
        exc._config_locations = tuple(
            (f"{path}.{field}" if field else path, value)
            for field, value in _error_locations(config, exc, context.get("ctx"))
        )
        raise


def validation_message(config: Any, path: str, exc: Exception) -> str:
    values = ", ".join(
        f"{path}.{field}={value!r}" if field else f"{path}={value!r}"
        for field, value in _error_locations(config, exc)
    )
    return f"{values}: {exc}"


def _error_locations(
    config: Any, exc: Exception, context_name: str | None = None
) -> tuple[tuple[str, Any], ...]:
    locations = getattr(exc, "_config_locations", None)
    if locations is None and exc.__cause__ is not None:
        locations = getattr(exc.__cause__, "_config_locations", None)
    if locations is not None:
        return locations

    # Existing validators use ClassName.field or registered_type.field in messages.
    names = {cls.__name__ for cls in type(config).__mro__}
    type_name = getattr(config, "type_name", None)
    if isinstance(type_name, str):
        names.add(type_name)
    if context_name:
        names.add(context_name)
    owners = "|".join(re.escape(name) for name in sorted(names))
    match = re.search(rf"(?<![\w.])(?:{owners})(\.[a-zA-Z_]\w*{_FIELD_SUFFIX})", str(exc))
    if match:
        value = config
        path = ""
        for part in re.findall(r"\.[a-zA-Z_]\w*|\[\d+\]", match[1]):
            if part.startswith("["):
                index = int(part[1:-1])
                if not isinstance(value, list | tuple) or index >= len(value):
                    break
                value = value[index]
            else:
                name = part[1:]
                if not is_dataclass(value):
                    break
                field_names = {field.name for field in fields(value)}
                if name not in field_names and f"_{name}" in field_names:
                    name = f"_{name}"
                    part = f".{name}"
                if name not in field_names:
                    break
                value = getattr(value, name)
            path += part
        if path:
            return ((path.lstrip("."), value),)
    return (("", getattr(config, "type", type_name) or config),)
