"""Attach JSON field paths to existing semantic validation errors."""

from __future__ import annotations

import re
from dataclasses import fields, is_dataclass
from collections.abc import Callable
from typing import Any

_FIELD_SUFFIX = r"(?:\.[a-zA-Z_]\w*|\[\d+\])*"


def validate_child(
    path: str, config: Any, validator: Callable[..., None], **context: Any
) -> None:
    """Preserve the validated child's location without changing the exception text."""
    try:
        validator(config, **context)
    except (TypeError, ValueError) as exc:
        suffix, value = _error_location(config, exc, context.get("ctx"))
        exc._config_location = (path + suffix, value)
        raise


def validation_message(config: Any, path: str, exc: Exception) -> str:
    suffix, value = _error_location(config, exc)
    return f"{path}{suffix}={value!r}: {exc}"


def _error_location(
    config: Any, exc: Exception, context_name: str | None = None
) -> tuple[str, Any]:
    location = getattr(exc, "_config_location", None)
    if location is None and exc.__cause__ is not None:
        location = getattr(exc.__cause__, "_config_location", None)
    if location is not None:
        path, value = location
        return f".{path}", value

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
            return path, value
    return "", getattr(config, "type", type_name) or config
