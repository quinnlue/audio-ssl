"""Config inspection commands and the schema used by documentation generators."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from contextlib import redirect_stdout
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path
from types import NoneType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from audiossl.config import AudioSSLTrainingConfig
from audiossl.config.config import REQUIRED_NON_NULL
from audiossl.config.json_loader import (
    _is_union,
    annotation_label,
    config_discriminators,
    requires_discriminator,
)
from audiossl.config.registry import CONFIG_CATEGORIES, config_types
from audiossl.config.run import CheckpointConfig, RunConfig
from audiossl.presets.registry import get_config
from audiotrainer.plugins import DATA_SOURCES, EVALS, load_plugins

from .spec import (
    EvalRequest,
    InitFromCheckpoint,
    InitFromPretrained,
    RunSpecValidationError,
    _json_safe_tree,
    _resolved_run,
    load_run_spec,
)


def config_schema(
    category: str | None = None,
    type_name: str | None = None,
    *,
    plugins: Sequence[str] = (),
    preset: str | None = None,
) -> dict[str, Any]:
    """Return JSON-ready categories, types, fields and nested definitions, or a preset model.

    Call with no selectors to list categories, with a category to list its types,
    and with both to describe one type. Names in field annotations refer to
    entries in ``definitions`` for any nested dataclass. Each field has a type,
    a required flag, and a default when one exists. Literal choices and object
    discriminator choices are included when applicable.
    """
    if preset is not None and (category is not None or type_name is not None):
        raise ValueError("--preset cannot be combined with a category or type")
    load_plugins(list(plugins), Path.cwd())
    if preset is not None:
        return _json_safe_tree(get_config(preset))

    categories = {name: config_types(name) for name in CONFIG_CATEGORIES}
    categories.update(
        data=DATA_SOURCES,
        eval=EVALS,
        train={"train": AudioSSLTrainingConfig},
        run={"run": RunConfig},
        init_from={"checkpoint": InitFromCheckpoint, "pretrained": InitFromPretrained},
    )
    if category is None:
        if type_name is not None:
            raise ValueError(f"type={type_name!r} requires a category from {sorted(categories)}")
        return {"categories": sorted(categories)}
    if category not in categories:
        raise ValueError(f"category={category!r} must be one of {sorted(categories)}")
    types = categories[category]
    if type_name is None:
        return {"category": category, "types": sorted(types)}
    if type_name not in types:
        raise ValueError(f"{category} type={type_name!r} must be one of {sorted(types)}")

    cls = types[type_name]
    definitions: dict[str, Any] = {}
    member_requires_type = category in CONFIG_CATEGORIES and requires_discriminator(
        CONFIG_CATEGORIES[category], cls
    )
    members = _fields_schema(cls, definitions, require_type=member_requires_type)
    if category in {"data", "eval"}:
        members = {"type": {"type": "str", "choices": [type_name], "required": True}, **members}
    if category == "eval":
        wrapper_fields = _fields_schema(EvalRequest, definitions, exclude=frozenset({"eval"}))
        wrapper_fields["name"].update(required=False, default=type_name)
        members.update(wrapper_fields)
    return {
        "category": category,
        "type": type_name,
        "description": _description(cls),
        "fields": members,
        "definitions": definitions,
    }


def _description(cls: type) -> str:
    # dataclasses synthesize a signature as the docstring for undocumented classes.
    doc = cls.__doc__ or ""
    return "" if doc.startswith(f"{cls.__name__}(") else doc.strip()


def _fields_schema(
    cls: type,
    definitions: dict[str, Any],
    *,
    exclude: frozenset[str] = frozenset(),
    require_type: bool = False,
) -> dict[str, Any]:
    hints = get_type_hints(cls)
    run_defaults = _resolved_run({}) if cls is RunConfig else None
    if cls is RunConfig:
        exclude = frozenset({"run_dir"})
    elif cls is CheckpointConfig:
        exclude = frozenset({"save_dir"})
    elif cls is InitFromCheckpoint:
        exclude = frozenset({"source_label"})  # filled by the loader, not a JSON field
    exclude = exclude.union(getattr(cls, "operational_fields", ()))
    members = {}
    for field in fields(cls):
        if not field.init or field.name in exclude:
            continue
        annotation = hints[field.name]
        non_null = field.metadata.get(REQUIRED_NON_NULL, False)
        if non_null and _is_union(annotation):
            annotation = Union[tuple(arg for arg in get_args(annotation) if arg is not NoneType)]
        entry = {"type": _annotation_schema(annotation, definitions)}
        choices = get_args(annotation) if get_origin(annotation) is Literal else field.metadata.get("choices")
        if choices is not None:
            entry["choices"] = _json_safe_tree(choices)
        variants = _variant_definitions(annotation, definitions)
        if variants and (_is_union(annotation) or len(variants) > 1):
            entry["variants"] = variants

        required = (
            non_null
            or (field.name == "type" and require_type)
            or (field.default is MISSING and field.default_factory is MISSING)
        )
        entry["required"] = required
        if run_defaults is not None:
            entry["default"] = run_defaults[field.name]
        elif not required:
            default = field.default_factory() if field.default is MISSING else field.default
            entry["default"] = _json_safe_tree(default)
        members[field.name] = entry
    if cls is InitFromCheckpoint:
        # Written by show and config.json. Omit unavailable values.
        members["resolved_checkpoint"] = {"type": "str", "required": False}
        members["resolved_checkpoint_from"] = {"type": "str", "required": False}
    return members


def _annotation_schema(annotation: Any, definitions: dict[str, Any]) -> str:
    args = get_args(annotation)
    if _is_union(annotation):
        if not config_discriminators(annotation):
            return " or ".join(_annotation_schema(arg, definitions) for arg in args)
        _variant_definitions(annotation, definitions)
        return annotation_label(annotation)
    if is_dataclass(annotation):
        alternatives = _variant_definitions(annotation, definitions)
        if alternatives:
            return " or ".join(alternatives.values())
        return _definition(annotation, definitions)

    origin = get_origin(annotation)
    if origin in (list, tuple, dict) and args:
        nested = ", ".join(
            "..." if arg is Ellipsis else _annotation_schema(arg, definitions) for arg in args
        )
        return f"{origin.__name__}[{nested}]"
    return annotation_label(annotation)


def _variant_definitions(annotation: Any, definitions: dict[str, Any]) -> dict[str, str]:
    return {
        str(name): _definition(cls, definitions, require_type=requires_discriminator(annotation, cls))
        for name, cls in config_discriminators(annotation).items()
    }


def _definition(cls: type, definitions: dict[str, Any], *, require_type: bool = False) -> str:
    name = cls.__name__
    if name in definitions and definitions[name]["fields"].get("type", {}).get("required", False) != require_type:
        suffix = "type required" if require_type else "type inferred"
        name = f"{name} ({suffix})"
    if name not in definitions:
        definition = {
            "description": _description(cls),
            "fields": {"type": {"required": require_type}},
        }
        definitions[name] = definition
        definition["fields"] = _fields_schema(cls, definitions, require_type=require_type)
    return name


def _cmd_show(args: argparse.Namespace) -> int:
    try:
        with redirect_stdout(sys.stderr):
            spec = load_run_spec(args.config, allow_stored_identity=True)
        print(json.dumps(spec.to_json(resolved=True), indent=2))
    except (RunSpecValidationError, TypeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    try:
        with redirect_stdout(sys.stderr):
            schema = config_schema(
                args.category, args.type_name, plugins=args.plugin, preset=args.preset
            )
    except (TypeError, ValueError, KeyError, OSError, ImportError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "errors": [str(exc)]}))
        else:
            print(exc, file=sys.stderr)
        return 2
    if args.json or args.preset:
        print(json.dumps(schema, indent=2))
    elif args.type_name:
        print(f"{schema['category']} {schema['type']}")
        if schema["description"]:
            print(schema["description"])
        _print_fields(schema["fields"])
        for name, definition in schema["definitions"].items():
            print(f"\n{name}")
            _print_fields(definition["fields"])
    else:
        print("\n".join(schema["types"] if args.category else schema["categories"]))
    return 0


def _print_fields(members: dict[str, Any]) -> None:
    for name, field in members.items():
        details = [field["type"]]
        if "choices" in field and not field["type"].startswith("one of "):
            details.append(f"one of {json.dumps(field['choices'])}")
        if field["required"]:
            details.append("required")
        if "default" in field:
            details.append(f"default {json.dumps(field['default'])}")
        print(f"  {name} ({', '.join(details)})")


def add_config_commands(sub: Any) -> None:
    show = sub.add_parser("show", help="Print a run config with its defaults filled in")
    show.add_argument("config", type=Path)
    show.set_defaults(func=_cmd_show)

    schema = sub.add_parser("schema", help="List config categories, types and fields")
    schema.add_argument("category", nargs="?")
    schema.add_argument("type_name", metavar="TYPE", nargs="?")
    schema.add_argument("--plugin", action="append", default=[], help="Load a plugin file or module")
    schema.add_argument("--json", action="store_true", help="Print JSON")
    schema.add_argument("--preset", help="Print a preset model config")
    schema.set_defaults(func=_cmd_schema)
