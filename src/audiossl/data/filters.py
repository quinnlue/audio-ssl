"""Filter files: one ``keep`` flag (0 or 1) per example key, in Parquet or JSONL."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

FILTER_SUFFIXES = (".parquet", ".jsonl")
_SHOWN = 5
_JSONL_BATCH = 65536


@dataclass(frozen=True)
class FilterReport:
    """What one filter file did to one dataset."""

    path: str
    sha256: str
    extra_keys: int
    """Keys of the file that the dataset does not have."""


def check_filter_path(path: str | Path) -> Path:
    """Check the suffix and that the file exists, without reading it."""
    path = Path(path)
    if path.suffix.lower() not in FILTER_SUFFIXES:
        raise ValueError(
            f"{path}: filter suffix {path.suffix!r}, expected one of {', '.join(FILTER_SUFFIXES)}"
        )
    if not path.is_file():
        raise ValueError(f"{path}: filter file does not exist")
    return path


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _first(values: Sequence[Any]) -> str:
    shown = ", ".join(repr(value) for value in values[:_SHOWN])
    return shown + (", ..." if len(values) > _SHOWN else "")


def _bad(path: Path, count: int, problem: str, keys: Sequence[Any], *, label: str = "keys") -> ValueError:
    return ValueError(f"{path}: {count} {problem}; first {label}: {_first(keys)}")


def _read_parquet(path: Path) -> tuple[pa.ChunkedArray, np.ndarray]:
    try:
        names = pq.read_schema(path).names
    except (OSError, pa.ArrowException) as exc:
        raise ValueError(f"{path}: expected a Parquet file ({exc})") from exc
    missing = [name for name in ("key", "keep") if name not in names]
    if missing:
        raise ValueError(f"{path}: column(s) {missing} missing, expected 'key' and 'keep', got {names}")
    try:
        table = pq.read_table(path, columns=["key", "keep"])
    except (OSError, pa.ArrowException) as exc:
        raise ValueError(f"{path}: expected a Parquet file ({exc})") from exc

    keys, keep = table.column("key"), table.column("keep")
    if pa.types.is_dictionary(keys.type):
        keys = keys.cast(keys.type.value_type)
    if not (pa.types.is_string(keys.type) or pa.types.is_large_string(keys.type)):
        raise _bad(
            path, len(keys), f"row(s) have a 'key' of type {keys.type}, expected string",
            keys.slice(0, _SHOWN + 1).to_pylist(),
        )
    if keys.null_count:
        rows = np.flatnonzero(pc.is_null(keys).to_numpy(zero_copy_only=False))
        raise _bad(path, len(rows), "row(s) have a null 'key'", rows.tolist(), label="rows")
    if not pa.types.is_integer(keep.type):
        raise _bad(
            path, len(keys), f"row(s) have a 'keep' of type {keep.type}, expected integer 0 or 1",
            keys.slice(0, _SHOWN + 1).to_pylist(),
        )
    valid = pc.fill_null(pc.is_in(keep, value_set=pa.array([0, 1], type=keep.type)), False)
    invalid = pc.invert(valid)
    count = pc.sum(invalid).as_py() or 0
    if count:
        raise _bad(
            path, count, "key(s) have a 'keep' other than 0 or 1",
            keys.filter(invalid).slice(0, _SHOWN + 1).to_pylist(),
        )
    return keys.cast(pa.large_string()), keep.to_numpy(zero_copy_only=False).astype(np.bool_)


def _read_jsonl(path: Path) -> tuple[pa.ChunkedArray, np.ndarray]:
    keys: list[str] = []
    keep: list[int] = []
    key_chunks: list[pa.Array] = []
    keep_chunks: list[np.ndarray] = []
    bad_lines: list[int] = []
    bad_keep: list[str] = []
    bad_line_count = bad_keep_count = 0

    def flush() -> None:
        key_chunks.append(pa.array(keys, type=pa.large_string()))
        keep_chunks.append(np.array(keep, dtype=np.bool_))
        keys.clear()
        keep.clear()

    try:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    key, value = row["key"], row["keep"]
                    if not isinstance(key, str):
                        raise TypeError("key is not a string")
                    key.encode("utf-8")  # a lone surrogate parses but cannot be stored
                except (ValueError, KeyError, TypeError):
                    bad_line_count += 1
                    if len(bad_lines) <= _SHOWN:
                        bad_lines.append(number)
                    continue
                if type(value) is not int or value not in (0, 1):
                    bad_keep_count += 1
                    if len(bad_keep) <= _SHOWN:
                        bad_keep.append(key)
                    continue
                keys.append(key)
                keep.append(value)
                if len(keys) >= _JSONL_BATCH:
                    flush()
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path}: expected a readable UTF-8 JSONL file ({exc})") from exc
    if bad_line_count:
        raise _bad(
            path, bad_line_count,
            'line(s) are not a JSON object like {"key": "<source>/<id>", "keep": 1}',
            bad_lines, label="line numbers",
        )
    if bad_keep_count:
        raise _bad(path, bad_keep_count, "key(s) have a 'keep' other than 0 or 1", bad_keep)
    flush()
    return pa.chunked_array(key_chunks, type=pa.large_string()), np.concatenate(keep_chunks)


def _read_filter(path: Path) -> tuple[pa.ChunkedArray, np.ndarray]:
    """Read one filter's keys and flags; keys are unique."""
    keys, keep = (_read_parquet if path.suffix.lower() == ".parquet" else _read_jsonl)(path)
    if len(pc.unique(keys)) != len(keys):
        counts = pc.value_counts(keys)
        repeated = counts.field("values").filter(pc.greater(counts.field("counts"), 1))
        raise _bad(
            path, len(repeated), "duplicated key(s)", repeated.slice(0, _SHOWN + 1).to_pylist()
        )
    return keys, keep


def apply_filters(
    keys: pa.ChunkedArray, paths: Sequence[str | Path], *, dataset: str | Path
) -> tuple[np.ndarray, tuple[FilterReport, ...]]:
    """Return which of ``keys`` every filter keeps, and one report per filter.

    Every key of the dataset must be in each filter. A filter may hold keys the
    dataset does not have, so one file can cover several datasets.
    """
    keys = keys.cast(pa.large_string())
    mask = np.ones(len(keys), dtype=np.bool_)
    reports = []
    for path in paths:
        path = check_filter_path(path)
        digest = file_sha256(path)
        filter_keys, keep = _read_filter(path)
        found = pc.fill_null(pc.index_in(keys, value_set=filter_keys), -1)
        found = found.to_numpy(zero_copy_only=False)
        missing = found < 0
        if missing.any():
            shown = keys.filter(pa.array(missing)).slice(0, _SHOWN + 1).to_pylist()
            raise _bad(path, int(missing.sum()), f"key(s) of {dataset} are missing", shown)
        mask &= keep[found]
        reports.append(FilterReport(str(path), digest, len(filter_keys) - len(keys)))
    if paths and not mask.any():
        raise _bad(
            Path(paths[0]), len(keys),
            f"key(s) of {dataset} are all dropped by {', '.join(map(str, paths))}; "
            "at least one must be kept",
            keys.slice(0, _SHOWN + 1).to_pylist(),
        )
    return mask, tuple(reports)
