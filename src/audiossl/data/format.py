"""The on-disk realssl.audio format and its streaming writer and checker."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import struct
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from .decode import DECODERS, PCM_DTYPES, decoded_frame_count, open_audio

if TYPE_CHECKING:
    from datasets import Dataset, Features

MANIFEST = "audiodata.json"
_FORMAT = "realssl.audio"
_VERSION = 1
_KEY = re.compile(r"[^/\s]+/[^/\s]+")
_REQUIRED_COLUMNS = ("key", "audio", "duration", "sampling_rate")


@dataclass(frozen=True)
class AudioManifest:
    decoder: str
    num_examples: int
    total_seconds: float
    label_names: tuple[str, ...]
    content_sha256: str
    channels: int | None = None


def _invalid(location: str | Path, column: str, value: Any, expected: str) -> ValueError:
    return ValueError(f"{location}: {column}={value!r}, expected {expected}")


def _positive_int(value: Any, *, maximum: int | None = None) -> bool:
    return type(value) is int and value > 0 and (maximum is None or value <= maximum)


def _positive_number(value: Any) -> bool:
    return type(value) in (int, float) and 0 < value < math.inf


def _decoder_options(location: str | Path, decoder: str, channels: int | None) -> None:
    if decoder not in DECODERS:
        raise _invalid(location, "decoder", decoder, ", ".join(DECODERS))
    if decoder in PCM_DTYPES and not _positive_int(channels):
        raise _invalid(location, "channels", channels, "a positive integer for headerless PCM")
    if decoder == "soundfile" and channels is not None:
        raise _invalid(location, "channels", channels, "null for soundfile (audio has a header)")


def _label_names(location: str | Path, values: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)) or any(
        not isinstance(value, str) or not value for value in values
    ):
        raise _invalid(location, "label_names", values, "an array of non-empty strings")
    return tuple(values)


def read_manifest(directory: str | Path) -> AudioManifest:
    """Read and validate metadata without opening Arrow shards."""
    path = Path(directory) / MANIFEST
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: manifest must be a readable JSON object ({exc})") from exc
    if not isinstance(raw, dict):
        raise _invalid(path, "manifest", raw, "a JSON object")
    if raw.get("format") != _FORMAT:
        raise _invalid(path, "format", raw.get("format"), repr(_FORMAT))
    version = raw.get("version")
    if type(version) is not int or version != _VERSION:
        raise _invalid(path, "version", version, str(_VERSION))
    decoder, channels = raw.get("decoder"), raw.get("channels")
    _decoder_options(path, decoder, channels)
    count = raw.get("num_examples")
    if not _positive_int(count):
        raise _invalid(path, "num_examples", count, "a positive integer")
    duration = raw.get("total_seconds")
    if not _positive_number(duration):
        raise _invalid(path, "total_seconds", duration, "a positive finite number")
    digest = raw.get("content_sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise _invalid(path, "content_sha256", digest, "64 lowercase hexadecimal characters")
    names = _label_names(path, raw.get("label_names", []))
    return AudioManifest(decoder, count, float(duration), names, digest, channels)


def _features(*, labeled: bool, plain_audio: bool = False) -> Features:
    from datasets import Audio, Features, Value

    return Features({
        "key": Value("string"),
        "audio": (
            {"bytes": Value("binary"), "path": Value("string")}
            if plain_audio else Audio(decode=False)
        ),
        "duration": Value("float64"),
        "sampling_rate": Value("int32"),
        **({"label": Value("int64")} if labeled else {}),
    })


def open_dataset(directory: str | Path, manifest: AudioManifest) -> Dataset:
    """Memory-map one split, validate its schema, and select the standard columns."""
    from datasets import Dataset, load_from_disk

    path = Path(directory)
    try:
        dataset = load_from_disk(str(path), keep_in_memory=False)
    except Exception as exc:
        raise ValueError(f"{path}: dataset must be a readable save_to_disk split ({exc})") from exc
    if not isinstance(dataset, Dataset):
        raise _invalid(path, "dataset", type(dataset).__name__, "a single split")
    labeled = "label" in dataset.features
    for name, expected in _features(labeled=labeled).items():
        if dataset.features.get(name) != expected:
            raise _invalid(path, name, dataset.features.get(name), str(expected))
    if len(dataset) != manifest.num_examples:
        raise _invalid(path / MANIFEST, "num_examples", manifest.num_examples, str(len(dataset)))
    if manifest.label_names and not labeled:
        raise _invalid(path, "label", None, "an int64 column when label_names are provided")
    return dataset.select_columns([*_REQUIRED_COLUMNS, *(["label"] if labeled else [])])


def _key_index(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE keys (key TEXT PRIMARY KEY) WITHOUT ROWID")
    return connection


def _validate_key(directory: Path, index: int, key: Any, seen: sqlite3.Connection) -> str:
    location = f"{directory}: row {index}"
    if not isinstance(key, str) or _KEY.fullmatch(key) is None:
        raise _invalid(location, "key", key, "a stable <source>/<id> without spaces")
    try:
        seen.execute("INSERT INTO keys VALUES (?)", (key,))
    except sqlite3.IntegrityError as exc:
        raise _invalid(location, "key", key, "a unique key (duplicate)") from exc
    return key


def _rate(location: str, rate: Any) -> int:
    if not _positive_int(rate, maximum=2**31 - 1):
        raise _invalid(location, "sampling_rate", rate, "a positive int32 sample rate")
    return rate


def _label(location: str, label: Any, names: tuple[str, ...]) -> int:
    limit = len(names) or 2**63
    if type(label) is not int or not 0 <= label < limit:
        raise _invalid(location, "label", label, f"an integer in [0, {limit})")
    return label


def _hash_row(digest, key: str, payload: bytes, sampling_rate: int, label: int | None) -> None:
    key_bytes = key.encode("utf-8")
    for field in (key_bytes, payload):
        digest.update(struct.pack(">Q", len(field)))
        digest.update(field)
    digest.update(struct.pack(">Iq", sampling_rate, -1 if label is None else label))


def _audio_metadata(
    location: str,
    payload: bytes,
    decoder: str,
    rate: int | None,
    channels: int | None,
    *,
    verify: bool,
) -> tuple[int, int]:
    try:
        with open_audio(payload, decoder, sampling_rate=rate, channels=channels) as clip:
            count = decoded_frame_count(clip) if verify else clip.frames
            if count < 1:
                raise ValueError("expected at least one audio frame")
            return count, clip.samplerate
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"{location}: audio must contain decodable {decoder} bytes ({exc})") from exc


def _audio_bytes(location: str, value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, (str, os.PathLike)):
        try:
            return Path(value).read_bytes()
        except OSError as exc:
            raise _invalid(location, "audio", value, f"a readable audio file ({exc.strerror})") from exc
    raise _invalid(location, "audio", value, "a path or encoded bytes")


def _write_split(
    rows: Iterable[Mapping[str, Any]],
    target: Path,
    stage: Path,
    decoder: str,
    channels: int | None,
    names: tuple[str, ...],
) -> None:
    import pyarrow as pa
    from datasets import Audio, Dataset, Features
    from datasets.arrow_writer import ArrowWriter

    items = iter(rows)
    first = next(items, None)
    if first is None:
        raise _invalid(target, "num_examples", 0, "at least one row")
    has_label = "label" in first
    features = _features(labeled=has_label, plain_audio=True)
    extra = {key: value for key, value in first.items() if key not in features}
    features.update(Features.from_arrow_schema(pa.Table.from_pylist([extra]).schema))

    digest = hashlib.sha256()
    duration = 0.0
    arrow = stage / "rows.arrow"
    with closing(_key_index(stage / "keys.sqlite")) as seen, ArrowWriter(
        features=features, path=str(arrow), writer_batch_size=16
    ) as writer:
        for index, row in enumerate(chain((first,), items)):
            key = _validate_key(target, index, row.get("key"), seen)
            location = f"{target}: key {key!r}"
            unknown = row.keys() - features.keys()
            if unknown:
                raise _invalid(location, "columns", sorted(unknown), "columns declared by row 0")
            payload = _audio_bytes(location, row.get("audio"))
            rate = _rate(location, row.get("sampling_rate")) if decoder in PCM_DTYPES else None
            frames, rate = _audio_metadata(location, payload, decoder, rate, channels, verify=False)
            rate = _rate(location, rate)
            seconds = frames / rate
            label = _label(location, row.get("label"), names) if has_label else None
            _hash_row(digest, key, payload, rate, label)
            duration += seconds
            writer.write({
                **{column: row.get(column) for column in extra},
                "key": key,
                "audio": {"bytes": payload, "path": None},
                "duration": seconds,
                "sampling_rate": rate,
                **({"label": label} if has_label else {}),
            })
        count, _ = writer.finalize()

    split = stage / "split"
    dataset = Dataset.from_file(str(arrow)).cast_column("audio", Audio(decode=False))
    dataset.save_to_disk(str(split), max_shard_size="64MB")
    manifest = {
        "format": _FORMAT, "version": _VERSION, "decoder": decoder,
        "num_examples": count, "total_seconds": duration,
        "label_names": list(names), "content_sha256": digest.hexdigest(),
    }
    if channels is not None:
        manifest["channels"] = channels
    (split / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    split.rename(target)


def write_dataset(
    rows: Iterable[Mapping[str, Any]],
    directory: str | Path,
    *,
    decoder: str = "soundfile",
    channels: int | None = None,
    label_names: Sequence[str] = (),
) -> None:
    """Atomically publish one local split. PCM rows must supply sampling_rate."""
    target = Path(directory).expanduser()
    if target.is_symlink() or (
        target.exists() and (not target.is_dir() or any(target.iterdir()))
    ):
        raise ValueError(f"{target}: dataset destination must be absent or an empty directory")
    _decoder_options(target, decoder, channels)
    names = _label_names(target, label_names)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as directory:
        _write_split(rows, target, Path(directory), decoder, channels, names)


def check_dataset(directory: str | Path, *, sample: int | None = None) -> dict[str, Any]:
    """Validate a split, optionally decoding only its first sample rows."""
    path = Path(directory).expanduser()
    if sample is not None and not _positive_int(sample):
        raise _invalid(path, "sample", sample, "a positive integer")
    manifest = read_manifest(path)
    dataset = open_dataset(path, manifest)
    labeled = "label" in dataset.features
    decoded = len(dataset) if sample is None else min(sample, len(dataset))
    digest = hashlib.sha256()
    total_seconds = 0.0
    with TemporaryDirectory(prefix="realssl-data-check-") as temp, closing(
        _key_index(Path(temp) / "keys.sqlite")
    ) as seen:
        for index, row in enumerate(dataset):
            key = _validate_key(path, index, row["key"], seen)
            location = f"{path}: key {key!r}"
            payload = (row["audio"] or {}).get("bytes")
            if not isinstance(payload, bytes) or not payload:
                raise _invalid(location, "audio.bytes", payload, "embedded non-empty audio bytes")
            rate = _rate(location, row["sampling_rate"])
            duration = row["duration"]
            if not _positive_number(duration):
                raise _invalid(location, "duration", duration, "positive finite seconds")
            label = _label(location, row["label"], manifest.label_names) if labeled else None
            if index < decoded:
                frames, actual_rate = _audio_metadata(
                    location, payload, manifest.decoder, rate, manifest.channels, verify=True
                )
                if rate != actual_rate:
                    raise _invalid(location, "sampling_rate", rate, f"{actual_rate} from audio")
                if not math.isclose(duration, frames / rate, rel_tol=1e-9, abs_tol=1e-9):
                    raise _invalid(location, "duration", duration, f"{frames / rate} s from audio")
            _hash_row(digest, key, payload, rate, label)
            total_seconds += duration

    if not math.isclose(total_seconds, manifest.total_seconds, rel_tol=1e-9, abs_tol=1e-9):
        raise _invalid(path / MANIFEST, "total_seconds", manifest.total_seconds, str(total_seconds))
    if digest.hexdigest() != manifest.content_sha256:
        raise _invalid(path / MANIFEST, "content_sha256", manifest.content_sha256, digest.hexdigest())
    return {
        "num_examples": len(dataset),
        "total_seconds": total_seconds,
        "decoded_examples": decoded,
        "content_sha256": digest.hexdigest(),
    }
