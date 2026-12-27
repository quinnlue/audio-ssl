"""Splits with their filters applied, and a summary of planned training data."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .filters import FilterReport, apply_filters
from .format import AudioManifest, open_dataset, read_manifest
from .schedule import cropped_micros


@dataclass(frozen=True)
class FilteredSplit:
    """One split after its filters: which rows are left and how long they are."""

    path: Path
    manifest: AudioManifest
    keys: pa.ChunkedArray
    durations: np.ndarray
    kept: np.ndarray
    """Row numbers that every filter keeps, ascending."""
    labeled: bool
    filters: tuple[FilterReport, ...]

    def micros(self, crop_seconds: float) -> np.ndarray:
        """Length of each kept row after cropping, in microseconds."""
        return cropped_micros(self.durations[self.kept], crop_seconds)


def load_split(directory: str | Path, filters: Sequence[str | Path] = ()) -> FilteredSplit:
    """Read a split's keys and durations and apply ``filters``. Reads no audio."""
    path = Path(directory)
    manifest = read_manifest(path)
    dataset = open_dataset(path, manifest)
    keys = dataset.data.column("key")
    durations = dataset.data.column("duration").to_numpy()
    bad = np.flatnonzero(~(np.isfinite(durations) & (durations > 0)))
    if len(bad):
        raise ValueError(
            f"{path}: column 'duration' is not positive finite seconds in {len(bad)} row(s); "
            f"run `realssl data check {path}`"
        )
    mask, reports = apply_filters(keys, filters, dataset=path)
    return FilteredSplit(
        path, manifest, keys, durations, np.flatnonzero(mask), "label" in dataset.features, reports
    )


def check_distinct_keys(splits: Sequence[FilteredSplit]) -> None:
    """Refuse sources that share a key: a key names one example of the mixture."""
    for number, split in enumerate(splits):
        keys = split.keys.cast(pa.large_string())
        for earlier in splits[:number]:
            shared = pc.is_in(keys, value_set=earlier.keys.cast(pa.large_string()))
            count = pc.sum(shared).as_py() or 0
            if count:
                shown = keys.filter(shared).slice(0, 5).to_pylist()
                raise ValueError(
                    f"{split.path}: {count} key(s) are also in {earlier.path}, but sources must "
                    f"not share keys; first keys: {', '.join(map(repr, shown))}"
                )


def shared_labels(splits: Sequence[FilteredSplit]) -> bool:
    """Whether a label means the same class in every source."""
    return all(split.labeled for split in splits) and (
        len({split.manifest.label_names for split in splits}) == 1
    )


def source_summary(
    split: FilteredSplit,
    *,
    written_path: str,
    written_filters: Sequence[str],
    positions: int | None,
    total_positions: int | None,
    seconds: float | None,
    total_seconds: float | None,
    passes: float | None,
) -> dict:
    """One source's row of ``summary.json``."""
    return {
        "path": written_path,
        "examples": len(split.keys),
        "kept": len(split.kept),
        "filtered": len(split.keys) - len(split.kept),
        "filters": [
            {"path": written, "sha256": report.sha256, "extra_keys": report.extra_keys}
            for written, report in zip(written_filters, split.filters, strict=True)
        ],
        "positions": positions,
        "share_examples": None if not total_positions else positions / total_positions,
        "seconds": seconds,
        "share_seconds": None if not total_seconds else seconds / total_seconds,
        "passes": passes,
    }


def format_summary(summary: dict) -> str:
    """The summary as a few lines of text."""
    positions = summary["positions"] if summary["positions"] is not None else "unknown"
    head = f"{summary['type']}: {positions} planned positions"
    if "weight_unit" in summary:
        head += f", weights in {summary['weight_unit']}, seed {summary['seed']}"
    lines = [head]
    for source in summary["sources"]:
        line = f"{source['path']}: {source['kept']} kept, {source['filtered']} filtered"
        if "weight" in source:
            line += f", weight {source['weight']:g}"
        if source["share_examples"] is not None:
            line += f", {source['share_examples']:.2%} of examples"
        if source["share_seconds"] is not None:
            line += f", {source['share_seconds']:.2%} of seconds"
        if source["passes"] is not None:
            line += f", {source['passes']:.2f} passes"
        for report in source["filters"]:
            if report["extra_keys"]:
                line += f"; {report['path']}: {report['extra_keys']} key(s) not in this source"
        lines.append(line)
    return "\n".join(lines)
