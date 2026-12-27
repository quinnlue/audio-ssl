"""The fixed order of a weighted mixture: which source and row fill each position.

Source ``i`` is walked in its own shuffled order, without replacement, and
reshuffled after each pass. Its ``k``-th item starts at the virtual time
``units / weight``, where ``units`` counts what the source gave before it
(examples, or microseconds of audio). The schedule is the merge of all sources
by that time, ties going to the source listed first: the source furthest behind
its weight gets the next position.

``units`` and ``weight`` are exact integers and each time is one division of
the two, so nothing accumulates rounding error, and position ``n`` never depends
on how many positions were asked for.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterator, Sequence
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np

from audiossl.runtime import derive_seed

INDEX_DTYPE = np.dtype([("source", "<i4"), ("row", "<i8")])
"""One position of the index: 12 bytes."""
WEIGHT_UNITS = ("examples", "seconds")
_MICROS = 1_000_000
_INT64_MAX = (1 << 63) - 1
# Passes over a small source are shuffled in blocks of about this many items.
_BLOCK = 1 << 16
# How many positions of each source are merged at a time. It changes speed only.
_CHUNK = 1 << 18


class SourceRows(NamedTuple):
    rows: np.ndarray
    """Row numbers of the examples that may be used."""
    micros: np.ndarray
    """Their length in microseconds, after cropping."""


def cropped_micros(durations: np.ndarray, crop_seconds: float) -> np.ndarray:
    """``min(duration, crop_seconds)`` as whole microseconds, at least one."""
    seconds = np.minimum(np.asarray(durations, dtype=np.float64), crop_seconds)
    micros = np.rint(seconds * _MICROS)
    if np.any(micros >= 2**63):
        raise ValueError(f"crop_seconds={crop_seconds!r}: cropped durations must fit in int64 microseconds")
    return np.maximum(micros.astype(np.int64), 1)


def _sum_micros(sizes: np.ndarray, max_micros: int) -> int:
    if len(sizes) * max_micros <= _INT64_MAX:
        return int(sizes.sum())
    return sum(map(int, sizes))


def integer_weights(weights: Sequence[float]) -> list[int]:
    """The smallest integers in the exact decimal ratio of the weights."""
    fractions = []
    for weight in weights:
        if type(weight) not in (int, float) or not 0 < weight < math.inf:
            raise ValueError(f"weight={weight!r}, expected a positive finite number")
        fractions.append(Fraction(repr(weight)))
    scale = math.lcm(*(fraction.denominator for fraction in fractions))
    integers = [int(fraction * scale) for fraction in fractions]
    divisor = math.gcd(*integers)
    return [value // divisor for value in integers]


class _Walk:
    """One source's endless sequence of passes, each in its own shuffled order."""

    def __init__(self, source: SourceRows, *, seed: int, number: int) -> None:
        self.rows = np.asarray(source.rows, dtype=np.int64)
        self.micros = np.asarray(source.micros, dtype=np.int64)
        if not len(self.rows) or len(self.rows) != len(self.micros):
            raise ValueError(f"source {number}: expected one length for each of at least one row")
        self.max_micros = int(self.micros.max())
        if int(self.micros.min()) < 1:
            raise ValueError(f"source {number}: expected positive durations in microseconds")
        self._pass_micros = _sum_micros(self.micros, self.max_micros)
        self.seed = seed
        self.number = number
        self.passes_per_block = max(1, _BLOCK // len(self.rows))
        self.block_length = self.passes_per_block * len(self.rows)
        self._block = -1
        self._order = np.empty(0, dtype=np.int64)

    def block(self, number: int) -> np.ndarray:
        """Indices into ``rows`` for passes ``number * passes_per_block`` onwards."""
        if number != self._block:
            seed = derive_seed(self.seed, f"mixture/{self.number}/block/{number}")
            # Raw bit generator output is the part of NumPy whose values never change.
            raw = np.random.PCG64(seed).random_raw(self.block_length)
            raw = raw.reshape(self.passes_per_block, len(self.rows))
            self._order = np.argsort(raw, axis=1, kind="stable").ravel()
            self._block = number
        return self._order

    def take(self, start: int, count: int) -> np.ndarray:
        """Up to ``count`` indices into ``rows``, from item ``start`` of the walk."""
        block, offset = divmod(start, self.block_length)
        return self.block(block)[offset : offset + count]

    def micros_before(self, taken: int) -> int:
        """Exact total length of the first ``taken`` items."""
        block, offset = divmod(taken, self.block_length)
        total = block * self.passes_per_block * self._pass_micros
        if offset:
            total += _sum_micros(self.micros[self.block(block)[:offset]], self.max_micros)
        return total


class Schedule:
    """Positions 0, 1, 2, ... of a mixture of ``sources``."""

    def __init__(
        self,
        sources: Sequence[SourceRows],
        weights: Sequence[float],
        *,
        unit: str,
        seed: int,
    ) -> None:
        if unit not in WEIGHT_UNITS:
            raise ValueError(f"weight_unit={unit!r}, expected one of {', '.join(WEIGHT_UNITS)}")
        if not sources or len(sources) != len(weights):
            raise ValueError("Schedule expects one weight for each of at least one source")
        self.unit = unit
        self.weights = integer_weights(weights)
        common_weight = math.lcm(*self.weights)
        self._time_factors = [common_weight // weight for weight in self.weights]
        self._walks = [
            _Walk(source, seed=seed, number=number) for number, source in enumerate(sources)
        ]

    def seconds(self, taken: Sequence[int]) -> list[float]:
        """Seconds of audio, after cropping, in the first ``taken[i]`` items of each source."""
        return [walk.micros_before(int(n)) / _MICROS for walk, n in zip(self._walks, taken)]

    def positions(
        self, taken: Sequence[int] | None = None, *, chunk: int = _CHUNK
    ) -> Iterator[np.ndarray]:
        """Yield the schedule forever, in pieces of :data:`INDEX_DTYPE`.

        ``taken`` holds how many positions each source has already filled; the
        pieces then start at position ``sum(taken)``. ``chunk`` changes only the
        size of the pieces.
        """
        if chunk < 2:
            raise ValueError(f"chunk={chunk}, expected at least 2")
        count = len(self._walks)
        given = [0] * count if taken is None else [int(n) for n in taken]
        # Units before the next item of each walk that is not buffered yet.
        units = [
            walk.micros_before(n) if self.unit == "seconds" else n
            for walk, n in zip(self._walks, given)
        ]
        times = [np.empty(0, dtype=np.int64) for _ in range(count)]
        rows = [np.empty(0, dtype=np.int64) for _ in range(count)]
        while True:
            for i, walk in enumerate(self._walks):
                missing = chunk - len(times[i])
                if missing <= 0:
                    continue
                new_times, new_rows = [times[i]], [rows[i]]
                while missing > 0:
                    order = walk.take(given[i], missing)
                    if self.unit == "seconds":
                        sizes = walk.micros[order]
                        if units[i] + len(sizes) * walk.max_micros > _INT64_MAX:
                            sizes = sizes.astype(object)
                        cumulative = np.cumsum(sizes)
                        before = cumulative - sizes + units[i]
                        units[i] += int(cumulative[-1])
                    else:
                        end = units[i] + len(order)
                        offsets = np.arange(len(order), dtype=np.int64)
                        if end - 1 > _INT64_MAX:
                            offsets = offsets.astype(object)
                        before = units[i] + offsets
                        units[i] = end
                    # A common denominator makes virtual times comparable as integers.
                    # Use Python integers when the scaled times exceed NumPy's range.
                    factor = self._time_factors[i]
                    if max(factor, int(before[-1]) * factor) > _INT64_MAX:
                        before = before.astype(object, copy=False)
                    new_times.append(before * factor)
                    new_rows.append(walk.rows[order])
                    given[i] += len(order)
                    missing -= len(order)
                times[i] = np.concatenate(new_times)
                rows[i] = np.concatenate(new_rows)
            # Emit through the earliest buffered tail, including its source's ties.
            # This always consumes at least that source's buffer.
            horizon, source = min((buffer[-1], i) for i, buffer in enumerate(times))
            cuts = [
                int(np.searchsorted(buffer, horizon, side="right" if i <= source else "left"))
                for i, buffer in enumerate(times)
            ]
            merged = np.concatenate([buffer[:cut] for buffer, cut in zip(times, cuts)])
            # A stable sort of the sources laid end to end breaks ties by source.
            order = np.argsort(merged, kind="stable")
            piece = np.empty(len(order), dtype=INDEX_DTYPE)
            piece["source"] = np.repeat(np.arange(count, dtype=np.int32), cuts)[order]
            piece["row"] = np.concatenate([buffer[:cut] for buffer, cut in zip(rows, cuts)])[order]
            times = [buffer[cut:] for buffer, cut in zip(times, cuts)]
            rows = [buffer[cut:] for buffer, cut in zip(rows, cuts)]
            yield piece

    def first(self, length: int, *, chunk: int = _CHUNK) -> Iterator[np.ndarray]:
        """Yield positions ``0 .. length - 1``."""
        if length < 0:
            raise ValueError(f"length={length}, expected >= 0")
        if not length:
            return
        for piece in self.positions(chunk=min(chunk, max(2, length))):
            yield piece[:length]
            length -= len(piece)
            if length <= 0:
                return

    def count(self, length: int) -> list[int]:
        """How many of the first ``length`` positions each source fills."""
        taken = np.zeros(len(self._walks), dtype=np.int64)
        for piece in self.first(length):
            taken += np.bincount(piece["source"], minlength=len(self._walks))
        return taken.tolist()

    def write(
        self, path: str | Path, length: int, *, chunk: int = _CHUNK,
        data_fingerprint: str | None = None,
    ) -> list[int]:
        """Save the first ``length`` positions as ``.npy`` and return the count per source.

        The file is replaced in one step, so a reader that has an older one
        memory-mapped keeps reading it.
        """
        if length < 1:
            raise ValueError(f"length={length}, expected at least one position")
        # A field title is stored in the NPY header and leaves the records unchanged.
        dtype = INDEX_DTYPE if data_fingerprint is None else np.dtype(
            [((data_fingerprint, "source"), "<i4"), ("row", "<i8")]
        )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        taken = np.zeros(len(self._walks), dtype=np.int64)
        try:
            with temporary.open("wb") as stream:
                np.lib.format.write_array_header_2_0(stream, {
                    "descr": np.lib.format.dtype_to_descr(dtype),
                    "fortran_order": False,
                    "shape": (length,),
                })
                for piece in self.first(length, chunk=chunk):
                    taken += np.bincount(piece["source"], minlength=len(self._walks))
                    stream.write(piece.tobytes())
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return taken.tolist()
