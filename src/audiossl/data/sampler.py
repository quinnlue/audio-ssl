"""Deterministic shuffling and epoch-bearing indices for map-style datasets."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import Sampler


class ResumableSampler(Sampler):
    """Per-rank index sampler with deterministic shuffle and batch skip."""

    def __init__(
        self,
        length: int,
        *,
        batch_size: int,
        shuffle: bool,
        generator: torch.Generator,
        drop_last: bool,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if length < 0:
            raise ValueError(f"ResumableSampler length must be >= 0, got {length}")
        if batch_size < 1:
            raise ValueError(f"ResumableSampler batch_size must be >= 1, got {batch_size}")
        if world_size < 1:
            raise ValueError(f"ResumableSampler world_size must be >= 1, got {world_size}")
        if not (0 <= rank < world_size):
            raise ValueError(f"ResumableSampler rank must be in [0, {world_size}), got {rank}")

        self.length = length
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.generator = generator
        self.drop_last = drop_last
        self.rank = rank
        self.world_size = world_size
        self._batches_to_skip = 0
        self._epoch_seed: int | None = None

    def seed_epoch(self, seed: int) -> None:
        """Seed the next shuffle after any DataLoader worker-seed draw."""
        self._epoch_seed = seed

    def skip_next_batches(self, n: int) -> None:
        """Skip the first ``n`` batches on the next iteration only."""

        if n < 0:
            raise ValueError(f"skip_next_batches expected n >= 0, got {n}")
        self._batches_to_skip = n

    def _permute_all_indices(self) -> list[int]:
        if self.length == 0:
            return []
        if self.shuffle:
            if self._epoch_seed is not None:
                self.generator.manual_seed(self._epoch_seed)
                self._epoch_seed = None
            return torch.randperm(self.length, generator=self.generator).tolist()
        return list(range(self.length))

    def _pad_to_length(self, indices: list[int], target: int) -> list[int]:
        if target <= 0:
            return []
        if not indices:
            raise ValueError("Cannot pad empty indices to a positive target length")
        if len(indices) >= target:
            return indices[:target]
        out = list(indices)
        pos = 0
        while len(out) < target:
            out.append(indices[pos % len(indices)])
            pos += 1
        return out

    def _shard_indices(self, indices: list[int]) -> list[int]:
        if not indices:
            return []
        world_size = self.world_size
        if self.drop_last:
            total = (len(indices) // world_size) * world_size
            indices = indices[:total]
        else:
            per_rank = math.ceil(len(indices) / world_size)
            target = per_rank * world_size
            indices = self._pad_to_length(indices, target)
        per_rank = len(indices) // world_size
        start = self.rank * per_rank
        return indices[start : start + per_rank]

    def __iter__(self) -> Iterator[int]:
        shard = self._shard_indices(self._permute_all_indices())
        if self._batches_to_skip:
            offset = self._batches_to_skip * self.batch_size
            self._batches_to_skip = 0
            shard = shard[offset:]
        yield from shard

    def _per_rank_sample_count(self) -> int:
        if self.length == 0:
            return 0
        if self.drop_last:
            return self.length // self.world_size
        return math.ceil(self.length / self.world_size)

    def __len__(self) -> int:
        return self._per_rank_sample_count()


class EpochIndex(NamedTuple):
    row: int
    epoch: int


class EpochSampler(ResumableSampler):
    """Send the epoch with each row so persistent workers always see it."""

    epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[EpochIndex]:
        epoch = self.epoch
        for row in super().__iter__():
            yield EpochIndex(row, epoch)


class ScheduleIndex(NamedTuple):
    position: int
    source: int
    row: int


class ScheduleSampler(Sampler):
    """One rank's walk along a fixed index of positions.

    Rank ``r`` reads positions ``r``, ``r + world_size``, ..., so all ranks are
    at the same point of the schedule in every batch. ``seek`` places the
    sampler by the number of batches already done; an iteration then runs to the
    next multiple of ``len(self)`` batches. Past the end of the index, which
    happens when optimizer steps are skipped, positions come from ``extend``.
    """

    def __init__(
        self,
        index: np.ndarray,
        *,
        batch_size: int,
        rank: int = 0,
        world_size: int = 1,
        extend: Callable[[Sequence[int]], Iterator[np.ndarray]],
        num_sources: int,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"ScheduleSampler batch_size must be >= 1, got {batch_size}")
        if not 0 <= rank < world_size:
            raise ValueError(f"ScheduleSampler rank must be in [0, {world_size}), got {rank}")
        if not len(index) or len(index) % (batch_size * world_size):
            raise ValueError(
                f"ScheduleSampler index of {len(index)} positions is not a whole number of "
                f"batches of {batch_size} on each of {world_size} rank(s)"
            )
        self.index = index
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.num_batches = len(index) // (batch_size * world_size)
        self._extend = extend
        self._num_sources = num_sources
        self._batches_done = 0

    def __len__(self) -> int:
        return self.num_batches * self.batch_size

    def seek(self, batches_done: int) -> None:
        """Start the next iteration after ``batches_done`` batches of this rank."""
        if batches_done < 0:
            raise ValueError(f"ScheduleSampler.seek expected >= 0, got {batches_done}")
        self._batches_done = batches_done

    def _pieces(self, start: int) -> Iterator[np.ndarray]:
        """The schedule from position ``start`` on, without end."""
        for offset in range(start, len(self.index), 1 << 16):
            yield self.index[offset : offset + (1 << 16)]
        taken = np.zeros(self._num_sources, dtype=np.int64)
        for offset in range(0, len(self.index), 1 << 20):
            sources = self.index["source"][offset : offset + (1 << 20)]
            taken += np.bincount(sources, minlength=self._num_sources)
        skip = max(start - len(self.index), 0)
        for piece in self._extend(taken.tolist()):
            if skip < len(piece):
                yield piece[skip:]
            skip = max(skip - len(piece), 0)

    def __iter__(self) -> Iterator[ScheduleIndex]:
        done = self._batches_done
        stride = self.world_size
        position = done * self.batch_size * stride + self.rank
        remaining = (self.num_batches - done % self.num_batches) * self.batch_size
        start = position - self.rank
        for piece in self._pieces(start):
            chosen = piece[position - start :: stride][:remaining]
            for source, row in zip(chosen["source"].tolist(), chosen["row"].tolist()):
                yield ScheduleIndex(position, source, row)
                position += stride
            remaining -= len(chosen)
            if not remaining:
                return
            start += len(piece)
