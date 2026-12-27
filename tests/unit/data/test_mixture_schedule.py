"""The mixture schedule and its sampler: order, shares, prefixes and ranks."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from audiossl.data.sampler import ScheduleSampler
from audiossl.data.schedule import (
    INDEX_DTYPE,
    Schedule,
    SourceRows,
    _Walk,
    integer_weights,
)


def _sources(sizes, *, seed: int = 0, offset: int = 100) -> list[SourceRows]:
    """Sources of ``sizes`` rows with row numbers from ``offset`` and random lengths."""
    rng = np.random.default_rng(seed)
    return [
        SourceRows(np.arange(n) + offset * (i + 1), rng.integers(100_000, 2_000_000, size=n))
        for i, n in enumerate(sizes)
    ]


def _take(schedule: Schedule, length: int, **kwargs) -> np.ndarray:
    return np.concatenate(list(schedule.first(length, **kwargs)))


def _by_hand(sources, weights, unit: str, seed: int, length: int) -> list[tuple[int, int]]:
    """The same rule one position at a time, in exact fractions."""
    weights = [Fraction(str(w)) for w in weights]
    walks = [_Walk(source, seed=seed, number=i) for i, source in enumerate(sources)]
    given, units, out = [0] * len(walks), [0] * len(walks), []
    for _ in range(length):
        i = min(range(len(walks)), key=lambda i: (Fraction(units[i]) / weights[i], i))
        index = int(walks[i].take(given[i], 1)[0])
        out.append((i, int(walks[i].rows[index])))
        given[i] += 1
        units[i] += int(walks[i].micros[index]) if unit == "seconds" else 1
    return out


CASES = [
    ((7, 3), (0.7, 0.3)),
    ((5, 11), (0.5, 0.5)),
    ((4, 9, 2), (1, 2, 3)),
    ((13, 1, 6), (0.9, 0.05, 0.05)),
    ((8, 8), (1 / 3, 2 / 3)),
]


@pytest.mark.parametrize("unit", ["examples", "seconds"])
@pytest.mark.parametrize("sizes, weights", CASES)
@pytest.mark.parametrize("seed", [0, 1, 7])
def test_schedule_is_the_exact_rule(sizes, weights, seed, unit) -> None:
    sources = _sources(sizes, seed=seed)
    got = _take(Schedule(sources, weights, unit=unit, seed=seed), 300)
    assert list(zip(got["source"].tolist(), got["row"].tolist())) == _by_hand(
        sources, weights, unit, seed, 300
    )


def test_exact_ties_go_to_the_source_listed_first() -> None:
    # 0.7 and 0.3 meet exactly at every tenth position; floats would disagree.
    got = _take(Schedule(_sources((50, 50)), (0.7, 0.3), unit="examples", seed=0), 1000)
    for start in range(0, 1000, 10):
        assert got["source"][start : start + 2].tolist() == [0, 1]
        assert (got["source"][start : start + 10] == 0).sum() == 7


@pytest.mark.parametrize("unit", ["examples", "seconds"])
@pytest.mark.parametrize("seed", range(4))
def test_a_longer_schedule_starts_with_the_shorter_one(unit, seed) -> None:
    """Over several reshuffles, lengths and ways of building it in pieces."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 40, size=int(rng.integers(1, 4))).tolist()
    weights = rng.uniform(0.05, 5.0, size=len(sizes)).tolist()
    schedule = lambda: Schedule(_sources(sizes, seed=seed), weights, unit=unit, seed=seed)
    full = _take(schedule(), 20_000)
    for chunk in (2, 3, 17, 4096):
        length = int(rng.integers(1, 3000 if chunk < 17 else 20_000))
        assert np.array_equal(_take(schedule(), length, chunk=chunk), full[:length])


def test_passes_shuffle_without_replacement_and_differ() -> None:
    sources = _sources((1000, 3))
    got = _take(Schedule(sources, (0.5, 0.5), unit="examples", seed=0), 200_000)
    for number, source in enumerate(sources):
        rows = got["row"][got["source"] == number]
        n = len(source.rows)
        passes = rows[: len(rows) // n * n].reshape(-1, n)
        assert (np.sort(passes, axis=1) == np.sort(source.rows)).all()
        assert len(np.unique(passes, axis=0)) > 1
    # 3 rows pass through several shuffle blocks and use all 6 orders.
    rows = got["row"][got["source"] == 1][:99_999].reshape(-1, 3)
    assert len(np.unique(rows, axis=0)) == 6
    other = _take(Schedule(sources, (0.5, 0.5), unit="examples", seed=1), 2000)
    assert not np.array_equal(other, got[:2000])


@pytest.mark.parametrize("unit", ["examples", "seconds"])
def test_shares_follow_the_weights(unit) -> None:
    sources = _sources((50, 30, 20), seed=3)
    # Source 0 holds long clips and source 2 short ones, so the units differ a lot.
    sources = [
        SourceRows(s.rows, s.micros * factor) for s, factor in zip(sources, (8, 2, 1))
    ]
    weights = (0.6, 0.3, 0.1)
    schedule = Schedule(sources, weights, unit=unit, seed=0)
    taken = schedule.count(20_000)
    seconds = schedule.seconds(taken)
    amounts = np.array(taken if unit == "examples" else seconds, dtype=float)
    assert amounts / amounts.sum() == pytest.approx(weights, abs=2e-3)
    other = np.array(seconds if unit == "examples" else taken, dtype=float)
    assert other / other.sum() != pytest.approx(weights, abs=0.05)
    # The running share never strays by more than about one clip.
    got = _take(schedule, 20_000)
    lengths = {int(r): int(m) for s in sources for r, m in zip(s.rows, s.micros)}
    size = np.array([1 if unit == "examples" else lengths[r] for r in got["row"].tolist()])
    totals = np.cumsum(size)
    for number, weight in enumerate(weights):
        mine = np.cumsum(size * (got["source"] == number))
        assert np.abs(mine - weight * totals).max() <= 2 * size.max()


@pytest.mark.parametrize("unit", ["examples", "seconds"])
def test_continuing_from_counts_gives_the_rest(unit) -> None:
    schedule = Schedule(_sources((9, 4)), (2, 1), unit=unit, seed=5)
    full = _take(schedule, 5000)
    for cut in (1, 7, 1234):
        taken = np.bincount(full["source"][:cut], minlength=2).tolist()
        rest = []
        for piece in schedule.positions(taken, chunk=64):
            rest.append(piece)
            if sum(map(len, rest)) >= 5000 - cut:
                break
        assert np.array_equal(np.concatenate(rest)[: 5000 - cut], full[cut:])


def test_write_replaces_the_file_and_leaves_an_open_map_alone(tmp_path) -> None:
    schedule = Schedule(_sources((9, 4)), (2, 1), unit="seconds", seed=0)
    path = tmp_path / "data" / "index.npy"
    assert schedule.write(path, 100) == schedule.count(100)
    short = np.load(path, mmap_mode="r")
    assert short.dtype == INDEX_DTYPE and short.dtype.itemsize == 12
    schedule.write(path, 1000)
    long = np.load(path, mmap_mode="r")
    assert np.array_equal(long[:100], short) and len(short) == 100 and len(long) == 1000
    assert [p.name for p in path.parent.iterdir()] == ["index.npy"]


def test_weights_become_the_smallest_integers() -> None:
    assert integer_weights([0.7, 0.3]) == [7, 3]
    assert integer_weights([70, 30]) == [7, 3]
    assert integer_weights([1 / 3, 2 / 3]) == [1, 2]
    fine = integer_weights([4.016308602771665, 2.9317020785186205, 0.515936779089976])
    assert Fraction(fine[1], fine[0]) == Fraction("2.9317020785186205") / Fraction("4.016308602771665")
    assert integer_weights([1e-12, 1.0]) == [1, 10**12]
    for bad in (0, -1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="weight="):
            integer_weights([1.0, bad])


def _sampler(schedule, length, **kwargs) -> ScheduleSampler:
    return ScheduleSampler(
        _take(schedule, length), extend=schedule.positions, num_sources=2, **kwargs
    )


@pytest.mark.parametrize("world_size", [1, 2, 3])
def test_ranks_read_every_position_once_in_step(world_size) -> None:
    schedule = Schedule(_sources((9, 4)), (2, 1), unit="seconds", seed=0)
    length = 10 * 4 * world_size
    full = _take(schedule, length)
    for rank in range(world_size):
        sampler = _sampler(schedule, length, batch_size=4, rank=rank, world_size=world_size)
        assert len(sampler) == 40 and sampler.num_batches == 10
        items = list(sampler)
        assert [item.position for item in items] == list(range(rank, length, world_size))
        assert [(i.source, i.row) for i in items] == [
            (int(full[p]["source"]), int(full[p]["row"])) for p in range(rank, length, world_size)
        ]


@pytest.mark.parametrize("done", [0, 3, 9, 10, 17, 25])
def test_seek_resumes_and_runs_past_the_end_of_the_index(done) -> None:
    """Ten batches are indexed; later ones continue the schedule, never from 0."""
    schedule = Schedule(_sources((9, 4)), (2, 1), unit="seconds", seed=0)
    world, batch = 2, 3
    full = _take(schedule, 40 * batch * world)
    sampler = _sampler(schedule, 10 * batch * world, batch_size=batch, rank=1, world_size=world)
    sampler.seek(done)
    items = list(sampler)
    positions = [item.position for item in items]
    # One iteration ends at the next multiple of the index length.
    end = (done // 10 + 1) * 10 * batch * world
    assert positions == list(range(done * batch * world + 1, end, world))
    assert [(i.source, i.row) for i in items] == [
        (int(full[p]["source"]), int(full[p]["row"])) for p in positions
    ]


def test_index_must_hold_whole_batches() -> None:
    schedule = Schedule(_sources((9, 4)), (2, 1), unit="examples", seed=0)
    with pytest.raises(ValueError, match="whole number of batches"):
        _sampler(schedule, 10, batch_size=4)


def test_long_rows_cannot_wrap_the_schedule_totals() -> None:
    micros = 2**62
    sources = [SourceRows(np.array([i]), np.array([micros])) for i in range(2)]
    schedule = Schedule(sources, [1, 1], unit="seconds", seed=0)
    pieces = schedule.positions(chunk=4)
    first = next(pieces)
    assert len(first) > 0
    assert first["source"].tolist() == ([0, 1] * len(first))[:len(first)]
    assert schedule.seconds([5, 7]) == [5 * micros / 1e6, 7 * micros / 1e6]


def test_merge_advances_even_at_a_large_start_position() -> None:
    schedule = Schedule(_sources((1,)), [1], unit="examples", seed=0)
    first = next(schedule.positions([2**54], chunk=2))
    assert len(first) > 0


@pytest.mark.parametrize("weights", [(0.111111111, 0.333333333), (5.1e-10, 1e-9), (1e-300, 1e300)])
def test_decimal_weights_keep_their_exact_ratio(weights) -> None:
    sources = _sources((3, 5))
    got = _take(Schedule(sources, weights, unit="examples", seed=0), 500, chunk=29)
    assert got.tolist() == _by_hand(sources, weights, "examples", 0, 500)


def test_large_close_times_are_ordered_exactly() -> None:
    schedule = Schedule(_sources((1, 1)), [1, 1], unit="examples", seed=0)
    piece = next(schedule.positions([2**54 + 1, 2**54], chunk=2))
    assert piece["source"][0] == 1
