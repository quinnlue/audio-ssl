"""Plugin loading, synthetic data, and resumable sampling."""

from __future__ import annotations

import multiprocessing as mp
import textwrap
from pathlib import Path

import pytest
import torch
from audiossl.config import BatchConfig
from audiossl.config.run import LoaderConfig

from audiotrainer.data import DataSource, ResumableSampler, make_loader
from audiotrainer.plugins import (
    DATA_SOURCES,
    EVALS,
    Eval,
    load_plugins,
    register_data,
    register_eval,
)


@pytest.fixture(autouse=True)
def _restore_plugin_registries():
    import audiotrainer.plugins as plugins_mod

    ds_state = DATA_SOURCES.snapshot()
    ev_state = EVALS.snapshot()
    loaded_sources = dict(plugins_mod._LOADED_RECORDS)
    registered_sources = dict(plugins_mod._PLUGIN_REGISTRATIONS)
    yield
    DATA_SOURCES.restore(ds_state)
    EVALS.restore(ev_state)
    plugins_mod._LOADED_RECORDS.clear()
    plugins_mod._LOADED_RECORDS.update(loaded_sources)
    plugins_mod._PLUGIN_REGISTRATIONS.clear()
    plugins_mod._PLUGIN_REGISTRATIONS.update(registered_sources)


def test_synthetic_registers_on_import():
    import audiotrainer.synthetic_data  # noqa: F401

    assert "synthetic" in DATA_SOURCES
    cls = DATA_SOURCES["synthetic"]
    assert getattr(cls, "type_name", None) == "synthetic"
    source = cls(num_examples=4, length=100, seed=1)
    loader = source.make_train_loader(
        BatchConfig(per_device_batch_size=2),
        LoaderConfig(),
        generator=torch.Generator().manual_seed(0),
    )
    assert len(loader) == 2
    batch = next(iter(loader))
    assert batch.x.shape[0] == 2


def test_register_data_decorator_registers_dataclass():
    @register_data("dynamic_set")
    class DynamicSet(DataSource):
        items: int = 3

        def fingerprint(self) -> str:
            return f"dynamic-{self.items}"

        def make_train_loader(
            self,
            batch,
            loader,
            *,
            generator,
            rank: int = 0,
            world_size: int = 1,
        ):
            from torch.utils.data import Dataset

            class _DS(Dataset):
                def __len__(self):
                    return self.outer.items

                def __getitem__(self, index: int):
                    return {"x": torch.full((8,), float(index))}

            ds = _DS()
            ds.outer = self
            from audiotrainer.collate_fn import collate_fn

            return make_loader(
                ds,
                batch,
                loader,
                generator=generator,
                collate_fn=collate_fn,
                rank=rank,
                world_size=world_size,
            )

    inst = DynamicSet(items=5)
    assert DynamicSet.type_name == "dynamic_set"
    assert DATA_SOURCES["dynamic_set"] is DynamicSet


def test_duplicate_data_registration_rejected():
    with pytest.raises(ValueError, match="already registered"):

        @register_data("dup_data")
        class A(DataSource):
            def fingerprint(self):
                return "a"

            def make_train_loader(self, *a, **k):
                raise NotImplementedError

        @register_data("dup_data")
        class B(DataSource):
            def fingerprint(self):
                return "b"

            def make_train_loader(self, *a, **k):
                raise NotImplementedError


def test_register_eval_sets_type_name():
    @register_eval("noop_eval")
    class NoopEval(Eval):
        tag: str = "t"

    assert NoopEval.type_name == "noop_eval"
    assert EVALS["noop_eval"] is NoopEval


def test_plugin_registration_rejects_reserved_and_unknown_fields():
    with pytest.raises(ValueError, match="reserved.*type"):

        @register_data("reserved_data")
        class ReservedData(DataSource):
            type: str

    with pytest.raises(ValueError, match="reserved.*weights"):

        @register_eval("reserved_eval")
        class ReservedEval(Eval):
            weights: str

    with pytest.raises(ValueError, match="operational_fields.*rot"):

        @register_data("misspelled_root")
        class MisspelledRoot(DataSource):
            root: str
            operational_fields = frozenset({"rot"})


def test_synthetic_validation_keeps_partial_batches():
    from audiotrainer.synthetic_data import SyntheticDataSource

    source = SyntheticDataSource(num_val_examples=3, num_classes=2)
    loader = source.make_val_loader(
        BatchConfig(per_device_batch_size=4, drop_last=True, shuffle=True),
        LoaderConfig(),
        generator=torch.Generator().manual_seed(0),
    )

    assert len(loader) == 1
    assert next(iter(loader)).labels.tolist() == [0, 1, 0]


def _plugin_source() -> str:
    return textwrap.dedent(
        """
        import torch
        from torch.utils.data import Dataset
        from audiotrainer.collate_fn import collate_fn
        from audiotrainer.data import DataSource, make_loader
        from audiotrainer.plugins import register_data, register_eval, Eval

        class _Rows(Dataset):
            def __init__(self, n):
                self.n = n
            def __len__(self):
                return self.n
            def __getitem__(self, i):
                return {"x": torch.full((16,), float(i))}

        def _collate_rows(items):
            return collate_fn({"x": [item["x"] for item in items]})

        @register_data("file_plugin_data")
        class FilePluginData(DataSource):
            count: int = 24
            def fingerprint(self):
                return "file-plugin"
            def make_train_loader(self, batch, loader, *, generator, rank=0, world_size=1):
                return make_loader(
                    _Rows(self.count), batch, loader, generator=generator,
                    collate_fn=_collate_rows, rank=rank, world_size=world_size,
                )
            def make_val_loader(self, batch, loader, *, generator):
                return None

        @register_eval("file_plugin_eval")
        class FilePluginEval(Eval):
            note: str = "x"
            def run(self, **_kwargs):
                raise NotImplementedError
        """
    )


def test_load_plugins_records_sha_and_registers(tmp_path: Path):
    plugin = tmp_path / "my_plugin.py"
    plugin.write_text(_plugin_source())
    records = load_plugins(["my_plugin.py"], tmp_path)
    assert len(records) == 1
    assert records[0].path == str(plugin.resolve())
    assert len(records[0].sha256) == 64
    assert "file_plugin_data" in DATA_SOURCES
    assert "file_plugin_eval" in EVALS
    again = load_plugins(["my_plugin.py"], tmp_path)
    assert len(again) == 1
    assert again[0].path == records[0].path
    assert again[0].sha256 == records[0].sha256


def test_failed_plugin_import_rolls_back_registry(tmp_path: Path):
    plugin = tmp_path / "broken_plugin.py"
    plugin.write_text(
        """
from audiotrainer.data import DataSource
from audiotrainer.plugins import register_data

@register_data("broken_half")
class Half(DataSource):
    n: int = 1
    def fingerprint(self):
        return "half"
    def make_train_loader(self, *a, **k):
        raise NotImplementedError

raise RuntimeError("plugin failed after register")
"""
    )
    before = set(DATA_SOURCES)
    with pytest.raises(ImportError):
        load_plugins(["broken_plugin.py"], tmp_path)
    assert set(DATA_SOURCES) == before
    assert "broken_half" not in DATA_SOURCES


def test_reload_returns_import_time_sha_not_post_edit_disk(tmp_path: Path):
    plugin = tmp_path / "sha_plugin.py"
    plugin.write_text(_plugin_source().replace("file_plugin_data", "sha_plugin_data"))
    first = load_plugins(["sha_plugin.py"], tmp_path)[0]
    plugin.write_text("# changed on disk\n")
    second = load_plugins(["sha_plugin.py"], tmp_path)[0]
    assert second.sha256 == first.sha256
    assert second.path == first.path


def _worker_smoke(plugin_dir: str, plugin_file: str, start_method: str) -> None:
    import audiotrainer.plugins as plugins_mod
    from audiotrainer.plugins import DATA_SOURCES

    plugins_mod.load_plugins([plugin_file], plugin_dir)
    cls = DATA_SOURCES["file_plugin_data"]
    data = cls(count=32)
    loader = data.make_train_loader(
        BatchConfig(per_device_batch_size=4, drop_last=True),
        LoaderConfig(num_workers=2),
        generator=torch.Generator().manual_seed(7),
    )
    loader.multiprocessing_context = start_method
    seen = 0
    for batch in loader:
        seen += batch.x.shape[0]
    assert seen > 0


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_plugin_train_loader_with_workers(tmp_path: Path, start_method: str):
    plugin_file = f"worker_{start_method}_plugin.py"
    plugin = tmp_path / plugin_file
    plugin.write_text(_plugin_source())
    ctx = mp.get_context(start_method)
    proc = ctx.Process(target=_worker_smoke, args=(str(tmp_path), plugin_file, start_method))
    proc.start()
    proc.join(timeout=120)
    if proc.is_alive():
        proc.kill()
        proc.join()
        pytest.fail(f"{start_method} DataLoader workers timed out")
    assert proc.exitcode == 0, f"worker process failed with {proc.exitcode}"


def _shard_lengths(length: int, world_size: int, *, drop_last: bool) -> list[int]:
    gens = [torch.Generator().manual_seed(99) for _ in range(world_size)]
    lengths = []
    for rank in range(world_size):
        sampler = ResumableSampler(
            length,
            batch_size=2,
            shuffle=True,
            generator=gens[rank],
            drop_last=drop_last,
            rank=rank,
            world_size=world_size,
        )
        lengths.append(len(sampler))
    return lengths


@pytest.mark.parametrize("world_size", [1, 2, 3])
def test_resumable_sampler_shards_equal_length(world_size: int):
    assert _shard_lengths(17, world_size, drop_last=False) == [
        (17 + world_size - 1) // world_size
    ] * world_size
    assert _shard_lengths(17, world_size, drop_last=True) == [17 // world_size] * world_size


def _collect_indices(
    length: int,
    *,
    world_size: int,
    rank: int,
    drop_last: bool,
    seed: int,
) -> list[int]:
    gen = torch.Generator().manual_seed(seed)
    sampler = ResumableSampler(
        length,
        batch_size=3,
        shuffle=False,
        generator=gen,
        drop_last=drop_last,
        rank=rank,
        world_size=world_size,
    )
    return list(sampler)


def test_resumable_sampler_pads_small_dataset_by_cycling():
    """Padding must work when world_size exceeds len(dataset)."""
    length = 2
    world_size = 5
    seed = 3
    shards = [
        _collect_indices(length, world_size=world_size, rank=r, drop_last=False, seed=seed)
        for r in range(world_size)
    ]
    assert all(len(shard) == 1 for shard in shards)
    assert sum(shards, []) == [0, 1, 0, 1, 0]


def test_resumable_sampler_covers_indices_with_padding():
    world_size = 3
    length = 10
    seed = 1
    shards = [
        _collect_indices(length, world_size=world_size, rank=r, drop_last=False, seed=seed)
        for r in range(world_size)
    ]
    assert len({len(s) for s in shards}) == 1
    flat = [i for shard in shards for i in shard]
    assert len(flat) >= length
    assert set(flat) == set(range(length))


def _batch_index_lists(sampler: ResumableSampler, batch_size: int) -> list[list[int]]:
    batch: list[int] = []
    out: list[list[int]] = []
    for idx in sampler:
        batch.append(idx)
        if len(batch) == batch_size:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out


def test_skip_next_batches_matches_tail():
    gen = torch.Generator().manual_seed(42)
    sampler = ResumableSampler(
        20,
        batch_size=4,
        shuffle=True,
        generator=gen,
        drop_last=False,
        rank=0,
        world_size=1,
    )
    expected = _batch_index_lists(
        ResumableSampler(
            20,
            batch_size=4,
            shuffle=True,
            generator=torch.Generator().manual_seed(42),
            drop_last=False,
        ),
        4,
    )
    skip_n = 2
    sampler.skip_next_batches(skip_n)
    skipped = _batch_index_lists(sampler, 4)
    assert skipped == expected[skip_n:]
    assert len(sampler) == 20


def test_make_loader_exposes_shared_generator():
    from torch.utils.data import Dataset

    class _One(Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, i):
            return {"x": torch.tensor([float(i)])}

    from audiotrainer.collate_fn import collate_fn

    gen = torch.Generator().manual_seed(0)
    loader = make_loader(
        _One(),
        BatchConfig(per_device_batch_size=2),
        LoaderConfig(),
        generator=gen,
        collate_fn=collate_fn,
    )
    assert loader.generator is gen
    assert loader.sampler.generator is gen
