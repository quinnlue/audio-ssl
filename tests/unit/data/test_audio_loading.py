"""Decoding, cropping, the epoch-carrying sampler, and keys in batches."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torchaudio.functional import resample

from audiossl.config import BatchConfig
from audiossl.config.batch_dataclasses import AudioBatch
from audiossl.config.run import LoaderConfig
from audiossl.data import write_dataset
from audiossl.data.dataset import (
    AudioDataset,
    collate_audio,
    crop_generator,
    validate_audio_processor,
)
from audiossl.data.decode import _read_span, open_audio
from audiossl.data.sampler import EpochIndex
from audiossl.modelling.model import AudioModel
from audiossl.modelling.processors.kaldi_fbank import KaldiFbankProcessor
from audiotrainer.audio_data import AudioDataSource
from audiotrainer.augment import AugmentationPipeline
from testkit import configs as c
from testkit.audio import encode, noise, write_tones


@pytest.mark.parametrize(
    "fmt, subtype, rate, options",
    [
        ("WAV", "PCM_16", 16_000, {}),
        ("WAV", "PCM_16", 8_000, {}),
        ("FLAC", "PCM_16", 44_100, {}),
        ("WAV", "FLOAT", 22_050, {}),
        ("OGG", "VORBIS", 16_000, {}),
        ("OGG", "VORBIS", 48_000, {}),
        ("OGG", "OPUS", 48_000, {}),
        ("MP3", None, 16_000, {}),
        ("MP3", None, 44_100, {"bitrate_mode": "VARIABLE", "compression_level": 0.5}),
    ],
)
def test_crop_equals_the_same_span_of_the_whole_clip(
    tmp_path: Path, fmt: str, subtype: str | None, rate: int, options: dict
) -> None:
    """Decoding only the span, or seeking in a codec, must not change a sample."""
    payload = encode(noise(48_000, seed=5), rate, fmt, subtype, **options)
    write_dataset([{"key": "a/b", "audio": payload}], tmp_path / "split")
    whole = AudioDataset(tmp_path / "split", sample_rate=16_000, crop_seconds=60)[0]["x"]
    crops = AudioDataset(tmp_path / "split", sample_rate=16_000, crop_seconds=0.1, crop_seed=7)
    starts = set()
    for epoch in range(40):
        crop = crops[EpochIndex(0, epoch)]["x"]
        start = int(torch.randint(len(whole) - 1600 + 1, (), generator=crop_generator(7, epoch, 0)))
        starts.add(start)
        torch.testing.assert_close(crop, whole[start : start + 1600], rtol=0, atol=2e-6)
    assert len(starts) > 30
    # Spans that end where the clip ends, where some codecs seek to the wrong place.
    for tail in (64, 300, 1_600, 3_000):
        with open_audio(payload, "soundfile") as clip:
            everything = clip.read(dtype="float32")
        with open_audio(payload, "soundfile") as clip:
            got = _read_span(clip, len(everything) - tail, tail)[:, 0]
        torch.testing.assert_close(
            torch.from_numpy(got), torch.from_numpy(everything[-tail:]), rtol=0, atol=2e-6
        )


def test_crop_is_fixed_by_seed_epoch_and_row(tmp_path: Path) -> None:
    write_tones(tmp_path / "split", count=4)

    def crop(seed: int | None, epoch: int, row: int) -> torch.Tensor:
        data = AudioDataset(tmp_path / "split", sample_rate=16_000, crop_seconds=0.05, crop_seed=seed)
        return data[EpochIndex(row, epoch)]["x"]

    torch.rand(3)  # the global stream has no say
    assert torch.equal(crop(1, 2, 3), crop(1, 2, 3))
    for other in (crop(2, 2, 3), crop(1, 3, 3), crop(1, 2, 2)):
        assert not torch.equal(crop(1, 2, 3), other)
    # Validation: always the start of the clip, whatever the epoch.
    assert torch.equal(crop(None, 0, 1), crop(None, 9, 1))


def test_resampling_and_short_clips_are_padded(tmp_path: Path) -> None:
    long, short = noise(4_000, seed=1), noise(500, seed=2)
    write_dataset(
        [{"key": "a/long", "audio": encode(long, 8_000, subtype="FLOAT")},
         {"key": "a/short", "audio": encode(short, 8_000, subtype="FLOAT")}],
        tmp_path / "split",
    )
    data = AudioDataset(tmp_path / "split", sample_rate=16_000, crop_seconds=0.25)
    batch = collate_audio([data[0], data[1]])
    assert batch.keys == ("a/long", "a/short")
    assert batch.x.shape == (2, 4_000)
    assert batch.mask.sum(dim=1).tolist() == [4_000, 1_000]
    expected = resample(torch.from_numpy(short), 8_000, 16_000)
    torch.testing.assert_close(batch.x[1, :1_000], expected, rtol=0, atol=2e-6)
    assert not batch.x[1, 1_000:].any()


@pytest.mark.parametrize("workers", [0, 2])
def test_epoch_reaches_persistent_workers_and_resume_skips(tmp_path: Path, workers: int) -> None:
    write_tones(tmp_path / "split", count=6)
    source = AudioDataSource(train=str(tmp_path / "split"), sample_rate=16_000, crop_seconds=0.02)
    batch = BatchConfig(per_device_batch_size=2)
    options = LoaderConfig(num_workers=workers, persistent_workers=workers > 0)

    def build():
        return source.make_train_loader(batch, options, generator=torch.Generator().manual_seed(11))

    def epoch(loader, number: int, skip: int = 0) -> list[tuple]:
        loader.sampler.set_epoch(number)
        loader.sampler.seed_epoch(100 + number)
        loader.sampler.skip_next_batches(skip)
        return [(item.keys, item.x) for item in loader]

    loader = build()
    epochs = [epoch(loader, 0), epoch(loader, 1)]
    by_key = [{k: x for keys, xs in e for k, x in zip(keys, xs, strict=True)} for e in epochs]
    assert set(by_key[0]) == set(by_key[1]) == {f"tones/{i:03d}" for i in range(6)}
    assert all(not torch.equal(by_key[0][key], by_key[1][key]) for key in by_key[0])

    resumed = epoch(build(), 1, skip=2)
    assert [keys for keys, _ in resumed] == [keys for keys, _ in epochs[1][2:]]
    assert torch.equal(resumed[0][1], epochs[1][2][1])


def test_every_rank_crops_a_row_the_same_way(tmp_path: Path) -> None:
    write_tones(tmp_path / "split", count=6)
    source = AudioDataSource(train=str(tmp_path / "split"), sample_rate=16_000, crop_seconds=0.02)
    seen: dict[str, torch.Tensor] = {}
    for world_size in (1, 2, 3):
        for rank in range(world_size):
            loader = source.make_train_loader(
                BatchConfig(per_device_batch_size=2), LoaderConfig(num_workers=0),
                generator=torch.Generator().manual_seed(4), rank=rank, world_size=world_size,
            )
            for batch in loader:
                for key, x in zip(batch.keys, batch.x, strict=True):
                    assert torch.equal(x, seen.setdefault(key, x))
    assert len(seen) == 6


@pytest.mark.parametrize("sr", [16_000, 22_050])
def test_kaldi_limit_is_the_processors_own_frame_count(sr: int) -> None:
    config = c.kaldi_fbank(sr=sr)
    processor = KaldiFbankProcessor(config=config)
    window, shift = processor.window_size, processor.window_shift
    longest = window + config.target_length * shift - 1  # still target_length frames

    for samples, frames in ((window, 1), (longest, config.target_length)):
        validate_audio_processor(config, sr, samples / sr)
        batch = AudioBatch(x=torch.randn(1, samples), mask=torch.ones(1, samples, dtype=torch.bool))
        assert int(processor(batch).mask.sum()) == frames
    for samples in (window - 1, longest + 1):
        with pytest.raises(ValueError, match="crop_seconds.*Kaldi frames.*target_length=32"):
            validate_audio_processor(config, sr, samples / sr)


@pytest.mark.parametrize("processor", [c.melspec(), c.kaldi_fbank(), c.wav2vec2_processor()])
def test_processor_rate_must_match(processor) -> None:
    with pytest.raises(ValueError, match=r"data.sample_rate=8000, expected .*processor.sr=16000"):
        validate_audio_processor(processor, 8_000, 0.02)
    validate_audio_processor(c.conv_processor(), 8_000, 0.02)


@pytest.mark.parametrize(
    "options",
    [{}, {"processor": c.conv_processor()}, {"processor": c.wav2vec2_processor()},
     {"processor": c.kaldi_fbank(), "embedding": c.eat_embedding()},
     {"embedding": c.conv_embedding(c.pe_conv1d(), subsampling=c.subsampling())}],
    ids=["melspec", "conv", "wav2vec2", "kaldi-eat", "conv-embedding"],
)
def test_keys_survive_every_stage(options: dict) -> None:
    if "processor" in options and not isinstance(options["processor"], type(c.kaldi_fbank())):
        options = {**options, "tokenizer": c.noop_tokenizer()}
    model = AudioModel(c.model(**options))
    keys = ("a/1", "a/2")
    batch = AudioBatch(
        x=torch.randn(2, 1_600), mask=torch.ones(2, 1_600, dtype=torch.bool), keys=keys
    )
    batch = AugmentationPipeline(c.training(c.mae_objective()).trainer.augmentor)(batch)
    batch = batch.to("cpu", non_blocking=True).to(torch.device("meta")).to("meta")
    assert batch.keys == keys
    batch = AudioBatch(
        x=torch.randn(2, 1_600), mask=torch.ones(2, 1_600, dtype=torch.bool), keys=keys
    )
    processed = model.processor(batch)
    tokenized = model.tokenizer(processed)
    embedded = model.embed(tokenized, layout=model.token_layout(processed))
    assert processed.keys == tokenized.keys == embedded.keys == keys


def test_keys_must_match_the_batch() -> None:
    with pytest.raises(ValueError, match="keys length"):
        AudioBatch(x=torch.zeros(2, 4), mask=torch.ones(2, 4, dtype=torch.bool), keys=("a/1",))
