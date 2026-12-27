"""The ``realssl.audio`` format: writing, checking and what each failure says."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from datasets import Audio, Dataset, DatasetInfo, Features, Value, load_from_disk

from audiossl.data import write_dataset
from audiossl.data.dataset import AudioDataset
from audiossl.data.format import check_dataset, read_manifest
from testkit.audio import encode, noise

RATE = 16_000


def _read(directory: Path) -> list[np.ndarray]:
    dataset = AudioDataset(directory, sample_rate=RATE, crop_seconds=10.0)
    return [dataset[index]["x"].numpy() for index in range(len(dataset))]


@pytest.mark.parametrize(
    "fmt, subtype, tolerance",
    [("WAV", "PCM_16", 1e-4), ("WAV", "FLOAT", 0.0), ("FLAC", "PCM_24", 1e-6)],
)
def test_write_then_read_encoded(tmp_path: Path, fmt: str, subtype: str, tolerance: float) -> None:
    waves = [noise(900, seed=1), noise(1_700, seed=2, channels=2)]
    paths = []
    for index, wave in enumerate(waves):
        paths.append(tmp_path / f"{index}.{fmt.lower()}")
        paths[-1].write_bytes(encode(wave, RATE, fmt, subtype))
    write_dataset(
        ({"key": f"set/{p.stem}", "audio": p} for p in paths), tmp_path / "split"
    )

    read = _read(tmp_path / "split")
    np.testing.assert_allclose(read[0], waves[0], atol=tolerance)
    np.testing.assert_allclose(read[1], waves[1].mean(axis=1), atol=tolerance)
    report = check_dataset(tmp_path / "split")
    assert report["num_examples"] == report["decoded_examples"] == 2
    assert report["total_seconds"] == pytest.approx(2_600 / RATE)


@pytest.mark.parametrize("decoder, dtype, scale", [("pcm_s16le", "<i2", 32768), ("pcm_f32le", "<f4", 1)])
def test_write_then_read_pcm(tmp_path: Path, decoder: str, dtype: str, scale: int) -> None:
    stereo = np.round(noise(1_200, seed=3, channels=2) * scale).astype(dtype) if scale > 1 else (
        noise(1_200, seed=3, channels=2).astype(dtype)
    )
    write_dataset(
        [{"key": "raw/a", "audio": stereo.tobytes(), "sampling_rate": RATE, "label": np.int64(1)}],
        tmp_path / "split",
        decoder=decoder,
        channels=2,
    )
    manifest = read_manifest(tmp_path / "split")
    assert (manifest.decoder, manifest.channels) == (decoder, 2)
    np.testing.assert_allclose(
        _read(tmp_path / "split")[0], stereo.astype("float32").mean(axis=1) / scale, atol=1e-6
    )
    assert check_dataset(tmp_path / "split")["total_seconds"] == pytest.approx(1_200 / RATE)


def test_content_hash_covers_keys_bytes_rate_and_labels(tmp_path: Path) -> None:
    """The documented scheme, so the same data hashes the same on any machine."""
    payload = np.arange(8, dtype="<i2").tobytes()

    def write(name: str, **changes) -> str:
        row = {"key": "a/b", "audio": payload, "sampling_rate": 8_000, "label": 2, **changes}
        row = {column: value for column, value in row.items() if value is not None}
        write_dataset([row], tmp_path / name, decoder="pcm_s16le", channels=1)
        return read_manifest(tmp_path / name).content_sha256

    expected = hashlib.sha256()
    for field in (b"a/b", payload):
        expected.update(struct.pack(">Q", len(field)) + field)
    expected.update(struct.pack(">Iq", 8_000, 2))
    assert write("base") == write("again") == expected.hexdigest()
    others = [
        write("key", key="a/c"),
        write("bytes", audio=payload[::-1]),
        write("rate", sampling_rate=16_000),
        write("label", label=1),
        write("unlabelled", label=None),
    ]
    assert len({expected.hexdigest(), *others}) == 6


def test_extra_columns_are_kept_and_audio_is_not_decoding(tmp_path: Path) -> None:
    rows = [
        {"key": "x/one two", "audio": encode(noise(400), RATE), "speaker": "p1", "snr": 3.5},
        {"key": "x/nested/3", "audio": encode(noise(400), RATE), "speaker": None, "snr": 1.0},
    ]
    write_dataset(rows, tmp_path / "split")
    saved = load_from_disk(str(tmp_path / "split"))
    assert saved.features["audio"] == Audio(decode=False)
    assert saved["speaker"][:] == ["p1", None]
    assert saved["snr"][:] == [3.5, 1.0]
    assert "speaker" not in AudioDataset(
        tmp_path / "split", sample_rate=RATE, crop_seconds=1.0
    ).rows.column_names


def _rows(*changes: dict) -> list[dict]:
    wave = encode(noise(400), RATE)
    return [{"key": f"s/{i}", "audio": wave, **change} for i, change in enumerate(changes)]


@pytest.mark.parametrize(
    "rows, options, message",
    [
        ([], {}, "num_examples=0"),
        (_rows({}, {"key": "s/0"}), {}, r"key='s/0'.*duplicate"),
        (_rows({"key": "7"}), {}, r"key='7'.*<source>/<id>"),
        (_rows({"key": 7}), {}, "key=7"),
        (_rows({"audio": b""}), {}, r"key 's/0': audio must hold"),
        (_rows({"audio": encode(noise(0), RATE)}), {}, "at least one audio frame"),
        (_rows({"audio": b"not audio"}), {}, r"key 's/0': audio must hold"),
        (_rows({"audio": "/no/such.wav"}), {}, "a readable audio file"),
        (_rows({"label": 0}, {}), {}, r"key 's/1': label=None"),
        (_rows({}, {"label": 0}), {}, r"key 's/1': columns=\['label'\]"),
        (_rows({"label": 2}), {"label_names": ["a", "b"]}, r"label=2, expected an integer in \[0, 2\)"),
        (_rows({}), {"label_names": ["a"]}, "row 0 has no 'label'"),
        (_rows({"note": None}), {}, "column 'note' is None in row 0"),
        (_rows({"note": 1}, {"note": "one"}), {}, r"cannot store extra columns \['note'\]"),
        (_rows({}), {"decoder": "ffmpeg"}, "decoder='ffmpeg'"),
        (_rows({}), {"decoder": "pcm_s16le"}, "channels=None"),
        (_rows({}), {"decoder": "pcm_s16le", "channels": 1}, "sampling_rate=None"),
    ],
)
def test_writer_refuses_bad_input_and_leaves_nothing(
    tmp_path: Path, rows: list, options: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        write_dataset(rows, tmp_path / "split", **options)
    assert list(tmp_path.iterdir()) == []


def test_writer_never_overwrites_but_fills_an_empty_folder(tmp_path: Path) -> None:
    (tmp_path / "split").mkdir()
    write_dataset(_rows({}), tmp_path / "split")
    before = read_manifest(tmp_path / "split")
    with pytest.raises(ValueError, match="absent or an empty directory"):
        write_dataset(_rows({}, {}), tmp_path / "split")
    assert read_manifest(tmp_path / "split") == before


def test_killed_writer_leaves_no_split(tmp_path: Path) -> None:
    script = (
        "import os, sys\n"
        "from audiossl.data import write_dataset\n"
        "from testkit.audio import tone_rows\n"
        "def rows():\n"
        "    yield from tone_rows(40)\n"
        "    os._exit(9)\n"
        "write_dataset(rows(), sys.argv[1])\n"
    )
    tests = str(Path(__file__).resolve().parents[2])
    result = subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path.insert(0, {tests!r})\n{script}",
         str(tmp_path / "split")],
        timeout=120,
        check=False,
    )
    assert result.returncode == 9
    assert not (tmp_path / "split").exists()
    assert not list(tmp_path.glob("*/audiodata.json"))


# ------------------------------------------------------------ damaged files

_VBR = {"bitrate_mode": "VARIABLE", "compression_level": 0.5}


def _with_id3(payload: bytes, size: int = 300) -> bytes:
    syncsafe = bytes((size >> shift) & 0x7F for shift in (21, 14, 7, 0))
    return b"ID3\x03\x00\x00" + syncsafe + bytes(size) + payload


def _without_first_frame(payload: bytes) -> bytes:
    """Drop the Xing/Info frame: the file then states no length at all."""
    return payload[payload.index(payload[:2], 4) :]


def _set_sizes(wav: bytes, *, riff: int | None = None, data: int) -> bytes:
    out = bytearray(wav)
    if riff is not None:
        out[4:8] = riff.to_bytes(4, "little")
    at = wav.index(b"data") + 4
    out[at : at + 4] = data.to_bytes(4, "little")
    return bytes(out)


@pytest.mark.parametrize(
    "fmt, subtype, options, keep",
    [
        ("WAV", "PCM_16", {}, 0.5),
        ("WAV", "PCM_16", {}, 0.999),
        ("WAV", "IMA_ADPCM", {}, 0.5),
        ("WAV", "MS_ADPCM", {}, 0.95),
        ("WAV", "GSM610", {}, 0.5),
        ("RF64", "PCM_16", {}, 0.5),
        ("FLAC", "PCM_16", {}, 0.5),
        ("MP3", None, {}, 0.5),
        ("MP3", None, {}, 0.95),
        ("MP3", None, _VBR, 0.5),
    ],
)
def test_a_cut_off_file_is_refused(
    tmp_path: Path, fmt: str, subtype: str | None, options: dict, keep: float
) -> None:
    rate = 8_000 if subtype == "GSM610" else RATE
    payload = encode(noise(2 * rate), rate, fmt, subtype, **options)
    write_dataset([{"key": "a/whole", "audio": payload}], tmp_path / "whole")
    cut = payload[: int(len(payload) * keep)]
    for name, damaged in [("plain", cut), ("tagged", _with_id3(cut) if fmt == "MP3" else cut)]:
        with pytest.raises(ValueError, match=r"key 'a/cut': audio must hold"):
            write_dataset([{"key": "a/cut", "audio": damaged}], tmp_path / name)
        assert not (tmp_path / name).exists()


@pytest.mark.parametrize("rate", [8_000, 16_000, 44_100])
@pytest.mark.parametrize("options", [{}, _VBR], ids=["cbr", "vbr"])
def test_complete_mp3_files_are_accepted(tmp_path: Path, rate: int, options: dict) -> None:
    """Including ones whose frame count libsndfile can only estimate."""
    long = encode(noise(2 * rate, seed=1), rate, "MP3", **options)
    short = encode(noise(rate // 20), rate, "MP3", **options)
    files = [long, short, _with_id3(long), _without_first_frame(long), long + bytes(100)]
    write_dataset(
        [{"key": f"a/{i}", "audio": payload} for i, payload in enumerate(files)],
        tmp_path / "split",
    )
    assert check_dataset(tmp_path / "split")["num_examples"] == len(files)


def test_wav_sizes_that_lose_no_audio_are_accepted(tmp_path: Path) -> None:
    wav = encode(noise(1_000), RATE, subtype="PCM_16")
    files = [
        _set_sizes(wav, riff=0xFFFFFFFF, data=0xFFFFFFFF),  # written to a pipe
        _set_sizes(wav, riff=8, data=0),  # never closed
        _set_sizes(wav, data=2_001),  # one byte more than there is, no whole sample
        wav + b"LIST\x40\x00\x00\x00cut",  # only trailing metadata is cut
    ]
    write_dataset(
        [{"key": f"a/{i}", "audio": payload} for i, payload in enumerate(files)],
        tmp_path / "split",
    )
    assert check_dataset(tmp_path / "split")["total_seconds"] == pytest.approx(4_000 / RATE)


# ------------------------------------------------------------ data check


def _save(directory: Path, columns: dict, manifest: dict, features: dict | None = None) -> None:
    """Write a split by hand, so it can hold what ``write_dataset`` refuses."""
    kinds = {
        "key": Value("string"),
        "audio": {"bytes": Value("binary"), "path": Value("string")},
        "duration": Value("float64"),
        "sampling_rate": Value("int32"),
        "label": Value("int64"),
        **(features or {}),
    }
    kinds = Features({name: kinds[name] for name in columns})
    Dataset.from_dict(columns, features=kinds).save_to_disk(str(directory))
    if "audio" in columns and not (features or {}).get("audio"):
        info = DatasetInfo.from_directory(str(directory))
        info.features["audio"] = Audio(decode=False)
        info.write_to_directory(str(directory))
    (directory / "audiodata.json").write_text(json.dumps(manifest), encoding="utf-8")


def _good(tmp_path: Path) -> tuple[dict, dict]:
    wave = encode(noise(1_600), RATE)
    write_dataset(
        [{"key": f"s/{i}", "audio": wave, "label": 0} for i in range(3)],
        tmp_path / "good",
        label_names=["only"],
    )
    saved = load_from_disk(str(tmp_path / "good"))
    columns = {name: list(saved[name][:]) for name in saved.column_names}
    manifest = json.loads((tmp_path / "good" / "audiodata.json").read_text(encoding="utf-8"))
    return columns, manifest


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("format", "other", "format='other'"),
        ("version", 2, "version=2"),
        ("decoder", None, "decoder=None, expected soundfile, pcm_s16le, pcm_f32le"),
        ("decoder", "pcm_s16le", "channels=None"),
        ("channels", 2, "channels=2"),
        ("num_examples", 4, r"num_examples=4, expected 3"),
        ("num_examples", "3", "num_examples='3'"),
        ("total_seconds", 9.0, "total_seconds=9.0"),
        ("content_sha256", "0" * 64, "content_sha256='000"),
        ("content_sha256", "abc", "content_sha256='abc'"),
        ("label_names", [1], "label_names"),
        ("label_names", [], None),
    ],
)
def test_check_names_the_manifest_field(tmp_path: Path, field: str, value, message) -> None:
    columns, manifest = _good(tmp_path)
    _save(tmp_path / "bad", columns, {**manifest, field: value})
    if message is None:
        assert check_dataset(tmp_path / "bad")["num_examples"] == 3
        return
    with pytest.raises(ValueError, match=message):
        check_dataset(tmp_path / "bad")


@pytest.mark.parametrize(
    "column, value, message",
    [
        ("key", "s/0", r"row 1: key='s/0'.*duplicate"),
        ("key", "one", r"row 1: key='one'"),
        ("key", None, "row 1: key=None"),
        ("audio", {"bytes": None, "path": "x.wav"}, r"key 's/1': audio.bytes=None"),
        ("audio", {"bytes": b"junk", "path": None}, r"key 's/1': audio must hold"),
        ("audio", None, r"key 's/1': audio.bytes=None"),
        ("duration", 0.2, r"key 's/1': duration=0.2, expected 0.1 s from audio"),
        ("duration", None, r"key 's/1': duration=None"),
        ("sampling_rate", 8_000, r"key 's/1': sampling_rate=8000, expected 16000 from audio"),
        ("sampling_rate", 0, r"key 's/1': sampling_rate=0"),
        ("label", 5, r"key 's/1': label=5"),
        ("label", None, r"key 's/1': label=None"),
    ],
)
def test_check_names_the_key_and_column(tmp_path: Path, column: str, value, message: str) -> None:
    columns, manifest = _good(tmp_path)
    columns[column][1] = value
    _save(tmp_path / "bad", columns, manifest)
    with pytest.raises(ValueError, match=message):
        check_dataset(tmp_path / "bad")


@pytest.mark.parametrize("fmt", ["WAV", "MP3"])
def test_check_finds_a_cut_off_clip_stored_with_its_short_length(tmp_path: Path, fmt: str) -> None:
    columns, manifest = _good(tmp_path)
    payload = encode(noise(2 * RATE), RATE, fmt)
    cut = payload[: len(payload) // 2]
    with sf.SoundFile(io.BytesIO(cut)) as clip:
        decoded = len(clip.read(clip.frames))
    columns["audio"][1] = {"bytes": cut, "path": None}
    columns["duration"][1] = decoded / RATE
    _save(tmp_path / "bad", columns, manifest)
    with pytest.raises(ValueError, match=r"key 's/1': audio must hold .*cut off"):
        check_dataset(tmp_path / "bad")


def test_check_names_missing_and_mistyped_columns(tmp_path: Path) -> None:
    columns, manifest = _good(tmp_path)
    for name, change, message in [
        ("nokey", {"key": None}, "column 'key' is missing"),
        ("nolabel", {"label": None}, "column 'label' is missing"),
    ]:
        _save(tmp_path / name, {k: v for k, v in columns.items() if k not in change}, manifest)
        with pytest.raises(ValueError, match=message):
            check_dataset(tmp_path / name)
    _save(tmp_path / "typed", columns, manifest, {"duration": Value("float32")})
    with pytest.raises(ValueError, match="column 'duration' is Value\\('float32'\\)"):
        check_dataset(tmp_path / "typed")
    _save(tmp_path / "plain", columns, manifest, {"audio": {"bytes": Value("binary"), "path": Value("string")}})
    with pytest.raises(ValueError, match="column 'audio' is .* expected Audio"):
        check_dataset(tmp_path / "plain")
    with pytest.raises(ValueError, match="audiodata.json: manifest must be"):
        check_dataset(tmp_path / "absent")
    (tmp_path / "onlymanifest").mkdir()
    (tmp_path / "onlymanifest" / "audiodata.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="expected a split written by save_to_disk"):
        check_dataset(tmp_path / "onlymanifest")


def test_check_sample_decodes_only_the_first_rows(tmp_path: Path) -> None:
    columns, manifest = _good(tmp_path)
    columns["duration"][2] = 0.2
    _save(tmp_path / "bad", columns, {**manifest, "total_seconds": 0.4})
    assert check_dataset(tmp_path / "bad", sample=2)["decoded_examples"] == 2
    with pytest.raises(ValueError, match="key 's/2': duration"):
        check_dataset(tmp_path / "bad")
    with pytest.raises(ValueError, match="sample=0"):
        check_dataset(tmp_path / "bad", sample=0)


def test_data_check_command(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from audiotrainer.runs.cli import main

    good, bad = tmp_path / "good", tmp_path / "missing"
    write_dataset(_rows({}, {}), good)
    assert main(["data", "check", str(good), "--sample", "1"]) == 0
    assert capsys.readouterr().out == f"{good} ok — 2 examples, 0.050 s, 1 decoded\n"
    assert main(["data", "check", str(bad), str(good), "--json"]) == 2
    first, second = map(json.loads, capsys.readouterr().out.splitlines())
    assert first["ok"] is False and "audiodata.json" in first["error"]
    assert second["ok"] is True and second["content_sha256"] == read_manifest(good).content_sha256
