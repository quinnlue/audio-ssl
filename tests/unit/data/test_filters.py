"""Filter files: what they keep and every way of getting one wrong."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from audiossl.data.filters import apply_filters, check_filter_path

KEYS = pa.chunked_array([[f"set/{i:02d}" for i in range(8)]])


def _jsonl(path: Path, rows) -> Path:
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")
    return path


def _parquet(path: Path, rows) -> Path:
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def _rows(keep=lambda i: 1, indices=range(8)):
    return [{"key": f"set/{i:02d}", "keep": keep(i)} for i in indices]


@pytest.fixture(params=[_jsonl, _parquet], ids=["jsonl", "parquet"])
def write(request, tmp_path: Path):
    suffix = ".jsonl" if request.param is _jsonl else ".parquet"
    return lambda rows, name="f": request.param(tmp_path / f"{name}{suffix}", rows)


def _apply(*paths):
    return apply_filters(KEYS, paths, dataset="data/set")


def test_an_example_is_kept_only_if_every_filter_says_so(write) -> None:
    even = write(_rows(lambda i: int(i % 2 == 0)), "even")
    # In another order, and with keys of another dataset.
    low = write([*reversed(_rows(lambda i: int(i < 5))), {"key": "other/1", "keep": 0}], "low")
    mask, reports = _apply(even, low)
    assert mask.tolist() == [True, False, True, False, True, False, False, False]
    assert [r.extra_keys for r in reports] == [0, 1]
    assert [r.path for r in reports] == [str(even), str(low)]
    assert all(len(r.sha256) == 64 for r in reports)
    assert _apply()[0].all()


@pytest.mark.parametrize(
    "rows, message",
    [
        (_rows(indices=[0, 3]), r"6 key\(s\) of data/set are missing; first keys: 'set/01', "
         r"'set/02', 'set/04', 'set/05', 'set/06', \.\.\."),
        (_rows(indices=[*range(8), 2, 2, 5]), r"2 duplicated key\(s\); first keys: 'set/02', 'set/05'"),
        (_rows(lambda i: 2 if i in (1, 6) else 1),
         r"2 key\(s\) have a 'keep' other than 0 or 1; first keys: 'set/01', 'set/06'"),
        (_rows(lambda i: -1 if i == 4 else 1), r"1 key\(s\) have a 'keep'.*'set/04'"),
        (_rows(lambda i: 0), r"8 key\(s\) of data/set are all dropped by .*first keys: 'set/00'"),
    ],
    ids=["missing", "duplicated", "two", "negative", "nothing-kept"],
)
def test_filter_errors_name_the_file_the_count_and_keys(write, rows, message) -> None:
    path = write(rows)
    with pytest.raises(ValueError, match=message) as error:
        _apply(path)
    assert str(error.value).startswith(f"{path}: ")


@pytest.mark.parametrize("value", [True, 1.0, "1", None])
def test_keep_must_be_the_integer_0_or_1(write, value) -> None:
    path = write(_rows(lambda i: value))
    with pytest.raises(ValueError, match=r"8 (key|row)\(s\) have a 'keep'.*first keys: 'set/00'"):
        _apply(path)


def test_parquet_null_keep_and_bad_keys(tmp_path: Path) -> None:
    path = _parquet(tmp_path / "f.parquet", _rows(lambda i: None if i == 3 else 1))
    with pytest.raises(ValueError, match=r"1 key\(s\) have a 'keep' other than 0 or 1.*'set/03'"):
        _apply(path)
    path = _parquet(path, [{"key": None, "keep": 1}, {"key": "a/1", "keep": 1}])
    with pytest.raises(ValueError, match=r"1 row\(s\) have a null 'key'; first rows: 0"):
        _apply(path)
    path = _parquet(path, [{"key": 7, "keep": 1}])
    with pytest.raises(ValueError, match=r"1 row\(s\) have a 'key' of type int64.*first keys: 7"):
        _apply(path)
    path = _parquet(path, [{"name": "set/00", "keep": 1}])
    with pytest.raises(ValueError, match=r"column\(s\) \['key'\] missing"):
        _apply(path)
    path.write_bytes(b"not parquet")
    with pytest.raises(ValueError, match="expected a Parquet file"):
        _apply(path)


def test_dictionary_encoded_keys_are_read(tmp_path: Path) -> None:
    """What pandas writes for a categorical column."""
    path = tmp_path / "f.parquet"
    pq.write_table(pa.table({"key": KEYS.combine_chunks().dictionary_encode(), "keep": [1] * 8}), path)
    assert _apply(path)[0].all()


@pytest.mark.parametrize(
    "line", ["nonsense", '["set/00", 1]', '{"key": "set/00"}', '{"key": 1, "keep": 1}', '{"keep": 1}']
)
def test_jsonl_lines_that_are_not_rows(tmp_path: Path, line: str) -> None:
    path = _jsonl(tmp_path / "f.jsonl", _rows())
    path.write_text(path.read_text() + f"\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"1 line\(s\) are not a JSON object.*line numbers: 10"):
        _apply(path)


def test_filter_path_suffix_and_existence(tmp_path: Path) -> None:
    (tmp_path / "f.csv").write_text("key,keep\n")
    with pytest.raises(ValueError, match="expected one of .parquet, .jsonl"):
        check_filter_path(tmp_path / "f.csv")
    with pytest.raises(ValueError, match="none.jsonl: filter file does not exist"):
        check_filter_path(tmp_path / "none.jsonl")
