from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import pfpred.io as io_module
from pfpred.io import (
    expect_header,
    open_text,
    read_tsv,
    write_json_atomic,
    write_json_atomic_many,
)
from pfpred.records import DataFormatError


def test_read_tsv_plain(tmp_path: Path) -> None:
    path = tmp_path / "tiny.tsv"
    path.write_text("a\tb\n\n1\t2\n", encoding="utf-8")
    assert list(read_tsv(path)) == [["a", "b"], ["1", "2"]]


def test_read_tsv_gzip(tmp_path: Path, gzipped) -> None:
    source = tmp_path / "tiny.tsv"
    source.write_text("a\tb\n1\t2\n", encoding="utf-8")
    packed = gzipped(source)
    assert list(read_tsv(packed)) == [["a", "b"], ["1", "2"]]


def test_open_text_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        with open_text(tmp_path / "absent.tsv") as handle:
            handle.read()


def test_expect_header_accepts_match() -> None:
    expect_header(["Entry", "GO"], ["Entry", "GO"], source="tiny")


def test_expect_header_rejects_mismatch() -> None:
    with pytest.raises(DataFormatError, match="tiny: expected header"):
        expect_header(["Entry", "Term"], ["Entry", "GO"], source="tiny")


def test_write_json_atomic_is_deterministic_and_cleans_temporary_files(
    tmp_path: Path,
) -> None:
    output = tmp_path / "nested" / "result.json"
    payload = {"z": 2, "a": {"value": 1}}
    write_json_atomic(output, payload)
    first = output.read_bytes()
    write_json_atomic(output, payload)
    assert output.read_bytes() == first
    assert first.endswith(b"\n")
    assert list(output.parent.iterdir()) == [output]


def test_write_json_atomic_many_publishes_every_file_deterministically(
    tmp_path: Path,
) -> None:
    first = tmp_path / "nested" / "first.json"
    second = tmp_path / "other" / "second.json"
    items = {first: {"z": 2, "a": 1}, second: {"b": [1, 2]}}

    write_json_atomic_many(items)

    assert first.read_text(encoding="utf-8") == '{\n  "a": 1,\n  "z": 2\n}\n'
    assert second.read_text(encoding="utf-8") == '{\n  "b": [\n    1,\n    2\n  ]\n}\n'
    assert not list(tmp_path.rglob("*.tmp"))

    before = (first.read_bytes(), second.read_bytes())
    write_json_atomic_many(items)
    assert (first.read_bytes(), second.read_bytes()) == before
    assert not list(tmp_path.rglob("*.tmp"))


def test_write_json_atomic_many_leaves_nothing_behind_when_staging_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text("original first\n", encoding="utf-8")
    second.write_text("original second\n", encoding="utf-8")

    original_dump = io_module.json.dump
    calls = {"count": 0}

    def flaky_dump(payload, handle, **kwargs) -> None:
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("disk full while staging")
        original_dump(payload, handle, **kwargs)

    # Rebinding the io module's `json` name keeps the patch local to io.py,
    # instead of mutating the shared stdlib module object process-wide.
    monkeypatch.setattr(io_module, "json", SimpleNamespace(dump=flaky_dump))

    with pytest.raises(RuntimeError, match="disk full while staging"):
        write_json_atomic_many({first: {"a": 1}, second: {"b": 2}})

    assert first.read_text(encoding="utf-8") == "original first\n"
    assert second.read_text(encoding="utf-8") == "original second\n"
    assert not list(tmp_path.rglob("*.tmp"))


def test_write_json_atomic_many_empty_is_a_noop(tmp_path: Path) -> None:
    write_json_atomic_many({})
    assert list(tmp_path.iterdir()) == []


def test_write_json_atomic_many_replace_failure_leaves_no_temporaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    real_replace = Path.replace

    def flaky_replace(self: Path, target: Path) -> Path:
        if Path(target).name == "b.json":
            raise OSError("simulated publication failure")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)

    with pytest.raises(OSError, match="simulated publication failure"):
        write_json_atomic_many({first: {"a": 1}, second: {"b": 2}})

    leftovers = [item.name for item in tmp_path.iterdir() if item.name.endswith(".tmp")]
    assert leftovers == []
    assert first.exists()
    assert not second.exists()


def test_write_json_atomic_many_rejects_aliased_destinations(tmp_path: Path) -> None:
    destination = tmp_path / "a.json"
    alias = tmp_path / "sub" / ".." / "a.json"

    with pytest.raises(ValueError, match="duplicate destination path"):
        write_json_atomic_many({destination: {"a": 1}, alias: {"a": 2}})

    assert not destination.exists()
    assert not list(tmp_path.rglob("*.tmp"))
