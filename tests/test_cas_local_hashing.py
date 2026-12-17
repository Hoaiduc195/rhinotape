"""Local CAS checks should never read a complete cassette into memory."""

import gzip
import hashlib
from pathlib import Path
from typing import Any

import pytest

from rhinotape import (
    CorruptCassetteError,
    build_lockfile,
    cas_store,
    pull_cassettes,
    write_lockfile,
)


def test_lock_and_dry_run_use_bounded_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixtures = {
        "empty.tape.json": b"",
        "large.tape.json": b"x" * (2 * 1024 * 1024 + 13),
        "packed.tape.json.gz": gzip.compress(b"fixture"),
    }
    for name, data in fixtures.items():
        (tmp_path / name).write_bytes(data)
    original = Path.open
    reads: list[str] = []

    def guarded_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        handle = original(path, *args, **kwargs)
        if path.name in fixtures and handle.mode == "rb":
            read = handle.read

            def bounded_read(size: int = -1) -> bytes:
                assert 0 < size <= 1024 * 1024
                reads.append(path.name)
                return read(size)

            handle.read = bounded_read
        return handle

    monkeypatch.setattr(Path, "open", guarded_open)
    lock = build_lockfile(tmp_path)
    assert lock == {
        "version": 1,
        "entries": {
            name: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            for name, data in fixtures.items()
        },
    }
    assert reads.count("large.tape.json") >= 3
    write_lockfile(tmp_path)
    (tmp_path / "empty.tape.json").write_bytes(b"larger")
    (tmp_path / "large.tape.json").write_bytes(b"y" + fixtures["large.tape.json"][1:])
    reads.clear()
    report = pull_cassettes(tmp_path, (lambda _: b"", lambda *_: None), dry_run=True)
    assert {item["path"]: item["status"] for item in report["actions"]} == {
        "empty.tape.json": "different",
        "large.tape.json": "different",
        "packed.tape.json.gz": "up_to_date",
    }
    assert "empty.tape.json" not in reads
    assert reads.count("large.tape.json") >= 3


def test_lock_enforces_limit_if_file_grows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "growing.tape.json"
    path.write_bytes(b"ok")
    original = Path.open

    def grow_before_read(file: Path, *args: Any, **kwargs: Any) -> Any:
        if file == path:
            with original(file, "ab") as out:
                out.write(b"extra")
        return original(file, *args, **kwargs)

    monkeypatch.setattr(cas_store, "MAX_CASSETTE_BYTES", 4)
    monkeypatch.setattr(Path, "open", grow_before_read)
    with pytest.raises(CorruptCassetteError, match="MAX_CASSETTE_BYTES"):
        build_lockfile(tmp_path)
