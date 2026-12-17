from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhinotape.cas_store import pull_cassettes, write_lockfile
from rhinotape.models import CorruptCassetteError


def _make_source(tmp_path: Path) -> tuple[Path, Path]:
    src = tmp_path / "src"
    src.mkdir()
    same = b'{"synthetic": "a"}'
    (src / "a.tape.json").write_bytes(same)
    (src / "b.tape.json").write_bytes(same)  # duplicate digest
    (src / "c.tape.json").write_bytes(b'{"synthetic": "c"}')
    lock = write_lockfile(src, tmp_path / "tapes.lock.json")
    return src, lock


def _recording_remote() -> tuple[list[str], tuple[object, object]]:
    calls: list[str] = []

    def _get(digest: str) -> bytes:
        calls.append(digest)
        raise AssertionError("dry run must not fetch blobs")

    def _put(digest: str, data: bytes) -> None:
        calls.append(digest)

    return calls, (_get, _put)


def test_pull_dry_run_classifies_without_writing_or_fetching(tmp_path: Path) -> None:
    _src, lock = _make_source(tmp_path)
    calls, remote = _recording_remote()

    # Absent output directory: dry run must not create it.
    absent = tmp_path / "absent" / "out"
    report = pull_cassettes(absent, remote, lock_path=lock, dry_run=True)  # type: ignore[arg-type]
    assert not absent.exists()
    assert calls == []
    assert report["files"] == 3
    assert report["missing"] == 3
    assert report["would_download"] == 3
    paths = [a["path"] for a in report["actions"]]
    assert paths == ["a.tape.json", "b.tape.json", "c.tape.json"]

    # Mismatched local file (same size, different bytes) is "different"; exact copy is up-to-date.
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.tape.json").write_bytes(b'{"synthetic": "x"}')  # same length as original
    (out / "b.tape.json").write_bytes(b'{"synthetic": "a"}')  # exact copy
    report = pull_cassettes(out, remote, lock_path=lock, dry_run=True)  # type: ignore[arg-type]
    statuses = {a["path"]: a["status"] for a in report["actions"]}
    assert statuses == {
        "a.tape.json": "different",
        "b.tape.json": "up_to_date",
        "c.tape.json": "missing",
    }
    assert report["up_to_date"] == 1 and report["different"] == 1 and report["missing"] == 1
    assert report["would_download"] == 2
    assert calls == []
    assert (out / "a.tape.json").read_bytes() == b'{"synthetic": "x"}'
    assert not (out / "c.tape.json").exists()

    # --force turns up-to-date entries into downloads too.
    forced = pull_cassettes(
        out,
        remote,
        lock_path=lock,
        force=True,
        dry_run=True,  # type: ignore[arg-type]
    )
    assert forced["would_download"] == 3
    assert {a["action"] for a in forced["actions"]} == {"download"}


def test_pull_dry_run_rejects_malformed_manifest(tmp_path: Path) -> None:
    bad = tmp_path / "tapes.lock.json"
    bad.write_text(
        json.dumps({"version": 1, "entries": {"a.tape.json": {"sha256": "nothex", "size": 1}}}),
        encoding="utf-8",
    )
    _calls, remote = _recording_remote()
    with pytest.raises(CorruptCassetteError):
        pull_cassettes(
            tmp_path / "out",
            remote,
            lock_path=bad,
            dry_run=True,  # type: ignore[arg-type]
        )
