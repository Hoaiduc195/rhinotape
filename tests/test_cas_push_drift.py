"""An upload must use the exact bytes described by its lockfile entry."""

import hashlib
from pathlib import Path

import pytest

from rhinotape import CorruptCassetteError, push_cassettes


@pytest.mark.parametrize("edit", [b"other", b"longer than planned", b""])
def test_push_rejects_drift_before_upload(tmp_path: Path, edit: bytes) -> None:
    (tmp_path / "a.tape.json").write_bytes(b"first")
    second = tmp_path / "b.tape.json"
    second.write_bytes(b"later")
    accepted: list[bytes] = []

    def put(digest: str, data: bytes) -> None:
        assert hashlib.sha256(data).hexdigest() == digest
        accepted.append(data)
        second.write_bytes(edit)

    with pytest.raises(CorruptCassetteError, match=r"b\.tape\.json"):
        push_cassettes(tmp_path, (lambda _: b"", put))
    assert accepted == [b"first"]


def test_push_uploads_unchanged_duplicates_once(tmp_path: Path) -> None:
    for name in ("a.tape.json", "b.tape.json"):
        (tmp_path / name).write_bytes(b"same")
    uploads: list[tuple[str, bytes]] = []
    stats = push_cassettes(tmp_path, (lambda _: b"", lambda key, data: uploads.append((key, data))))
    assert uploads == [(hashlib.sha256(b"same").hexdigest(), b"same")]
    assert stats["uploaded"] == stats["skipped"] == 1
