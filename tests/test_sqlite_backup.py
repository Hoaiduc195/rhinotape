"""Offline regression tests for SQLiteCassetteStore.backup (issue #269)."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from rhinotape import CassetteBuilder, SQLiteCassetteStore


@pytest.mark.parametrize("memory", [False, True])
def test_backup_reopens_committed_data(tmp_path: Path, memory: bool) -> None:
    source = ":memory:" if memory else str(tmp_path / "source.db")
    target = tmp_path / "snapshot.db"
    key = "example.tape.json"
    tape = (
        CassetteBuilder(tmp_path / key).add_openai_chat("fictional query", reply="answer").build()
    )
    with SQLiteCassetteStore(source) as store:
        if not memory:
            store._conn.execute("PRAGMA wal_autocheckpoint=0")
            store._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        store.save(key, tape)
        if not memory:
            assert Path(source + "-wal").stat().st_size > 0
        assert store.backup(target) == target.resolve()
        # Reopen while the original connection is still open.
        with SQLiteCassetteStore(target) as restored:
            assert restored.load(key).interactions[0].llm.text == "answer"
            assert restored.query(text="fictional query") == store.query(text="fictional query")
            store.delete(key)
            assert restored.list_keys() == [key]


def test_backup_preserves_encrypted_payload(tmp_path: Path) -> None:
    source, target = tmp_path / "source.db", tmp_path / "snapshot.db"
    key = "sample.tape.json.enc"
    passphrase = "fictional-test-passphrase"
    tape = (
        CassetteBuilder(tmp_path / key)
        .add_openai_chat("fictional confidential prompt", reply="fictional confidential reply")
        .build()
    )
    with SQLiteCassetteStore(source, encryption_key=passphrase) as store:
        store.save(key, tape)
        expected = tuple(store._conn.execute("SELECT * FROM cassettes").fetchone())
        store.backup(target)
        with closing(sqlite3.connect(target)) as snapshot:
            assert snapshot.execute("SELECT * FROM cassettes").fetchone() == expected
            assert snapshot.execute("SELECT search_text FROM cassettes").fetchone() == ("",)
        assert b"fictional confidential prompt" not in target.read_bytes()
        with SQLiteCassetteStore(target, encryption_key=passphrase) as restored:
            assert restored.load(key).interactions[0].llm.text == "fictional confidential reply"
            expected_hits = store.query(text="confidential prompt")
            assert restored.query(text="confidential prompt") == expected_hits


def test_backup_destination_and_overwrite(tmp_path: Path) -> None:
    source, target = tmp_path / "source.db", tmp_path / "snapshot.db"
    tape = CassetteBuilder(tmp_path / "a.tape.json").add_openai_chat("q", reply="a").build()
    with SQLiteCassetteStore(source) as store:
        store.save("a.tape.json", tape)
        with pytest.raises(ValueError, match="source database"):
            store.backup(source, overwrite=True)
        with pytest.raises(ValueError, match="source database"):
            store.backup(Path(str(source) + "-wal"), overwrite=True)
        store.backup(target)
        prior = target.read_bytes()
        store.clear()
        with pytest.raises(FileExistsError):
            store.backup(target)
        assert target.read_bytes() == prior
        store.backup(target, overwrite=True)
        with SQLiteCassetteStore(target) as restored:
            assert restored.list_keys() == []


def test_backup_failed_publication_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "snapshot.db"
    with SQLiteCassetteStore() as store:
        store.backup(target)
        prior = target.read_bytes()
        tape = CassetteBuilder(tmp_path / "a.tape.json").add_openai_chat("q", reply="a").build()
        store.save("a.tape.json", tape)

        def fail_replace(src: Path, dst: Path) -> None:
            assert src.is_file()
            assert dst == target
            raise PermissionError("injected publication failure")

        monkeypatch.setattr(os, "replace", fail_replace)
        with pytest.raises(PermissionError, match="injected"):
            store.backup(target, overwrite=True)
        assert target.read_bytes() == prior
        assert not list(tmp_path.glob(".rhinotape-backup-*"))
        assert store.list_keys() == ["a.tape.json"]


def test_backup_rejects_hardlink_alias_and_sidecars(tmp_path: Path) -> None:
    source = tmp_path / "source.db"
    alias = tmp_path / "alias.db"
    target = tmp_path / "snapshot.db"
    with SQLiteCassetteStore(source) as store:
        os.link(source, alias)
        with pytest.raises(ValueError, match="source database"):
            store.backup(alias, overwrite=True)
        sidecar = Path(str(target) + "-wal")
        sidecar.write_bytes(b"fictional sidecar")
        with pytest.raises(FileExistsError):
            store.backup(target, overwrite=True)
        assert sidecar.read_bytes() == b"fictional sidecar"
        assert not target.exists()


def test_backup_refuses_active_transaction(tmp_path: Path) -> None:
    with SQLiteCassetteStore() as store:
        store._conn.execute("BEGIN")
        try:
            with pytest.raises(sqlite3.OperationalError, match="active transaction"):
                store.backup(tmp_path / "snapshot.db")
        finally:
            store._conn.rollback()
