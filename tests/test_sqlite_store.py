"""Tests for Wave 19 SQLiteCassetteStore and corpus search."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

import pytest

from rhinotape import (
    CassetteBuilder,
    CassetteSearchHit,
    CassetteStore,
    SQLiteCassetteStore,
    TapeNotFoundError,
    search_cassettes,
)
from rhinotape.cli import main as cli_main


def test_sqlite_store_crud_protocol_and_directory_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "tapes.sqlite3"
    c1 = (
        CassetteBuilder(tmp_path / "alpha.tape.json")
        .add_openai_chat(
            "Find weather in Tokyo",
            reply="Sunny in Tokyo",
            model="gpt-4o",
            tool_calls=[{"name": "get_weather", "arguments": {"city": "Tokyo"}}],
        )
        .build()
    )
    c2 = (
        CassetteBuilder(tmp_path / "beta.tape.json")
        .add_anthropic_message(
            "Summarize invoice #99", reply="Total due $42", model="claude-3-5-sonnet-20241022"
        )
        .add_anthropic_message(
            "Retry",
            reply="upstream overloaded",
            model="claude-3-5-sonnet-20241022",
            status_code=503,
        )
        .build()
    )

    with SQLiteCassetteStore(db_path) as store:
        assert isinstance(store, CassetteStore)
        store.save("team/alpha.tape.json", c1)
        store.save("beta.tape.json", c2)

        assert store.exists("team/alpha.tape.json")
        assert not store.exists("missing.tape.json")
        assert store.list_keys() == ["beta.tape.json", "team/alpha.tape.json"]

        loaded = store.load("team/alpha.tape.json")
        assert loaded.interactions[0].llm.text == "Sunny in Tokyo"

        # Query filters
        weather_hits = store.query(text="tokyo", tool="get_weather", model="gpt-4*")
        assert len(weather_hits) == 1
        assert isinstance(weather_hits[0], CassetteSearchHit)
        assert weather_hits[0].key == "team/alpha.tape.json"
        assert "Tokyo" in weather_hits[0].snippet

        err_hits = store.query(only_errors=True)
        assert [h.key for h in err_hits] == ["beta.tape.json"]
        assert err_hits[0].has_errors is True

        # Export back to directory preserving relative structure
        exported_dir = tmp_path / "exported"
        exported_count = store.export_directory(exported_dir)
        assert exported_count == 2
        assert (exported_dir / "team" / "alpha.tape.json").is_file()
        assert (exported_dir / "beta.tape.json").is_file()

        assert store.delete("beta.tape.json") is True
        assert store.delete("beta.tape.json") is False
        store.clear()
        assert store.list_keys() == []

    # Path traversal guards
    with SQLiteCassetteStore(":memory:") as mem:
        with pytest.raises(ValueError):
            mem.save("../escape.tape.json", c1)
        with pytest.raises(TapeNotFoundError):
            mem.load("missing.tape.json")


def test_sqlite_store_encrypted_never_leaks_plaintext_into_index(tmp_path: Path) -> None:
    db_path = tmp_path / "encrypted.db"
    secret_prompt = "CONFIDENTIAL_PROJECT_ORION_SECRET_PROMPT"
    secret_reply = "CONFIDENTIAL_REPLY_88421"
    cas = (
        CassetteBuilder(tmp_path / "secret.tape.json.enc")
        .add_openai_chat(secret_prompt, reply=secret_reply, model="gpt-4o")
        .build()
    )

    with SQLiteCassetteStore(db_path, encryption_key="correct-horse-battery-staple") as store:
        store.save("secret.tape.json.enc", cas)
        loaded = store.load("secret.tape.json.enc")
        assert loaded.interactions[0].llm.text == secret_reply

    # Raw SQLite file and search_text column must NOT contain plaintext prompt/reply
    raw_bytes = db_path.read_bytes()
    assert secret_prompt.encode("utf-8") not in raw_bytes
    assert secret_reply.encode("utf-8") not in raw_bytes

    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT search_text FROM cassettes").fetchall()
        assert rows == [("",)]
    finally:
        conn.close()

    # In-memory decryption allows querying encrypted cassettes when key is supplied,
    # while returning 0 text matches when no key is available.
    hits_with_key = search_cassettes(
        db_path, text="PROJECT_ORION", encryption_key="correct-horse-battery-staple"
    )
    assert len(hits_with_key) == 1
    assert hits_with_key[0].key == "secret.tape.json.enc"
    assert "PROJECT_ORION" in hits_with_key[0].snippet

    hits_without_key = search_cassettes(db_path, text="PROJECT_ORION")
    assert hits_without_key == []


def test_sqlite_store_concurrent_writes_and_search_directory_or_db(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tape_dir = tmp_path / "corpus"
    CassetteBuilder(tape_dir / "a.tape.json").add_openai_chat(
        "SQL migration plan", reply="Use alembic upgrade", model="gpt-4o"
    ).save()
    CassetteBuilder(tape_dir / "sub" / "b.tape.json.gz").add_openai_chat(
        "Refactor router", reply="Use APIRouter", model="gpt-4o-mini"
    ).save()

    # Thread-safe concurrent saves
    db_mem = SQLiteCassetteStore(tmp_path / "concurrent.db")
    errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            cas = (
                CassetteBuilder(tmp_path / f"w{idx}.tape.json")
                .add_openai_chat(f"worker {idx}", reply=f"done {idx}", model="gpt-4o")
                .build()
            )
            db_mem.save(f"worker_{idx}.tape.json", cas)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    db_mem.close()
    assert errors == []

    # search_cassettes directly on directory
    dir_hits = search_cassettes(tape_dir, text="alembic")
    assert len(dir_hits) == 1
    assert dir_hits[0].key == "a.tape.json"

    # CLI search with --import-dir into SQLite DB and --json
    index_db = tmp_path / "index.db"
    rc = cli_main(
        [
            "search",
            str(index_db),
            "--import-dir",
            str(tape_dir),
            "--text",
            "APIRouter",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["imported"] == 2
    assert out["count"] == 1
    assert out["hits"][0]["key"] == "sub/b.tape.json.gz"


def test_sqlite_store_batch_import_limit_pushdown_and_symlink_escape(tmp_path: Path) -> None:
    corpus = tmp_path / "batch_corpus"
    corpus.mkdir()
    outside = tmp_path / "outside.tape.json"
    CassetteBuilder(outside).add_openai_chat("outside secret", reply="nope").save()

    for i in range(15):
        CassetteBuilder(corpus / f"item_{i:02d}.tape.json").add_openai_chat(
            f"Query number {i} with Strasse ß", reply=f"Reply {i}", model="gpt-4o-mini"
        ).save()

    link_path = corpus / "escaped_link.tape.json"
    try:
        link_path.symlink_to(outside)
    except OSError:
        pass

    # Directory search must ignore symlinks resolving outside base_dir instead of raising ValueError
    assert search_cassettes(corpus, text="outside secret") == []
    unicode_hits = search_cassettes(corpus, text="STRASSE SS", limit=5)
    assert len(unicode_hits) == 5

    db_path = tmp_path / "batch.db"
    with SQLiteCassetteStore(db_path) as store:
        imported = store.import_directory(corpus)
        assert imported == 15
        assert len(store.query(limit=4)) == 4
        assert len(store.query(text="query number 12")) == 1
        assert len(store.query(text="STRASSE SS", limit=3)) == 3


def test_encrypted_query_filters_metadata_before_decryption_and_exports_all(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhinotape.cassette import Cassette

    enc_key = "unit-test-passphrase-for-sqlite"
    db_path = tmp_path / "encrypted.db"
    c_oai = (
        CassetteBuilder(tmp_path / "oai.tape.json")
        .add_openai_chat("Needle in OpenAI cassette", reply="ok", model="gpt-4o-mini")
        .build()
    )
    c_ant = (
        CassetteBuilder(tmp_path / "ant.tape.json")
        .add_anthropic_message(
            "Needle in Anthropic cassette", reply="match", model="claude-3-5-sonnet-20241022"
        )
        .build()
    )

    with SQLiteCassetteStore(db_path, encryption_key=enc_key) as store:
        store.save("openai/one.tape.json", c_oai)
        store.save("anthropic/two.tape.json", c_ant)

        decrypt_calls = 0
        orig_from_bytes = Cassette.from_bytes

        def _counting_from_bytes(*args: object, **kwargs: object) -> Cassette:
            nonlocal decrypt_calls
            decrypt_calls += 1
            return orig_from_bytes(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(Cassette, "from_bytes", _counting_from_bytes)
        hits = store.query(provider="anthropic", text="needle")
        assert [h.key for h in hits] == ["anthropic/two.tape.json"]
        assert decrypt_calls == 1

        export_dir = tmp_path / "exported_enc"
        assert store.export_directory(export_dir) == 2
        reloaded = Cassette.load(export_dir / "anthropic/two.tape.json", encryption_key=enc_key)
        assert reloaded.interactions[0].llm.text == "match"


def test_directory_migration_empty(tmp_path: Path) -> None:
    with SQLiteCassetteStore() as store:
        assert store.import_directory(tmp_path) == 0
        assert store.export_directory(tmp_path / "out") == 0
        assert list((tmp_path / "out").iterdir()) == []
        assert not store._conn.in_transaction


def test_directory_import_rolls_back_late_corruption(tmp_path: Path) -> None:
    from rhinotape.models import CorruptCassetteError

    first = "00.tape.json"
    original = CassetteBuilder(tmp_path / first).add_openai_chat("q", reply="original").build()
    for i in range(10):
        CassetteBuilder(tmp_path / f"{i:02}.tape.json").add_openai_chat("q", reply="new").save()
    broken = tmp_path / "last.tape.json"
    broken.write_bytes(b"{")
    with SQLiteCassetteStore(tmp_path / "test.db") as store:
        store.save(first, original)
        before = store._conn.total_changes
        with pytest.raises(CorruptCassetteError):
            store.import_directory(tmp_path)
        # SQLite counts even rolled-back writes: the failure really came after upserts.
        assert store._conn.total_changes - before == 10
        assert not store._conn.in_transaction
        assert store.list_keys() == [first]
        assert store.load(first).interactions[0].llm.text == "original"
        assert [hit.key for hit in store.query(text="original")] == [first]
        broken.unlink()
        assert store.import_directory(tmp_path) == 10
        assert store.load(first).interactions[0].llm.text == "new"


def test_directory_encrypted_round_trip(tmp_path: Path) -> None:
    from rhinotape.cassette import Cassette

    key = "unit-test-passphrase-for-sqlite"
    src, dest = tmp_path / "src", tmp_path / "dest"
    names = ["nested/a.tape.json.gz", "b.tape.json", "c.tape.json.gz"]
    for name in names:
        tape = CassetteBuilder(src / name).add_openai_chat("q", reply="private reply").build()
        tape.save(encryption_key=key)
    with SQLiteCassetteStore(compress=False, encryption_key=key) as store:
        assert store.import_directory(src) == len(names)
        assert sorted(hit.key for hit in store.query(provider="openai")) == sorted(names)
        assert store.export_directory(dest) == len(names)
    for name in names:
        assert b"private reply" not in (dest / name).read_bytes()
        loaded = Cassette.load(dest / name, encryption_key=key)
        assert loaded.interactions[0].llm.text == "private reply"


def test_directory_export_streams_one_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rhinotape.cassette import Cassette

    db = tmp_path / "snapshot.db"
    out = tmp_path / "out"
    names = [f"{i:02}.tape.json" for i in range(10)]
    original = CassetteBuilder(tmp_path / names[0]).add_openai_chat("q", reply="old").build()
    changed = CassetteBuilder(tmp_path / names[-1]).add_openai_chat("q", reply="new").build()
    with SQLiteCassetteStore(db) as reader, SQLiteCassetteStore(db) as writer:
        for name in reversed(names):
            writer.save(name, original)
        fetched: list[str] = []
        written: list[str] = []

        def track_row(cursor: sqlite3.Cursor, values: tuple[object, ...]) -> sqlite3.Row:
            fetched.append(str(values[0]))
            return sqlite3.Row(cursor, values)

        save = Cassette.save

        def track_save(tape: Cassette, *, encryption_key: str | bytes | None = None) -> None:
            if not written:
                assert fetched == [names[0]]
                writer.save(names[-1], changed)
            written.append(tape.path.name)
            save(tape, encryption_key=encryption_key)

        reader._conn.row_factory = track_row
        monkeypatch.setattr(Cassette, "save", track_save)
        assert reader.export_directory(out) == len(names)
        assert written == names
        assert Cassette.load(out / names[-1]).interactions[0].llm.text == "old"
        assert reader.load(names[-1]).interactions[0].llm.text == "new"


@pytest.mark.parametrize(
    ("prefix", "match", "query"),
    [
        ("Straße " * 60, "Berlin", "BERLIN"),
        ("a" * 60, "ss" * 90, "ß" * 90),
        ("a" * 60, "ﬁrst", "first"),
        ("a" * 60, "ßabcß", "sabcs"),
    ],
)
def test_search_snippet_uses_original_text_offsets(
    tmp_path: Path, prefix: str, match: str, query: str
) -> None:
    corpus = tmp_path / "tapes"
    corpus.mkdir()
    prompt = prefix + match + "x" * 100
    CassetteBuilder(corpus / "example.tape.json").add_openai_chat(prompt, reply="ok").save()
    expected = "..." + prefix[-40:].lstrip() + match + "x" * 80 + "..."

    hits = search_cassettes(corpus, text=query)
    assert hits[0].snippet == expected
    with SQLiteCassetteStore() as store:
        store.import_directory(corpus)
        assert store.query(text=query)[0].snippet == expected


class _QueryCursor(sqlite3.Cursor):
    """Observe actual SQLite reads without relying on timing."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        super().__init__(connection)
        self.batches: list[int] = []
        self.fetchall_called = False
        self.closed = False

    def fetchmany(self, size: int = 1) -> list[sqlite3.Row]:
        rows = super().fetchmany(size)
        self.batches.append(len(rows))
        return rows

    def fetchall(self) -> list[sqlite3.Row]:
        self.fetchall_called = True
        return super().fetchall()

    def close(self) -> None:
        self.closed = True
        super().close()


class _QueryConnection(sqlite3.Connection):
    query_cursor: _QueryCursor

    def execute(self, sql: str, parameters: tuple[object, ...] = ()) -> sqlite3.Cursor:
        if sql.startswith("SELECT key, recorded_at, calls, providers_json"):
            self.query_cursor = self.cursor(factory=_QueryCursor)
            return self.query_cursor.execute(sql, parameters)
        return super().execute(sql, parameters)


@pytest.fixture
def tracked_store(monkeypatch: pytest.MonkeyPatch) -> SQLiteCassetteStore:
    connect = sqlite3.connect

    def tracked_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
        return connect(*args, **kwargs, factory=_QueryConnection)  # type: ignore[arg-type]

    monkeypatch.setattr(sqlite3, "connect", tracked_connect)
    return SQLiteCassetteStore()


def test_filtered_query_reads_bounded_batches_and_respects_order(
    tmp_path: Path, tracked_store: SQLiteCassetteStore
) -> None:
    plain = (
        CassetteBuilder(tmp_path / "plain.tape.json")
        .add_openai_chat("Ordinary text", reply="ok", model="gpt-4o")
        .build()
    )
    matching = (
        CassetteBuilder(tmp_path / "match.tape.json")
        .add_openai_chat(
            "Straße Berlin",
            reply="ok",
            model="gpt-4o-mini",
            tool_calls=[{"name": "lookup", "arguments": {}}],
        )
        .build()
    )
    with tracked_store as store:
        for i in reversed(range(150)):
            store.save(f"{i:03}.tape.json", matching if i in (1, 80, 120) else plain)
        # Fix timestamps to exercise key tie-breaking.
        store._conn.execute("UPDATE cassettes SET recorded_at = '2026-01-01'")
        store._conn.commit()
        connection = store._conn
        assert isinstance(connection, _QueryConnection)

        hits = store.query(
            text="STRASSE", provider="OPENAI", model="gpt-4*", tool="lookup", limit=1
        )
        assert [hit.key for hit in hits] == ["001.tape.json"]
        assert "Straße" in hits[0].snippet
        cursor = connection.query_cursor
        assert not cursor.fetchall_called
        assert 0 < sum(cursor.batches) < 150
        assert cursor.closed

        hits = store.query(text="strasse", tool="lookup", limit=2)
        assert [hit.key for hit in hits] == ["001.tape.json", "080.tape.json"]
        cursor = connection.query_cursor
        assert not cursor.fetchall_called
        assert 81 <= sum(cursor.batches) < 150
        assert cursor.closed

        assert store.query(text="missing") == []
        cursor = connection.query_cursor
        assert not cursor.fetchall_called
        assert sum(cursor.batches) == 150
        assert len(cursor.batches) > 1
        assert max(cursor.batches) < 150
        assert cursor.closed

        store._conn.execute(
            "UPDATE cassettes SET recorded_at = '2026-01-02' WHERE key = '120.tape.json'"
        )
        store._conn.commit()
        assert [hit.key for hit in store.query(tool="lookup", limit=2)] == [
            "120.tape.json",
            "001.tape.json",
        ]
        assert connection.query_cursor.closed


def test_filtered_query_closes_cursor_on_error(
    tmp_path: Path, tracked_store: SQLiteCassetteStore
) -> None:
    tape = CassetteBuilder(tmp_path / "bad.tape.json").add_openai_chat("q", reply="ok").build()
    with tracked_store as store:
        store.save("bad.tape.json", tape)
        store._conn.execute("UPDATE cassettes SET providers_json = 'not-json'")
        store._conn.commit()
        with pytest.raises(json.JSONDecodeError):
            store.query(provider="openai")
        connection = store._conn
        assert isinstance(connection, _QueryConnection)
        assert connection.query_cursor.closed


def test_filtered_query_encrypted_fallback_stops_after_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rhinotape.cassette import Cassette

    with SQLiteCassetteStore(encryption_key="unit-test-key") as store:
        for i, prompt in enumerate(("ordinary", "Straße Berlin", "Straße later")):
            tape = (
                CassetteBuilder(tmp_path / f"{i}.tape.json")
                .add_openai_chat(prompt, reply="ok")
                .build()
            )
            store.save(f"{i}.tape.json", tape)
        store._conn.execute("UPDATE cassettes SET recorded_at = '2026-01-01'")
        store._conn.commit()
        decoded: list[str] = []
        original = Cassette.from_bytes

        def track_decode(*args: object, **kwargs: object) -> Cassette:
            result = original(*args, **kwargs)  # type: ignore[arg-type]
            decoded.append(result.path.name)
            return result

        monkeypatch.setattr(Cassette, "from_bytes", track_decode)
        hits = store.query(text="STRASSE", limit=1)
        assert [hit.key for hit in hits] == ["1.tape.json"]
        assert "Straße Berlin" in hits[0].snippet
        assert decoded == ["0.tape.json", "1.tape.json"]
