"""Security and data-integrity regression tests for crypto, cassette, locks, bundles, and stores."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import stat
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    CorruptCassetteError,
    FileCassetteStore,
    HTTPCassetteStore,
    MemoryCassetteStore,
    S3CassetteStore,
    SQLiteCassetteStore,
    TapeError,
    TieredCassetteStore,
    create_bundle,
    decrypt_bytes,
    extract_bundle,
    make_remote_blob_callbacks,
    search_cassettes,
    sign_s3_request,
    verify_bundle,
)
from rhinotape._filelock import _LOCK_STATES, _lock_file_for_target, advisory_file_lock
from rhinotape.cassette import iter_cassette_files
from rhinotape.crypto import verify_canonical_signature


def test_encrypted_path_cannot_be_bypassed_with_gzip_magic(tmp_path: Path) -> None:
    plain_cas = (
        CassetteBuilder(tmp_path / "p.tape.json").add_openai_chat("hi", reply="forged").build()
    )
    forged_gz = gzip.compress(plain_cas.to_json().encode("utf-8"), mtime=0)

    enc_path = tmp_path / "secret.tape.json.enc"
    enc_path.write_bytes(forged_gz)
    with pytest.raises(CorruptCassetteError, match="valid envelope"):
        Cassette.load(enc_path, encryption_key="super-secret")

    gz_enc_path = tmp_path / "secret.tape.json.gz.enc"
    gz_enc_path.write_bytes(forged_gz)
    with pytest.raises(CorruptCassetteError, match="valid envelope"):
        Cassette.load(gz_enc_path, encryption_key="super-secret")


def test_encrypted_stores_reject_plaintext_downgrade(tmp_path: Path) -> None:
    plain_cas = CassetteBuilder("plain.tape.json").add_openai_chat("hi", reply="plain").build()
    plain_bytes = plain_cas.to_json().encode("utf-8")

    # FileCassetteStore with encryption_key must reject plaintext substitution
    fstore = FileCassetteStore(tmp_path / "fs", encryption_key="k1")
    (tmp_path / "fs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "fs" / "plain.tape.json").write_bytes(plain_bytes)
    with pytest.raises(CorruptCassetteError, match="valid envelope"):
        fstore.load("plain.tape.json")

    # MemoryCassetteStore with encryption_key must reject plaintext substitution
    mstore = MemoryCassetteStore(encryption_key="k1")
    mstore._data["plain.tape.json"] = plain_bytes
    with pytest.raises(CorruptCassetteError, match="valid envelope"):
        mstore.load("plain.tape.json")

    # Explicit require_encryption on from_bytes
    with pytest.raises(CorruptCassetteError, match="valid envelope"):
        Cassette.from_bytes(
            plain_bytes, path="plain.tape.json", encryption_key="k1", require_encryption=True
        )


def test_non_ascii_signature_returns_false_without_typeerror() -> None:
    assert verify_canonical_signature(b"{}", "hmac-sha256:é", key="secret") is False
    assert verify_canonical_signature(b"{}", "hmac-sha256:🔥", key="secret") is False


def test_overflow_float_1e999_rejected_in_cassette_and_crypto() -> None:
    bad_json = '{"schema_version": 2, "interactions": [], "metadata": {"x": 1e999}}'
    with pytest.raises(CorruptCassetteError):
        Cassette.from_json(bad_json)
    with pytest.raises(CorruptCassetteError):
        decrypt_bytes(b'{"rhinotape_encrypted": 1, "x": 1e999}', "secret")


def test_iter_cassette_files_skips_directories(tmp_path: Path) -> None:
    (tmp_path / "fake.tape.json").mkdir()
    real = tmp_path / "real.tape.json"
    CassetteBuilder(real).add_openai_chat("a", reply="b").save()
    assert iter_cassette_files(tmp_path) == [real]


def test_filelock_evicts_state_and_uses_secure_per_uid_dir(tmp_path: Path) -> None:
    target = tmp_path / "ephemeral.tape.json"
    with advisory_file_lock(target):
        lock_file = _lock_file_for_target(target.resolve())
        if sys.platform != "win32":
            st = os.lstat(lock_file.parent)
            assert st.st_uid == os.geteuid()
            assert stat.S_IMODE(st.st_mode) == 0o700
    assert target.resolve() not in _LOCK_STATES


def test_bundle_rejects_gzip_bomb_invalid_version_and_scrubs_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rhinotape.bundle as bundle_mod

    # 1. Metadata & split stream chunk scrubbing
    cpath = tmp_path / "meta.tape.json"
    cas = CassetteBuilder(cpath).add_openai_chat("hello", reply="ok").build()
    cas.metadata["owner_email"] = "alice@example.com"
    cas.metadata["token"] = "sk-ant-api03-123456789012345678901234"
    cas.save()

    bundle_path = tmp_path / "repro.tar.gz"
    create_bundle(
        [cpath], bundle_path, redact_pii=True, include_html_report=False, include_pytest_repro=False
    )
    out_dir = tmp_path / "extracted"
    extract_bundle(bundle_path, out_dir)
    extracted_json = next((out_dir / "cassettes").glob("*.tape.json")).read_text(encoding="utf-8")
    assert "alice@example.com" not in extracted_json
    assert "sk-ant-api03-" not in extracted_json

    # 2. Bad bundle_version rejected
    bad_bundle = tmp_path / "bad_ver.tar.gz"
    manifest = {
        "bundle_version": 99,
        "created_at": "2026-01-01T00:00:00Z",
        "rhinotape_version": "1.0.0",
        "cassette_count": 0,
        "total_calls": 0,
        "total_tokens": 0,
        "total_cost_usd": 0.0,
        "scrubbed_pii": True,
        "entries": [],
    }
    raw_m = json.dumps(manifest).encode("utf-8")
    with tarfile.open(bad_bundle, "w:gz") as tf:
        info = tarfile.TarInfo("manifest.json")
        info.size = len(raw_m)
        tf.addfile(info, io.BytesIO(raw_m))
    with pytest.raises(CorruptCassetteError, match="Unsupported bundle_version"):
        verify_bundle(bad_bundle)

    # 3. Tar member with ./C:/evil rejected consistently
    drive_bundle = tmp_path / "drive.tar.gz"
    with tarfile.open(drive_bundle, "w:gz") as tf:
        info = tarfile.TarInfo("./C:/evil.txt")
        info.size = 1
        tf.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(CorruptCassetteError, match="Absolute path"):
        verify_bundle(drive_bundle)

    # 4. Decompression cap enforced via streaming reader
    bomb_bundle = tmp_path / "bomb.tar.gz"
    big = b"\x00" * 100_000
    with tarfile.open(bomb_bundle, "w:gz") as tf:
        info = tarfile.TarInfo("big.bin")
        info.size = len(big)
        tf.addfile(info, io.BytesIO(big))
    monkeypatch.setattr(bundle_mod, "MAX_BUNDLE_BYTES", 4096)
    monkeypatch.setattr(bundle_mod, "MAX_BUNDLE_MEMBERS", 4)
    with pytest.raises(CorruptCassetteError, match="safety limit|size cap"):
        verify_bundle(bomb_bundle)


def test_http_and_s3_stores_reject_3xx_redirects_and_ssrf_and_sigv4_encoding() -> None:
    redir_transport = httpx.MockTransport(
        lambda req: httpx.Response(307, headers={"Location": "https://other.region.example/x"})
    )
    with HTTPCassetteStore("https://store.example/tapes", transport=redir_transport) as hs:
        with pytest.raises(TapeError, match="307"):
            hs.put_bytes("a.tape.json", b"{}")
        with pytest.raises(TapeError, match="307"):
            hs.get_bytes("a.tape.json")
        with pytest.raises(TapeError, match="307"):
            hs.exists("a.tape.json")
        with pytest.raises(TapeError, match="307"):
            hs.delete("a.tape.json")

    # S3 bucket / region / endpoint SSRF validation
    with pytest.raises(ValueError, match="Invalid S3 bucket"):
        S3CassetteStore("attacker.com#")
    with pytest.raises(ValueError, match="Invalid S3 region"):
        S3CassetteStore("valid-bucket", region="evil.com#")
    with pytest.raises(ValueError, match="Invalid S3 endpoint_url"):
        S3CassetteStore("valid-bucket", endpoint_url="https://user:pass@minio.local")

    # SigV4 Host strips userinfo, lowercases host, and does not double-unquote %2520
    fixed = datetime(2026, 11, 27, 12, 0, 0, tzinfo=timezone.utc)
    h1 = sign_s3_request(
        "GET",
        "https://user:secret@EXAMPLE.COM:443/bucket?prefix=foo%2520bar",
        access_key="AKIA",
        secret_key="SECRET",
        now=fixed,
    )
    assert h1["Host"] == "example.com"
    assert "secret" not in h1["Host"]
    h2 = sign_s3_request(
        "GET",
        "https://EXAMPLE.COM/bucket?prefix=foo%20bar",
        access_key="AKIA",
        secret_key="SECRET",
        now=fixed,
    )
    assert h1["Authorization"] != h2["Authorization"]


def test_s3_pagination_loop_and_truncation_guards() -> None:
    loop_xml = (
        "<ListBucketResult><IsTruncated>true</IsTruncated>"
        "<NextContinuationToken>same-tok</NextContinuationToken></ListBucketResult>"
    )
    with S3CassetteStore(
        "my-bucket",
        access_key="ak",
        secret_key="sk",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text=loop_xml)),
    ) as s3:
        with pytest.raises(CorruptCassetteError, match="duplicate continuation token"):
            s3.list_keys()

    missing_tok_xml = "<ListBucketResult><IsTruncated>true</IsTruncated></ListBucketResult>"
    with S3CassetteStore(
        "my-bucket",
        access_key="ak",
        secret_key="sk",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text=missing_tok_xml)),
    ) as s3:
        with pytest.raises(CorruptCassetteError, match="without NextContinuationToken"):
            s3.list_keys()


def test_tiered_store_write_through_order_and_corrupt_local_recovery() -> None:
    class FailingRemote(MemoryCassetteStore):
        def save(self, key: str, cassette: Cassette) -> None:
            raise TapeError("remote unavailable")

    local = MemoryCassetteStore()
    remote_fail = FailingRemote()
    tiered = TieredCassetteStore(local, remote_fail, write_through=True)
    cas = CassetteBuilder("k.tape.json").add_openai_chat("hi", reply="ok").build()
    with pytest.raises(TapeError, match="remote unavailable"):
        tiered.save("k.tape.json", cas)
    # Local must NOT be poisoned with uncommitted write when remote failed
    assert not local.exists("k.tape.json")

    # Corrupt local cache copy falls back to remote cleanly
    remote_ok = MemoryCassetteStore()
    remote_ok.save("k.tape.json", cas)
    local._data["k.tape.json"] = b"{corrupt json"
    tiered_ok = TieredCassetteStore(local, remote_ok)
    loaded = tiered_ok.load("k.tape.json")
    assert loaded.interactions[0].llm.text == "ok"


def test_cas_file_put_rejects_mismatched_digest_and_heals_corrupt_blob(tmp_path: Path) -> None:
    get_blob, put_blob = make_remote_blob_callbacks(tmp_path.as_uri())
    payload = b"hello world"
    digest = hashlib.sha256(payload).hexdigest()
    with pytest.raises(CorruptCassetteError, match="mismatched SHA-256"):
        put_blob(digest, b"wrong bytes")

    # Pre-plant corrupt blob on disk; put_blob must heal it
    blob_path = tmp_path / "blobs" / "sha256" / digest[:2] / digest
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path.write_bytes(b"corrupt")
    put_blob(digest, payload)
    assert get_blob(digest) == payload


def test_sqlite_store_readonly_search_and_key_validation(tmp_path: Path) -> None:
    db = tmp_path / "ro.db"
    cas = CassetteBuilder("a.tape.json").add_openai_chat("needle query", reply="found it").build()
    with SQLiteCassetteStore(db) as store:
        with pytest.raises(ValueError, match="relative"):
            store.save("./C:/evil.tape.json", cas)
        store.save("a.tape.json", cas)

    if sys.platform != "win32":
        os.chmod(db, 0o444)
        try:
            hits = search_cassettes(db, text="needle")
            assert len(hits) == 1
            assert hits[0].key == "a.tape.json"
        finally:
            os.chmod(db, 0o644)
