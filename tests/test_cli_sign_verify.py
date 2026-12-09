"""Tests for `rhinotape sign` and `rhinotape verify --signing-key`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhinotape import Cassette, CassetteBuilder
from rhinotape.cli import main as cli_main


def _build_unsigned(path: Path, prompt: str = "hello", reply: str = "world") -> Cassette:
    cas = CassetteBuilder(path).add_openai_chat(prompt, reply=reply).build()
    cas.save()
    return cas


def test_cli_sign_single_file_and_verify_with_explicit_signing_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("RHINOTAPE_SIGNING_KEY", raising=False)
    monkeypatch.delenv("RHINOTAPE_ENCRYPTION_KEY", raising=False)
    cass_path = tmp_path / "chat.tape.json"
    _build_unsigned(cass_path)

    assert cli_main(["sign", str(cass_path), "--signing-key", "flag-secret", "--json"]) == 0
    sign_payload = json.loads(capsys.readouterr().out)
    assert sign_payload["ok"] is True
    assert sign_payload["dry_run"] is False
    assert sign_payload["signed_files"] == 1
    assert sign_payload["files"][0]["signature"].startswith("hmac-sha256:")
    assert Cassette.load(cass_path).verify_signature("flag-secret") is True

    # --signing-key works without requiring --verify-signatures
    assert cli_main(["verify", str(cass_path), "--signing-key", "flag-secret", "--json"]) == 0
    ver_ok = json.loads(capsys.readouterr().out)
    assert ver_ok["ok"] is True
    assert ver_ok["signature_errors"] == []

    # Wrong --signing-key fails cleanly with exit 1
    assert cli_main(["verify", str(cass_path), "--signing-key", "wrong-secret", "--json"]) == 1
    ver_bad = json.loads(capsys.readouterr().out)
    assert ver_bad["ok"] is False
    assert len(ver_bad["signature_errors"]) == 1


def test_cli_verify_signing_key_flag_overrides_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cass_path = tmp_path / "override.tape.json"
    CassetteBuilder(cass_path).add_openai_chat("hi", reply="there").build().sign("cli-key").save()
    monkeypatch.setenv("RHINOTAPE_SIGNING_KEY", "stale-env-key")

    assert (
        cli_main(
            [
                "verify",
                str(cass_path),
                "--verify-signatures",
                "--signing-key",
                "cli-key",
                "--json",
            ]
        )
        == 0
    )
    ver_ok = json.loads(capsys.readouterr().out)
    assert ver_ok["ok"] is True
    assert ver_ok["signature_errors"] == []


def test_cli_sign_dry_run_preserves_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("RHINOTAPE_SIGNING_KEY", raising=False)
    cass_dir = tmp_path / "cassettes"
    cass_dir.mkdir()
    c1 = cass_dir / "a.tape.json"
    c2 = cass_dir / "b.tape.json"
    _build_unsigned(c1, prompt="one", reply="r1")
    _build_unsigned(c2, prompt="two", reply="r2")
    before_bytes = (c1.read_bytes(), c2.read_bytes())

    assert cli_main(["sign", str(cass_dir), "--signing-key", "k1", "--dry-run", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["dry_run"] is True
    assert out["signed_files"] == 2
    assert (c1.read_bytes(), c2.read_bytes()) == before_bytes
    assert not Cassette.load(c1).verify_signature("k1")
    assert not Cassette.load(c2).verify_signature("k1")


def test_cli_sign_mixed_plain_and_encrypted_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("RHINOTAPE_SIGNING_KEY", raising=False)
    monkeypatch.delenv("RHINOTAPE_ENCRYPTION_KEY", raising=False)
    cass_dir = tmp_path / "mixed"
    cass_dir.mkdir()
    plain_path = cass_dir / "plain.tape.json"
    enc_path = cass_dir / "secret.tape.json.enc"
    _build_unsigned(plain_path, prompt="plain", reply="ok")
    CassetteBuilder(enc_path).add_openai_chat("enc", reply="ok").build().save(
        encryption_key="enc-pass"
    )

    assert (
        cli_main(
            [
                "sign",
                str(cass_dir),
                "--signing-key",
                "mix-sig",
                "--encryption-key",
                "enc-pass",
            ]
        )
        == 0
    )
    text_out = capsys.readouterr().out
    assert "SIGNED:" in text_out
    assert "2/2 cassette(s) signed." in text_out

    # Plain file remains unencrypted JSON and valid under mix-sig
    assert '"rhinotape_encrypted"' not in plain_path.read_text(encoding="utf-8")
    assert Cassette.load(plain_path).verify_signature("mix-sig") is True

    # Encrypted file remains encrypted and valid under mix-sig
    assert '"rhinotape_encrypted"' in enc_path.read_text(encoding="utf-8")
    assert Cassette.load(enc_path, encryption_key="enc-pass").verify_signature("mix-sig") is True


def test_cli_sign_error_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("RHINOTAPE_SIGNING_KEY", raising=False)
    monkeypatch.delenv("RHINOTAPE_ENCRYPTION_KEY", raising=False)
    cass_path = tmp_path / "one.tape.json"
    _build_unsigned(cass_path)

    assert cli_main(["sign", str(tmp_path / "does_not_exist.tape.json"), "--signing-key", "k"]) == 1
    assert cli_main(["sign", str(cass_path)]) == 1
    capsys.readouterr()
