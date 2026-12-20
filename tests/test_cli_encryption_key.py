"""Explicit cassette keys work on core CLI paths without global environment state."""

from __future__ import annotations

import io
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from rhinotape import Cassette, CassetteBuilder, compare_cassettes
from rhinotape.cli import main

_KEY = "offline-cassette-passphrase"


@pytest.fixture
def encrypted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("RHINOTAPE_ENCRYPTION_KEY", raising=False)
    path = tmp_path / "chat.tape.json.enc"
    CassetteBuilder(path).add_openai_chat("hello", reply="offline answer").build().save(
        encryption_key=_KEY
    )
    return path


@pytest.mark.parametrize(
    "command",
    ["inspect", "summary", "verify", "diff", "export", "stats", "list", "replay-check", "compare"],
)
@pytest.mark.parametrize("directory", [False, True])
def test_core_readers_decrypt(
    encrypted: Path, command: str, directory: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    target = encrypted.parent if directory and command not in {"inspect"} else encrypted
    paths = [str(target)] * (2 if command in {"diff", "compare"} else 1)
    before = encrypted.read_bytes()
    assert main([command, *paths, "--encryption-key", _KEY]) == 0
    assert encrypted.read_bytes() == before
    assert _KEY not in capsys.readouterr().out


@pytest.mark.parametrize("key_source", ["flag", "environment", "file"])
@pytest.mark.parametrize("command", ["reparse", "heal"])
@pytest.mark.parametrize("suffix", [".tape.json.enc", ".tape.json.gz.enc", ".tape.json"])
def test_rewrites_preserve_encryption_in_mixed_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, suffix: str, key_source: str
) -> None:
    monkeypatch.delenv("RHINOTAPE_ENCRYPTION_KEY", raising=False)
    directory = tmp_path / "tapes"
    path = directory / ("encrypted" + suffix)
    plain = directory / "plain.tape.json"
    for p in (path, plain):
        cassette = CassetteBuilder(p).add_openai_chat("hello", reply="offline answer").build()
        data = json.loads(cassette.to_json())
        data["interactions"][0]["request"]["fingerprint"] = "stale-fingerprint"
        data["interactions"][0]["llm"]["text"] = "stale summary"
        Cassette.from_json(json.dumps(data), path=p).save(
            encryption_key=_KEY if p == path else None
        )
    before = path.read_bytes(), plain.read_bytes()
    args = [command, str(directory)]
    if key_source == "flag":
        args += ["--encryption-key", _KEY]
    elif key_source == "file":
        key = tmp_path / "key"
        key.write_bytes(_KEY.encode() + b"\n")
        args += ["--encryption-key-file", str(key)]
    else:
        monkeypatch.setenv("RHINOTAPE_ENCRYPTION_KEY", _KEY)
    assert main([*args, "--dry-run"]) == 0
    assert (path.read_bytes(), plain.read_bytes()) == before
    assert main(args) == 0
    assert (path.read_bytes(), plain.read_bytes()) != before
    assert '"rhinotape_encrypted"' in path.read_text()
    assert '"rhinotape_encrypted"' not in plain.read_text()
    loaded = Cassette.load(path, encryption_key=_KEY)
    if command == "heal":
        assert loaded.interactions[0].request.fingerprint != "stale-fingerprint"
    else:
        assert loaded.interactions[0].llm.text == "offline answer"
    assert len(Cassette.load(plain).interactions) == 1


@pytest.mark.parametrize("directory", [False, True])
def test_compare_api_accepts_bytes_key(encrypted: Path, directory: bool) -> None:
    target = encrypted.parent if directory else encrypted
    report = compare_cassettes(target, target, encryption_key=_KEY.encode())
    assert len(report.pairs) == 1
    assert report.baseline_calls == report.candidate_calls == 1
    assert report.pairs[0].text_similarity == 1.0


def test_key_precedence_and_wrong_key(
    encrypted: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RHINOTAPE_ENCRYPTION_KEY", "stale-environment-key")
    assert main(["inspect", str(encrypted), "--encryption-key", _KEY]) == 0
    monkeypatch.setenv("RHINOTAPE_ENCRYPTION_KEY", _KEY)
    assert main(["inspect", str(encrypted)]) == 0
    assert main(["inspect", str(encrypted), "--encryption-key", "wrong-key"]) == 1
    output = capsys.readouterr()
    assert _KEY not in output.out + output.err
    assert "wrong-key" not in output.out + output.err


def test_run_replays_encrypted_cassette(encrypted: Path, tmp_path: Path) -> None:
    script = tmp_path / "consumer.py"
    script.write_text(
        "import json, os, urllib.request\n"
        "req = urllib.request.Request(os.environ['OPENAI_BASE_URL'] + '/chat/completions', "
        "data=json.dumps({'model': 'gpt-4o', "
        "'messages': [{'role': 'user', 'content': 'hello'}]}).encode(), "
        "headers={'Content-Type': 'application/json'})\n"
        "with urllib.request.urlopen(req) as response:\n"
        "    assert json.load(response)['choices'][0]['message']['content'] == 'offline answer'\n"
    )
    assert (
        main(["run", str(encrypted), "--encryption-key", _KEY, "--", sys.executable, str(script)])
        == 0
    )


def test_serve_replays_encrypted_cassette(encrypted: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rhinotape._cli import replay
    from rhinotape.server import TapeReplayServer

    original_start = TapeReplayServer.start

    def start_and_request(server: TapeReplayServer) -> None:
        original_start(server)
        try:
            with httpx.Client() as client:
                response = client.post(
                    server.url + "/v1/chat/completions",
                    json={
                        "model": "gpt-4o",
                        "messages": [{"role": "user", "content": "hello"}],
                    },
                )
            assert response.json()["choices"][0]["message"]["content"] == "offline answer"
        finally:
            server.stop()

    class StopImmediately:
        def wait(self, timeout: float) -> bool:
            return True

    monkeypatch.setattr(TapeReplayServer, "start", start_and_request)
    monkeypatch.setattr(
        replay,
        "threading",
        SimpleNamespace(
            Event=StopImmediately,
            current_thread=threading.current_thread,
            main_thread=threading.main_thread,
        ),
    )
    assert main(["serve", str(encrypted), "--port", "0", "--encryption-key", _KEY]) == 0


def test_mcp_proxy_replays_encrypted_cassette(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from rhinotape import Interaction, RecordedRequest, RecordedResponse

    monkeypatch.delenv("RHINOTAPE_ENCRYPTION_KEY", raising=False)
    path = tmp_path / "mcp.tape.json.enc"
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    response = {"jsonrpc": "2.0", "id": 1, "result": {"tools": []}}
    Cassette(
        path=path,
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url="mcp://stdio/tools/list",
                    headers={},
                    body=request,
                    fingerprint="mcp",
                ),
                response=RecordedResponse(status_code=200, headers={}, body=response),
            )
        ],
    ).save(encryption_key=_KEY)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request) + "\n"))
    assert (
        main(["mcp-proxy", "--tape", str(path), "--mode", "replay", "--encryption-key", _KEY]) == 0
    )
    assert json.loads(capsys.readouterr().out) == response


@pytest.mark.parametrize("ending", [b"", b"\n", b"\r\n"])
def test_mounted_key_overrides_environment(
    encrypted: Path, monkeypatch: pytest.MonkeyPatch, ending: bytes
) -> None:
    key = encrypted.parent / "key"
    key.write_bytes(_KEY.encode() + ending)
    monkeypatch.setenv("RHINOTAPE_ENCRYPTION_KEY", "wrong")
    assert main(["inspect", str(encrypted), "--encryption-key-file", str(key)]) == 0


def test_mounted_key_errors(encrypted: Path, capsys: pytest.CaptureFixture[str]) -> None:
    key = encrypted.parent / "key"
    args = ["inspect", str(encrypted), "--encryption-key-file", str(key)]
    with pytest.raises(SystemExit) as exc:
        main([*args, "--encryption-key", _KEY])
    assert exc.value.code == 2
    assert "not allowed" in capsys.readouterr().err
    for data, message in [(None, "not found"), (b"\n", "empty"), (b"secret\xff", "UTF-8")]:
        if data is not None:
            key.write_bytes(data)
        assert main(args) == 1
        err = capsys.readouterr().err
        assert message in err
        assert "secret" not in err
    assert main([*args[:-1], str(key.parent)]) == 1
    assert "Cannot read" in capsys.readouterr().err
