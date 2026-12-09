"""Tests for Wave 17 bidirectional WebSocket / Realtime API session tape."""

from __future__ import annotations

import asyncio
import base64
import copy
import json
from collections import deque
from pathlib import Path
from typing import Any

import pytest

from rhinotape import (
    RecordingWebSocket,
    ReplayWebSocket,
    TapeAssertionError,
    TapeError,
    TapeNotFoundError,
    UnmatchedRequestError,
    WSCassette,
    WSFrame,
    WSRealtimeSummary,
    summarize_ws_realtime,
    ws_tape,
)
from rhinotape.scrubbing import DEFAULT_SENSITIVE_HEADERS, REDACTED


class _FakeLiveWebSocket:
    def __init__(self, script_recvs: list[str | bytes]) -> None:
        self.sent: list[str | bytes] = []
        self._recvs: deque[str | bytes] = deque(script_recvs)
        self.closed = False

    async def send(self, data: str | bytes) -> None:
        self.sent.append(data)

    async def recv(self) -> str | bytes:
        if not self._recvs:
            raise EOFError("done")
        return self._recvs.popleft()

    async def close(self) -> None:
        self.closed = True


def test_ws_realtime_record_replay_encrypted_signed_and_gemini(tmp_path: Path) -> None:
    async def _run() -> None:
        enc_path = tmp_path / "realtime.ws.tape.json.enc"
        audio_b64 = base64.b64encode(b"\x01\x02\x03\x04").decode("ascii")
        server_script: list[str | bytes] = [
            json.dumps({"type": "session.created", "session": {"model": "gpt-4o"}}),
            json.dumps({"type": "response.audio_transcript.delta", "delta": "Hello "}),
            json.dumps({"type": "response.audio_transcript.delta", "delta": "user_<ok>."}),
            json.dumps({"type": "response.audio.delta", "delta": audio_b64}),
            json.dumps(
                {
                    "type": "response.function_call_arguments.done",
                    "name": "lookup_order",
                    "call_id": "call_1",
                    "arguments": '{"id": 42}',
                }
            ),
            json.dumps(
                {
                    "type": "response.done",
                    "response": {"usage": {"input_tokens": 100, "output_tokens": 40}},
                }
            ),
        ]

        live_ws = _FakeLiveWebSocket(server_script)

        async def fake_connect(target_url: str) -> _FakeLiveWebSocket:
            assert "wss://" in target_url
            return live_ws

        # 1. Record mode with PII redaction, encryption, and HMAC signing
        async with ws_tape(
            enc_path,
            url="wss://api.openai.com/v1/realtime?api_key=sk-secret&model=gpt-4o",
            mode="record",
            connect=fake_connect,
            redact_pii=["email"],
            encryption_key="ws-enc-key",
            signing_key="ws-sig-key",
        ) as ws:
            await ws.send_json(
                {
                    "type": "conversation.item.create",
                    "event_id": "ev-live-111",
                    "item": {"text": "Check order for alice@example.com"},
                }
            )
            await ws.send(b"\xaa\xbb")
            received: list[Any] = []
            async for msg in ws:
                if isinstance(msg, bytes):
                    received.append(msg)
                else:
                    received.append(json.loads(msg))
            assert len(received) == 6
            ws.assert_transcript_contains("Hello user_<ok>.")
            ws.assert_tool_called("lookup_order")

        # Cassette on disk is encrypted & scrubbed of raw email and api_key
        raw_disk = enc_path.read_text(encoding="utf-8")
        assert "alice@example.com" not in raw_disk and "sk-secret" not in raw_disk
        loaded = WSCassette.load(enc_path, encryption_key="ws-enc-key")
        assert loaded.verify_signature("ws-sig-key") is True
        assert "sk-secret" not in loaded.url
        assert loaded.summary.audio_bytes_sent == 2 and loaded.summary.audio_bytes_received == 4
        assert loaded.summary.estimated_cost_usd > 0.0

        # 2. Offline replay mode with DIFFERENT event_id (ignored dynamically)
        async with ws_tape(
            enc_path,
            mode="replay",
            redact_pii=["email"],
            encryption_key="ws-enc-key",
        ) as rep:
            await rep.send_json(
                {
                    "type": "conversation.item.create",
                    "event_id": "ev-replay-999",
                    "item": {"text": "Check order for alice@example.com"},
                }
            )
            await rep.send(b"\xaa\xbb")
            first = await rep.receive_json()
            assert first["type"] == "session.created"
            rest = [m async for m in rep]
            assert len(rest) == 5
            rep.assert_transcript_contains("Hello")
            rep.assert_tool_called("lookup_order")
            rep.assert_cost_under(1.0)
            with pytest.raises(TapeAssertionError):
                rep.assert_tool_called("missing_tool")
            with pytest.raises(TapeAssertionError):
                rep.assert_cost_under(0.0)

        # 3. Strict outbound mismatch & missing file error
        async with ws_tape(enc_path, mode="once", encryption_key="ws-enc-key") as mismatch_ws:
            with pytest.raises(UnmatchedRequestError):
                await mismatch_ws.send_json({"type": "wrong_event"})

        with pytest.raises(TapeNotFoundError):
            async with ws_tape(tmp_path / "missing.ws.json", mode="replay"):
                pass

        with pytest.raises(TapeError):
            async with ws_tape(tmp_path / "rec_no_conn.ws.json", mode="record"):
                pass

    asyncio.run(_run())


def test_gemini_live_ws_summary_and_gzip_roundtrip(tmp_path: Path) -> None:
    audio_in = base64.b64encode(b"123456").decode("ascii")
    audio_out = base64.b64encode(b"abcdef").decode("ascii")
    frames = [
        WSFrame(
            direction="send", opcode="text", payload={"setup": {"model": "models/gemini-2.5-flash"}}
        ),
        WSFrame(
            direction="send",
            opcode="text",
            payload={
                "realtimeInput": {"mediaChunks": [{"mimeType": "audio/pcm", "data": audio_in}]}
            },
        ),
        WSFrame(
            direction="recv",
            opcode="text",
            payload={
                "serverContent": {
                    "modelTurn": {
                        "parts": [
                            {"text": "Hi from Gemini!"},
                            {"inlineData": {"mimeType": "audio/pcm", "data": audio_out}},
                        ]
                    }
                },
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 25},
            },
        ),
        WSFrame(
            direction="recv",
            opcode="text",
            payload={
                "toolCall": {
                    "functionCalls": [{"name": "search", "id": "fc1", "args": {"q": "hi"}}]
                }
            },
        ),
    ]
    summary = summarize_ws_realtime(
        "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent",
        frames,
    )
    assert isinstance(summary, WSRealtimeSummary)
    assert summary.provider == "gemini"
    assert summary.model == "gemini-2.5-flash"
    assert summary.transcript_text == "Hi from Gemini!"
    assert summary.tool_calls[0].name == "search"
    assert summary.audio_bytes_sent == 6 and summary.audio_bytes_received == 6

    gz_path = tmp_path / "gem.ws.tape.json.gz"
    cas = WSCassette(path=gz_path, url="wss://generativelanguage.googleapis.com/ws", frames=frames)
    cas.save()
    reloaded = WSCassette.load(gz_path)
    assert reloaded.summary.transcript_text == "Hi from Gemini!"
    assert reloaded.to_dict()["ws_schema_version"] == 1


@pytest.mark.parametrize("key", sorted(DEFAULT_SENSITIVE_HEADERS))
@pytest.mark.parametrize("uppercase", [False, True])
def test_ws_auth_frames_record_replay(tmp_path: Path, key: str, uppercase: bool) -> None:
    async def _run() -> None:
        auth_key = key.upper() if uppercase else key
        secret = "record-only-credential"
        auth = {auth_key: secret, "enabled": True}
        payload = {"type": "auth", **auth, "setup": {"parts": [auth, None, 7]}}
        original = copy.deepcopy(payload)
        live = _FakeLiveWebSocket([json.dumps(payload)])
        path = tmp_path / "auth.ws.tape.json"
        rec = RecordingWebSocket(live, path=path)
        await rec.send_json(payload)
        # A top-level array must use the same policy as nested arrays and objects.
        await rec.send_json([payload])
        assert await rec.receive_json() == original
        assert payload == original
        assert json.loads(live.sent[0]) == original
        assert json.loads(live.sent[1]) == [original]
        cassette = rec.build_cassette()
        cassette.save()
        assert secret not in path.read_text(encoding="utf-8")
        loaded = WSCassette.load(path)
        expected = {
            "type": "auth",
            auth_key: REDACTED,
            "enabled": True,
            "setup": {"parts": [{auth_key: REDACTED, "enabled": True}, None, 7]},
        }
        assert [f.payload for f in loaded.frames] == [expected, [expected], expected]
        saved = copy.deepcopy(loaded.to_dict())
        replay = ReplayWebSocket(loaded)
        changed = copy.deepcopy(payload)
        changed[auth_key] = "replay-only-credential"
        changed["setup"]["parts"][0][auth_key] = "replay-only-credential"
        await replay.send_json(changed)
        await replay.send_json([changed])
        assert await replay.receive_json() == expected
        assert loaded.to_dict() == saved
        assert payload == original
        with pytest.raises(UnmatchedRequestError, match="Unexpected extra outbound"):
            await replay.send_json(changed)

    asyncio.run(_run())


def test_ws_auth_redaction_preserves_pii_and_strict_matching(tmp_path: Path) -> None:
    async def _run() -> None:
        payload = {
            "type": "auth",
            "event_id": "record-event",
            "authorization": "record-only-credential",
            "setup": {"text": "Contact alice@example.com", "model": "test-model"},
        }
        live = _FakeLiveWebSocket([])
        path = tmp_path / "auth-pii.ws.tape.json"
        rec = RecordingWebSocket(live, path=path, redact_pii="email")
        await rec.send_json(payload)
        rec.build_cassette().save()
        raw = path.read_text(encoding="utf-8")
        assert "record-only-credential" not in raw
        assert "alice@example.com" not in raw
        loaded = WSCassette.load(path)
        replay = ReplayWebSocket(loaded, redact_pii="email")
        changed = copy.deepcopy(payload)
        changed["event_id"] = "replay-event"
        changed["authorization"] = "replay-only-credential"
        changed["setup"]["text"] = "Contact bob@example.com"
        mismatch = copy.deepcopy(changed)
        mismatch["setup"]["model"] = "different-model"
        with pytest.raises(UnmatchedRequestError, match="frame mismatch") as exc:
            await replay.send_json(mismatch)
        assert "replay-only-credential" not in str(exc.value)
        assert "bob@example.com" not in str(exc.value)
        # A failed send must not consume the expected frame.
        await replay.send_json(changed)
        with pytest.raises(UnmatchedRequestError):
            await ReplayWebSocket(loaded).send_json(changed)

    asyncio.run(_run())


@pytest.mark.parametrize("redact_pii", [False, "email"])
def test_ws_sanitization_preserves_binary_and_non_json_frames(
    tmp_path: Path, redact_pii: bool | str
) -> None:
    async def _run() -> None:
        binary = b"\x00\xffopaque alice@example.com"
        messages: list[str | bytes] = [binary, "Contact alice@example.com", "null", "42"]
        path = tmp_path / "opaque.ws.tape.json"
        live = _FakeLiveWebSocket(messages)
        rec = RecordingWebSocket(live, path=path, redact_pii=redact_pii)
        for message in messages:
            await rec.send(message)
            assert await rec.recv() == message
        rec.build_cassette().save()
        loaded = WSCassette.load(path)
        replay = ReplayWebSocket(loaded, redact_pii=redact_pii)
        for message in messages:
            await replay.send(message)
        assert live.sent == messages
        assert await replay.recv() == binary
        assert await replay.recv() == (
            "Contact [REDACTED]" if redact_pii else "Contact alice@example.com"
        )
        with pytest.raises(UnmatchedRequestError):
            await ReplayWebSocket(loaded, redact_pii=redact_pii).send(binary + b"x")

    asyncio.run(_run())


def test_multiturn_gemini_live_usage_and_thoughts_token_accumulation() -> None:
    frames = [
        WSFrame("send", "text", {"setup": {"model": "models/gemini-2.5-flash"}}),
        WSFrame(
            "recv",
            "text",
            {
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 40,
                    "cachedContentTokenCount": 20,
                    "thoughtsTokenCount": 10,
                }
            },
        ),
        # Duplicate identical usageMetadata within the same turn must not double-count
        WSFrame(
            "recv",
            "text",
            {
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 40,
                    "cachedContentTokenCount": 20,
                    "thoughtsTokenCount": 10,
                }
            },
        ),
        WSFrame(
            "recv",
            "text",
            {"usageMetadata": {"promptTokenCount": 150, "candidatesTokenCount": 60}},
        ),
        # Client turn boundary resets dedup so an identical second turn still accumulates
        WSFrame("send", "text", {"realtimeInput": {"mediaChunks": []}}),
        WSFrame(
            "recv",
            "text",
            {"usageMetadata": {"promptTokenCount": 150, "candidatesTokenCount": 60}},
        ),
    ]
    summary = summarize_ws_realtime("wss://generativelanguage.googleapis.com/ws", frames)
    assert summary.usage.input_tokens == 400
    assert summary.usage.output_tokens == 170
    assert summary.usage.cached_input_tokens == 20
    assert summary.usage.reasoning_tokens == 10
