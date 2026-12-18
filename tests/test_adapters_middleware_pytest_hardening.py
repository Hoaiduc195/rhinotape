"""Regression tests for HTTP/Bedrock adapters, EventStream, middleware, and pytest plugin."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import aiohttp
import pytest
import requests

from rhinotape import (
    EVENTSTREAM_CONTENT_TYPE,
    Cassette,
    GlobalTapeHandle,
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeASGIMiddleware,
    TapeConfig,
    TapeSession,
    TapeTestCaseMixin,
    TapeWSGIMiddleware,
    decode_eventstream_messages,
    encode_eventstream_message,
    eventstream_bytes_to_sse_chunks,
    sse_chunks_to_eventstream_bytes,
    wrap_botocore_client,
)
from rhinotape.aiohttp_adapter import (
    _extract_request_body,
    _ReplayAiohttpResponse,
    _ReplayAiohttpStreamReader,
    _resolve_url,
)
from rhinotape.bedrock_adapter import handle_botocore_request
from rhinotape.eventstream import sse_chunks_to_eventstream_frames
from rhinotape.integrations import _WSGIResponseWrapper
from rhinotape.requests_adapter import _RecordingRequestsRaw


def test_aiohttp_url_query_extend_body_extraction_and_stream_methods() -> None:
    dummy_sess = SimpleNamespace(_base_url=None)
    resolved = _resolve_url(dummy_sess, "https://api.example.com/v1?a=1", {"b": "2"})
    assert "a=1" in resolved and "b=2" in resolved

    # File-like object body is extracted and replaced with bytes so upstream still gets it
    kw: dict[str, Any] = {"data": io.BytesIO(b"hello-file")}
    assert _extract_request_body(kw) == b"hello-file"
    assert kw["data"] == b"hello-file"

    # aiohttp BytesPayload and FormData produce deterministic bytes (no memory addresses)
    payload = aiohttp.BytesPayload(b'{"k":1}')
    assert _extract_request_body({"data": payload}) == b'{"k":1}'

    fd1 = aiohttp.FormData()
    fd1.add_field("prompt", "hi")
    fd2 = aiohttp.FormData()
    fd2.add_field("prompt", "hi")
    b1 = _extract_request_body({"data": fd1})
    b2 = _extract_request_body({"data": fd2})
    assert b1 == b2
    assert b"0x" not in b1

    # readexactly / readuntil on _ReplayAiohttpStreamReader
    async def _check_reader() -> None:
        reader = _ReplayAiohttpStreamReader((b"line1\nli", b"ne2\ntail"))
        assert await reader.readuntil(b"\n") == b"line1\n"
        assert await reader.readexactly(6) == b"line2\n"
        with pytest.raises(asyncio.IncompleteReadError) as exc_info:
            await reader.readexactly(10)
        assert exc_info.value.partial == b"tail"

        reader2 = _ReplayAiohttpStreamReader((b"abc",))
        with pytest.raises(asyncio.IncompleteReadError) as exc_info2:
            await reader2.readuntil(b"\r\n")
        assert exc_info2.value.partial == b"abc"

    asyncio.run(_check_reader())


def _make_interaction(
    *,
    method: str = "GET",
    url: str = "https://example.com/keep",
    request_headers: dict[str, str] | None = None,
    response_headers: dict[str, str] | None = None,
    response_body: Any = None,
) -> Interaction:
    return Interaction(
        request=RecordedRequest(
            method=method,
            url=url,
            headers=request_headers or {},
            body=None,
            fingerprint="fp",
            body_encoding="empty",
        ),
        response=RecordedResponse(
            status_code=200,
            headers=response_headers or {"content-type": "application/json"},
            body=response_body if response_body is not None else {"ok": True},
            body_encoding="json",
        ),
        latency_ms=1.0,
    )


def test_aiohttp_replay_request_info_uses_request_headers_and_repopulates_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    interaction = _make_interaction(
        method="POST",
        url="https://api.example.com/v1/chat",
        request_headers={"x-req-hdr": "from-req"},
        response_headers={"x-resp-hdr": "from-resp", "content-type": "application/json"},
        response_body={"ok": True},
    )
    replay = _ReplayAiohttpResponse(
        method="POST",
        url="https://api.example.com/v1/chat",
        interaction=interaction,
    )
    assert replay.request_info.headers.get("x-req-hdr") == "from-req"
    assert replay.request_info.headers.get("x-resp-hdr") is None

    # Non-SSE live recording repopulates response.content so iter_chunked works
    class _FakeResp:
        def __init__(self) -> None:
            self.status = 200
            self.headers = {"Content-Type": "application/json"}
            self.content: Any = _ReplayAiohttpStreamReader((b'{"ok":true}',))
            self.released = False

        async def read(self) -> bytes:
            return await self.content.read()

        def release(self) -> None:
            self.released = True

    async def _fake_request(
        self_sess: Any, method: str, str_or_url: Any, **kwargs: Any
    ) -> _FakeResp:
        del self_sess, method, str_or_url, kwargs
        return _FakeResp()

    monkeypatch.setattr(aiohttp.ClientSession, "_request", _fake_request)
    tape_path = tmp_path / "aio_repop.tape.json"

    async def _run() -> None:
        async with TapeSession(tape_path, mode="once", patch_aiohttp=True):
            async with aiohttp.ClientSession() as client:
                resp = await client.get("https://api.example.com/data")
                chunks = [chunk async for chunk in resp.content.iter_chunked(4)]
                assert b"".join(chunks) == b'{"ok":true}'

    asyncio.run(_run())
    assert len(Cassette.load(tape_path).interactions) == 1


def test_requests_recording_raw_fallbacks_and_session_stream_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Upstream raw without .stream() and read() without decode_content kwarg
    class _PlainIO:
        def __init__(self, data: bytes) -> None:
            self._bio = io.BytesIO(data)

        def read(self, amt: int | None = None) -> bytes:
            return self._bio.read() if amt is None else self._bio.read(amt)

    captured: list[bytes] = []
    rec = _RecordingRequestsRaw(
        _PlainIO(b"hello world"),
        is_sse=False,
        on_complete_bytes=captured.append,
    )
    assert b"".join(rec.stream(amt=5)) == b"hello world"
    assert captured == [b"hello world"]

    # Session.stream = True respected when kwargs omits stream
    orig_send = requests.Session.send
    live_calls = 0

    def _fake_send(self_sess: Any, prep: Any, **kwargs: Any) -> Any:
        nonlocal live_calls
        del self_sess, kwargs
        live_calls += 1
        r = requests.Response()
        r.status_code = 200
        r.url = prep.url
        r.headers["Content-Type"] = "text/event-stream"
        r.raw = _PlainIO(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')
        r._content = False
        r._content_consumed = False
        return r

    monkeypatch.setattr(requests.Session, "send", _fake_send)
    tape_path = tmp_path / "req_stream_attr.tape.json"
    with TapeSession(tape_path, mode="once", patch_requests=True):
        s = requests.Session()
        s.stream = True
        resp = s.get("https://api.openai.com/v1/chat/completions")
        body = b"".join(resp.iter_content(chunk_size=16))
        assert b"[DONE]" in body
    assert live_calls == 1
    assert Cassette.load(tape_path).interactions[0].response.stream_chunks is not None
    assert requests.Session.send is _fake_send
    monkeypatch.setattr(requests.Session, "send", orig_send)


def test_urllib_gzip_sse_and_ignored_url_preserves_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sse_payload = b'data: {"choices":[{"delta":{"content":"gz-ok"}}]}\n\ndata: [DONE]\n\n'
    gz_payload = gzip.compress(sse_payload)

    class _FakeResp:
        def __init__(self) -> None:
            self.status = 200
            self.code = 200
            self.url = "https://api.openai.com/v1/chat/completions"
            self.headers = {
                "Content-Type": "text/event-stream",
                "Content-Encoding": "gzip",
                "Content-Length": str(len(gz_payload)),
            }
            self._bio = io.BytesIO(gz_payload)

        def read(self) -> bytes:
            return self._bio.read()

        def close(self) -> None:
            self._bio.close()

    def _fake_open(self_opener: Any, fullurl: Any, data: Any = None, timeout: Any = None) -> Any:
        del self_opener, timeout
        url = fullurl.full_url if isinstance(fullurl, urllib.request.Request) else str(fullurl)
        if "ignored.local" in url:
            # Verify data stream was NOT prematurely drained by rhinotape
            assert hasattr(data, "read")
            return SimpleNamespace(read=lambda: data.read(), close=lambda: None)
        return _FakeResp()

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", _fake_open)
    tape_path = tmp_path / "urllib_gz.tape.json"
    with TapeSession(tape_path, mode="once", patch_urllib=True, ignore_hosts=["ignored.local"]):
        ignored_buf = io.BytesIO(b"untouched")
        res_ignored = urllib.request.urlopen("https://ignored.local/ping", data=ignored_buf)
        assert res_ignored.read() == b"untouched"

        resp = urllib.request.urlopen("https://api.openai.com/v1/chat/completions")
        assert resp.headers.get("Content-Length") == str(len(gz_payload))
        assert resp.read() == gz_payload

    cass = Cassette.load(tape_path)
    assert len(cass.interactions) == 1
    assert cass.interactions[0].response.stream_chunks is not None
    assert "gz-ok" in "".join(cass.interactions[0].response.stream_chunks)
    assert "content-encoding" not in {k.lower() for k in cass.interactions[0].response.headers}

    with TapeSession(tape_path, mode="replay", patch_urllib=True):
        replayed = urllib.request.urlopen("https://api.openai.com/v1/chat/completions")
        assert replayed.headers.get("Content-Encoding") is None
        assert b"gz-ok" in replayed.read()


def test_eventstream_exception_json_string_crlf_and_cardinality() -> None:
    # Exception frame preserves :message-type and :exception-type across SSE round-trip
    exc_wire = encode_eventstream_message(
        "throttlingException",
        {"message": "Slow down"},
        message_type="exception",
    )
    chunks = eventstream_bytes_to_sse_chunks(exc_wire)
    assert chunks == ['event: exception:throttlingException\ndata: {"message":"Slow down"}\n\n']
    rebuilt = sse_chunks_to_eventstream_bytes(chunks)
    decoded = decode_eventstream_messages(rebuilt)
    assert len(decoded) == 1
    assert decoded[0].message_type == "exception"
    assert decoded[0].headers[":exception-type"] == "throttlingException"
    assert decoded[0].json_payload() == {"message": "Slow down"}

    # JSON string payload stays valid JSON
    str_wire = encode_eventstream_message(
        "chunk", json.dumps("hello").encode("utf-8"), content_type="application/json"
    )
    str_chunks = eventstream_bytes_to_sse_chunks(str_wire)
    str_decoded = decode_eventstream_messages(sse_chunks_to_eventstream_bytes(str_chunks))
    assert str_decoded[0].payload == b'"hello"'

    # CRLF + trailing unterminated chunk preserves 1-to-1 frame cardinality
    crlf_chunks = [
        'event: a\r\ndata: {"x":1}\r\n\r\n',
        'event: b\r\ndata: {"y":2}',
    ]
    frames = sse_chunks_to_eventstream_frames(crlf_chunks)
    assert len(frames) == len(crlf_chunks)
    assert [m.event_type for m in decode_eventstream_messages(b"".join(frames))] == ["a", "b"]


def test_bedrock_adapter_ignores_urls_handles_errors_and_active_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tape_path = tmp_path / "bedrock_hard.tape.json"
    live_calls = 0

    class _ExplodingRaw:
        def read(self) -> bytes:
            raise OSError("boom")

    req_ignored = SimpleNamespace(
        method="POST", url="https://ignored.amazonaws.com/x", headers={}, body=b"{}"
    )
    req_err = SimpleNamespace(
        method="POST",
        url="https://bedrock-runtime.us-east-1.amazonaws.com/model/m/converse-stream",
        headers={},
        body=b"{}",
    )

    with TapeSession(tape_path, mode="record", ignore_hosts=["ignored.amazonaws.com"]) as sess:
        # Ignored URL bypasses recording
        def _send_ignored(req: Any) -> Any:
            nonlocal live_calls
            del req
            live_calls += 1
            return SimpleNamespace(status_code=200, headers={}, content=b"ok")

        handle_botocore_request(sess, req_ignored, _send_ignored)
        assert live_calls == 1
        assert sess.call_count == 0

        # Error during _extract_resp_bytes still releases recording slot (no leak)
        with pytest.raises(OSError, match="boom"):
            handle_botocore_request(
                sess,
                req_err,
                lambda _r: SimpleNamespace(
                    status_code=200,
                    headers={"content-type": EVENTSTREAM_CONTENT_TYPE},
                    raw=_ExplodingRaw(),
                ),
            )
        assert sess._inflight_recordings == 0

        # HTTP 500 with EventStream content-type falls back to raw body instead of raising
        handle_botocore_request(
            sess,
            req_err,
            lambda _r: SimpleNamespace(
                status_code=500,
                headers={"content-type": EVENTSTREAM_CONTENT_TYPE},
                content=b'{"message":"InternalFailure"}',
            ),
        )
        assert sess._inflight_recordings == 0

    cass = Cassette.load(tape_path)
    assert len(cass.interactions) == 1
    assert cass.interactions[0].response.status_code == 500

    # wrap_botocore_client(client) without explicit session uses contextvars active session
    class _FakeHttpSession:
        def send(self, req: Any, **kwargs: Any) -> Any:
            del req, kwargs
            return SimpleNamespace(status_code=200, headers={}, content=b"live")

    client = SimpleNamespace(_endpoint=SimpleNamespace(http_session=_FakeHttpSession()))
    wrap_botocore_client(client)  # no session arg, no patch_botocore
    with TapeSession(tape_path, mode="replay"):
        replayed = client._endpoint.http_session.send(req_err)
        assert replayed.status_code == 500

    # Patch/unpatch race safety: captured orig_send remains callable after unpatch
    fake_botocore = ModuleType("botocore")
    fake_httpsession = ModuleType("botocore.httpsession")

    class _FakeURLLib3Session:
        def send(self, req: Any, **kwargs: Any) -> Any:
            del req, kwargs
            return SimpleNamespace(status_code=200, headers={}, content=b"orig")

    fake_httpsession.URLLib3Session = _FakeURLLib3Session  # type: ignore[attr-defined]
    fake_botocore.httpsession = fake_httpsession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "botocore", fake_botocore)
    monkeypatch.setitem(sys.modules, "botocore.httpsession", fake_httpsession)

    with TapeSession(tmp_path / "race.tape.json", mode="none", patch_botocore=True):
        patched_fn = _FakeURLLib3Session.send
    # Now unpatched (_orig_urllib3_send is None), invoking stale patched_fn still succeeds!
    out = patched_fn(_FakeURLLib3Session(), req_ignored)
    assert out.content == b"orig"


def test_integrations_wsgi_asgi_unittest_and_global_handle(tmp_path: Path) -> None:
    # _WSGIResponseWrapper finalizes even when inner.close() raises, and only closes inner once
    close_calls = 0
    finalized: list[bool] = []

    class _BadCloseIter:
        def __iter__(self) -> Any:
            yield b"a"

        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1
            raise RuntimeError("close failed")

    wrapper = _WSGIResponseWrapper(_BadCloseIter(), finalized.append)
    with pytest.raises(RuntimeError, match="close failed"):
        list(wrapper)
    assert close_calls == 1
    assert finalized == [False]
    wrapper.close()
    assert close_calls == 1

    # header_name=None disables untrusted X-Tape-Name routing on ASGI and WSGI
    asgi_mw = TapeASGIMiddleware(
        lambda s, r, sd: None,
        config=TapeConfig(tape_dir=tmp_path),
        header_name=None,
    )
    target = asgi_mw._resolve_target(
        {"method": "GET", "headers": [(b"x-tape-name", b"evil")]}, "/chat"
    )
    assert target != "evil"

    wsgi_mw = TapeWSGIMiddleware(
        lambda e, sr: [],
        config=TapeConfig(tape_dir=tmp_path),
        header_name=None,
    )
    assert (
        wsgi_mw._resolve_target({"REQUEST_METHOD": "GET", "HTTP_X_TAPE_NAME": "evil"}, "/c")
        != "evil"
    )

    # Skipped unittest in record mode does NOT overwrite existing cassette
    unit_tape_dir = tmp_path / "unit_tapes"
    unit_tape_dir.mkdir()
    existing = unit_tape_dir / "SkipRecordCase__test_skip.tape.json"
    Cassette(path=existing, interactions=[_make_interaction(response_body={"keep": True})]).save()

    class SkipRecordCase(TapeTestCaseMixin, unittest.TestCase):
        tape_dir = str(unit_tape_dir)
        tape_mode = "record"

        def test_skip(self) -> None:
            self.skipTest("temporarily skipped")

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SkipRecordCase)
    res = unittest.TestResult()
    suite.run(res)
    assert len(res.skipped) == 1
    assert len(Cassette.load(existing).interactions) == 1

    # GlobalTapeHandle.close() is thread-safe & idempotent
    sess = TapeSession(tmp_path / "global.tape.json", mode="none")
    sess.__enter__()
    handle = GlobalTapeHandle(sess)
    handle.close()
    handle.close()
    assert handle.closed is True


def test_pytest_plugin_skipped_xfail_marker_validation_and_encrypted_html(
    pytester: pytest.Pytester,
) -> None:
    pytester.makepyfile(
        """
        import httpx
        import pytest
        from rhinotape import Cassette, CassetteBuilder

        @pytest.mark.tape("positional_not_allowed")
        def test_positional_arg(rhinotape):
            pass

        @pytest.mark.tape(match_on=())
        def test_empty_match_on(rhinotape):
            pass

        @pytest.mark.tape(replay_latency_scale=True)
        def test_bool_latency_scale(rhinotape):
            pass

        @pytest.mark.tape(name="skip_record", mode="record")
        def test_skip_preserves_existing_cassette(rhinotape):
            pytest.skip("skipping inside test body")

        @pytest.mark.tape(name="skip_strict", mode="replay", strict_unused=True)
        def test_skip_does_not_fail_strict_unused(rhinotape):
            pytest.skip("skipping before replay")

        @pytest.mark.xfail(reason="expected failure")
        @pytest.mark.tape(name="xfail_strict", mode="replay", strict_unused=True)
        def test_xfail_does_not_error_strict_unused(rhinotape):
            assert False
        """
    )

    # Seed cassettes for skip/xfail tests
    tapes_dir = (
        pytester.path
        / "tapes"
        / "test_pytest_plugin_skipped_xfail_marker_validation_and_encrypted_html"
    )
    tapes_dir.mkdir(parents=True)
    for cname in ("skip_record", "skip_strict", "xfail_strict"):
        cpath = tapes_dir / f"{cname}.tape.json"
        Cassette(path=cpath, interactions=[_make_interaction()]).save()

    res = pytester.runpytest("-q", "-p", "no:asyncio")
    outcomes = res.parseoutcomes()
    # 3 usage/value errors (positional arg, empty match_on, bool replay_latency_scale),
    # 2 skipped (no teardown error!), 1 xfailed (no teardown error!)
    assert outcomes.get("skipped") == 2
    assert outcomes.get("xfailed") == 1
    assert outcomes.get("errors", 0) == 3
    # Existing cassette in record mode was NOT overwritten by skipped test
    assert len(Cassette.load(tapes_dir / "skip_record.tape.json").interactions) == 1
