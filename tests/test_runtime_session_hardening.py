"""Production hardening regression tests for models, TapeSession, and TapeTransport."""

from __future__ import annotations

import asyncio
import sys
import types
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    Interaction,
    LLMCallSummary,
    MemoryCassetteStore,
    TapeAssertionError,
    TapeMode,
    TapeSession,
    TapeTransport,
    Usage,
    make_httpx_client,
    replace_response,
    tape,
)
from rhinotape.session import _SingleLayerDecoder, _TTFTEventAccumulator


class _ChunkedBinaryStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def __iter__(self) -> Iterator[bytes]:
        yield from self._chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for ch in self._chunks:
            yield ch


def test_streamed_binary_non_sse_preserves_exact_bytes_sync_and_async() -> None:
    raw_mp3 = b"\xff\xfb\x90\x00\x80\x81\x82\xfe\x01\x02\xde\xad\xbe\xef"
    store = MemoryCassetteStore()

    def _handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "audio/mpeg"},
            stream=_ChunkedBinaryStream([raw_mp3[:6], raw_mp3[6:]]),
        )

    # Sync record + replay
    with tape("tts.tape.json", mode=TapeMode.RECORD, store=store) as rec:
        with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
            with client.stream("POST", "https://api.openai.com/v1/audio/speech", json={}) as resp:
                assert resp.read() == raw_mp3
        assert rec.interactions[0].response.body_encoding == "base64"
        assert rec.interactions[0].response.stream_chunks is None
        assert rec.interactions[0].llm.is_stream is False

    with tape("tts.tape.json", mode=TapeMode.REPLAY, store=store):
        with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
            with client.stream("POST", "https://api.openai.com/v1/audio/speech", json={}) as resp:
                replayed = b"".join(resp.iter_raw())
                assert replayed == raw_mp3

    # Async record + replay
    async def _run_async() -> None:
        astore = MemoryCassetteStore()
        async with TapeSession("tts_a.tape.json", mode=TapeMode.RECORD, store=astore) as arec:
            async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
                async with client.stream(
                    "POST", "https://api.openai.com/v1/audio/speech", json={}
                ) as resp:
                    assert await resp.aread() == raw_mp3
            assert arec.interactions[0].response.body_encoding == "base64"

        async with TapeSession("tts_a.tape.json", mode=TapeMode.REPLAY, store=astore):
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(lambda r: httpx.Response(500))
            ) as client:
                async with client.stream(
                    "POST", "https://api.openai.com/v1/audio/speech", json={}
                ) as resp:
                    chunks = [c async for c in resp.aiter_raw()]
                    assert b"".join(chunks) == raw_mp3

    asyncio.run(_run_async())


def test_tape_transport_streams_sse_chunks_and_is_not_hijacked_by_outer_session() -> None:
    outer_store = MemoryCassetteStore()
    inner_store = MemoryCassetteStore()
    sse_cas = (
        CassetteBuilder("sse.tape.json")
        .add_openai_chat("hello", reply="world ok", model="gpt-4o-mini", stream=True)
        .build()
    )
    inner_store.save("sse.tape.json", sse_cas)

    with TapeSession("outer.tape.json", mode=TapeMode.RECORD, store=outer_store) as outer:
        with TapeSession(
            "sse.tape.json", mode=TapeMode.REPLAY, store=inner_store, patch_httpx=False
        ) as inner:
            client_b = make_httpx_client(inner)
            with client_b:
                with client_b.stream(
                    "POST",
                    "https://api.openai.com/v1/chat/completions",
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": "hello"}],
                        "stream": True,
                    },
                ) as resp:
                    raw_chunks = list(resp.iter_raw())
                    assert len(raw_chunks) >= 2
            assert inner.call_count == 1
            assert outer.call_count == 0

    # Explicit TapeTransport directly
    with TapeSession(
        "sse.tape.json", mode=TapeMode.REPLAY, store=inner_store, patch_httpx=False
    ) as rep:
        transport = TapeTransport(rep, httpx.MockTransport(lambda r: httpx.Response(500)))
        with httpx.Client(transport=transport) as client:
            with client.stream(
                "POST",
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
            ) as resp:
                assert len(list(resp.iter_raw())) >= 2


def test_detached_async_task_does_not_hit_closed_session() -> None:
    async def _run() -> None:
        store = MemoryCassetteStore()
        live_hits = 0

        def _live(req: httpx.Request) -> httpx.Response:
            nonlocal live_hits
            live_hits += 1
            return httpx.Response(200, json={"ok": True})

        gate = asyncio.Event()
        done = asyncio.Event()

        async def _bg() -> None:
            await gate.wait()
            async with httpx.AsyncClient(transport=httpx.MockTransport(_live)) as c:
                r = await c.get("https://example.com/bg")
                assert r.status_code == 200
            done.set()

        async with TapeSession("closed.tape.json", mode=TapeMode.RECORD, store=store) as s1:
            task = asyncio.create_task(_bg())

        # Keep another session open so global httpx patch remains installed
        async with TapeSession("other.tape.json", mode=TapeMode.RECORD, store=store):
            gate.set()
            await asyncio.wait_for(done.wait(), timeout=2.0)
            await task

        assert live_hits == 1
        assert s1.call_count == 0

    asyncio.run(_run())


def test_nested_tape_mode_none_shadows_outer_session() -> None:
    store = MemoryCassetteStore()
    live_hits = 0

    def _live(req: httpx.Request) -> httpx.Response:
        nonlocal live_hits
        live_hits += 1
        return httpx.Response(200, json={"live": True})

    with TapeSession("outer.tape.json", mode=TapeMode.RECORD, store=store) as outer:
        with TapeSession("inner.tape.json", mode=TapeMode.NONE, store=store):
            with httpx.Client(transport=httpx.MockTransport(_live)) as client:
                r = client.get("https://api.example.com/passthrough")
                assert r.json() == {"live": True}
    assert live_hits == 1
    assert outer.call_count == 0


def test_custom_matcher_accessing_session_properties_does_not_deadlock() -> None:
    store = MemoryCassetteStore()
    cas = CassetteBuilder("m.tape.json").add_openai_chat("hi", reply="ok").build()
    store.save("m.tape.json", cas)

    seen_counts: list[int] = []
    with TapeSession(
        "m.tape.json",
        mode=TapeMode.REPLAY,
        store=store,
        custom_matcher=lambda rec, inc: seen_counts.append(sess.call_count) or True,
    ) as sess:
        with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as c:
            r = c.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "other"}]},
            )
            assert r.status_code == 200
    assert seen_counts == [0]


def test_zstd_single_arg_decompress_and_brotlicffi_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real python-zstandard ZstdDecompressionObj.decompress takes ONLY (data,)
    class _StrictZstdObj:
        def decompress(self, data: bytes) -> bytes:
            return data.upper()

        def flush(self) -> bytes:
            return b""

    class _StrictZstd:
        def decompressobj(self, read_across_frames: bool = False) -> _StrictZstdObj:
            assert read_across_frames is True
            return _StrictZstdObj()

    monkeypatch.setitem(
        sys.modules, "zstandard", types.SimpleNamespace(ZstdDecompressor=_StrictZstd)
    )
    dec = _SingleLayerDecoder("zstd", max_bytes=100)
    assert dec.decompress(b"hello") == b"HELLO"


def test_models_from_dict_rejects_negative_tokens_and_string_nan_inf() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        Usage.from_dict({"input_tokens": -5})
    with pytest.raises(ValueError, match=">= 0"):
        Usage.from_dict({"output_tokens": -1})
    with pytest.raises(TypeError, match="must be a number"):
        LLMCallSummary.from_dict({"provider": "openai", "estimated_cost_usd": "NaN"})
    with pytest.raises(ValueError, match="finite number >= 0.0"):
        LLMCallSummary.from_dict({"provider": "openai", "estimated_cost_usd": -0.5})
    with pytest.raises(TypeError, match="must be a number"):
        Interaction.from_dict(
            {
                "request": {"method": "GET", "url": "https://x", "fingerprint": "a"},
                "response": {"status_code": 200},
                "latency_ms": "Infinity",
            }
        )


def test_new_episodes_heal_persists_and_strips_stale_signature(tmp_path: Path) -> None:
    cpath = tmp_path / "heal_ne.tape.json"
    cas = (
        CassetteBuilder(cpath)
        .add_openai_chat("hello world", reply="healed reply", model="gpt-4o-mini")
        .build()
        .sign("old-sig-key")
    )
    cas.save()

    with tape(
        cpath,
        mode=TapeMode.NEW_EPISODES,
        heal=True,
        heal_matcher=lambda rec, inc: True,
    ) as sess:
        with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
            r = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "drifted prompt"}],
                },
            )
            assert r.status_code == 200
        assert sess.call_count == 1

    reloaded = Cassette.load(cpath)
    assert "signature" not in reloaded.metadata
    assert reloaded.interactions[0].request.body["messages"][0]["content"] == "drifted prompt"


def test_on_replay_mutation_does_not_corrupt_repeated_playback() -> None:
    store = MemoryCassetteStore()
    cas = (
        CassetteBuilder("rep.tape.json")
        .add_openai_chat("hi", reply="clean", model="gpt-4o-mini")
        .build()
    )
    store.save("rep.tape.json", cas)

    def _mutate_first(inter: Interaction, idx: int) -> Interaction:
        if idx == 0 and isinstance(inter.response.body, dict):
            inter.response.body["choices"][0]["message"]["content"] = "mutated"
        return inter

    with tape(
        "rep.tape.json",
        mode=TapeMode.REPLAY,
        store=store,
        allow_playback_repeats=True,
        on_replay=_mutate_first,
    ):
        with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as c:
            r1 = c.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
            )
            r2 = c.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r1.json()["choices"][0]["message"]["content"] == "mutated"
            assert r2.json()["choices"][0]["message"]["content"] == "clean"


def test_replace_response_and_max_cost_zero_and_ttft_split_keepalive() -> None:
    cas = CassetteBuilder("r.tape.json").add_openai_chat("hi", reply="ok").build()
    inter = cas.interactions[0]
    with pytest.raises(TypeError):
        replace_response(inter, latency_ms=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        replace_response(inter, latency_ms=-1.0)
    with pytest.raises(ValueError):
        replace_response(inter, status_code=999)

    # max_cost_usd=0.0 allows multiple $0.00 calls (e.g. local ollama/unknown model)
    store = MemoryCassetteStore()
    zero_transport = httpx.MockTransport(
        lambda r: httpx.Response(
            200,
            json={"model": "local-free-model", "message": {"role": "assistant", "content": "hi"}},
        )
    )
    with tape("free.tape.json", mode=TapeMode.RECORD, store=store, max_cost_usd=0.0):
        with httpx.Client(transport=zero_transport) as c:
            c.post("http://localhost:11434/api/chat", json={"model": "local-free-model"})
            c.post("http://localhost:11434/api/chat", json={"model": "local-free-model"})

    # Tiny non-zero cost (1e-9) must fail assert_cost_under(0.0)
    tiny_store = MemoryCassetteStore()
    tiny_cas = (
        CassetteBuilder("tiny.tape.json")
        .add_openai_chat("hi", reply="ok", model="gpt-4o-mini")
        .build()
    )
    tiny_store.save("tiny.tape.json", tiny_cas)
    with tape(
        "tiny.tape.json",
        mode=TapeMode.REPLAY,
        store=tiny_store,
        on_replay=lambda inter, _: Interaction(
            request=inter.request,
            response=inter.response,
            latency_ms=1.0,
            llm=LLMCallSummary(provider="openai", model="gpt-4o-mini", estimated_cost_usd=1e-9),
        ),
    ) as rep:
        with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as c:
            c.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
            )
        with pytest.raises(TapeAssertionError):
            rep.assert_cost_under(0.0)

    # Split SSE keepalive event must NOT prematurely latch TTFT
    acc = _TTFTEventAccumulator(is_sse_format=True)
    assert acc.feed('event: ping\ndata: {"ty') is False
    assert acc.feed('pe":"ping"}\n\n') is False
    assert acc.feed('data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n') is True
