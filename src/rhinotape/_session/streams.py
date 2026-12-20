"""Bounded content decoding and sync/async recording and replay byte streams."""

from __future__ import annotations

import asyncio
import codecs
import json
import time
import zlib
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from typing import Any

import httpx

import rhinotape.cassette as _cassette_mod
from rhinotape.eventstream import (
    EVENTSTREAM_CONTENT_TYPE,
    EventStreamIncrementalDecoder,
)
from rhinotape.models import (
    TapeError,
    is_meaningful_stream_chunk,
)


class _SingleLayerDecoder:
    """Single-layer incremental decompressor with output cap and graceful error fallback."""

    def __init__(self, encoding: str, *, max_bytes: int) -> None:
        self._max_bytes = max_bytes
        self._emitted_bytes = 0
        self._mode = "identity"
        self._zlib_obj: Any = None
        self._brotli_obj: Any = None
        self._zstd_obj: Any = None
        self._deflate_pending: bytearray | None = None

        if encoding in {"gzip", "x-gzip"}:
            self._mode = "zlib"
            self._zlib_obj = zlib.decompressobj(16 + zlib.MAX_WBITS)
        elif encoding == "deflate":
            self._mode = "zlib"
            self._deflate_pending = bytearray()
        elif encoding == "br":
            import brotli  # type: ignore[import-not-found]

            self._mode = "brotli"
            self._brotli_obj = brotli.Decompressor()
        elif encoding == "zstd":
            import zstandard  # type: ignore[import-not-found]

            self._mode = "zstd"
            self._zstd_obj = zstandard.ZstdDecompressor().decompressobj()

    def _enforce_cap(self, count: int) -> None:
        self._emitted_bytes += count
        if self._emitted_bytes > self._max_bytes:
            raise TapeError(
                f"Decompressed stream exceeds maximum allowed size ({self._max_bytes} bytes)."
            )

    def _zlib_decompress_bounded(self, obj: Any, data: bytes) -> bytes:
        parts: list[bytes] = []
        buf = data
        while buf:
            allow = (self._max_bytes - self._emitted_bytes) + 1
            piece = bytes(obj.decompress(buf, allow))
            self._enforce_cap(len(piece))
            if piece:
                parts.append(piece)
            buf = obj.unconsumed_tail
        return b"".join(parts)

    def _init_deflate(self, data: bytes) -> bytes:
        self._deflate_pending = None
        saved_emitted = self._emitted_bytes
        try:
            obj = zlib.decompressobj(zlib.MAX_WBITS)
            out = self._zlib_decompress_bounded(obj, data)
            self._zlib_obj = obj
            return out
        except zlib.error:
            self._emitted_bytes = saved_emitted
        try:
            obj = zlib.decompressobj(-zlib.MAX_WBITS)
            out = self._zlib_decompress_bounded(obj, data)
            self._zlib_obj = obj
            return out
        except zlib.error:
            self._emitted_bytes = saved_emitted
            self._mode = "identity"
            self._zlib_obj = None
            self._enforce_cap(len(data))
            return data

    def decompress(self, chunk: bytes) -> bytes:
        if not chunk:
            return b""
        if self._mode == "identity":
            self._enforce_cap(len(chunk))
            return chunk
        if self._mode == "zlib":
            if self._deflate_pending is not None:
                self._deflate_pending.extend(chunk)
                if len(self._deflate_pending) < 2:
                    return b""
                return self._init_deflate(bytes(self._deflate_pending))
            try:
                return self._zlib_decompress_bounded(self._zlib_obj, chunk)
            except (zlib.error, EOFError):
                self._mode = "identity"
                self._zlib_obj = None
                self._enforce_cap(len(chunk))
                return chunk
        if self._mode == "brotli":
            try:
                out = bytes(self._brotli_obj.process(chunk))
            except Exception as exc:
                if isinstance(exc, TapeError):
                    raise
                self._mode = "identity"
                self._brotli_obj = None
                self._enforce_cap(len(chunk))
                return chunk
            self._enforce_cap(len(out))
            return out
        if self._mode == "zstd":
            try:
                allow = (self._max_bytes - self._emitted_bytes) + 1
                out = bytes(self._zstd_obj.decompress(chunk, max_output_size=allow))
            except Exception as exc:
                if isinstance(exc, TapeError):
                    raise
                self._mode = "identity"
                self._zstd_obj = None
                self._enforce_cap(len(chunk))
                return chunk
            self._enforce_cap(len(out))
            return out
        self._enforce_cap(len(chunk))
        return chunk

    def flush(self) -> bytes:
        if self._mode == "zlib":
            if self._deflate_pending is not None:
                if not self._deflate_pending:
                    self._deflate_pending = None
                    return b""
                out = self._init_deflate(bytes(self._deflate_pending))
                if self._zlib_obj is not None:
                    try:
                        tail = bytes(self._zlib_obj.flush())
                    except (zlib.error, EOFError):
                        self._mode = "identity"
                        self._zlib_obj = None
                        return out
                    self._enforce_cap(len(tail))
                    return out + tail
                return out
            if self._zlib_obj is not None:
                try:
                    tail = bytes(self._zlib_obj.flush())
                except (zlib.error, EOFError):
                    self._mode = "identity"
                    self._zlib_obj = None
                    return b""
                self._enforce_cap(len(tail))
                return tail
            return b""
        if self._mode == "zstd" and self._zstd_obj is not None:
            try:
                tail = bytes(self._zstd_obj.flush())
            except Exception as exc:
                if isinstance(exc, TapeError):
                    raise
                self._mode = "identity"
                self._zstd_obj = None
                return b""
            self._enforce_cap(len(tail))
            return tail
        return b""


def _is_encoding_supported(enc: str) -> bool:
    if enc in {"gzip", "x-gzip", "deflate"}:
        return True
    if enc == "br":
        try:
            import brotli  # noqa: F401
        except ImportError:
            return False
        return True
    if enc == "zstd":
        try:
            import zstandard  # noqa: F401
        except ImportError:
            return False
        return True
    return False


class _StreamContentDecoder:
    """Incrementally decompresses gzip/deflate/br/zstd stream chunks for recording."""

    def __init__(self, content_encoding: str, *, max_bytes: int | None = None) -> None:
        limit = _cassette_mod.MAX_CASSETTE_BYTES if max_bytes is None else max_bytes
        self._max_bytes = limit
        self._identity_bytes = 0
        self._layers: list[_SingleLayerDecoder] = []
        raw_tokens = [t.strip().lower() for t in content_encoding.split(",") if t.strip()]
        for tok in reversed(raw_tokens):
            if tok == "identity":
                continue
            if not _is_encoding_supported(tok):
                break
            self._layers.append(_SingleLayerDecoder(tok, max_bytes=limit))

    def decompress(self, chunk: bytes) -> bytes:
        if not chunk:
            return b""
        if not self._layers:
            self._identity_bytes += len(chunk)
            if self._identity_bytes > self._max_bytes:
                raise TapeError(
                    f"Decompressed stream exceeds maximum allowed size ({self._max_bytes} bytes)."
                )
            return chunk
        data = chunk
        for layer in self._layers:
            data = layer.decompress(data)
        return data

    def flush(self) -> bytes:
        if not self._layers:
            return b""
        carry = b""
        for layer in self._layers:
            piece = layer.decompress(carry) if carry else b""
            carry = piece + layer.flush()
        return carry


def _decode_stream_delta(
    decoded_bytes: bytes,
    *,
    eventstream_decoder: EventStreamIncrementalDecoder | None,
    utf8_decoder: codecs.IncrementalDecoder,
    final: bool = False,
) -> list[str]:
    if eventstream_decoder is not None:
        chunks = eventstream_decoder.feed(decoded_bytes) if decoded_bytes else []
        if final:
            eventstream_decoder.finish()
        return chunks
    text = utf8_decoder.decode(decoded_bytes, final=final)
    return [text] if text else []


def _classify_stream_content_type(content_type: str) -> tuple[bool, bool]:
    lower_ct = content_type.lower()
    is_eventstream = EVENTSTREAM_CONTENT_TYPE in lower_ct
    is_sse = (
        "text/event-stream" in lower_ct
        or "application/x-ndjson" in lower_ct
        or "application/ndjson" in lower_ct
        or is_eventstream
    )
    return is_sse, is_eventstream


def _streamed_json_object(content_type: str, chunks: list[str]) -> bytes | None:
    """Return a streamed (non-SSE) body as bytes if it is one JSON object, else None."""
    if "json" not in content_type.lower():
        return None
    text = "".join(chunks)
    try:
        if not isinstance(json.loads(text), dict):
            return None
    except (ValueError, RecursionError):
        return None
    return text.encode("utf-8")


class _ReplayByteStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    """Yields recorded SSE/stream chunks lazily for both sync and async httpx replay."""

    def __init__(
        self,
        chunks: Sequence[str | bytes],
        *,
        chunk_delay_s: float = 0.0,
        chunk_delays_s: tuple[float, ...] | None = None,
    ) -> None:
        self._chunks: tuple[str | bytes, ...] = tuple(chunks)
        self._chunk_delay_s = max(0.0, chunk_delay_s)
        self._chunk_delays_s = chunk_delays_s

    def __iter__(self) -> Iterator[bytes]:
        if self._chunk_delays_s is not None and len(self._chunk_delays_s) == len(self._chunks):
            for chunk, delay_s in zip(self._chunks, self._chunk_delays_s, strict=True):
                if delay_s > 0.0:
                    time.sleep(delay_s)
                yield chunk if isinstance(chunk, bytes) else chunk.encode("utf-8")
            return
        for chunk in self._chunks:
            if self._chunk_delay_s > 0.0:
                time.sleep(self._chunk_delay_s)
            yield chunk if isinstance(chunk, bytes) else chunk.encode("utf-8")

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._chunk_delays_s is not None and len(self._chunk_delays_s) == len(self._chunks):
            for chunk, delay_s in zip(self._chunks, self._chunk_delays_s, strict=True):
                if delay_s > 0.0:
                    await asyncio.sleep(delay_s)
                yield chunk if isinstance(chunk, bytes) else chunk.encode("utf-8")
            return
        for chunk in self._chunks:
            if self._chunk_delay_s > 0.0:
                await asyncio.sleep(self._chunk_delay_s)
            yield chunk if isinstance(chunk, bytes) else chunk.encode("utf-8")


class _ReplayRawBytesStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    """Yields a single raw bytes buffer (used when a streamed response had a non-SSE error body)."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def __iter__(self) -> Iterator[bytes]:
        if self._data:
            yield self._data

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._data:
            yield self._data


class _RecordingSyncStream(httpx.SyncByteStream):
    """Wraps a live sync stream, decompressing & decoding incrementally and committing on EOF."""

    def __init__(
        self,
        upstream_stream: httpx.SyncByteStream,
        on_complete: Callable[[list[str], list[float], float | None], None],
        *,
        on_abort: Callable[[], None] | None = None,
        content_encoding: str = "",
        content_type: str = "",
        start_time: float | None = None,
    ) -> None:
        self._upstream = upstream_stream
        self._on_complete = on_complete
        self._on_abort = on_abort
        self._content_decoder = _StreamContentDecoder(content_encoding)
        self._eventstream_decoder = (
            EventStreamIncrementalDecoder()
            if EVENTSTREAM_CONTENT_TYPE in content_type.lower()
            else None
        )
        self._utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._start_time = time.perf_counter() if start_time is None else start_time
        self._last_ts = self._start_time
        self._chunks: list[str] = []
        self._chunk_delays_ms: list[float] = []
        self._ttft_ms: float | None = None
        self._reached_eof = False
        self._settled = False

    def _record_text_piece(self, text: str, now: float) -> None:
        delay_ms = max(0.0, (now - self._last_ts) * 1000.0)
        self._last_ts = now
        self._chunks.append(text)
        self._chunk_delays_ms.append(round(delay_ms, 2))
        if self._ttft_ms is None and is_meaningful_stream_chunk(text):
            self._ttft_ms = round(max(0.0, (now - self._start_time) * 1000.0), 2)

    def __iter__(self) -> Iterator[bytes]:
        try:
            for chunk in self._upstream:
                now = time.perf_counter()
                decoded_bytes = self._content_decoder.decompress(chunk)
                for text in _decode_stream_delta(
                    decoded_bytes,
                    eventstream_decoder=self._eventstream_decoder,
                    utf8_decoder=self._utf8_decoder,
                ):
                    self._record_text_piece(text, now)
                yield chunk
            flushed = self._content_decoder.flush()
            tail_now = time.perf_counter()
            for tail in _decode_stream_delta(
                flushed,
                eventstream_decoder=self._eventstream_decoder,
                utf8_decoder=self._utf8_decoder,
                final=True,
            ):
                self._record_text_piece(tail, tail_now)
            self._reached_eof = True
            self._commit()
        except BaseException:
            self._abort()
            raise

    def close(self) -> None:
        try:
            self._upstream.close()
        finally:
            if self._reached_eof:
                self._commit()
            else:
                self._abort()

    def _commit(self) -> None:
        if not self._settled:
            self._settled = True
            self._on_complete(self._chunks, self._chunk_delays_ms, self._ttft_ms)

    def _abort(self) -> None:
        if not self._settled:
            self._settled = True
            if self._on_abort is not None:
                self._on_abort()


class _RecordingAsyncStream(httpx.AsyncByteStream):
    """Wraps a live async stream, decompressing & decoding incrementally and committing on EOF."""

    def __init__(
        self,
        upstream_stream: httpx.AsyncByteStream,
        on_complete: Callable[[list[str], list[float], float | None], None],
        *,
        on_abort: Callable[[], None] | None = None,
        content_encoding: str = "",
        content_type: str = "",
        start_time: float | None = None,
    ) -> None:
        self._upstream = upstream_stream
        self._on_complete = on_complete
        self._on_abort = on_abort
        self._content_decoder = _StreamContentDecoder(content_encoding)
        self._eventstream_decoder = (
            EventStreamIncrementalDecoder()
            if EVENTSTREAM_CONTENT_TYPE in content_type.lower()
            else None
        )
        self._utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._start_time = time.perf_counter() if start_time is None else start_time
        self._last_ts = self._start_time
        self._chunks: list[str] = []
        self._chunk_delays_ms: list[float] = []
        self._ttft_ms: float | None = None
        self._reached_eof = False
        self._settled = False

    def _record_text_piece(self, text: str, now: float) -> None:
        delay_ms = max(0.0, (now - self._last_ts) * 1000.0)
        self._last_ts = now
        self._chunks.append(text)
        self._chunk_delays_ms.append(round(delay_ms, 2))
        if self._ttft_ms is None and is_meaningful_stream_chunk(text):
            self._ttft_ms = round(max(0.0, (now - self._start_time) * 1000.0), 2)

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._upstream:
                now = time.perf_counter()
                decoded_bytes = self._content_decoder.decompress(chunk)
                for text in _decode_stream_delta(
                    decoded_bytes,
                    eventstream_decoder=self._eventstream_decoder,
                    utf8_decoder=self._utf8_decoder,
                ):
                    self._record_text_piece(text, now)
                yield chunk
            flushed = self._content_decoder.flush()
            tail_now = time.perf_counter()
            for tail in _decode_stream_delta(
                flushed,
                eventstream_decoder=self._eventstream_decoder,
                utf8_decoder=self._utf8_decoder,
                final=True,
            ):
                self._record_text_piece(tail, tail_now)
            self._reached_eof = True
            self._commit()
        except BaseException:
            self._abort()
            raise

    async def aclose(self) -> None:
        try:
            await self._upstream.aclose()
        finally:
            if self._reached_eof:
                self._commit()
            else:
                self._abort()

    def _commit(self) -> None:
        if not self._settled:
            self._settled = True
            self._on_complete(self._chunks, self._chunk_delays_ms, self._ttft_ms)

    def _abort(self) -> None:
        if not self._settled:
            self._settled = True
            if self._on_abort is not None:
                self._on_abort()
