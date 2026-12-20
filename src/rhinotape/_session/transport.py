"""Record and replay HTTPX requests using the session’s matching queues."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import httpx

from rhinotape._session.matching import _RequestMatching
from rhinotape._session.responses import _with_perf_metrics
from rhinotape._session.streams import (
    _classify_stream_content_type,
    _RecordingAsyncStream,
    _RecordingSyncStream,
    _ReplayByteStream,
    _ReplayRawBytesStream,
    _streamed_json_object,
)
from rhinotape.eventstream import (
    EVENTSTREAM_CONTENT_TYPE,
    eventstream_bytes_to_sse_chunks,
    sse_chunks_to_eventstream_bytes,
    sse_chunks_to_eventstream_frames,
)
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    TapeMode,
    compute_ttft_from_chunks,
)
from rhinotape.parsers import parse_llm_interaction, redact_stream_chunks
from rhinotape.scrubbing import (
    decode_body_with_encoding,
    encode_body_with_encoding,
    redact_body,
    scrub_headers,
)

_STRIP_REPLAY_HEADERS = frozenset({"content-encoding", "transfer-encoding", "content-length"})
_HANDLED_EXT_KEY = "_rhinotape_handled"


class _SessionTransport(_RequestMatching):
    def _build_replay_httpx_response(
        self,
        request: httpx.Request,
        interaction: Interaction,
        *,
        stream: bool = False,
        chunk_delay_s: float = 0.0,
        chunk_delays_s: tuple[float, ...] | None = None,
    ) -> httpx.Response:
        replay_headers = {
            k: v
            for k, v in interaction.response.headers.items()
            if k.lower() not in _STRIP_REPLAY_HEADERS
        }
        replay_ct = next(
            (v.lower() for k, v in replay_headers.items() if k.lower() == "content-type"),
            "",
        )
        if interaction.response.stream_chunks is not None:
            is_eventstream = EVENTSTREAM_CONTENT_TYPE in replay_ct
            if stream:
                replay_chunks: Sequence[str | bytes] = (
                    sse_chunks_to_eventstream_frames(interaction.response.stream_chunks)
                    if is_eventstream
                    else interaction.response.stream_chunks
                )
                return httpx.Response(
                    status_code=interaction.response.status_code,
                    headers=replay_headers,
                    stream=_ReplayByteStream(
                        replay_chunks,
                        chunk_delay_s=chunk_delay_s,
                        chunk_delays_s=chunk_delays_s,
                    ),
                    request=request,
                )
            joined = (
                sse_chunks_to_eventstream_bytes(interaction.response.stream_chunks)
                if is_eventstream
                else "".join(interaction.response.stream_chunks).encode("utf-8")
            )
            return httpx.Response(
                status_code=interaction.response.status_code,
                headers=replay_headers,
                content=joined,
                request=request,
            )
        return httpx.Response(
            status_code=interaction.response.status_code,
            headers=replay_headers,
            content=encode_body_with_encoding(
                interaction.response.body, interaction.response.body_encoding
            ),
            request=request,
        )

    def _replay_interaction_response(
        self,
        request: httpx.Request,
        interaction: Interaction,
        *,
        stream: bool = False,
    ) -> httpx.Response:
        scale = self.replay_latency_scale
        chunks = interaction.response.stream_chunks
        delays_ms = interaction.response.chunk_delays_ms
        if (
            scale > 0.0
            and stream
            and chunks
            and delays_ms is not None
            and len(delays_ms) == len(chunks)
        ):
            chunk_delays_s = tuple(max(0.0, (d * scale) / 1000.0) for d in delays_ms)
            return self._build_replay_httpx_response(
                request, interaction, stream=stream, chunk_delays_s=chunk_delays_s
            )
        delay_s = (
            (interaction.latency_ms * scale) / 1000.0
            if scale > 0.0 and interaction.latency_ms > 0.0
            else 0.0
        )
        chunk_delay_s = 0.0
        if delay_s > 0.0:
            if stream and chunks:
                chunk_delay_s = delay_s / len(chunks)
            else:
                time.sleep(delay_s)
        return self._build_replay_httpx_response(
            request, interaction, stream=stream, chunk_delay_s=chunk_delay_s
        )

    async def _replay_interaction_response_async(
        self,
        request: httpx.Request,
        interaction: Interaction,
        *,
        stream: bool = False,
    ) -> httpx.Response:
        scale = self.replay_latency_scale
        chunks = interaction.response.stream_chunks
        delays_ms = interaction.response.chunk_delays_ms
        if (
            scale > 0.0
            and stream
            and chunks
            and delays_ms is not None
            and len(delays_ms) == len(chunks)
        ):
            chunk_delays_s = tuple(max(0.0, (d * scale) / 1000.0) for d in delays_ms)
            return self._build_replay_httpx_response(
                request, interaction, stream=stream, chunk_delays_s=chunk_delays_s
            )
        delay_s = (
            (interaction.latency_ms * scale) / 1000.0
            if scale > 0.0 and interaction.latency_ms > 0.0
            else 0.0
        )
        chunk_delay_s = 0.0
        if delay_s > 0.0:
            if stream and chunks:
                chunk_delay_s = delay_s / len(chunks)
            else:
                await asyncio.sleep(delay_s)
        return self._build_replay_httpx_response(
            request, interaction, stream=stream, chunk_delay_s=chunk_delay_s
        )

    def _record_interaction_parts(
        self,
        *,
        recorded_req: RecordedRequest,
        status_code: int,
        response_headers: Iterable[tuple[str, str]],
        response_bytes: bytes | None,
        latency_ms: float,
        stream_chunks: list[str] | None = None,
        chunk_delays_ms: Sequence[float] | None = None,
        ttft_ms: float | None = None,
        release_slot: bool = False,
    ) -> Interaction:
        slot_settled = False
        try:
            headers_list = list(response_headers)
            clean_resp_headers = scrub_headers(
                headers_list, compiled=self._compiled_sensitive_headers
            )
            content_type = ""
            for k, v in headers_list:
                if k.lower() == "content-type":
                    content_type = v
                    break

            if stream_chunks is not None:
                chunks_tuple = tuple(
                    redact_stream_chunks(stream_chunks, self._compiled_redact_patterns)
                )
                delays_tuple: tuple[float, ...] | None = (
                    tuple(round(float(d), 2) for d in chunk_delays_ms)
                    if (chunk_delays_ms is not None and len(chunk_delays_ms) == len(chunks_tuple))
                    else None
                )
                recorded_resp = RecordedResponse(
                    status_code=status_code,
                    headers=clean_resp_headers,
                    body=None,
                    body_encoding="stream",
                    stream_chunks=chunks_tuple,
                    chunk_delays_ms=delays_tuple,
                )
                parsed_summary = parse_llm_interaction(
                    url=recorded_req.url,
                    request_body=recorded_req.body,
                    response_body=None,
                    custom_pricing=self.custom_pricing,
                    stream_chunks=chunks_tuple,
                    content_type=content_type,
                )
                eff_ttft = (
                    ttft_ms
                    if ttft_ms is not None
                    else (
                        compute_ttft_from_chunks(chunks_tuple, delays_tuple)
                        if delays_tuple is not None
                        else None
                    )
                )
                llm_summary = _with_perf_metrics(
                    parsed_summary,
                    latency_ms=latency_ms,
                    ttft_ms=eff_ttft,
                    stream_chunks=chunks_tuple,
                )
            else:
                decoded_resp_body, resp_encoding = decode_body_with_encoding(response_bytes or b"")
                if self._has_body_redaction and resp_encoding not in {"base64", "empty"}:
                    decoded_resp_body = redact_body(
                        decoded_resp_body,
                        redact_fields=self.redact_fields,
                        redact_patterns=self._compiled_redact_patterns,
                        scrub_body=self.scrub_body,
                    )
                recorded_resp = RecordedResponse(
                    status_code=status_code,
                    headers=clean_resp_headers,
                    body=decoded_resp_body,
                    body_encoding=resp_encoding,
                )
                parsed_summary = parse_llm_interaction(
                    url=recorded_req.url,
                    request_body=recorded_req.body,
                    response_body=decoded_resp_body,
                    custom_pricing=self.custom_pricing,
                    content_type=content_type,
                )
                llm_summary = _with_perf_metrics(
                    parsed_summary, latency_ms=latency_ms, ttft_ms=None
                )

            interaction = Interaction(
                request=recorded_req,
                response=recorded_resp,
                latency_ms=latency_ms,
                llm=llm_summary,
            )
            if self.on_record is not None:
                transformed = self.on_record(interaction)
                if transformed is None:
                    return interaction
                if not isinstance(transformed, Interaction):
                    raise TypeError(
                        f"on_record callback must return Interaction or None, "
                        f"got {type(transformed).__name__}"
                    )
                interaction = transformed

            has_nonfinite_cost = False
            with self._lock:
                self._interactions.append(interaction)
                self._recorded.append(interaction)
                if release_slot and self._inflight_recordings > 0:
                    self._inflight_recordings -= 1
                slot_settled = True
                if self.max_cost_usd is not None:
                    has_nonfinite_cost = any(
                        not math.isfinite(i.llm.estimated_cost_usd) for i in self._recorded
                    )
                    recorded_cost = (
                        float("nan")
                        if has_nonfinite_cost
                        else sum(i.llm.estimated_cost_usd for i in self._recorded)
                    )
                else:
                    recorded_cost = 0.0

            if self.on_interaction is not None:
                self.on_interaction(interaction, True)

            if self.max_cost_usd is not None:
                if (
                    isinstance(self.max_cost_usd, bool)
                    or not math.isfinite(self.max_cost_usd)
                    or self.max_cost_usd < 0.0
                ):
                    raise ValueError("max_cost_usd must be a finite number >= 0.0")
                if (
                    has_nonfinite_cost
                    or not math.isfinite(recorded_cost)
                    or round(recorded_cost, 8) > self.max_cost_usd
                ):
                    raise TapeAssertionError(
                        f"Live cost circuit-breaker tripped: recorded ${recorded_cost:.6f} "
                        f"(limit: max_cost_usd=${self.max_cost_usd:.6f})."
                    )
            return interaction
        finally:
            if release_slot and not slot_settled:
                self._release_recording_slot()

    def _record_interaction(
        self,
        recorded_req: RecordedRequest,
        response: httpx.Response,
        response_bytes: bytes | None,
        latency_ms: float,
        *,
        stream_chunks: list[str] | None = None,
        chunk_delays_ms: Sequence[float] | None = None,
        ttft_ms: float | None = None,
        release_slot: bool = False,
    ) -> Interaction:
        return self._record_interaction_parts(
            recorded_req=recorded_req,
            status_code=response.status_code,
            response_headers=response.headers.items(),
            response_bytes=response_bytes,
            latency_ms=latency_ms,
            stream_chunks=stream_chunks,
            chunk_delays_ms=chunk_delays_ms,
            ttft_ms=ttft_ms,
            release_slot=release_slot,
        )

    def handle_sync(
        self,
        request: httpx.Request,
        sender: Callable[[httpx.Request], httpx.Response],
        *,
        stream: bool = False,
    ) -> httpx.Response:
        if request.extensions.get(_HANDLED_EXT_KEY):
            return sender(request)
        if self.mode is TapeMode.NONE or self._should_ignore(request):
            return sender(request)

        request.extensions[_HANDLED_EXT_KEY] = True
        slot_owned = False
        try:
            body_bytes = request.read()
            recorded_req = self._build_recorded_request(request, body_bytes)

            matched, slot_owned = self._match_or_acquire_slot(recorded_req)
            if matched is not None:
                return self._replay_interaction_response(request, matched, stream=stream)

            slot_for_call = slot_owned
            start = time.perf_counter()
            response = sender(request)
            content_type = response.headers.get("content-type", "")
            is_sse, is_eventstream = _classify_stream_content_type(content_type)
            should_wrap_stream = (
                not response.is_stream_consumed
                and (is_sse or (stream and response.status_code < 400))
                and isinstance(response.stream, httpx.SyncByteStream)
            )

            if should_wrap_stream:
                content_encoding = response.headers.get("content-encoding", "")

                def _on_complete(
                    chunks: list[str],
                    delays_ms: list[float],
                    ttft_val: float | None,
                ) -> None:
                    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    body = None if is_sse else _streamed_json_object(content_type, chunks)
                    if body is not None:
                        self._record_interaction(
                            recorded_req, response, body, latency_ms, release_slot=slot_for_call
                        )
                        return
                    self._record_interaction(
                        recorded_req,
                        response,
                        None,
                        latency_ms,
                        stream_chunks=chunks,
                        chunk_delays_ms=delays_ms,
                        ttft_ms=ttft_val,
                        release_slot=slot_for_call,
                    )

                assert isinstance(response.stream, httpx.SyncByteStream)
                response.stream = _RecordingSyncStream(
                    response.stream,
                    _on_complete,
                    on_abort=self._release_recording_slot if slot_for_call else None,
                    content_encoding=content_encoding,
                    content_type=content_type,
                    start_time=start,
                )
                slot_owned = False
                return response

            response_bytes = response.content if response.is_stream_consumed else response.read()
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            slot_owned = False
            if is_sse:
                recorded_chunks = (
                    eventstream_bytes_to_sse_chunks(response_bytes)
                    if is_eventstream
                    else [response_bytes.decode("utf-8", errors="replace")]
                )
                self._record_interaction(
                    recorded_req,
                    response,
                    None,
                    latency_ms,
                    stream_chunks=recorded_chunks,
                    release_slot=slot_for_call,
                )
            else:
                self._record_interaction(
                    recorded_req,
                    response,
                    response_bytes,
                    latency_ms,
                    release_slot=slot_for_call,
                )
            if stream:
                cleaned_headers = {
                    k: v
                    for k, v in response.headers.items()
                    if k.lower() not in _STRIP_REPLAY_HEADERS
                }
                return httpx.Response(
                    status_code=response.status_code,
                    headers=cleaned_headers,
                    stream=_ReplayRawBytesStream(response_bytes),
                    request=request,
                )
            return response
        finally:
            if slot_owned:
                self._release_recording_slot()
            request.extensions.pop(_HANDLED_EXT_KEY, None)

    async def handle_async(
        self,
        request: httpx.Request,
        sender: Callable[[httpx.Request], Any],
        *,
        stream: bool = False,
    ) -> httpx.Response:
        if request.extensions.get(_HANDLED_EXT_KEY):
            return await sender(request)  # type: ignore[no-any-return]
        if self.mode is TapeMode.NONE or self._should_ignore(request):
            return await sender(request)  # type: ignore[no-any-return]

        request.extensions[_HANDLED_EXT_KEY] = True
        slot_owned = False
        try:
            body_bytes = await request.aread()
            recorded_req = self._build_recorded_request(request, body_bytes)

            matched, slot_owned = self._match_or_acquire_slot(recorded_req)
            if matched is not None:
                return await self._replay_interaction_response_async(
                    request, matched, stream=stream
                )

            slot_for_call = slot_owned
            start = time.perf_counter()
            response: httpx.Response = await sender(request)
            content_type = response.headers.get("content-type", "")
            is_sse, is_eventstream = _classify_stream_content_type(content_type)
            should_wrap_stream = (
                not response.is_stream_consumed
                and (is_sse or (stream and response.status_code < 400))
                and isinstance(response.stream, httpx.AsyncByteStream)
            )

            if should_wrap_stream:
                content_encoding = response.headers.get("content-encoding", "")

                def _on_complete(
                    chunks: list[str],
                    delays_ms: list[float],
                    ttft_val: float | None,
                ) -> None:
                    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    body = None if is_sse else _streamed_json_object(content_type, chunks)
                    if body is not None:
                        self._record_interaction(
                            recorded_req, response, body, latency_ms, release_slot=slot_for_call
                        )
                        return
                    self._record_interaction(
                        recorded_req,
                        response,
                        None,
                        latency_ms,
                        stream_chunks=chunks,
                        chunk_delays_ms=delays_ms,
                        ttft_ms=ttft_val,
                        release_slot=slot_for_call,
                    )

                assert isinstance(response.stream, httpx.AsyncByteStream)
                response.stream = _RecordingAsyncStream(
                    response.stream,
                    _on_complete,
                    on_abort=self._release_recording_slot if slot_for_call else None,
                    content_encoding=content_encoding,
                    content_type=content_type,
                    start_time=start,
                )
                slot_owned = False
                return response

            response_bytes = (
                response.content if response.is_stream_consumed else await response.aread()
            )
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            slot_owned = False
            if is_sse:
                recorded_chunks = (
                    eventstream_bytes_to_sse_chunks(response_bytes)
                    if is_eventstream
                    else [response_bytes.decode("utf-8", errors="replace")]
                )
                self._record_interaction(
                    recorded_req,
                    response,
                    None,
                    latency_ms,
                    stream_chunks=recorded_chunks,
                    release_slot=slot_for_call,
                )
            else:
                self._record_interaction(
                    recorded_req,
                    response,
                    response_bytes,
                    latency_ms,
                    release_slot=slot_for_call,
                )
            if stream:
                cleaned_headers = {
                    k: v
                    for k, v in response.headers.items()
                    if k.lower() not in _STRIP_REPLAY_HEADERS
                }
                return httpx.Response(
                    status_code=response.status_code,
                    headers=cleaned_headers,
                    stream=_ReplayRawBytesStream(response_bytes),
                    request=request,
                )
            return response
        finally:
            if slot_owned:
                self._release_recording_slot()
            request.extensions.pop(_HANDLED_EXT_KEY, None)
