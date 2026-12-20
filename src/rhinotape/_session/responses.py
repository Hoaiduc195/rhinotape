"""Response replacement and streaming performance metrics."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedResponse,
    compute_ttft_from_chunks,
    is_meaningful_stream_chunk,
)
from rhinotape.parsers import parse_llm_interaction
from rhinotape.pricing import ModelPrice
from rhinotape.scrubbing import decode_body_with_encoding

_UNSET: Any = object()


def _with_perf_metrics(
    summary: LLMCallSummary,
    *,
    latency_ms: float,
    ttft_ms: float | None,
    stream_chunks: tuple[str, ...] | None = None,
) -> LLMCallSummary:
    clean_lat = round(latency_ms, 2) if (math.isfinite(latency_ms) and latency_ms >= 0.0) else None
    clean_ttft: float | None = None
    if ttft_ms is not None and math.isfinite(ttft_ms) and ttft_ms >= 0.0:
        capped = min(ttft_ms, clean_lat) if clean_lat is not None else ttft_ms
        clean_ttft = round(capped, 2)

    has_multi_chunk_decode = True if stream_chunks is None else len(stream_chunks) > 1

    tps: float | None = None
    out_tokens = summary.usage.output_tokens
    if out_tokens > 0 and clean_lat is not None:
        if has_multi_chunk_decode and clean_ttft is not None and (clean_lat - clean_ttft) >= 1.0:
            decode_s = (clean_lat - clean_ttft) / 1000.0
            tps = round(out_tokens / decode_s, 2)
        elif clean_lat > 0.0:
            tps = round(out_tokens / (clean_lat / 1000.0), 2)

    if clean_ttft == summary.ttft_ms and tps == summary.tokens_per_second:
        return summary
    return dataclasses.replace(summary, ttft_ms=clean_ttft, tokens_per_second=tps)


def replace_response(
    interaction: Interaction,
    *,
    status_code: int | None = None,
    body: Any = _UNSET,
    headers: dict[str, str] | None = None,
    stream_chunks: tuple[str, ...] | None = _UNSET,
    latency_ms: float | None = None,
    custom_pricing: dict[str, ModelPrice] | None = None,
) -> Interaction:
    """Return a copy of an Interaction with modified response fields for chaos/fault replay."""
    orig = interaction.response
    new_status = orig.status_code if status_code is None else int(status_code)
    new_headers = dict(orig.headers) if headers is None else dict(headers)
    new_latency = interaction.latency_ms if latency_ms is None else float(latency_ms)

    body_changed = body is not _UNSET
    chunks_changed = stream_chunks is not _UNSET

    if chunks_changed and stream_chunks is not None:
        chunks_tuple = tuple(stream_chunks)
        new_chunks: tuple[str, ...] | None = chunks_tuple
        new_body: Any = None
        new_encoding = "stream"
        new_delays = (
            orig.chunk_delays_ms[: len(chunks_tuple)]
            if (orig.chunk_delays_ms is not None and len(chunks_tuple) <= len(orig.chunk_delays_ms))
            else None
        )
    elif body_changed:
        new_chunks = None
        new_delays = None
        if isinstance(body, (bytes, bytearray, memoryview)):
            new_body, new_encoding = decode_body_with_encoding(bytes(body))
        elif body is None:
            new_body = None
            new_encoding = "empty"
        elif isinstance(body, (dict, list, int, float, bool)):
            new_body = body
            new_encoding = "json"
        else:
            new_body = body
            new_encoding = "text"
    else:
        new_chunks = orig.stream_chunks if stream_chunks is _UNSET else stream_chunks
        new_body = orig.body
        new_encoding = orig.body_encoding
        new_delays = orig.chunk_delays_ms if new_chunks is not None else None
        if new_chunks is None and new_encoding == "stream":
            new_encoding = "empty" if new_body is None else "text"

    new_resp = RecordedResponse(
        status_code=new_status,
        headers=new_headers,
        body=new_body,
        body_encoding=new_encoding,
        stream_chunks=new_chunks,
        chunk_delays_ms=new_delays,
    )
    if body_changed or chunks_changed:
        ct = ""
        for k, v in new_headers.items():
            if k.lower() == "content-type":
                ct = v
                break
        parsed_llm = parse_llm_interaction(
            url=interaction.request.url,
            request_body=interaction.request.body,
            response_body=new_body,
            custom_pricing=custom_pricing,
            stream_chunks=new_chunks,
            content_type=ct,
        )
        if new_chunks is not None and new_delays is not None:
            eff_ttft = compute_ttft_from_chunks(new_chunks, new_delays)
        elif new_chunks is not None and any(is_meaningful_stream_chunk(c) for c in new_chunks):
            eff_ttft = interaction.llm.ttft_ms
        else:
            eff_ttft = None
        new_llm = _with_perf_metrics(
            parsed_llm, latency_ms=new_latency, ttft_ms=eff_ttft, stream_chunks=new_chunks
        )
    elif latency_ms is not None:
        new_llm = _with_perf_metrics(
            interaction.llm,
            latency_ms=new_latency,
            ttft_ms=interaction.llm.ttft_ms,
            stream_chunks=new_chunks,
        )
    else:
        new_llm = interaction.llm

    return Interaction(
        request=interaction.request,
        response=new_resp,
        latency_ms=new_latency,
        llm=new_llm,
    )
