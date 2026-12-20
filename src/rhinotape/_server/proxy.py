"""Forward upstream HTTP requests and capture streaming responses."""

from __future__ import annotations

import codecs
import re
import time

import httpx

from rhinotape._server.http_base import (
    _CORRUPT_JSON_BYTES,
    _HOP_BY_HOP_REQ_HEADERS,
    _extract_path_and_query,
    _HTTPBase,
)
from rhinotape.cassette import MAX_CASSETTE_BYTES

_HANDLED_EXT_KEY = "_rhinotape_handled"
_SSE_EVENT_BOUNDARY_RE = re.compile(rb"\r?\n\r?\n")


def _extract_complete_sse_events(buf: bytearray) -> list[bytes]:
    """Pop complete SSE frames (delimited by blank lines) from `buf` in place."""
    events: list[bytes] = []
    while True:
        match = _SSE_EVENT_BOUNDARY_RE.search(buf)
        if match is None:
            break
        end = match.end()
        events.append(bytes(buf[:end]))
        del buf[:end]
    return events


class _Proxy(_HTTPBase):
    def _proxy_and_record(
        self,
        method: str,
        body_bytes: bytes,
        *,
        corrupt_json: bool = False,
        truncate_chunks: int | None = None,
    ) -> None:
        req_path, _req_query = _extract_path_and_query(self.path)
        header_up = self.headers.get("X-Tape-Upstream")
        resolved_upstream, _stripped, forbidden = self.server_ref._resolve_request_upstream(
            req_path, header_up
        )
        if forbidden:
            self._send_json(403, {"error": "forbidden_upstream"})
            return
        if resolved_upstream is None:
            self._send_json(502, {"error": "upstream_not_configured"})
            return

        target_url = self.server_ref._build_upstream_target_url(
            self.path, upstream_base=resolved_upstream
        )
        raw_req_headers = list(self.headers.items())
        forward_headers = [
            (k, v) for k, v in raw_req_headers if k.lower() not in _HOP_BY_HOP_REQ_HEADERS
        ]
        client = self.server_ref._get_upstream_client()
        req = client.build_request(
            method=method,
            url=target_url,
            headers=forward_headers,
            content=body_bytes,
            extensions={_HANDLED_EXT_KEY: True},
        )

        start = time.perf_counter()
        try:
            up_resp = client.send(req, stream=True)
        except httpx.HTTPError as exc:
            self._send_json(502, {"error": "upstream_error", "detail": str(exc)})
            return

        try:
            resp_headers_list = list(up_resp.headers.items())
            resp_ct = up_resp.headers.get("content-type", "").lower()
            is_sse = (
                (
                    "text/event-stream" in resp_ct
                    or "application/x-ndjson" in resp_ct
                    or "application/ndjson" in resp_ct
                )
                and up_resp.status_code < 400
                and self.command != "HEAD"
            )

            if is_sse:
                utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                text_chunks: list[str] = []
                recorded_bytes = 0
                oversized = False
                sent_chunks = 0
                sse_wire_buf = bytearray()

                if not corrupt_json:
                    self.close_connection = True
                    self.send_response(up_resp.status_code)
                    self._send_cors_headers()
                    self._write_filtered_headers(resp_headers_list)
                    self.send_header("Connection", "close")
                    self.end_headers()

                for raw_chunk in up_resp.iter_bytes():
                    if not raw_chunk:
                        continue
                    recorded_bytes += len(raw_chunk)
                    if recorded_bytes <= MAX_CASSETTE_BYTES:
                        decoded_piece = utf8_decoder.decode(raw_chunk, final=False)
                        if decoded_piece:
                            text_chunks.append(decoded_piece)
                    else:
                        oversized = True

                    if corrupt_json:
                        continue
                    if truncate_chunks is None:
                        try:
                            self.wfile.write(raw_chunk)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            self.close_connection = True
                            return
                    elif sent_chunks < truncate_chunks:
                        sse_wire_buf.extend(raw_chunk)
                        for event_bytes in _extract_complete_sse_events(sse_wire_buf):
                            if sent_chunks >= truncate_chunks:
                                break
                            try:
                                self.wfile.write(event_bytes)
                                self.wfile.flush()
                                sent_chunks += 1
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                self.close_connection = True
                                return

                if (
                    not corrupt_json
                    and truncate_chunks is not None
                    and sent_chunks < truncate_chunks
                    and sse_wire_buf
                ):
                    try:
                        self.wfile.write(bytes(sse_wire_buf))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        self.close_connection = True
                        return

                if not oversized:
                    tail = utf8_decoder.decode(b"", final=True)
                    if tail:
                        text_chunks.append(tail)
                    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    self.server_ref._record_live_interaction(
                        method=method,
                        target_url=target_url,
                        req_headers=raw_req_headers,
                        req_body_bytes=body_bytes,
                        status_code=up_resp.status_code,
                        resp_headers=resp_headers_list,
                        resp_bytes=None,
                        latency_ms=latency_ms,
                        stream_chunks=text_chunks,
                    )

                if corrupt_json:
                    try:
                        self.send_response(up_resp.status_code)
                        self._send_cors_headers()
                        filtered_ct = [
                            (k, v) for k, v in resp_headers_list if k.lower() != "content-type"
                        ]
                        self._write_filtered_headers(filtered_ct)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(_CORRUPT_JSON_BYTES)))
                        self.end_headers()
                        if self.command != "HEAD":
                            self.wfile.write(_CORRUPT_JSON_BYTES)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        self.close_connection = True
                return

            buf: list[bytes] = []
            total_up = 0
            for piece in up_resp.iter_bytes():
                if not piece:
                    continue
                total_up += len(piece)
                if total_up > MAX_CASSETTE_BYTES:
                    self._send_json(
                        502,
                        {"error": "upstream_response_too_large"},
                        close_conn=True,
                    )
                    return
                buf.append(piece)
            resp_bytes = b"".join(buf)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            self.server_ref._record_live_interaction(
                method=method,
                target_url=target_url,
                req_headers=raw_req_headers,
                req_body_bytes=body_bytes,
                status_code=up_resp.status_code,
                resp_headers=resp_headers_list,
                resp_bytes=resp_bytes,
                latency_ms=latency_ms,
            )
            wire_bytes = _CORRUPT_JSON_BYTES if corrupt_json else resp_bytes
            try:
                self.send_response(up_resp.status_code)
                self._send_cors_headers()
                if corrupt_json:
                    filtered_hdrs = [
                        (k, v) for k, v in resp_headers_list if k.lower() != "content-type"
                    ]
                    self._write_filtered_headers(filtered_hdrs)
                    self.send_header("Content-Type", "application/json")
                else:
                    self._write_filtered_headers(resp_headers_list)
                self.send_header("Content-Length", str(len(wire_bytes)))
                self.end_headers()
                if self.command != "HEAD" and wire_bytes:
                    self.wfile.write(wire_bytes)
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.close_connection = True
        finally:
            up_resp.close()
