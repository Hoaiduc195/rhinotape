"""Dispatch incoming requests and serve recorded responses."""

from __future__ import annotations

from urllib.parse import urlsplit

from rhinotape._server.control_plane import _ControlPlane
from rhinotape._server.http_base import _CORRUPT_JSON_BYTES, _extract_path_and_query
from rhinotape._server.proxy import _Proxy
from rhinotape._server.websocket import _WebSocket
from rhinotape.models import Interaction
from rhinotape.parsers import split_sse_chunks
from rhinotape.scrubbing import (
    decode_body_with_encoding,
    encode_body_with_encoding,
    redact_body,
    scrub_headers,
)


class _ReplayHandler(_ControlPlane, _Proxy, _WebSocket):
    def _handle(self, method: str) -> None:
        req_path, req_query = _extract_path_and_query(self.path)
        if self._handle_control_plane(method, req_path, req_query):
            return

        body_bytes = self._read_request_body()
        if body_bytes is None:
            return
        header_up = self.headers.get("X-Tape-Upstream")
        if header_up is not None:
            _u, _p, forbidden_up = self.server_ref._resolve_request_upstream(req_path, header_up)
            if forbidden_up:
                self._send_json(403, {"error": "forbidden_upstream"})
                return
        tape_name = self.headers.get("X-Tape-Name")
        if tape_name is not None:
            sw_code, sw_err = self.server_ref._switch_cassette_for_header(tape_name)
            if sw_err is not None:
                self._send_json(sw_code, sw_err)
                return
        clean_headers: dict[str, str] | None = (
            scrub_headers(
                self.headers.items(), compiled=self.server_ref._compiled_sensitive_headers
            )
            if self.server_ref._needs_headers_for_fp
            else None
        )

        chaos_act = self.server_ref._sample_chaos_action()
        extra_lat_ms = float(chaos_act.get("extra_latency_ms", 0.0))
        if chaos_act.get("enabled") and extra_lat_ms > 0.0:
            if self.server_ref._stop_event.wait(timeout=extra_lat_ms / 1000.0):
                self._send_json(503, {"error": "server_shutting_down"}, close_conn=True)
                return

        chaos_fail_status: int | None = chaos_act.get("fail_status")
        if chaos_act.get("enabled") and chaos_fail_status is not None:
            if clean_headers is None:
                clean_headers = scrub_headers(
                    self.headers.items(), compiled=self.server_ref._compiled_sensitive_headers
                )
            fault_body = {
                "error": {
                    "message": f"Chaos fault injected (HTTP {chaos_fail_status})",
                    "type": "chaos_fault",
                    "status": chaos_fail_status,
                }
            }
            fault_headers = {"Retry-After": "1"} if chaos_fail_status == 429 else None
            self._send_json(chaos_fail_status, fault_body, extra_headers=fault_headers)
            decoded_req, req_enc = decode_body_with_encoding(body_bytes)
            if self.server_ref._has_body_redaction and req_enc not in {"base64", "empty"}:
                decoded_req = redact_body(
                    decoded_req,
                    redact_fields=self.server_ref.redact_fields,
                    redact_patterns=self.server_ref._compiled_redact_patterns,
                )
            safe_target = self.server_ref._build_scrubbed_synthetic_url(self.path)
            self.server_ref._publish_event(
                "interaction",
                {
                    "type": "interaction",
                    "source": "chaos",
                    "method": method,
                    "url": safe_target,
                    "status_code": chaos_fail_status,
                    "latency_ms": round(extra_lat_ms, 2),
                    "provider": "chaos",
                    "model": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                    "estimated_cost_usd": 0.0,
                    "tool_calls": [],
                    "text": "",
                    "thinking": "",
                    "is_stream": False,
                    "request_headers": clean_headers,
                    "request_body": decoded_req,
                    "response_headers": fault_headers or {},
                    "response_body": fault_body,
                },
            )
            return

        corrupt_json = bool(chaos_act.get("corrupt_json", False))
        truncate_chunks: int | None = chaos_act.get("truncate_stream_chunks")

        with self.server_ref._lock:
            is_forked = self.server_ref.fork_at is not None
            is_replaying = self.server_ref._is_replaying
            is_recording = self.server_ref._is_recording

        if is_forked:
            action, fork_inter = self.server_ref._match_fork(
                method,
                self.path,
                body_bytes,
                headers=clean_headers,
                header_upstream=header_up,
            )
            if action == "replay":
                assert fork_inter is not None
                self._write_interaction(fork_inter)
                return
            if action == "proxy":
                self._proxy_and_record(method, body_bytes)
                return
            if action == "unmatched":
                safe_url = self.server_ref._build_scrubbed_synthetic_url(self.path)
                safe_parts = urlsplit(safe_url)
                safe_path = (
                    f"{safe_parts.path}?{safe_parts.query}" if safe_parts.query else safe_parts.path
                )
                self._send_json(
                    404,
                    {"error": "unmatched_request", "method": method, "path": safe_path},
                )
                return
            with self.server_ref._lock:
                is_replaying = self.server_ref._is_replaying
                is_recording = self.server_ref._is_recording

        if is_replaying:
            inter = self.server_ref._match(
                method,
                self.path,
                body_bytes,
                headers=clean_headers,
                count_unmatched=not is_recording,
                header_upstream=header_up,
            )
            if inter is not None:
                self._write_interaction(
                    inter,
                    corrupt_json=corrupt_json,
                    truncate_chunks=truncate_chunks,
                )
                self.server_ref._publish_interaction_event(inter, source="replay")
                return

        if is_recording:
            self._proxy_and_record(
                method,
                body_bytes,
                corrupt_json=corrupt_json,
                truncate_chunks=truncate_chunks,
            )
            return

        safe_url = self.server_ref._build_scrubbed_synthetic_url(self.path)
        safe_parts = urlsplit(safe_url)
        safe_path = f"{safe_parts.path}?{safe_parts.query}" if safe_parts.query else safe_parts.path
        self._send_json(
            404,
            {"error": "unmatched_request", "method": method, "path": safe_path},
        )

    def _write_interaction(
        self,
        inter: Interaction,
        *,
        corrupt_json: bool = False,
        truncate_chunks: int | None = None,
    ) -> None:
        delay_s = (
            (inter.latency_ms * self.server_ref.replay_latency_scale) / 1000.0
            if self.server_ref.replay_latency_scale > 0.0 and inter.latency_ms > 0.0
            else 0.0
        )
        try:
            if corrupt_json:
                if delay_s > 0.0 and self.server_ref._stop_event.wait(timeout=delay_s):
                    self.close_connection = True
                    return
                self.send_response(inter.response.status_code)
                self._send_cors_headers()
                filtered = [
                    (k, v) for k, v in inter.response.headers.items() if k.lower() != "content-type"
                ]
                self._write_filtered_headers(filtered)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(_CORRUPT_JSON_BYTES)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(_CORRUPT_JSON_BYTES)
                return

            if inter.response.stream_chunks is not None:
                raw_chunks = inter.response.stream_chunks
                chunks = (
                    split_sse_chunks("".join(raw_chunks))[:truncate_chunks]
                    if truncate_chunks is not None
                    else raw_chunks
                )
                encoded_chunks = [c.encode("utf-8") for c in chunks]
                total_len = sum(len(b) for b in encoded_chunks)
                chunk_delay = (
                    delay_s / len(encoded_chunks) if (delay_s > 0 and encoded_chunks) else 0.0
                )
                self.send_response(inter.response.status_code)
                self._send_cors_headers()
                self._write_filtered_headers(inter.response.headers.items())
                self.send_header("Content-Length", str(total_len))
                self.end_headers()
                if self.command == "HEAD":
                    return
                for chunk_bytes in encoded_chunks:
                    if chunk_delay > 0.0 and self.server_ref._stop_event.wait(timeout=chunk_delay):
                        self.close_connection = True
                        return
                    if chunk_bytes:
                        self.wfile.write(chunk_bytes)
                        self.wfile.flush()
                return

            if delay_s > 0.0 and self.server_ref._stop_event.wait(timeout=delay_s):
                self.close_connection = True
                return
            resp_obj = inter.response
            cached_entry = self.server_ref._encoded_resp_cache.get(id(resp_obj))
            if cached_entry is not None and cached_entry[0] is resp_obj:
                payload = cached_entry[1]
            else:
                payload = encode_body_with_encoding(resp_obj.body, resp_obj.body_encoding)
                if len(self.server_ref._encoded_resp_cache) < 4096:
                    self.server_ref._encoded_resp_cache[id(resp_obj)] = (resp_obj, payload)
            self.send_response(inter.response.status_code)
            self._send_cors_headers()
            self._write_filtered_headers(inter.response.headers.items())
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if self.command != "HEAD" and payload:
                self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def do_GET(self) -> None:
        if (self.headers.get("Upgrade") or "").strip().lower() == "websocket":
            self._handle_websocket_upgrade()
            return
        self._handle("GET")

    def do_HEAD(self) -> None:
        self._handle("HEAD")

    def do_OPTIONS(self) -> None:
        if self.server_ref.enable_cors:
            if self._read_request_body() is None:
                return
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._handle("OPTIONS")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_PUT(self) -> None:
        self._handle("PUT")

    def do_PATCH(self) -> None:
        self._handle("PATCH")

    def do_DELETE(self) -> None:
        self._handle("DELETE")
