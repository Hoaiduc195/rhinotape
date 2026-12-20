"""Handle administrative endpoints, the live console and its event stream."""

from __future__ import annotations

import hmac
import json
import select
import socket
from pathlib import Path
from urllib.parse import parse_qs

from rhinotape._server.http_base import (
    _NEG_INT_RE,
    _SIGNED_INT_RE,
    _HTTPBase,
    _parse_json_object_strict,
)
from rhinotape._server.status import _serialize_interaction_detail
from rhinotape.models import (
    CorruptCassetteError,
    TapeMode,
)
from rhinotape.server_ui import render_live_console_html

_MAX_SSE_SUBSCRIBERS = 16
_UI_CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'self'; img-src 'self' data:; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'"
)


class _ControlPlane(_HTTPBase):
    def _serve_metrics(self) -> None:
        data = self.server_ref._metrics_text().encode("utf-8")
        try:
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def _serve_ui(self) -> None:
        if not self.server_ref.enable_ui:
            self._send_json(
                404,
                {
                    "error": "ui_disabled",
                    "detail": (
                        "Live web console is disabled; pass enable_ui=True or "
                        "start with `rhinotape serve --ui`."
                    ),
                },
            )
            return
        html_bytes = render_live_console_html().encode("utf-8")
        try:
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", _UI_CSP)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(html_bytes)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _is_client_disconnected(self) -> bool:
        try:
            readable, _, _ = select.select([self.connection], [], [], 0.0)
            if not readable:
                return False
            peeked = self.connection.recv(1, socket.MSG_PEEK)
            return bool(peeked == b"")
        except (BlockingIOError, InterruptedError):
            return False
        except (OSError, ValueError):
            return True

    def _serve_sse_events(self, req_query: str) -> None:
        qs = parse_qs(req_query, keep_blank_values=True)
        raw_replay = (qs.get("replay_history", ["0"])[0] or "0").strip().lower()
        replay_history = raw_replay in {"1", "true", "yes", "on"}

        max_events: int | None = None
        if "max_events" in qs:
            raw_max = (qs["max_events"][0] or "").strip()
            if not raw_max or not raw_max.isascii() or not _SIGNED_INT_RE.fullmatch(raw_max):
                self._send_json(400, {"error": "invalid_max_events"}, close_conn=True)
                return
            parsed_max = int(raw_max)
            if parsed_max <= 0:
                self._send_json(400, {"error": "invalid_max_events"}, close_conn=True)
                return
            max_events = parsed_max

        subscribed = self.command != "HEAD"
        with self.server_ref._events_cond:
            if self.server_ref._stop_event.is_set():
                self._send_json(503, {"error": "server_shutting_down"}, close_conn=True)
                return
            if self.server_ref._active_sse_subscribers >= _MAX_SSE_SUBSCRIBERS:
                self._send_json(
                    503,
                    {
                        "error": "too_many_subscribers",
                        "max_subscribers": _MAX_SSE_SUBSCRIBERS,
                    },
                    close_conn=True,
                )
                return
            if subscribed:
                self.server_ref._active_sse_subscribers += 1
            cursor = 0 if replay_history else self.server_ref._next_event_seq

        try:
            self.close_connection = True
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            if not subscribed:
                return
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()

            emitted = 0
            idle_ticks = 0
            while not self.server_ref._stop_event.is_set():
                if self._is_client_disconnected():
                    return
                with self.server_ref._events_cond:
                    pending = [item for item in self.server_ref._event_history if item[0] >= cursor]
                    if not pending and not self.server_ref._stop_event.is_set():
                        self.server_ref._events_cond.wait(timeout=0.1)
                        pending = [
                            item for item in self.server_ref._event_history if item[0] >= cursor
                        ]
                if self.server_ref._stop_event.is_set() or self._is_client_disconnected():
                    return

                if pending:
                    idle_ticks = 0
                    for seq, ev_type, ev_raw in pending:
                        cursor = seq + 1
                        ev_data = (
                            {
                                "type": "interaction",
                                **_serialize_interaction_detail(ev_raw[0], source=ev_raw[1]),
                            }
                            if isinstance(ev_raw, tuple)
                            else ev_raw
                        )
                        frame = (
                            f"id: {seq}\nevent: {ev_type}\ndata: {json.dumps(ev_data)}\n\n"
                        ).encode()
                        self.wfile.write(frame)
                        self.wfile.flush()
                        emitted += 1
                        if max_events is not None and emitted >= max_events:
                            return
                        if self.server_ref._stop_event.is_set():
                            return
                else:
                    idle_ticks += 1
                    if idle_ticks >= 5:
                        idle_ticks = 0
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True
        finally:
            if subscribed:
                with self.server_ref._events_cond:
                    if self.server_ref._active_sse_subscribers > 0:
                        self.server_ref._active_sse_subscribers -= 1

    def _is_control_authorized(self) -> bool:
        expected = self.server_ref.admin_token
        if expected is None:
            return True
        exp_bytes = expected.encode("utf-8")
        hdr_tok = self.headers.get("X-Tape-Admin-Token")
        if hdr_tok is not None and hmac.compare_digest(hdr_tok.encode("utf-8"), exp_bytes):
            return True
        auth_hdr = self.headers.get("Authorization") or ""
        if auth_hdr.lower().startswith("bearer "):
            bearer = auth_hdr[7:].strip()
            if hmac.compare_digest(bearer.encode("utf-8"), exp_bytes):
                return True
        return False

    def _handle_control_plane(self, method: str, req_path: str, req_query: str = "") -> bool:
        if not req_path.startswith("/__tape__/"):
            return False

        if method in {"GET", "HEAD"} and req_path == "/__tape__/health":
            self._send_json(200, self.server_ref.health_payload())
            return True
        if method in {"GET", "HEAD"} and req_path == "/__tape__/ready":
            readiness_status, readiness_payload = self.server_ref._readiness_response()
            self._send_json(readiness_status, readiness_payload)
            return True
        if not self._is_control_authorized():
            self._send_json(
                401,
                {"error": "unauthorized", "detail": "Valid admin token required."},
                extra_headers={"WWW-Authenticate": "Bearer"},
            )
            return True

        if method in {"GET", "HEAD"} and req_path in {"/__tape__/ui", "/__tape__/ui/"}:
            self._serve_ui()
            return True
        if method in {"GET", "HEAD"} and req_path == "/__tape__/events":
            self._serve_sse_events(req_query)
            return True
        if method in {"GET", "HEAD"} and req_path == "/__tape__/metrics":
            self._serve_metrics()
            return True
        if method in {"GET", "HEAD"} and req_path == "/__tape__/stats":
            self._send_json(200, self.server_ref.stats())
            return True
        if method in {"GET", "HEAD"} and req_path == "/__tape__/interactions":
            self._send_json(200, self.server_ref.interactions_summary())
            return True
        if method in {"GET", "HEAD"} and req_path == "/__tape__/chaos":
            self._send_json(200, self.server_ref.chaos_state())
            return True

        if method == "POST" and req_path == "/__tape__/chaos":
            body = self._read_request_body()
            if body is None:
                return True
            spec = _parse_json_object_strict(body) if body.strip() else {}
            if spec is None:
                self._send_json(400, {"error": "invalid_json"})
                return True
            code, chaos_res = self.server_ref.update_chaos(spec)
            self._send_json(code, chaos_res)
            return True

        if method == "DELETE" and req_path == "/__tape__/chaos":
            body = self._read_request_body()
            if body is None:
                return True
            self._send_json(200, self.server_ref.reset_chaos())
            return True

        if method in {"PATCH", "POST"} and req_path.startswith("/__tape__/interactions/"):
            raw_idx = req_path[len("/__tape__/interactions/") :]
            body = self._read_request_body()
            if body is None:
                return True
            if not _NEG_INT_RE.fullmatch(raw_idx):
                self._send_json(400, {"error": "invalid_interaction_index"})
                return True
            idx = int(raw_idx)
            payload = _parse_json_object_strict(body)
            if payload is None:
                self._send_json(400, {"error": "invalid_json"})
                return True
            code, patch_res = self.server_ref.patch_interaction(idx, payload)
            self._send_json(code, patch_res)
            return True

        if method == "POST" and req_path == "/__tape__/reset":
            body = self._read_request_body()
            if body is None:
                return True
            try:
                result = self.server_ref.reset()
            except FileNotFoundError:
                self._send_json(404, {"error": "cassette_not_found"})
                return True
            except CorruptCassetteError as exc:
                self._send_json(400, {"error": "corrupt_cassette", "detail": str(exc)})
                return True
            self._send_json(200, result)
            return True

        if method == "POST" and req_path == "/__tape__/load":
            body = self._read_request_body()
            if body is None:
                return True
            payload = _parse_json_object_strict(body)
            if payload is None:
                self._send_json(400, {"error": "invalid_json"})
                return True
            candidate = self.server_ref._resolve_safe_cassette_path(payload.get("cassette"))
            if candidate is None:
                self._send_json(400, {"error": "invalid_cassette_path"})
                return True
            raw_mode = payload.get("mode")
            if raw_mode is not None:
                if not isinstance(raw_mode, str):
                    self._send_json(400, {"error": "invalid_mode"})
                    return True
                try:
                    target_mode = TapeMode.coerce(raw_mode)
                except ValueError:
                    self._send_json(400, {"error": "invalid_mode"})
                    return True
                if target_mode is TapeMode.NONE:
                    self._send_json(400, {"error": "invalid_mode"})
                    return True
            else:
                target_mode = self.server_ref.mode

            with self.server_ref._lock:
                should_flush = (
                    self.server_ref._dirty and self.server_ref._active_cassette_path is not None
                )
            if should_flush:
                self.server_ref.save_cassette()

            try:
                self.server_ref._configure_source(candidate, target_mode)
            except FileNotFoundError:
                self._send_json(
                    404,
                    {"error": "cassette_not_found", "cassette": payload.get("cassette")},
                )
                return True
            except CorruptCassetteError as exc:
                self._send_json(400, {"error": "corrupt_cassette", "detail": str(exc)})
                return True

            rel_str = str(candidate.relative_to(self.server_ref.cassette_dir.resolve()))
            self._send_json(
                200,
                {
                    "status": "loaded",
                    "cassette": rel_str,
                    "mode": self.server_ref.mode.value,
                    "loaded_interactions": self.server_ref._loaded_count,
                },
            )
            return True

        if method == "POST" and req_path == "/__tape__/save":
            body = self._read_request_body()
            if body is None:
                return True
            target_path: Path | None = None
            if body.strip():
                payload = _parse_json_object_strict(body)
                if payload is None:
                    self._send_json(400, {"error": "invalid_json"})
                    return True
                if payload.get("cassette") is not None:
                    target_path = self.server_ref._resolve_safe_cassette_path(
                        payload.get("cassette")
                    )
                    if target_path is None:
                        self._send_json(400, {"error": "invalid_cassette_path"})
                        return True
            try:
                saved_path, count = self.server_ref.save_cassette(target_path)
            except ValueError as exc:
                self._send_json(400, {"error": "no_active_cassette", "detail": str(exc)})
                return True
            self._send_json(
                200,
                {"status": "saved", "path": str(saved_path), "interactions": count},
            )
            return True

        if method == "POST" and req_path == "/__tape__/assert":
            body = self._read_request_body()
            if body is None:
                return True
            spec = _parse_json_object_strict(body) if body.strip() else {}
            if spec is None:
                self._send_json(
                    400,
                    {
                        "ok": False,
                        "error": "invalid_json",
                        "failures": ["Invalid JSON assertion payload."],
                    },
                )
                return True
            code, result = self.server_ref.evaluate_assertions(spec)
            self._send_json(code, result)
            return True

        self._send_json(404, {"error": "unknown_control_endpoint", "path": req_path})
        return True
