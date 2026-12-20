"""HTTP connection lifecycle, request framing and shared response helpers."""

from __future__ import annotations

import contextlib
import http.server
import json
import re
import select
import socket
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from rhinotape.server import TapeReplayServer

_STRIP_HEADERS = frozenset(
    {"content-encoding", "transfer-encoding", "content-length", "connection", "keep-alive"}
)
_SIGNED_INT_RE = re.compile(r"[+-]?\d+")
_NEG_INT_RE = re.compile(r"-?\d+")
_HOP_BY_HOP_REQ_HEADERS = frozenset(
    {
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "upgrade",
        "accept-encoding",
        "x-tape-upstream",
        "x-tape-name",
        "x-tape-admin-token",
    }
)


_CORRUPT_JSON_BYTES = b'{"choices":[{"message":'
_CORS_ALLOW_METHODS = "GET, POST, PUT, PATCH, DELETE, OPTIONS, HEAD"
_HEX_DIGITS = frozenset(b"0123456789abcdefABCDEF")
_MAX_CHUNK_LINE_BYTES = 4096
_MAX_TRAILER_LINES = 64


def _extract_path_and_query(raw_target: str) -> tuple[str, str]:
    """Extract normalized HTTP path and query from a request target safely via urlsplit."""
    if raw_target.startswith("//"):
        parts = urlsplit("/" + raw_target.lstrip("/"))
    else:
        parts = urlsplit(raw_target)
    req_path = parts.path if parts.path.startswith("/") else f"/{parts.path}"
    return req_path, parts.query


def _reject_nonfinite_constant(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {val!r} is not allowed")


def _parse_json_object_strict(raw_bytes: bytes) -> dict[str, Any] | None:
    try:
        text = raw_bytes.decode("utf-8")
        parsed = json.loads(text, parse_constant=_reject_nonfinite_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


class _HTTPBase(http.server.BaseHTTPRequestHandler):
    server_ref: TapeReplayServer
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def setup(self) -> None:
        self.request.settimeout(self.server_ref.request_timeout)
        with self.server_ref._conns_lock:
            self.server_ref._active_conns.add(self.request)
        super().setup()

    def finish(self) -> None:
        try:
            super().finish()
        finally:
            with self.server_ref._conns_lock:
                self.server_ref._active_conns.discard(self.request)

    def log_message(self, format: str, *args: Any) -> None:
        del format, args

    def _send_cors_headers(self) -> None:
        if self.server_ref.enable_cors:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", _CORS_ALLOW_METHODS)
            self.send_header("Access-Control-Allow-Headers", "*")

    def _write_filtered_headers(self, headers_items: Iterable[tuple[str, str]]) -> None:
        for k, v in headers_items:
            low_k = k.lower()
            if low_k in _STRIP_HEADERS:
                continue
            if self.server_ref.enable_cors and low_k.startswith("access-control-"):
                continue
            self.send_header(k, v)

    def _send_json(
        self,
        status_code: int,
        payload: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
        close_conn: bool = False,
    ) -> None:
        data = json.dumps(payload).encode("utf-8")
        if close_conn:
            self.close_connection = True
        try:
            self.send_response(status_code)
            self._send_cors_headers()
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if close_conn:
                self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)
            if close_conn:
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def _read_exact(self, n: int) -> bytes | None:
        chunks: list[bytes] = []
        remaining = n
        while remaining > 0:
            piece = self.rfile.read(min(remaining, 65536))
            if not piece:
                return None
            chunks.append(piece)
            remaining -= len(piece)
        return b"".join(chunks)

    def _read_chunked_body(self) -> bytes | None:
        out: list[bytes] = []
        total = 0
        while True:
            line = self.rfile.readline(_MAX_CHUNK_LINE_BYTES + 1)
            if not line or len(line) > _MAX_CHUNK_LINE_BYTES or not line.endswith(b"\r\n"):
                self._send_json(400, {"error": "invalid_chunked_encoding"}, close_conn=True)
                return None
            size_token = line[:-2].split(b";", 1)[0].strip()
            if not size_token or not all(b in _HEX_DIGITS for b in size_token):
                self._send_json(400, {"error": "invalid_chunked_encoding"}, close_conn=True)
                return None
            chunk_size = int(size_token, 16)
            if chunk_size == 0:
                for _ in range(_MAX_TRAILER_LINES + 1):
                    trailer = self.rfile.readline(_MAX_CHUNK_LINE_BYTES + 1)
                    if (
                        not trailer
                        or len(trailer) > _MAX_CHUNK_LINE_BYTES
                        or not trailer.endswith(b"\r\n")
                    ):
                        self._send_json(400, {"error": "invalid_chunked_encoding"}, close_conn=True)
                        return None
                    if trailer == b"\r\n":
                        return b"".join(out)
                self._send_json(400, {"error": "invalid_chunked_encoding"}, close_conn=True)
                return None

            if total + chunk_size > self.server_ref.max_request_bytes:
                self._send_json(413, {"error": "payload_too_large"}, close_conn=True)
                return None

            chunk_data = self._read_exact(chunk_size)
            if chunk_data is None:
                self._send_json(400, {"error": "invalid_chunked_encoding"}, close_conn=True)
                return None
            crlf = self._read_exact(2)
            if crlf != b"\r\n":
                self._send_json(400, {"error": "invalid_chunked_encoding"}, close_conn=True)
                return None
            out.append(chunk_data)
            total += chunk_size

    def _drain_unread_before_close(self, max_bytes: int = 65536) -> None:
        """Drain unread request bytes before close to avoid Winsock TCP RST."""
        conn = self.connection
        prev_timeout: float | None = None
        try:
            prev_timeout = conn.gettimeout()
            conn.settimeout(0.05)
            remaining = max_bytes
            while remaining > 0:
                readable, _, _ = select.select([conn], [], [], 0.02)
                if not readable:
                    break
                chunk = conn.recv(min(remaining, 16384))
                if not chunk:
                    break
                remaining -= len(chunk)
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_WR)
        except (OSError, ValueError):
            pass
        finally:
            if prev_timeout is not None:
                with contextlib.suppress(OSError):
                    conn.settimeout(prev_timeout)

    def _read_request_body(self) -> bytes | None:
        te_raw = self.headers.get("Transfer-Encoding")
        if te_raw is not None:
            encodings = [t.strip().lower() for t in te_raw.split(",") if t.strip()]
            if "chunked" in encodings:
                return self._read_chunked_body()
            self._send_json(400, {"error": "unsupported_transfer_encoding"}, close_conn=True)
            self._drain_unread_before_close()
            return None

        raw_len = self.headers.get("Content-Length", "0") or "0"
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(400, {"error": "invalid_content_length"}, close_conn=True)
            self._drain_unread_before_close()
            return None
        if length < 0:
            self._send_json(400, {"error": "invalid_content_length"}, close_conn=True)
            self._drain_unread_before_close()
            return None
        if length > self.server_ref.max_request_bytes:
            self._send_json(413, {"error": "payload_too_large"}, close_conn=True)
            self._drain_unread_before_close(min(length, 65536))
            return None
        return self.rfile.read(length) if length > 0 else b""
