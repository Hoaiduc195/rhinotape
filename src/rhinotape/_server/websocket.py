"""Handle WebSocket upgrades, frame recording and replay."""

from __future__ import annotations

import contextlib
import io
import os
import select
import socket
import ssl
import struct
import threading
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from rhinotape._server.http_base import _HOP_BY_HOP_REQ_HEADERS, _extract_path_and_query, _HTTPBase
from rhinotape.cassette import MAX_CASSETTE_BYTES
from rhinotape.models import CorruptCassetteError
from rhinotape.scrubbing import scrub_headers
from rhinotape.websocket_tape import (
    WSCassette,
    WSFrame,
    _decode_raw_ws_payload,
    _encode_ws_outbound_frame,
    _normalize_ws_compare_key,
    _scrub_ws_payload,
    compute_ws_accept_key,
    encode_ws_wire_frame,
    read_ws_wire_frame,
)


class _PrefixedBinaryReader:
    """Expose pre-drained buffered bytes followed by an unbuffered socket stream."""

    def __init__(self, prefix: bytes, raw: Any) -> None:
        self._buf = prefix
        self._pos = 0
        self._raw = raw

    def has_buffered(self) -> bool:
        return self._pos < len(self._buf)

    def read(self, n: int = -1) -> bytes:
        if n == 0:
            return b""
        if self._pos < len(self._buf):
            if n < 0:
                chunk = self._buf[self._pos :]
                self._buf = b""
                self._pos = 0
                return chunk
            end = min(len(self._buf), self._pos + n)
            chunk = self._buf[self._pos : end]
            self._pos = end
            if self._pos >= len(self._buf):
                self._buf = b""
                self._pos = 0
            return chunk
        data = self._raw.read(n)
        return data if data is not None else b""


def _open_ws_client_reader(rfile: Any, sock: Any) -> tuple[Any, Callable[[], bool], Any]:
    """Drain excess bytes from `rfile` and switch client WS reads to unbuffered I/O."""
    if not isinstance(rfile, io.BufferedReader) or not hasattr(sock, "makefile"):
        return rfile, lambda: False, None
    chunks: list[bytes] = []
    orig_timeout = sock.gettimeout() if hasattr(sock, "gettimeout") else None
    try:
        sock.settimeout(0.0)
        while True:
            try:
                chunk = rfile.read1(65536)
            except (BlockingIOError, ssl.SSLWantReadError):
                break
            if not chunk:
                break
            chunks.append(chunk)
    except OSError:
        return rfile, lambda: False, None
    finally:
        with contextlib.suppress(OSError):
            sock.settimeout(orig_timeout)
    raw_client = sock.makefile("rb", buffering=0)
    reader = _PrefixedBinaryReader(b"".join(chunks), raw_client)
    return reader, reader.has_buffered, raw_client


class _WebSocket(_HTTPBase):
    def _handle_websocket_upgrade(self) -> None:
        self.close_connection = True
        sec_key = self.headers.get("Sec-WebSocket-Key")
        if not sec_key or not sec_key.strip():
            self._send_json(400, {"error": "missing_sec_websocket_key"}, close_conn=True)
            return

        with self.server_ref._lock:
            ws_cas = self.server_ref._ws_cassette
            ws_path = self.server_ref._active_ws_path
            is_rec = self.server_ref._is_recording
            is_rep = self.server_ref._is_replaying

        if is_rep and ws_cas is not None and ws_cas.frames:
            accept = compute_ws_accept_key(sec_key)
            self.send_response(101, "Switching Protocols")
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", accept)
            self.end_headers()
            self.wfile.flush()

            frames = list(ws_cas.frames)
            cursor = 0
            ignore_tuple = tuple(self.server_ref.ignore_fields)
            try:
                while cursor < len(frames) and frames[cursor].direction == "recv":
                    out_payload = _encode_ws_outbound_frame(frames[cursor])
                    if isinstance(out_payload, str):
                        wire = encode_ws_wire_frame(0x1, out_payload.encode("utf-8"))
                    else:
                        wire = encode_ws_wire_frame(0x2, out_payload)
                    self.wfile.write(wire)
                    self.wfile.flush()
                    cursor += 1

                while cursor < len(frames) and not self.server_ref._stop_event.is_set():
                    parsed = read_ws_wire_frame(
                        self.rfile, max_bytes=self.server_ref.max_request_bytes
                    )
                    if parsed is None:
                        break
                    opcode, payload_bytes = parsed
                    if opcode == 0x8:
                        self.wfile.write(encode_ws_wire_frame(0x8, payload_bytes[:2]))
                        self.wfile.flush()
                        return
                    if opcode == 0x9:
                        self.wfile.write(encode_ws_wire_frame(0xA, payload_bytes))
                        self.wfile.flush()
                        continue
                    if opcode not in {0x1, 0x2}:
                        continue

                    raw_msg: str | bytes = (
                        payload_bytes.decode("utf-8", errors="replace")
                        if opcode == 0x1
                        else payload_bytes
                    )
                    inc_op, inc_val, _ = _decode_raw_ws_payload(raw_msg)
                    cleaned_inc = _scrub_ws_payload(
                        inc_val, self.server_ref._compiled_redact_patterns
                    )
                    exp_frame = frames[cursor]
                    inc_key = _normalize_ws_compare_key(
                        inc_op, cleaned_inc, ignore_fields=ignore_tuple
                    )
                    exp_key = _normalize_ws_compare_key(
                        exp_frame.opcode, exp_frame.payload, ignore_fields=ignore_tuple
                    )
                    if exp_frame.direction != "send" or inc_key != exp_key:
                        with self.server_ref._lock:
                            self.server_ref._unmatched_count += 1
                        close_payload = struct.pack("!H", 1008) + b"unmatched_ws_frame"
                        self.wfile.write(encode_ws_wire_frame(0x8, close_payload))
                        self.wfile.flush()
                        return

                    cursor += 1
                    with self.server_ref._lock:
                        self.server_ref._served_count += 1
                    while cursor < len(frames) and frames[cursor].direction == "recv":
                        resp_f = frames[cursor]
                        delay_s = (
                            (resp_f.delay_ms * self.server_ref.replay_latency_scale) / 1000.0
                            if self.server_ref.replay_latency_scale > 0.0 and resp_f.delay_ms > 0.0
                            else 0.0
                        )
                        if delay_s > 0.0 and self.server_ref._stop_event.wait(timeout=delay_s):
                            return
                        out_payload = _encode_ws_outbound_frame(resp_f)
                        wire = (
                            encode_ws_wire_frame(0x1, out_payload.encode("utf-8"))
                            if isinstance(out_payload, str)
                            else encode_ws_wire_frame(0x2, out_payload)
                        )
                        self.wfile.write(wire)
                        self.wfile.flush()
                        cursor += 1

                self.wfile.write(encode_ws_wire_frame(0x8, struct.pack("!H", 1000)))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return

        if not is_rec:
            self._send_json(404, {"error": "unmatched_websocket_session"}, close_conn=True)
            return

        req_path, _ = _extract_path_and_query(self.path)
        resolved_up, _, forbidden = self.server_ref._resolve_request_upstream(
            req_path, self.headers.get("X-Tape-Upstream")
        )
        if forbidden:
            self._send_json(403, {"error": "forbidden_upstream"}, close_conn=True)
            return
        if resolved_up is None:
            self._send_json(502, {"error": "upstream_not_configured"}, close_conn=True)
            return

        up_http_url = self.server_ref._build_upstream_target_url(
            self.path, upstream_base=resolved_up
        )
        up_parts = urlsplit(up_http_url)
        use_tls = up_parts.scheme.lower() in {"wss", "https"}
        ws_scheme = "wss" if use_tls else "ws"
        up_host = up_parts.hostname or "127.0.0.1"
        up_port = up_parts.port or (443 if use_tls else 80)
        up_req_target = (
            f"{up_parts.path or '/'}?{up_parts.query}" if up_parts.query else (up_parts.path or "/")
        )
        up_ws_url = urlunsplit(
            (ws_scheme, up_parts.netloc, up_parts.path or "/", up_parts.query, "")
        )

        up_key = os.urandom(16)
        import base64 as _b64

        up_sec_key = _b64.b64encode(up_key).decode("ascii")
        raw_sock: socket.socket | None = None
        up_rfile: Any = None
        raw_client_rfile: Any = None
        recorded_frames: list[WSFrame] = []
        ws_handshake_ok = False
        cur_ws_thread = threading.current_thread()
        with self.server_ref._conns_lock:
            self.server_ref._active_ws_threads.add(cur_ws_thread)
        try:
            raw_sock = socket.create_connection(
                (up_host, up_port), timeout=self.server_ref.request_timeout
            )
            raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if use_tls:
                ctx = ssl.create_default_context()
                raw_sock = ctx.wrap_socket(raw_sock, server_hostname=up_host)

            req_lines = [
                f"GET {up_req_target} HTTP/1.1",
                f"Host: {up_parts.netloc}",
                "Upgrade: websocket",
                "Connection: Upgrade",
                f"Sec-WebSocket-Key: {up_sec_key}",
                "Sec-WebSocket-Version: 13",
            ]
            for hk, hv in self.headers.items():
                low = hk.lower()
                if low in _HOP_BY_HOP_REQ_HEADERS or (
                    low.startswith("sec-websocket-") and low != "sec-websocket-protocol"
                ):
                    continue
                if "\r" not in hv and "\n" not in hv:
                    req_lines.append(f"{hk}: {hv}")
            raw_sock.sendall(("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8"))

            up_rfile = raw_sock.makefile("rb", buffering=0)
            status_line = up_rfile.readline(8192).decode("latin-1", errors="replace")
            if " 101 " not in status_line:
                self._send_json(
                    502,
                    {
                        "error": "upstream_ws_handshake_failed",
                        "detail": status_line.strip(),
                    },
                    close_conn=True,
                )
                return
            negotiated_ws_proto: str | None = None
            while True:
                hline = up_rfile.readline(8192)
                if not hline or hline in {b"\r\n", b"\n"}:
                    break
                if b":" in hline:
                    hname, hval = hline.split(b":", 1)
                    if hname.strip().lower() == b"sec-websocket-protocol":
                        cleaned = hval.decode("latin-1", errors="replace").strip()
                        if cleaned and "\r" not in cleaned and "\n" not in cleaned:
                            negotiated_ws_proto = cleaned

            accept = compute_ws_accept_key(sec_key)
            self.send_response(101, "Switching Protocols")
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", accept)
            if negotiated_ws_proto is not None:
                self.send_header("Sec-WebSocket-Protocol", negotiated_ws_proto)
            self.end_headers()
            self.wfile.flush()
            ws_handshake_ok = True

            last_tick = time.perf_counter()
            client_sock = self.connection
            client_rfile, client_has_buffered, raw_client_rfile = _open_ws_client_reader(
                self.rfile, client_sock
            )

            while not self.server_ref._stop_event.is_set():
                readable: list[Any] = []
                if client_has_buffered() or (
                    isinstance(client_sock, ssl.SSLSocket) and client_sock.pending() > 0
                ):
                    readable.append(client_sock)
                if isinstance(raw_sock, ssl.SSLSocket) and raw_sock.pending() > 0:
                    readable.append(raw_sock)
                if not readable:
                    readable, _, _ = select.select([client_sock, raw_sock], [], [], 0.05)
                if not readable:
                    continue
                if client_sock in readable:
                    c_frame = read_ws_wire_frame(
                        client_rfile, max_bytes=self.server_ref.max_request_bytes
                    )
                    if c_frame is None:
                        break
                    c_op, c_payload = c_frame
                    raw_sock.sendall(encode_ws_wire_frame(c_op, c_payload, mask_key=os.urandom(4)))
                    if c_op == 0x8:
                        break
                    if c_op in {0x1, 0x2}:
                        now = time.perf_counter()
                        delay_ms = (now - last_tick) * 1000.0
                        last_tick = now
                        raw_c: str | bytes = (
                            c_payload.decode("utf-8", errors="replace")
                            if c_op == 0x1
                            else c_payload
                        )
                        f_op, f_val, f_ev = _decode_raw_ws_payload(raw_c)
                        recorded_frames.append(
                            WSFrame(
                                direction="send",
                                opcode=f_op,
                                payload=_scrub_ws_payload(
                                    f_val, self.server_ref._compiled_redact_patterns
                                ),
                                delay_ms=delay_ms,
                                event_type=f_ev,
                            )
                        )
                if raw_sock in readable:
                    u_frame = read_ws_wire_frame(up_rfile, max_bytes=MAX_CASSETTE_BYTES)
                    if u_frame is None:
                        break
                    u_op, u_payload = u_frame
                    self.wfile.write(encode_ws_wire_frame(u_op, u_payload))
                    self.wfile.flush()
                    if u_op == 0x8:
                        break
                    if u_op in {0x1, 0x2}:
                        now = time.perf_counter()
                        delay_ms = (now - last_tick) * 1000.0
                        last_tick = now
                        raw_u: str | bytes = (
                            u_payload.decode("utf-8", errors="replace")
                            if u_op == 0x1
                            else u_payload
                        )
                        f_op, f_val, f_ev = _decode_raw_ws_payload(raw_u)
                        recorded_frames.append(
                            WSFrame(
                                direction="recv",
                                opcode=f_op,
                                payload=_scrub_ws_payload(
                                    f_val, self.server_ref._compiled_redact_patterns
                                ),
                                delay_ms=delay_ms,
                                event_type=f_ev,
                            )
                        )

        except (OSError, CorruptCassetteError):
            pass
        finally:
            for handle in (up_rfile, raw_client_rfile, raw_sock):
                if handle is not None:
                    with contextlib.suppress(OSError):
                        handle.close()
            if ws_handshake_ok:
                dest_ws_path = ws_path or (self.server_ref.cassette_dir / "recorded.ws.tape.json")
                new_ws_cas = WSCassette(
                    path=dest_ws_path,
                    url=up_ws_url,
                    headers=scrub_headers(
                        self.headers.items(),
                        compiled=self.server_ref._compiled_sensitive_headers,
                    ),
                    frames=recorded_frames,
                )
                with self.server_ref._lock:
                    self.server_ref._ws_cassette = new_ws_cas
                    self.server_ref._active_ws_path = dest_ws_path
                    self.server_ref._served_count += 1
                if self.server_ref.auto_save:
                    with contextlib.suppress(OSError):
                        with self.server_ref._save_lock:
                            new_ws_cas.save(encryption_key=self.server_ref.encryption_key)
            with self.server_ref._conns_lock:
                self.server_ref._active_ws_threads.discard(cur_ws_thread)
