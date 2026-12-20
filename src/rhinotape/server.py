"""Local HTTP replay & reverse-proxy server with polyglot control plane for any HTTP client."""

from __future__ import annotations

import contextlib
import http.server
import socket
import threading
from typing import Any

from rhinotape._server.controls import _LiveControls
from rhinotape._server.handler import _ReplayHandler
from rhinotape._server.http_base import _extract_path_and_query as _extract_path_and_query
from rhinotape._server.recording import _Recording
from rhinotape._server.routing import _ReplayRouting
from rhinotape._server.state import AUTO_PROVIDER_ROUTES as AUTO_PROVIDER_ROUTES
from rhinotape._server.status import _ReplayStatus


class _KeepAliveThreadingHTTPServer(http.server.ThreadingHTTPServer):
    """ThreadingHTTPServer with HTTP/1.1 daemon worker threads for instant shutdown."""

    daemon_threads = True
    block_on_close = False


class TapeReplayServer(_ReplayRouting, _Recording, _ReplayStatus, _LiveControls):
    """Thread-safe local HTTP reverse-proxy & replay server with `/__tape__/*` control plane.

    Matches incoming requests by ``(method, path, body)`` by default so SDKs in Python,
    Node/TypeScript, Go, Rust, Java, Ruby, or browsers pointed at ``http://127.0.0.1:<port>``
    transparently record and replay cassettes offline.
    """

    def _make_handler_cls(self) -> type[http.server.BaseHTTPRequestHandler]:
        class _Handler(_ReplayHandler):
            server_ref = self

        return _Handler

    @property
    def port(self) -> int:
        if self._httpd is None:
            return self.requested_port
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}"

    def start(self) -> TapeReplayServer:
        if self._httpd is not None:
            return self
        self._stop_event.clear()
        self._httpd = _KeepAliveThreadingHTTPServer(
            (self.host, self.requested_port), self._make_handler_cls()
        )
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        with self._events_cond:
            self._events_cond.notify_all()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        with self._conns_lock:
            stale_conns = list(self._active_conns)
            self._active_conns.clear()
            ws_threads = list(self._active_ws_threads)
        for conn in stale_conns:
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                conn.close()
        cur_thread = threading.current_thread()
        for ws_thread in ws_threads:
            if ws_thread is not cur_thread:
                ws_thread.join(timeout=2.0)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._lock:
            client = self._http_client
            self._http_client = None
            should_save = (
                self.auto_save
                and self._active_cassette_path is not None
                and (self._dirty or (self.fork_at == 0 and not self._fork_in_place))
            )
        if client is not None:
            client.close()
        if should_save:
            self.save_cassette()

    def __enter__(self) -> TapeReplayServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.stop()
