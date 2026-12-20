"""Resolve upstream routes and match requests to recorded interactions."""

from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit

import httpx

from rhinotape._server.http_base import _extract_path_and_query
from rhinotape._server.state import _ReplayState
from rhinotape.models import Interaction
from rhinotape.scrubbing import (
    decode_body_with_encoding,
    fingerprint_request,
    redact_body,
    scrub_url,
)


class _BorrowedSyncTransport(httpx.BaseTransport):
    """Delegates to a caller-owned httpx.BaseTransport without closing it on Client.close()."""

    def __init__(self, inner: httpx.BaseTransport) -> None:
        self._inner = inner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._inner.handle_request(request)

    def close(self) -> None:
        pass


class _ReplayRouting(_ReplayState):
    def _resolve_route_target(self, req_path: str) -> tuple[str | None, str]:
        for prefix, upstream in self._sorted_routes:
            if req_path == prefix:
                return upstream, "/"
            if req_path.startswith(f"{prefix}/"):
                return upstream, req_path[len(prefix) :]
        return self.upstream_url, req_path

    def _resolve_request_upstream(
        self,
        req_path: str,
        header_upstream: str | None = None,
    ) -> tuple[str | None, str, bool]:
        """Resolve (upstream_url, effective_path, forbidden) for an incoming request."""
        if header_upstream is not None:
            if not self.allow_header_upstream:
                return None, req_path, True
            cleaned = header_upstream.strip().rstrip("/")
            parts = urlsplit(cleaned)
            host = (parts.hostname or "").lower()
            if (
                parts.scheme.lower() not in {"http", "https", "ws", "wss"}
                or not parts.netloc
                or host not in self.allowed_upstream_hosts
            ):
                return None, req_path, True
            _routed_up, stripped_path = self._resolve_route_target(req_path)
            return cleaned, stripped_path, False
        upstream, stripped_path = self._resolve_route_target(req_path)
        return upstream, stripped_path, False

    def _join_upstream_path(self, req_path: str, upstream_base: str | None = None) -> str:
        target_base = self.upstream_url if upstream_base is None else upstream_base
        if not target_base:
            return req_path
        base_path = urlsplit(target_base).path.rstrip("/")
        if not base_path or req_path == base_path or req_path.startswith(f"{base_path}/"):
            return req_path
        return f"{base_path}{req_path}"

    def _build_scrubbed_synthetic_url(
        self, raw_target: str, *, header_upstream: str | None = None
    ) -> str:
        req_path, req_query = _extract_path_and_query(raw_target)
        resolved_upstream, stripped_path, forbidden = self._resolve_request_upstream(
            req_path, header_upstream
        )
        if forbidden:
            resolved_upstream, stripped_path = self._resolve_route_target(req_path)
        effective_path = self._join_upstream_path(stripped_path, resolved_upstream)
        if resolved_upstream:
            up_parts = urlsplit(resolved_upstream)
            scheme = up_parts.scheme or "http"
            netloc = up_parts.netloc or "localhost"
        else:
            scheme = "http"
            netloc = "localhost"
        raw_synthetic = urlunsplit((scheme, netloc, effective_path, req_query, ""))
        return scrub_url(
            raw_synthetic,
            self.extra_sensitive_query_params,
            redact_url_patterns=self._compiled_url_patterns,
        )

    def _compute_request_fp(
        self,
        method: str,
        path: str,
        body_bytes: bytes,
        headers: dict[str, str] | None = None,
        *,
        header_upstream: str | None = None,
    ) -> str:
        decoded_body, body_enc = decode_body_with_encoding(body_bytes)
        if self._has_body_redaction and body_enc not in {"base64", "empty"}:
            decoded_body = redact_body(
                decoded_body,
                redact_fields=self.redact_fields,
                redact_patterns=self._compiled_redact_patterns,
            )
        if self._needs_url_scrub_for_fp:
            synthetic_url = self._build_scrubbed_synthetic_url(
                path, header_upstream=header_upstream
            )
        else:
            req_path, _req_query = _extract_path_and_query(path)
            resolved_upstream, stripped_path, forbidden = self._resolve_request_upstream(
                req_path, header_upstream
            )
            if forbidden:
                resolved_upstream, stripped_path = self._resolve_route_target(req_path)
            effective_path = self._join_upstream_path(stripped_path, resolved_upstream)
            synthetic_url = f"http://localhost{effective_path}"
        with self._fp_lock:
            return fingerprint_request(
                method,
                synthetic_url,
                decoded_body,
                headers=headers,
                ignore_fields=self.ignore_fields,
                ignore_query_params=self.ignore_query_params,
                ignore_json_array_order=self.ignore_json_array_order,
                match_on=self.match_on,
                match_headers=self.match_headers,
                _body_memo=self._req_fp_memo,
            )

    def _match_fork(
        self,
        method: str,
        path: str,
        body_bytes: bytes,
        headers: dict[str, str] | None = None,
        *,
        header_upstream: str | None = None,
    ) -> tuple[str, Interaction | None]:
        fp = self._compute_request_fp(
            method, path, body_bytes, headers=headers, header_upstream=header_upstream
        )
        with self._lock:
            if self.fork_at is None:
                return "not_forked", None
            if len(self._fork_replayed_prefix) >= self.fork_at:
                return "proxy", None
            q = self._queues.get(fp)
            if not q:
                self._unmatched_count += 1
                return "unmatched", None
            orig_idx, inter = q.popleft()
            self._consumed_indices.add(orig_idx)
            self._served_count += 1
            self._observed_interactions.append(inter)
            self._fork_replayed_prefix.append(inter)
            reached = len(self._fork_replayed_prefix) >= self.fork_at
            if reached or not self._fork_in_place:
                self._dirty = True
            if reached:
                self._is_replaying = False
            return "replay", inter

    def _match(
        self,
        method: str,
        path: str,
        body_bytes: bytes,
        headers: dict[str, str] | None = None,
        *,
        count_unmatched: bool = True,
        header_upstream: str | None = None,
    ) -> Interaction | None:
        fp = self._compute_request_fp(
            method, path, body_bytes, headers=headers, header_upstream=header_upstream
        )
        with self._lock:
            q = self._queues.get(fp)
            if not q:
                if count_unmatched:
                    self._unmatched_count += 1
                return None
            repeat_allowed = self.allow_playback_repeats and self.fork_at is None
            orig_idx, inter = q[0] if (repeat_allowed and len(q) == 1) else q.popleft()
            self._consumed_indices.add(orig_idx)
            self._served_count += 1
            self._observed_interactions.append(inter)
            if self.fork_at is not None:
                self._fork_replayed_prefix.append(inter)
                reached = len(self._fork_replayed_prefix) >= self.fork_at
                if reached or not self._fork_in_place:
                    self._dirty = True
                if reached:
                    self._is_replaying = False
            return inter

    def _get_upstream_client(self) -> httpx.Client:
        with self._lock:
            if self._http_client is None:
                transport = (
                    _BorrowedSyncTransport(self.upstream_transport)
                    if self.upstream_transport is not None
                    else None
                )
                self._http_client = httpx.Client(
                    transport=transport,
                    timeout=self.request_timeout,
                    follow_redirects=True,
                )
            return self._http_client

    def _build_upstream_target_url(
        self, raw_target: str, *, upstream_base: str | None = None
    ) -> str:
        req_path, req_query = _extract_path_and_query(raw_target)
        routed_base, stripped_path = self._resolve_route_target(req_path)
        eff_base = upstream_base if upstream_base is not None else routed_base
        assert eff_base is not None
        up_parts = urlsplit(eff_base)
        joined_path = self._join_upstream_path(stripped_path, eff_base)
        http_scheme = {"ws": "http", "wss": "https"}.get(up_parts.scheme.lower(), up_parts.scheme)
        return urlunsplit((http_scheme, up_parts.netloc, joined_path, req_query, ""))
