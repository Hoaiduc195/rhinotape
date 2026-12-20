"""Initialize server state and build replay queues before committing a new source."""

from __future__ import annotations

import copy
import http.server
import math
import os
import random
import re
import socket
import threading
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from rhinotape.cassette import (
    Cassette,
    _CanonicalJsonMemo,
    _validate_fork_at,
    _validate_fork_output_path,
    iter_cassette_files,
)
from rhinotape.models import (
    CorruptCassetteError,
    Interaction,
    RecordedResponse,
    TapeMode,
)
from rhinotape.pricing import ModelPrice
from rhinotape.scrubbing import (
    compile_patterns,
    compile_sensitive_headers,
    fingerprint_request,
    resolve_pii_patterns,
    scrub_headers,
    scrub_url,
    validate_match_on,
)
from rhinotape.websocket_tape import (
    WSCassette,
    is_ws_cassette_path,
)

AUTO_PROVIDER_ROUTES: dict[str, str] = {
    "/openai": "https://api.openai.com",
    "/anthropic": "https://api.anthropic.com",
    "/gemini": "https://generativelanguage.googleapis.com",
    "/cohere": "https://api.cohere.com",
    "/ollama": "http://127.0.0.1:11434",
}
_MAX_EVENT_HISTORY = 200


def _default_chaos_state() -> dict[str, Any]:
    return {
        "enabled": False,
        "fail_status": None,
        "fail_rate": 1.0,
        "seed": None,
        "extra_latency_ms": 0.0,
        "corrupt_json": False,
        "truncate_stream_chunks": None,
    }


class _ReplayState:
    def __init__(
        self,
        source: str | Path | Cassette | WSCassette,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        mode: TapeMode | str = TapeMode.REPLAY,
        upstream_url: str | None = None,
        upstream_transport: httpx.BaseTransport | None = None,
        routes: Mapping[str, str] | None = None,
        allow_header_upstream: bool = False,
        allowed_upstream_hosts: Iterable[str] = (),
        admin_token: str | None = None,
        allow_playback_repeats: bool = True,
        ignore_fields: Iterable[str] = (),
        ignore_query_params: Iterable[str] = (),
        ignore_json_array_order: Iterable[str] = (),
        match_on: Iterable[str] = ("method", "path", "body"),
        match_headers: Iterable[str] = (),
        extra_sensitive_headers: Iterable[str] = (),
        extra_sensitive_query_params: Iterable[str] = (),
        redact_fields: Iterable[str] = (),
        redact_patterns: Iterable[str | re.Pattern[str]] = (),
        redact_pii: bool | str | Iterable[str] = False,
        redact_url_patterns: Iterable[str | re.Pattern[str]] = (),
        custom_pricing: dict[str, ModelPrice] | None = None,
        enable_cors: bool = False,
        enable_ui: bool = False,
        cassette_dir: str | Path | None = None,
        auto_save: bool = True,
        fork_at: int | None = None,
        fork_output: str | Path | None = None,
        encryption_key: str | bytes | None = None,
        replay_latency_scale: float = 0.0,
        max_request_bytes: int = 10 * 1024 * 1024,
        request_timeout: float = 30.0,
        ws_source: str | Path | WSCassette | None = None,
    ) -> None:
        coerced_mode = TapeMode.coerce(mode)
        if coerced_mode is TapeMode.NONE:
            raise ValueError(
                "TapeReplayServer does not support mode='none'; "
                "expected replay, once, record, or new_episodes."
            )
        if (
            isinstance(replay_latency_scale, bool)
            or not math.isfinite(replay_latency_scale)
            or replay_latency_scale < 0.0
        ):
            raise ValueError("replay_latency_scale must be a finite number >= 0.0")
        if (
            isinstance(max_request_bytes, bool)
            or not isinstance(max_request_bytes, int)
            or max_request_bytes < 0
        ):
            raise ValueError("max_request_bytes must be an integer >= 0")
        if (
            isinstance(request_timeout, bool)
            or not math.isfinite(request_timeout)
            or request_timeout <= 0.0
        ):
            raise ValueError("request_timeout must be a finite number > 0.0")

        cleaned_upstream: str | None = None
        if upstream_url is not None:
            cleaned_upstream = upstream_url.strip().rstrip("/")
            up_parts = urlsplit(cleaned_upstream)
            if up_parts.scheme.lower() not in {"http", "https", "ws", "wss"} or not up_parts.netloc:
                raise ValueError(
                    f"Invalid upstream_url {upstream_url!r}: expected http(s):// or ws(s)://host[:port]"
                )

        normalized_routes: dict[str, str] = {}
        if routes is not None:
            for raw_prefix, raw_target in routes.items():
                cleaned_prefix = "/" + raw_prefix.strip().strip("/")
                if cleaned_prefix == "/" or not cleaned_prefix[1:]:
                    raise ValueError(f"Invalid route prefix {raw_prefix!r}: must be non-empty")
                cleaned_target = raw_target.strip().rstrip("/")
                r_parts = urlsplit(cleaned_target)
                if (
                    r_parts.scheme.lower() not in {"http", "https", "ws", "wss"}
                    or not r_parts.netloc
                ):
                    raise ValueError(
                        f"Invalid route upstream {raw_target!r} for {raw_prefix!r}: "
                        "expected http(s):// or ws(s)://host[:port]"
                    )
                normalized_routes[cleaned_prefix] = cleaned_target

        if admin_token is not None and not admin_token:
            raise ValueError("admin_token must not be empty when explicitly provided.")
        resolved_admin_token: str | None = (
            admin_token
            if admin_token is not None
            else (os.environ.get("RHINOTAPE_ADMIN_TOKEN", "") or None)
        )

        if fork_output is not None and fork_at is None:
            raise ValueError("fork_output requires fork_at to be set")
        checked_fork_at: int | None = None
        if fork_at is not None:
            checked_fork_at = _validate_fork_at(fork_at)
            if coerced_mode is TapeMode.REPLAY:
                raise ValueError(
                    "fork_at cannot be used with mode='replay'; "
                    "expected 'once', 'record', or 'new_episodes'."
                )
            if cleaned_upstream is None and not normalized_routes:
                raise ValueError("upstream_url or routes is required when fork_at is set")
        checked_fork_output = (
            _validate_fork_output_path(fork_output) if fork_output is not None else None
        )

        self.host = host
        self.requested_port = port
        self.mode: TapeMode = coerced_mode
        self.fork_at: int | None = checked_fork_at
        self.fork_output: Path | None = checked_fork_output
        self.encryption_key = encryption_key
        self.upstream_url = cleaned_upstream
        self.upstream_transport = upstream_transport
        self.routes: dict[str, str] = normalized_routes
        self._sorted_routes: list[tuple[str, str]] = sorted(
            normalized_routes.items(), key=lambda kv: len(kv[0]), reverse=True
        )
        self.allow_header_upstream = bool(allow_header_upstream)
        self.allowed_upstream_hosts: frozenset[str] = frozenset(
            h.strip().lower() for h in allowed_upstream_hosts if h.strip()
        )
        self.admin_token: str | None = resolved_admin_token
        self.allow_playback_repeats = allow_playback_repeats
        self.ignore_fields = tuple(ignore_fields)
        self.ignore_query_params = tuple(ignore_query_params)
        self.ignore_json_array_order = tuple(ignore_json_array_order)
        self.match_on = validate_match_on(match_on)
        self.match_headers = tuple(h.lower().strip() for h in match_headers if h.strip())
        self._needs_headers_for_fp = ("headers" in self.match_on) or bool(self.match_headers)
        self.extra_sensitive_headers = tuple(extra_sensitive_headers)
        self._compiled_sensitive_headers = compile_sensitive_headers(self.extra_sensitive_headers)
        self.extra_sensitive_query_params = tuple(extra_sensitive_query_params)
        self.redact_fields = tuple(f.strip() for f in redact_fields if f.strip())
        self.redact_patterns = tuple(redact_patterns)
        self.redact_pii = redact_pii
        self.redact_url_patterns = tuple(redact_url_patterns)
        self._compiled_url_patterns = compile_patterns(self.redact_url_patterns)
        self._needs_url_scrub_for_fp = (
            ("url" in self.match_on)
            or ("query" in self.match_on)
            or ("host" in self.match_on)
            or bool(self._compiled_url_patterns)
        )
        self._compiled_redact_patterns = (
            *compile_patterns(self.redact_patterns),
            *resolve_pii_patterns(redact_pii),
        )
        self._has_body_redaction = bool(self.redact_fields or self._compiled_redact_patterns)
        self.custom_pricing = custom_pricing
        self.enable_cors = bool(enable_cors)
        self.enable_ui = bool(enable_ui)
        self.auto_save = bool(auto_save)
        self.replay_latency_scale = float(replay_latency_scale)
        self.max_request_bytes = max_request_bytes
        self.request_timeout = float(request_timeout)

        if cassette_dir is not None:
            self.cassette_dir = Path(cassette_dir).resolve()
        elif isinstance(source, (Cassette, WSCassette)):
            self.cassette_dir = source.path.parent.resolve()
        else:
            src_path = Path(source)
            self.cassette_dir = (
                src_path.resolve() if src_path.is_dir() else src_path.parent.resolve()
            )

        self._lock = threading.Lock()
        self._fp_lock = threading.Lock()
        self._req_fp_memo = _CanonicalJsonMemo()
        self._active_load_memo: _CanonicalJsonMemo | None = None
        self._save_lock = threading.Lock()
        self._conns_lock = threading.Lock()
        self._active_conns: set[socket.socket] = set()
        self._active_ws_threads: set[threading.Thread] = set()
        self._ws_cassette: WSCassette | None = None
        self._active_ws_path: Path | None = None
        self._queues: dict[str, deque[tuple[int, Interaction]]] = defaultdict(deque)
        self._initial_interactions: list[Interaction] = []
        self._initial_fps: list[str] = []
        self._encoded_resp_cache: dict[int, tuple[RecordedResponse, bytes]] = {}
        self._recording_source_indices: range | None = None
        self._existing_metadata: dict[str, Any] = {}
        self._recorded: list[Interaction] = []
        self._observed_interactions: list[Interaction] = []
        self._consumed_indices: set[int] = set()
        self._fork_source_ref = ""
        self._fork_source_prefix: list[Interaction] = []
        self._fork_source_fps: list[str] = []
        self._fork_source_metadata: dict[str, Any] = {}
        self._fork_replayed_prefix: list[Interaction] = []
        self._fork_in_place = False
        self._active_cassette_path: Path | None = None
        self._is_replaying = True
        self._is_recording = False
        self._dirty = False
        self._loaded_count = 0
        self._replay_source_loaded = False
        self._served_count = 0
        self._unmatched_count = 0
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._http_client: httpx.Client | None = None
        self._chaos: dict[str, Any] = _default_chaos_state()
        self._chaos_rng = random.Random()
        self._stop_event = threading.Event()
        self._events_cond = threading.Condition()
        self._event_history: deque[tuple[int, str, dict[str, Any] | tuple[Interaction, str]]] = (
            deque(maxlen=_MAX_EVENT_HISTORY)
        )
        self._next_event_seq = 1
        self._active_sse_subscribers = 0

        self._configure_source(source, self.mode, apply_fork=self.fork_at is not None)
        if ws_source is not None:
            self._configure_ws_source(ws_source, self.mode)

    def _configure_ws_source(
        self,
        ws_src: str | Path | WSCassette,
        mode: TapeMode,
    ) -> None:
        if isinstance(ws_src, WSCassette):
            with self._lock:
                self._ws_cassette = ws_src
                self._active_ws_path = ws_src.path.resolve()
                if mode is TapeMode.RECORD:
                    self._is_replaying = False
                    self._is_recording = True
                elif mode is TapeMode.ONCE and not ws_src.frames:
                    self._is_replaying = False
                    self._is_recording = True
                else:
                    self._is_replaying = True
                    self._is_recording = mode is TapeMode.NEW_EPISODES
                self._replay_source_loaded = self._is_replaying
            return

        p = Path(ws_src)
        resolved = p.resolve()
        loaded_ws: WSCassette | None = None
        if mode is TapeMode.REPLAY:
            if not p.is_file():
                raise FileNotFoundError(f"WebSocket cassette source not found: {p}")
            loaded_ws = WSCassette.load(p, encryption_key=self.encryption_key)
            is_rep, is_rec = True, False
        elif mode is TapeMode.RECORD:
            is_rep, is_rec = False, True
        elif mode is TapeMode.ONCE:
            if p.is_file():
                loaded_ws = WSCassette.load(p, encryption_key=self.encryption_key)
                is_rep, is_rec = True, False
            else:
                is_rep, is_rec = False, True
        else:  # NEW_EPISODES
            if p.is_file():
                loaded_ws = WSCassette.load(p, encryption_key=self.encryption_key)
            is_rep, is_rec = loaded_ws is not None, True

        with self._lock:
            self._ws_cassette = loaded_ws
            self._active_ws_path = resolved
            self._is_replaying = is_rep
            self._is_recording = is_rec
            self._replay_source_loaded = is_rep

    def _compute_interaction_fp(self, inter: Interaction) -> str:
        clean_inter_url = (
            scrub_url(
                inter.request.url,
                self.extra_sensitive_query_params,
                redact_url_patterns=self._compiled_url_patterns,
            )
            if self._needs_url_scrub_for_fp
            else inter.request.url
        )
        clean_inter_headers = (
            scrub_headers(inter.request.headers, compiled=self._compiled_sensitive_headers)
            if self._needs_headers_for_fp
            else None
        )
        return fingerprint_request(
            inter.request.method,
            clean_inter_url,
            inter.request.body,
            headers=clean_inter_headers,
            ignore_fields=self.ignore_fields,
            ignore_query_params=self.ignore_query_params,
            ignore_json_array_order=self.ignore_json_array_order,
            match_on=self.match_on,
            match_headers=self.match_headers,
            _body_memo=self._active_load_memo,
        )

    def _build_queues_locked(
        self,
        interactions: list[Interaction],
        fingerprints: list[str] | None = None,
    ) -> tuple[list[str], dict[str, deque[tuple[int, Interaction]]]]:
        if fingerprints is None or len(fingerprints) != len(interactions):
            self._active_load_memo = _CanonicalJsonMemo()
            try:
                fingerprints = [self._compute_interaction_fp(inter) for inter in interactions]
            finally:
                self._active_load_memo = None
        queues: dict[str, deque[tuple[int, Interaction]]] = defaultdict(deque)
        for idx, (fp, inter) in enumerate(zip(fingerprints, interactions, strict=True)):
            queues[fp].append((idx, inter))
        return fingerprints, queues

    def _configure_source(
        self,
        source: str | Path | Cassette | WSCassette,
        mode: TapeMode,
        *,
        apply_fork: bool = False,
    ) -> None:
        if isinstance(source, WSCassette) or (
            isinstance(source, (str, Path)) and is_ws_cassette_path(source)
        ):
            self._configure_ws_source(source, mode)
            return
        initial: list[Interaction] = []
        recording_source_indices: range | None = None
        existing_meta: dict[str, Any] = {}
        active_path: Path | None = None
        is_replaying = False
        is_recording = False
        fork_source_ref = ""
        fork_in_place = False

        if apply_fork and self.fork_at is not None:
            if isinstance(source, Cassette):
                src_interactions = list(source.interactions)
                existing_meta = copy.deepcopy(source.metadata)
                fork_source_ref = str(source.path)
                default_dest = source.path.resolve()
            else:
                p = Path(source)
                if p.is_file():
                    c = Cassette.load(p, encryption_key=self.encryption_key)
                    src_interactions = list(c.interactions)
                    existing_meta = copy.deepcopy(c.metadata)
                    fork_source_ref = str(p)
                    default_dest = p.resolve()
                elif p.is_dir():
                    files = iter_cassette_files(p)
                    if not files:
                        raise FileNotFoundError(f"Cassette source not found: {p}")
                    src_interactions = []
                    for file_path in files:
                        src_interactions.extend(
                            Cassette.load(
                                file_path, encryption_key=self.encryption_key
                            ).interactions
                        )
                    fork_source_ref = str(p)
                    default_dest = (p / "recorded.tape.json").resolve()
                else:
                    raise FileNotFoundError(f"Cassette source not found: {p}")
            _validate_fork_at(self.fork_at, max_len=len(src_interactions))
            initial = copy.deepcopy(src_interactions[: self.fork_at])
            active_path = (
                self.fork_output.resolve() if self.fork_output is not None else default_dest
            )
            fork_in_place = self.fork_output is None or active_path == default_dest
            is_replaying = self.fork_at > 0
            is_recording = True
        elif isinstance(source, Cassette):
            active_path = source.path.resolve()
            if mode is TapeMode.RECORD:
                is_replaying = False
                is_recording = True
            elif mode is TapeMode.ONCE:
                if source.interactions or active_path.is_file():
                    loaded = (
                        source
                        if source.interactions
                        else Cassette.load(active_path, encryption_key=self.encryption_key)
                    )
                    initial = list(loaded.interactions)
                    existing_meta = dict(loaded.metadata)
                    is_replaying = True
                    is_recording = False
                else:
                    is_replaying = False
                    is_recording = True
            elif mode is TapeMode.NEW_EPISODES:
                initial = list(source.interactions)
                existing_meta = dict(source.metadata)
                is_replaying = True
                is_recording = True
            else:  # REPLAY
                initial = list(source.interactions)
                existing_meta = dict(source.metadata)
                is_replaying = True
                is_recording = False
        else:
            p = Path(source)
            if mode is TapeMode.REPLAY:
                if p.is_file():
                    c = Cassette.load(p, encryption_key=self.encryption_key)
                    active_path = p.resolve()
                    initial = list(c.interactions)
                    existing_meta = dict(c.metadata)
                elif p.is_dir():
                    for file_path in iter_cassette_files(p):
                        initial.extend(
                            Cassette.load(
                                file_path, encryption_key=self.encryption_key
                            ).interactions
                        )
                else:
                    raise FileNotFoundError(f"Cassette source not found: {p}")
                is_replaying = True
                is_recording = False
            elif mode is TapeMode.RECORD:
                active_path = (p / "recorded.tape.json").resolve() if p.is_dir() else p.resolve()
                is_replaying = False
                is_recording = True
            elif mode is TapeMode.ONCE:
                if p.is_file():
                    c = Cassette.load(p, encryption_key=self.encryption_key)
                    active_path = p.resolve()
                    initial = list(c.interactions)
                    existing_meta = dict(c.metadata)
                    is_replaying = True
                    is_recording = False
                elif p.is_dir():
                    files = iter_cassette_files(p)
                    if files:
                        for file_path in files:
                            initial.extend(
                                Cassette.load(
                                    file_path, encryption_key=self.encryption_key
                                ).interactions
                            )
                        is_replaying = True
                        is_recording = False
                    else:
                        active_path = (p / "recorded.tape.json").resolve()
                        is_replaying = False
                        is_recording = True
                else:
                    active_path = p.resolve()
                    is_replaying = False
                    is_recording = True
            elif mode is TapeMode.NEW_EPISODES:
                if p.is_file():
                    c = Cassette.load(p, encryption_key=self.encryption_key)
                    active_path = p.resolve()
                    initial = list(c.interactions)
                    existing_meta = dict(c.metadata)
                    is_replaying = True
                    is_recording = True
                elif p.is_dir():
                    active_path = (p / "recorded.tape.json").resolve()
                    recording_path = p / "recorded.tape.json"
                    recording_start = 0
                    recording_count = 0
                    for file_path in iter_cassette_files(p):
                        interactions = Cassette.load(
                            file_path, encryption_key=self.encryption_key
                        ).interactions
                        if file_path.resolve() == active_path:
                            recording_count = len(interactions)
                        elif file_path < recording_path:
                            recording_start += len(interactions)
                        initial.extend(interactions)
                    recording_source_indices = range(
                        recording_start, recording_start + recording_count
                    )
                    is_replaying = True
                    is_recording = True
                else:
                    active_path = p.resolve()
                    is_replaying = False
                    is_recording = True

        with self._lock:
            # Validate the candidate before replacing any active replay state.
            try:
                initial_fps, queues = self._build_queues_locked(initial)
            except ValueError as exc:
                raise CorruptCassetteError(
                    "Could not fingerprint requests in the cassette."
                ) from exc

            if not apply_fork:
                self.fork_at = None
                self.fork_output = None
                self._fork_source_ref = ""
                self._fork_source_prefix.clear()
                self._fork_source_fps.clear()
                self._fork_source_metadata.clear()
                self._fork_in_place = False
            else:
                self._fork_source_ref = fork_source_ref
                self._fork_source_prefix = copy.deepcopy(initial)
                self._fork_source_metadata = copy.deepcopy(existing_meta)
                self._fork_in_place = fork_in_place
            self._fork_replayed_prefix.clear()
            self.mode = mode
            self._active_cassette_path = active_path
            self._initial_interactions = initial
            self._initial_fps = initial_fps
            self._queues = queues
            self._loaded_count = len(initial)
            self._encoded_resp_cache.clear()
            self._recording_source_indices = recording_source_indices
            self._existing_metadata = existing_meta
            self._recorded.clear()
            self._observed_interactions.clear()
            self._consumed_indices.clear()
            self._served_count = 0
            self._unmatched_count = 0
            self._is_replaying = is_replaying
            self._is_recording = is_recording
            self._dirty = False
            with self._fp_lock:
                self._req_fp_memo = _CanonicalJsonMemo()
            self._replay_source_loaded = is_replaying
            if apply_fork:
                self._fork_source_fps = list(self._initial_fps)

    def _publish_event(self, event_type: str, payload: dict[str, Any]) -> None:
        with self._events_cond:
            seq = self._next_event_seq
            self._next_event_seq += 1
            self._event_history.append((seq, event_type, payload))
            if self._active_sse_subscribers > 0:
                self._events_cond.notify_all()

    def _publish_interaction_event(self, inter: Interaction, *, source: str) -> None:
        with self._events_cond:
            seq = self._next_event_seq
            self._next_event_seq += 1
            self._event_history.append((seq, "interaction", (inter, source)))
            if self._active_sse_subscribers > 0:
                self._events_cond.notify_all()
