"""Shared session configuration, mutable replay state and inspection properties."""

from __future__ import annotations

import contextvars
import copy
import math
import re
import threading
from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from rhinotape.cassette import (
    Cassette,
    _CanonicalJsonMemo,
    _validate_fork_at,
    _validate_fork_output_path,
)
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    TapeMode,
    ToolCall,
    Usage,
)
from rhinotape.pricing import ModelPrice
from rhinotape.scrubbing import (
    DEFAULT_MATCH_ON,
    compile_patterns,
    compile_sensitive_headers,
    resolve_pii_patterns,
    validate_match_on,
)
from rhinotape.stores import CassetteStore

if TYPE_CHECKING:
    from rhinotape.mcp import MCPToolCall
    from rhinotape.session import TapeSession


class _SessionState:
    def __init__(
        self,
        cassette_path: str | Path,
        *,
        mode: TapeMode | str = TapeMode.ONCE,
        custom_pricing: dict[str, ModelPrice] | None = None,
        extra_sensitive_headers: Iterable[str] = (),
        extra_sensitive_query_params: Iterable[str] = (),
        ignore_hosts: Iterable[str] = (),
        ignore_localhost: bool = False,
        ignore_request: Callable[[httpx.Request], bool] | None = None,
        ignore_fields: Iterable[str] = (),
        ignore_query_params: Iterable[str] = (),
        ignore_json_array_order: Iterable[str] = (),
        redact_fields: Iterable[str] = (),
        redact_patterns: Iterable[str | re.Pattern[str]] = (),
        redact_pii: bool | str | Iterable[str] = False,
        redact_url_patterns: Iterable[str | re.Pattern[str]] = (),
        scrub_body: Callable[[Any], Any] | None = None,
        match_on: Iterable[str] = DEFAULT_MATCH_ON,
        match_headers: Iterable[str] = (),
        custom_matcher: Callable[[RecordedRequest, RecordedRequest], bool] | None = None,
        on_replay: Callable[[Interaction, int], Interaction | None] | None = None,
        on_record: Callable[[Interaction], Interaction | None] | None = None,
        on_interaction: Callable[[Interaction, bool], None] | None = None,
        metadata: dict[str, Any] | None = None,
        store: CassetteStore | None = None,
        max_interactions: int | None = None,
        max_cost_usd: float | None = None,
        replay_latency_scale: float = 0.0,
        allow_playback_repeats: bool = False,
        save_on_error: bool = False,
        heal: bool = False,
        heal_matcher: Callable[[RecordedRequest, RecordedRequest], bool] | None = None,
        fork_at: int | None = None,
        fork_output: str | Path | None = None,
        encryption_key: str | bytes | None = None,
        signing_key: str | bytes | None = None,
        patch_httpx: bool = True,
        patch_requests: bool = True,
        patch_aiohttp: bool = True,
        patch_urllib: bool = False,
        patch_botocore: bool = False,
    ) -> None:
        if (
            isinstance(replay_latency_scale, bool)
            or not math.isfinite(replay_latency_scale)
            or replay_latency_scale < 0.0
        ):
            raise ValueError("replay_latency_scale must be a finite number >= 0.0")
        if max_interactions is not None and (
            isinstance(max_interactions, bool) or max_interactions < 0
        ):
            raise ValueError("max_interactions must be >= 0")
        if max_cost_usd is not None and (
            isinstance(max_cost_usd, bool) or not math.isfinite(max_cost_usd) or max_cost_usd < 0.0
        ):
            raise ValueError("max_cost_usd must be a finite number >= 0.0")
        coerced_mode = TapeMode.coerce(mode)
        if fork_output is not None and fork_at is None:
            raise ValueError("fork_output requires fork_at to be set")
        checked_fork_at: int | None = None
        if fork_at is not None:
            checked_fork_at = _validate_fork_at(fork_at)
            if coerced_mode in {TapeMode.REPLAY, TapeMode.NONE}:
                raise ValueError(
                    f"fork_at cannot be used with mode={coerced_mode.value!r}; "
                    "expected 'once', 'record', or 'new_episodes'"
                )
        checked_fork_output: Path | None = None
        checked_fork_output_key: str | None = None
        if fork_output is not None:
            if store is not None:
                raw_out_key = str(fork_output)
                if not raw_out_key.strip() or Path(raw_out_key).name in {"", ".", ".."}:
                    raise ValueError("fork_output must be a non-empty store key")
                resolve_fn = getattr(store, "_resolve_key", None)
                if callable(resolve_fn):
                    resolve_fn(raw_out_key)
                checked_fork_output = Path(raw_out_key)
                checked_fork_output_key = raw_out_key
            else:
                checked_fork_output = _validate_fork_output_path(fork_output)
                checked_fork_output_key = str(fork_output)
        self.cassette_path = Path(cassette_path)
        self.mode = coerced_mode
        self.fork_at: int | None = checked_fork_at
        self.fork_output: Path | None = checked_fork_output
        self._fork_output_key: str | None = checked_fork_output_key
        self.custom_pricing = custom_pricing
        self.extra_sensitive_headers = tuple(extra_sensitive_headers)
        self._compiled_sensitive_headers = compile_sensitive_headers(self.extra_sensitive_headers)
        self.extra_sensitive_query_params = tuple(extra_sensitive_query_params)
        self.ignore_hosts = tuple(h.lower() for h in ignore_hosts)
        self.ignore_localhost = ignore_localhost
        self.ignore_request = ignore_request
        self.ignore_fields = tuple(ignore_fields)
        self.ignore_query_params = tuple(ignore_query_params)
        self.ignore_json_array_order = tuple(ignore_json_array_order)
        self.redact_fields = tuple(redact_fields)
        self.redact_patterns = tuple(redact_patterns)
        self.redact_pii = redact_pii
        self.redact_url_patterns = tuple(redact_url_patterns)
        self._compiled_url_patterns = compile_patterns(self.redact_url_patterns)
        self._compiled_redact_patterns = (
            *compile_patterns(self.redact_patterns),
            *resolve_pii_patterns(redact_pii),
        )
        self._has_body_redaction = bool(
            self.redact_fields or self._compiled_redact_patterns or scrub_body is not None
        )
        self.scrub_body = scrub_body
        self.match_on = validate_match_on(match_on)
        self.match_headers = tuple(h.lower().strip() for h in match_headers if h.strip())
        self._fp_lock = threading.Lock()
        self._req_fp_memo = _CanonicalJsonMemo()
        self.custom_matcher = custom_matcher
        self.on_replay = on_replay
        self.on_record = on_record
        self.on_interaction = on_interaction
        self.metadata: dict[str, Any] = copy.deepcopy(metadata) if metadata else {}
        self.store = store
        self._store_key = str(cassette_path)
        self.max_interactions = max_interactions
        self.max_cost_usd = float(max_cost_usd) if max_cost_usd is not None else None
        self.replay_latency_scale = float(replay_latency_scale)
        self.allow_playback_repeats = allow_playback_repeats
        self.save_on_error = save_on_error
        self.heal = bool(heal)
        self.heal_matcher = heal_matcher
        self.encryption_key = encryption_key
        self.signing_key = signing_key
        self.patch_httpx = patch_httpx
        self.patch_requests = patch_requests
        self.patch_aiohttp = patch_aiohttp
        self.patch_urllib = patch_urllib
        self.patch_botocore = patch_botocore

        self._lock = threading.Lock()
        self._interactions: list[Interaction] = []
        self._recorded: list[Interaction] = []
        self._inflight_recordings = 0
        self._existing_interactions: list[Interaction] = []
        self._existing_metadata: dict[str, Any] = {}
        self._replay_queues: dict[str, deque[tuple[int, Interaction]]] = defaultdict(deque)
        self._queue_by_orig_idx: dict[int, deque[tuple[int, Interaction]]] = {}
        self._in_queue_indices: set[int] = set()
        self._heal_route_cache: dict[int, tuple[str, str]] = {}
        self._heal_primary_cache: dict[int, Any] = {}
        self._heal_secondary_cache: dict[int, list[str] | None] = {}
        self._custom_replay_list: list[tuple[int, Interaction]] = []
        self._total_loaded_count = 0
        self._consumed_indices: set[int] = set()
        self._replay_call_seq = 0
        self._known_fingerprints: dict[str, int] = {}
        self._all_loaded_requests: list[RecordedRequest] = []
        self._loaded_cassette_interactions: list[Interaction] = []
        self._healed_updates: dict[int, Interaction] = {}
        self._fork_slot_seq = 0
        self._fork_prefix_slots: dict[int, Interaction] = {}
        self._is_replaying = False
        self._is_recording = False
        self._active = False
        self._ctx_token: contextvars.Token[TapeSession | None] | None = None
        self._patch_acquired = False
        self._requests_patch_acquired = False
        self._aiohttp_patch_acquired = False
        self._urllib_patch_acquired = False
        self._botocore_patch_acquired = False
        self._instrumented_handles: list[Any] = []

    def _assertion_cassette(self) -> Cassette:
        """Take a snapshot for an audit without exposing the live interaction list."""
        return Cassette(path=self.cassette_path, interactions=self.interactions)

    # --- Inspection properties ---------------------------------------------

    @property
    def interactions(self) -> list[Interaction]:
        with self._lock:
            return list(self._interactions)

    @property
    def call_count(self) -> int:
        with self._lock:
            return len(self._interactions)

    @property
    def total_usage(self) -> Usage:
        with self._lock:
            return Usage(
                input_tokens=sum(i.llm.usage.input_tokens for i in self._interactions),
                output_tokens=sum(i.llm.usage.output_tokens for i in self._interactions),
                cached_input_tokens=sum(
                    i.llm.usage.cached_input_tokens for i in self._interactions
                ),
                cache_creation_tokens=sum(
                    i.llm.usage.cache_creation_tokens for i in self._interactions
                ),
                reasoning_tokens=sum(i.llm.usage.reasoning_tokens for i in self._interactions),
            )

    @property
    def total_tokens(self) -> int:
        return self.total_usage.total_tokens

    @property
    def total_cost_usd(self) -> float:
        with self._lock:
            return sum(i.llm.estimated_cost_usd for i in self._interactions)

    @property
    def tool_calls(self) -> list[ToolCall]:
        with self._lock:
            calls: list[ToolCall] = []
            for interaction in self._interactions:
                calls.extend(interaction.llm.tool_calls)
            return calls

    @property
    def tool_names(self) -> list[str]:
        return [tc.name for tc in self.tool_calls]

    @property
    def mcp_tool_calls(self) -> tuple[MCPToolCall, ...]:
        """Normalized MCP JSON-RPC 2.0 `tools/call` invocations observed in this session."""
        from rhinotape.mcp import extract_mcp_tool_calls

        return extract_mcp_tool_calls(self.interactions)

    @property
    def all_texts(self) -> list[str]:
        with self._lock:
            return [i.llm.text for i in self._interactions if i.llm.text]

    @property
    def last_text(self) -> str:
        with self._lock:
            return self._interactions[-1].llm.text if self._interactions else ""

    @property
    def last_thinking(self) -> str:
        with self._lock:
            return self._interactions[-1].llm.thinking if self._interactions else ""

    @property
    def is_replaying(self) -> bool:
        with self._lock:
            return self._is_replaying

    @property
    def is_forked(self) -> bool:
        return self.fork_at is not None

    @property
    def fork_reached(self) -> bool:
        if self.fork_at is None:
            return False
        with self._lock:
            return len(self._fork_prefix_slots) >= self.fork_at

    @property
    def fork_prefix_count(self) -> int:
        if self.fork_at is None:
            return 0
        with self._lock:
            return len(self._fork_prefix_slots)

    @property
    def fork_live_count(self) -> int:
        if self.fork_at is None:
            return 0
        with self._lock:
            return len(self._recorded)

    @property
    def avg_ttft_ms(self) -> float | None:
        with self._lock:
            vals = [
                i.llm.ttft_ms
                for i in self._interactions
                if i.llm.ttft_ms is not None and math.isfinite(i.llm.ttft_ms)
            ]
        return round(sum(vals) / len(vals), 2) if vals else None

    @property
    def avg_tokens_per_second(self) -> float | None:
        with self._lock:
            vals = [
                i.llm.tokens_per_second
                for i in self._interactions
                if i.llm.tokens_per_second is not None and math.isfinite(i.llm.tokens_per_second)
            ]
        return round(sum(vals) / len(vals), 2) if vals else None

    @property
    def p95_latency_ms(self) -> float | None:
        with self._lock:
            vals = sorted(i.latency_ms for i in self._interactions if math.isfinite(i.latency_ms))
        if not vals:
            return None
        idx = max(0, min(len(vals) - 1, math.ceil(0.95 * len(vals)) - 1))
        return round(vals[idx], 2)

    def export_summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of interactions observed in this session."""
        interactions = self.interactions
        usage = self.total_usage
        return {
            "cassette_path": str(self.cassette_path),
            "mode": self.mode.value,
            "calls": len(interactions),
            "input_tokens": usage.input_tokens,
            "cached_input_tokens": usage.cached_input_tokens,
            "output_tokens": usage.output_tokens,
            "reasoning_tokens": usage.reasoning_tokens,
            "total_tokens": usage.total_tokens,
            "estimated_cost_usd": round(
                sum(
                    i.llm.estimated_cost_usd
                    for i in interactions
                    if math.isfinite(i.llm.estimated_cost_usd)
                ),
                8,
            ),
            "latency_ms": round(
                sum(i.latency_ms for i in interactions if math.isfinite(i.latency_ms)), 2
            ),
            "p95_latency_ms": self.p95_latency_ms,
            "avg_ttft_ms": self.avg_ttft_ms,
            "avg_tokens_per_second": self.avg_tokens_per_second,
            "providers": sorted({i.llm.provider for i in interactions}),
            "models": sorted({i.llm.model for i in interactions if i.llm.model}),
            "tools": [tc.name for i in interactions for tc in i.llm.tool_calls],
        }
