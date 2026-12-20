"""TapeSession: contextvars-safe recording, replaying, SSE streaming, and LLM assertions."""

from __future__ import annotations

import copy
import functools
import inspect
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

import httpx

from rhinotape._filelock import advisory_file_lock
from rhinotape._session.agent_checks import _AgentChecks
from rhinotape._session.assertions import _SessionAssertions
from rhinotape._session.dispatch import _acquire_httpx_patch, _release_httpx_patch
from rhinotape._session.dispatch import _active_session as _active_session
from rhinotape._session.infrastructure_checks import _InfrastructureChecks
from rhinotape._session.integration_checks import _IntegrationChecks
from rhinotape._session.output_checks import _OutputChecks
from rhinotape._session.responses import _with_perf_metrics as _with_perf_metrics
from rhinotape._session.responses import replace_response as replace_response
from rhinotape._session.streams import _ReplayByteStream as _ReplayByteStream
from rhinotape._session.streams import _ReplayRawBytesStream as _ReplayRawBytesStream
from rhinotape._session.streams import _StreamContentDecoder as _StreamContentDecoder
from rhinotape._session.transport import _SessionTransport
from rhinotape._version import __version__
from rhinotape.aiohttp_adapter import acquire_aiohttp_patch, release_aiohttp_patch
from rhinotape.cassette import (
    Cassette,
    _CanonicalJsonMemo,
    _validate_fork_at,
    is_plain_jsonl_cassette_path,
)
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    TapeError,
    TapeMode,
)
from rhinotape.pricing import ModelPrice
from rhinotape.requests_adapter import acquire_requests_patch, release_requests_patch
from rhinotape.scrubbing import (
    DEFAULT_MATCH_ON,
    fingerprint_request,
)
from rhinotape.stores import CassetteStore

if TYPE_CHECKING:
    from rhinotape.sdk_adapters import InstrumentedClientHandle

P = ParamSpec("P")
R = TypeVar("R")


class TapeSession(
    _SessionTransport,
    _SessionAssertions,
    _AgentChecks,
    _OutputChecks,
    _IntegrationChecks,
    _InfrastructureChecks,
):
    """Active recording/replaying session with LLM-aware inspection and assertions."""

    # --- Lifecycle ---------------------------------------------------------

    def _prepare(self) -> None:
        with self._lock:
            if self._active:
                raise TapeError(
                    "TapeSession is already active and cannot be re-entered concurrently."
                )
            self._active = True
            self._interactions.clear()
            self._recorded.clear()
            self._inflight_recordings = 0
            self._existing_interactions.clear()
            self._existing_metadata.clear()
            self._replay_queues.clear()
            self._queue_by_orig_idx.clear()
            self._in_queue_indices.clear()
            self._heal_route_cache.clear()
            self._heal_primary_cache.clear()
            self._heal_secondary_cache.clear()
            self._custom_replay_list.clear()
            self._total_loaded_count = 0
            self._consumed_indices.clear()
            self._replay_call_seq = 0
            self._known_fingerprints.clear()
            self._all_loaded_requests.clear()
            self._loaded_cassette_interactions.clear()
            self._healed_updates.clear()
            self._fork_slot_seq = 0
            self._fork_prefix_slots.clear()
            with self._fp_lock:
                self._req_fp_memo = _CanonicalJsonMemo()

        try:
            if self.mode is TapeMode.NONE:
                self._is_replaying = False
                self._is_recording = False
                return

            if self.fork_at is not None:
                cassette = self._load_cassette()
                _validate_fork_at(self.fork_at, max_len=len(cassette.interactions))
                prefix_cassette = Cassette(
                    path=cassette.path,
                    interactions=copy.deepcopy(cassette.interactions[: self.fork_at]),
                    recorded_at=cassette.recorded_at,
                    metadata=copy.deepcopy(cassette.metadata),
                )
                self._load_replay_queues(prefix_cassette)
                self._existing_metadata = copy.deepcopy(cassette.metadata)
                self._is_replaying = self.fork_at > 0
                self._is_recording = True
                return

            if self.mode is TapeMode.REPLAY:
                cassette = self._load_cassette()
                self._load_replay_queues(cassette)
                self._existing_metadata = dict(cassette.metadata)
                self._is_replaying = True
                self._is_recording = False
            elif self.mode is TapeMode.RECORD:
                self._is_replaying = False
                self._is_recording = True
            elif self.mode is TapeMode.ONCE:
                if self._cassette_exists():
                    cassette = self._load_cassette()
                    self._load_replay_queues(cassette)
                    self._existing_metadata = dict(cassette.metadata)
                    self._is_replaying = True
                    self._is_recording = False
                else:
                    self._is_replaying = False
                    self._is_recording = True
            elif self.mode is TapeMode.NEW_EPISODES:
                if self._cassette_exists():
                    cassette = self._load_cassette()
                    self._load_replay_queues(cassette)
                    self._existing_interactions = list(cassette.interactions)
                    self._existing_metadata = dict(cassette.metadata)
                    self._is_replaying = True
                    self._is_recording = True
                else:
                    self._is_replaying = False
                    self._is_recording = True
        except Exception:
            with self._lock:
                self._active = False
            raise

    def _cassette_exists(self) -> bool:
        if self.store is not None:
            return self.store.exists(self._store_key)
        return self.cassette_path.exists()

    def _load_cassette(self) -> Cassette:
        if self.store is not None:
            return self.store.load(self._store_key)
        return Cassette.load(self.cassette_path, encryption_key=self.encryption_key)

    def _save_cassette(self, cassette: Cassette) -> None:
        if self.store is not None:
            self.store.save(self._store_key, cassette)
        else:
            cassette.save(encryption_key=self.encryption_key)

    def _load_replay_queues(self, cassette: Cassette) -> None:
        with self._lock:
            self._total_loaded_count = len(cassette.interactions)
            self._loaded_cassette_interactions = list(cassette.interactions)
            if self.custom_matcher is not None:
                self._custom_replay_list = list(enumerate(cassette.interactions))
                self._all_loaded_requests = [inter.request for inter in cassette.interactions]
                return
            load_memo = _CanonicalJsonMemo()
            for idx, interaction in enumerate(cassette.interactions):
                req = interaction.request
                fp = fingerprint_request(
                    req.method,
                    req.url,
                    req.body,
                    headers=req.headers,
                    ignore_fields=self.ignore_fields,
                    ignore_query_params=self.ignore_query_params,
                    ignore_json_array_order=self.ignore_json_array_order,
                    match_on=self.match_on,
                    match_headers=self.match_headers,
                    _body_memo=load_memo,
                )
                q = self._replay_queues[fp]
                q.append((idx, interaction))
                self._queue_by_orig_idx[idx] = q
                self._in_queue_indices.add(idx)
                self._custom_replay_list.append((idx, interaction))
                self._known_fingerprints[fp] = self._known_fingerprints.get(fp, 0) + 1
                self._all_loaded_requests.append(interaction.request)

    def _install_httpx_patch(self) -> None:
        if self.mode is TapeMode.NONE or (
            not self.patch_httpx
            and not self.patch_requests
            and not self.patch_aiohttp
            and not self.patch_urllib
            and not self.patch_botocore
        ):
            return
        self._ctx_token = _active_session.set(self)
        try:
            if self.patch_httpx:
                _acquire_httpx_patch()
                self._patch_acquired = True
            if self.patch_requests:
                self._requests_patch_acquired = acquire_requests_patch(_active_session.get)
            if self.patch_aiohttp:
                self._aiohttp_patch_acquired = acquire_aiohttp_patch(_active_session.get)
            if self.patch_urllib:
                from rhinotape.urllib_adapter import acquire_urllib_patch

                self._urllib_patch_acquired = acquire_urllib_patch(_active_session.get)
            if self.patch_botocore:
                from rhinotape.bedrock_adapter import acquire_botocore_patch

                self._botocore_patch_acquired = acquire_botocore_patch(_active_session.get)
        except Exception:
            self._uninstall_httpx_patch()
            raise

    def _uninstall_httpx_patch(self) -> None:
        try:
            if self._patch_acquired:
                _release_httpx_patch()
                self._patch_acquired = False
        finally:
            try:
                if self._requests_patch_acquired:
                    release_requests_patch()
                    self._requests_patch_acquired = False
            finally:
                try:
                    if self._aiohttp_patch_acquired:
                        release_aiohttp_patch()
                        self._aiohttp_patch_acquired = False
                finally:
                    try:
                        if self._urllib_patch_acquired:
                            from rhinotape.urllib_adapter import release_urllib_patch

                            release_urllib_patch()
                            self._urllib_patch_acquired = False
                    finally:
                        try:
                            if self._botocore_patch_acquired:
                                from rhinotape.bedrock_adapter import release_botocore_patch

                                release_botocore_patch()
                                self._botocore_patch_acquired = False
                        finally:
                            if self._ctx_token is not None:
                                try:
                                    _active_session.reset(self._ctx_token)
                                except ValueError:
                                    pass
                                self._ctx_token = None

    def _is_in_place_fork(self) -> bool:
        if self.fork_at is None:
            return False
        if self.store is not None:
            if self._fork_output_key is None or self._fork_output_key == self._store_key:
                return True
            resolve_fn = getattr(self.store, "_resolve_key", None)
            if callable(resolve_fn):
                return bool(resolve_fn(self._fork_output_key) == resolve_fn(self._store_key))
            return False
        if self.fork_output is None:
            return True
        return self.fork_output.resolve() == self.cassette_path.resolve()

    def _build_cassette_for_save(
        self, target: Path
    ) -> tuple[Cassette, list[Interaction], list[Interaction]]:
        with self._lock:
            recorded_copy = list(self._recorded)
            existing_copy = list(self._existing_interactions)
            existing_meta_copy = copy.deepcopy(self._existing_metadata)
            prefix_copy = [self._fork_prefix_slots[k] for k in sorted(self._fork_prefix_slots)]

        if self.fork_at is not None:
            combined = [*prefix_copy, *recorded_copy]
            source_ref = self._store_key if self.store is not None else str(self.cassette_path)
            merged_meta: dict[str, Any] = {
                **existing_meta_copy,
                **copy.deepcopy(self.metadata),
                "forked_from": {"source": source_ref, "fork_at": self.fork_at},
                "rhinotape_version": __version__,
            }
        elif self.mode is TapeMode.NEW_EPISODES:
            combined = [*existing_copy, *recorded_copy]
            merged_meta = {
                **existing_meta_copy,
                **copy.deepcopy(self.metadata),
                "rhinotape_version": __version__,
            }
        else:
            combined = recorded_copy if self._is_recording else list(self.interactions)
            merged_meta = {**copy.deepcopy(self.metadata), "rhinotape_version": __version__}

        cassette = Cassette(path=target, interactions=combined, metadata=merged_meta)
        if self.signing_key is not None:
            cassette.sign(self.signing_key)
        return (
            cassette,
            prefix_copy,
            recorded_copy,
        )

    def _finalize(self, *, exc_occurred: bool = False) -> None:
        try:
            try:
                self._uninstall_httpx_patch()
            finally:
                with self._lock:
                    handles = list(self._instrumented_handles)
                    self._instrumented_handles.clear()
                for handle in reversed(handles):
                    handle.restore()
        finally:
            with self._lock:
                self._active = False
                self._inflight_recordings = 0

        if not self._is_recording:
            if not exc_occurred:
                with self._lock:
                    healed_map = dict(self._healed_updates)
                    loaded_list = list(self._loaded_cassette_interactions)
                    meta_copy = copy.deepcopy(self._existing_metadata)
                if healed_map and loaded_list:
                    merged_healed = [
                        healed_map.get(idx, inter) for idx, inter in enumerate(loaded_list)
                    ]
                    healed_cassette = Cassette(
                        path=self.cassette_path,
                        interactions=merged_healed,
                        metadata={**meta_copy, "rhinotape_version": __version__},
                    )
                    if self.signing_key is not None:
                        healed_cassette.sign(self.signing_key)
                    if self.store is not None:
                        self.store.save(self._store_key, healed_cassette)
                    else:
                        healed_cassette.save(encryption_key=self.encryption_key)
            return
        if exc_occurred and not self.save_on_error:
            return
        default_target = (
            self.fork_output
            if (self.fork_at is not None and self.fork_output is not None)
            else self.cassette_path
        )
        cassette, prefix_copy, recorded_copy = self._build_cassette_for_save(default_target)
        if self.fork_at is not None:
            if self._is_in_place_fork():
                if exc_occurred:
                    should_save = bool(recorded_copy)
                else:
                    should_save = len(prefix_copy) >= self.fork_at or bool(recorded_copy)
            else:
                should_save = not exc_occurred or bool(prefix_copy or recorded_copy)
        else:
            should_save = bool(recorded_copy) or (self.mode is TapeMode.RECORD and not exc_occurred)
        if should_save:
            if self.store is not None:
                dest_key = (
                    self._fork_output_key
                    if (self.fork_at is not None and self._fork_output_key is not None)
                    else self._store_key
                )
                self.store.save(dest_key, cassette)
            elif self.mode is TapeMode.NEW_EPISODES and recorded_copy and self.fork_at is None:
                if (
                    is_plain_jsonl_cassette_path(default_target)
                    and self.encryption_key is None
                    and self.signing_key is None
                    and not self.metadata
                    and default_target.exists()
                ):
                    Cassette.append_jsonl_interactions(default_target, recorded_copy)
                else:
                    with advisory_file_lock(default_target):
                        if default_target.exists():
                            try:
                                disk_cassette = Cassette.load(
                                    default_target, encryption_key=self.encryption_key
                                )
                            except TapeError:
                                disk_cassette = None
                            if disk_cassette is not None:
                                base_count = len(self._existing_interactions)
                                if len(disk_cassette.interactions) > base_count:
                                    disk_extra = disk_cassette.interactions[base_count:]
                                    merged_meta = {
                                        **disk_cassette.metadata,
                                        **copy.deepcopy(self.metadata),
                                        "rhinotape_version": __version__,
                                    }
                                    cassette = Cassette(
                                        path=default_target,
                                        interactions=[
                                            *self._existing_interactions,
                                            *disk_extra,
                                            *recorded_copy,
                                        ],
                                        metadata=merged_meta,
                                    )
                                    if self.signing_key is not None:
                                        cassette.sign(self.signing_key)
                        cassette.save(encryption_key=self.encryption_key)
            else:
                cassette.save(encryption_key=self.encryption_key)

    def save(self, path: str | Path | None = None) -> Path:
        """Explicitly flush recorded interactions to disk or store (default: self.cassette_path)."""
        default_target = (
            self.fork_output
            if (self.fork_at is not None and self.fork_output is not None)
            else self.cassette_path
        )
        target = Path(path) if path is not None else default_target
        cassette, _, _ = self._build_cassette_for_save(target)
        if path is None and self.store is not None:
            dest_key = (
                self._fork_output_key
                if (self.fork_at is not None and self._fork_output_key is not None)
                else self._store_key
            )
            self.store.save(dest_key, cassette)
        else:
            cassette.save(encryption_key=self.encryption_key)
        return target

    def discard_recording(self) -> None:
        """Clear any buffered interactions/heals and skip saving on session exit."""
        with self._lock:
            self._recorded.clear()
            self._healed_updates.clear()
            self._is_recording = False

    def __enter__(self) -> TapeSession:
        self._prepare()
        try:
            self._install_httpx_patch()
        except Exception:
            with self._lock:
                self._active = False
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._finalize(exc_occurred=exc_type is not None)

    async def __aenter__(self) -> TapeSession:
        self._prepare()
        try:
            self._install_httpx_patch()
        except Exception:
            with self._lock:
                self._active = False
            raise
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._finalize(exc_occurred=exc_type is not None)

    def instrument(self, client: Any) -> InstrumentedClientHandle:
        """Instrument a specific httpx or duck-typed LLM SDK client for this session."""
        from rhinotape.sdk_adapters import instrument_sdk_client

        handle = instrument_sdk_client(client, self)
        with self._lock:
            self._instrumented_handles.append(handle)
        return handle

    def assert_snapshot(
        self,
        snapshot_path: str | Path,
        *,
        update: bool | None = None,
        include_usage: bool = False,
        include_thinking: bool = True,
    ) -> Path:
        """Assert this session's recorded interactions match a golden Markdown snapshot."""
        from rhinotape.snapshot import assert_matches_snapshot

        return assert_matches_snapshot(
            self,
            snapshot_path,
            update=update,
            include_usage=include_usage,
            include_thinking=include_thinking,
        )


def tape(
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
) -> TapeSession:
    """Create a TapeSession context manager for recording/replaying LLM calls."""
    return TapeSession(
        cassette_path=cassette_path,
        mode=mode,
        custom_pricing=custom_pricing,
        extra_sensitive_headers=extra_sensitive_headers,
        extra_sensitive_query_params=extra_sensitive_query_params,
        ignore_hosts=ignore_hosts,
        ignore_localhost=ignore_localhost,
        ignore_request=ignore_request,
        ignore_fields=ignore_fields,
        ignore_query_params=ignore_query_params,
        ignore_json_array_order=ignore_json_array_order,
        redact_fields=redact_fields,
        redact_patterns=redact_patterns,
        redact_pii=redact_pii,
        redact_url_patterns=redact_url_patterns,
        scrub_body=scrub_body,
        match_on=match_on,
        match_headers=match_headers,
        custom_matcher=custom_matcher,
        on_replay=on_replay,
        on_record=on_record,
        on_interaction=on_interaction,
        metadata=metadata,
        store=store,
        max_interactions=max_interactions,
        max_cost_usd=max_cost_usd,
        replay_latency_scale=replay_latency_scale,
        allow_playback_repeats=allow_playback_repeats,
        save_on_error=save_on_error,
        heal=heal,
        heal_matcher=heal_matcher,
        fork_at=fork_at,
        fork_output=fork_output,
        encryption_key=encryption_key,
        signing_key=signing_key,
        patch_httpx=patch_httpx,
        patch_requests=patch_requests,
        patch_aiohttp=patch_aiohttp,
        patch_urllib=patch_urllib,
        patch_botocore=patch_botocore,
    )


def use_tape(
    cassette_path: str | Path,
    *,
    mode: TapeMode | str = TapeMode.ONCE,
    fork_at: int | None = None,
    fork_output: str | Path | None = None,
    **session_kwargs: Any,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator that wraps a sync or async function inside a TapeSession."""

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                async with TapeSession(
                    cassette_path,
                    mode=mode,
                    fork_at=fork_at,
                    fork_output=fork_output,
                    **session_kwargs,
                ):
                    return await fn(*args, **kwargs)

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(fn)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with TapeSession(
                cassette_path,
                mode=mode,
                fork_at=fork_at,
                fork_output=fork_output,
                **session_kwargs,
            ):
                return fn(*args, **kwargs)

        return sync_wrapper

    return decorator
