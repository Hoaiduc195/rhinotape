"""Match requests, reserve recording slots and enforce session budgets."""

from __future__ import annotations

import copy
import fnmatch
import math
from collections import deque
from collections.abc import Iterable
from urllib.parse import urlsplit

import httpx

from rhinotape._session.state import _SessionState
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    TapeAssertionError,
    UnmatchedRequestError,
)
from rhinotape.scrubbing import (
    decode_body_with_encoding,
    find_closest_request,
    fingerprint_request,
    format_request_diff,
    redact_body,
    scrub_headers,
    scrub_url,
)

_LOCALHOST_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class _RequestMatching(_SessionState):
    # --- Filtering & Matching ----------------------------------------------

    def _should_ignore_url(self, url: str) -> bool:
        host = (urlsplit(url).hostname or "").lower()
        if self.ignore_localhost and host in _LOCALHOST_HOSTS:
            return True
        if any(fnmatch.fnmatch(host, pattern) for pattern in self.ignore_hosts):
            return True
        return False

    def _should_ignore(self, request: httpx.Request) -> bool:
        host = (request.url.host or "").lower()
        if self.ignore_localhost and host in _LOCALHOST_HOSTS:
            return True
        if any(fnmatch.fnmatch(host, pattern) for pattern in self.ignore_hosts):
            return True
        if self.ignore_request is not None and self.ignore_request(request):
            return True
        return False

    def _build_recorded_request_parts(
        self,
        *,
        method: str,
        url: str,
        headers: Iterable[tuple[str, str]],
        body_bytes: bytes,
    ) -> RecordedRequest:
        clean_url = scrub_url(
            url,
            self.extra_sensitive_query_params,
            redact_url_patterns=self._compiled_url_patterns,
        )
        clean_headers = scrub_headers(headers, compiled=self._compiled_sensitive_headers)
        decoded_body, body_encoding = decode_body_with_encoding(body_bytes)
        if self._has_body_redaction and body_encoding not in {"base64", "empty"}:
            decoded_body = redact_body(
                decoded_body,
                redact_fields=self.redact_fields,
                redact_patterns=self._compiled_redact_patterns,
                scrub_body=self.scrub_body,
            )
        with self._fp_lock:
            fp = fingerprint_request(
                method,
                clean_url,
                decoded_body,
                headers=clean_headers,
                ignore_fields=self.ignore_fields,
                ignore_query_params=self.ignore_query_params,
                ignore_json_array_order=self.ignore_json_array_order,
                match_on=self.match_on,
                match_headers=self.match_headers,
                _body_memo=self._req_fp_memo,
            )
        return RecordedRequest(
            method=method.upper(),
            url=clean_url,
            headers=clean_headers,
            body=decoded_body,
            fingerprint=fp,
            body_encoding=body_encoding,
        )

    def _build_recorded_request(self, request: httpx.Request, body_bytes: bytes) -> RecordedRequest:
        return self._build_recorded_request_parts(
            method=request.method,
            url=str(request.url),
            headers=request.headers.items(),
            body_bytes=body_bytes,
        )

    def _pop_replay_or_fork_slot(
        self,
        recorded_req: RecordedRequest,
        *,
        acquire_slot: bool,
    ) -> tuple[Interaction | None, bool]:
        repeat_allowed = self.allow_playback_repeats and self.fork_at is None
        on_replay_cb = self.on_replay
        custom_pos: int | None = None
        popped_from_custom = False
        target_queue: deque[tuple[int, Interaction]] | None = None
        popped_from_queue = False
        healed_pair: tuple[int, Interaction] | None = None
        fork_slot_id: int | None = None

        with self._lock:
            if self.fork_at is not None and len(self._fork_prefix_slots) >= self.fork_at:
                self._check_recording_guardrails_locked(include_inflight=True)
                if acquire_slot and self._is_recording:
                    self._inflight_recordings += 1
                    return None, True
                return None, False

            if self.custom_matcher is not None:
                matched_pair: tuple[int, Interaction] | None = None
                for pos, (candidate_idx, candidate) in enumerate(self._custom_replay_list):
                    if self.custom_matcher(candidate.request, recorded_req):
                        has_later_match = repeat_allowed and any(
                            self.custom_matcher(later.request, recorded_req)
                            for _, later in self._custom_replay_list[pos + 1 :]
                        )
                        if repeat_allowed and not has_later_match:
                            matched_pair = (candidate_idx, candidate)
                        else:
                            custom_pos = pos
                            popped_from_custom = True
                            matched_pair = self._custom_replay_list.pop(pos)
                        break
                if matched_pair is None:
                    closest = find_closest_request(
                        recorded_req,
                        self._all_loaded_requests,
                        ignore_fields=self.ignore_fields,
                        ignore_query_params=self.ignore_query_params,
                    )
                    diff_text = format_request_diff(
                        recorded_req,
                        self._all_loaded_requests,
                        ignore_fields=self.ignore_fields,
                        ignore_query_params=self.ignore_query_params,
                        closest=closest,
                    )
                    raise UnmatchedRequestError(
                        f"No recorded interaction matched custom_matcher for "
                        f"{recorded_req.method} {recorded_req.url} in cassette "
                        f"{self.cassette_path}.\nClosest recorded request diff:\n{diff_text}",
                        incoming=recorded_req,
                        closest=closest,
                        diff_text=diff_text,
                    )
                orig_idx, orig_interaction = matched_pair
            else:
                queue = self._replay_queues.get(recorded_req.fingerprint)
                if (
                    not queue
                    and self.heal
                    and recorded_req.fingerprint not in self._known_fingerprints
                ):
                    from rhinotape.heal import find_heal_candidate

                    unconsumed = [
                        (idx, self._loaded_cassette_interactions[idx])
                        for idx in range(self._total_loaded_count)
                        if idx in self._in_queue_indices and idx not in self._consumed_indices
                    ]
                    healed_pair = find_heal_candidate(
                        recorded_req,
                        unconsumed,
                        matcher=self.heal_matcher,
                        _route_cache=self._heal_route_cache,
                        _primary_cache=self._heal_primary_cache,
                        _secondary_cache=self._heal_secondary_cache,
                    )
                    if healed_pair is not None:
                        h_idx, h_orig = healed_pair
                        cand_q = self._queue_by_orig_idx.get(h_idx)
                        if cand_q is not None:
                            for q_pos, (q_idx, _) in enumerate(cand_q):
                                if q_idx == h_idx:
                                    del cand_q[q_pos]
                                    self._in_queue_indices.discard(h_idx)
                                    popped_from_queue = True
                                    target_queue = cand_q
                                    break
                        healed_inter = Interaction(
                            request=recorded_req,
                            response=h_orig.response,
                            latency_ms=h_orig.latency_ms,
                            llm=h_orig.llm,
                        )
                        self._healed_updates[h_idx] = healed_inter
                        orig_idx, orig_interaction = h_idx, healed_inter
                if healed_pair is not None:
                    pass
                else:
                    if not queue:
                        if recorded_req.fingerprint in self._known_fingerprints:
                            total = self._known_fingerprints[recorded_req.fingerprint]
                            raise UnmatchedRequestError(
                                f"Replay queue exhausted for {recorded_req.method} "
                                f"{recorded_req.url}: cassette {self.cassette_path} only "
                                f"recorded {total} matching call(s), but code made call "
                                f"#{total + 1}. Pass allow_playback_repeats=True if repeated "
                                "identical calls are expected.",
                                incoming=recorded_req,
                            )
                        closest = find_closest_request(
                            recorded_req,
                            self._all_loaded_requests,
                            ignore_fields=self.ignore_fields,
                            ignore_query_params=self.ignore_query_params,
                        )
                        diff_text = format_request_diff(
                            recorded_req,
                            self._all_loaded_requests,
                            ignore_fields=self.ignore_fields,
                            ignore_query_params=self.ignore_query_params,
                            closest=closest,
                        )
                        raise UnmatchedRequestError(
                            f"No recorded interaction matches {recorded_req.method} "
                            f"{recorded_req.url} (fingerprint={recorded_req.fingerprint}) in "
                            f"cassette {self.cassette_path}.\nClosest recorded request "
                            f"diff:\n{diff_text}",
                            incoming=recorded_req,
                            closest=closest,
                            diff_text=diff_text,
                        )

                    if repeat_allowed and len(queue) == 1:
                        orig_idx, orig_interaction = queue[0]
                    else:
                        target_queue = queue
                        popped_from_queue = True
                        orig_idx, orig_interaction = queue.popleft()
                        self._in_queue_indices.discard(orig_idx)

            was_already_consumed = orig_idx in self._consumed_indices
            self._consumed_indices.add(orig_idx)
            call_idx = self._replay_call_seq
            self._replay_call_seq += 1
            if (
                isinstance(recorded_req.body, dict)
                and recorded_req.body.get("jsonrpc") == "2.0"
                and "id" in recorded_req.body
                and isinstance(orig_interaction.request.body, dict)
                and orig_interaction.request.body.get("jsonrpc") == "2.0"
                and recorded_req.body.get("id") != orig_interaction.request.body.get("id")
            ):
                from rhinotape.mcp import rewrite_mcp_interaction_id

                orig_interaction = rewrite_mcp_interaction_id(
                    orig_interaction, recorded_req.body["id"]
                )
            if self.fork_at is not None:
                fork_slot_id = self._fork_slot_seq
                self._fork_slot_seq += 1
                self._fork_prefix_slots[fork_slot_id] = orig_interaction
                self._is_replaying = len(self._fork_prefix_slots) < self.fork_at

            if on_replay_cb is None:
                self._interactions.append(orig_interaction)

        if on_replay_cb is None:
            if self.on_interaction is not None:
                self.on_interaction(orig_interaction, False)
            return orig_interaction, False

        interaction = copy.deepcopy(orig_interaction)
        try:
            transformed = on_replay_cb(interaction, call_idx)
            if transformed is not None:
                if not isinstance(transformed, Interaction):
                    raise TypeError(
                        f"on_replay callback must return Interaction or None, "
                        f"got {type(transformed).__name__}"
                    )
                interaction = transformed
        except BaseException:
            with self._lock:
                if popped_from_custom and custom_pos is not None:
                    insert_at = min(custom_pos, len(self._custom_replay_list))
                    self._custom_replay_list.insert(insert_at, (orig_idx, orig_interaction))
                elif popped_from_queue and target_queue is not None:
                    restore_pair = (
                        healed_pair if healed_pair is not None else (orig_idx, orig_interaction)
                    )
                    target_queue.appendleft(restore_pair)
                    self._in_queue_indices.add(restore_pair[0])
                    if healed_pair is not None:
                        self._healed_updates.pop(orig_idx, None)
                if not was_already_consumed:
                    self._consumed_indices.discard(orig_idx)
                if fork_slot_id is not None and self.fork_at is not None:
                    self._fork_prefix_slots.pop(fork_slot_id, None)
                    self._is_replaying = len(self._fork_prefix_slots) < self.fork_at
            raise

        with self._lock:
            self._interactions.append(interaction)
            if fork_slot_id is not None:
                self._fork_prefix_slots[fork_slot_id] = interaction
        if self.on_interaction is not None:
            self.on_interaction(interaction, False)
        return interaction, False

    def _pop_replay_interaction(self, recorded_req: RecordedRequest) -> Interaction:
        matched, _ = self._pop_replay_or_fork_slot(recorded_req, acquire_slot=False)
        if matched is None:
            raise UnmatchedRequestError(
                f"Replay prefix already exhausted at fork_at={self.fork_at} for "
                f"{recorded_req.method} {recorded_req.url}.",
                incoming=recorded_req,
            )
        return matched

    def _check_recording_guardrails_locked(self, *, include_inflight: bool = True) -> None:
        recorded_count = len(self._recorded)
        active_count = recorded_count + (self._inflight_recordings if include_inflight else 0)
        if self.max_interactions is not None and active_count >= self.max_interactions:
            raise TapeAssertionError(
                f"Live recording guardrail tripped: reached max_interactions="
                f"{self.max_interactions}."
            )
        if self.max_cost_usd is not None:
            if (
                isinstance(self.max_cost_usd, bool)
                or not math.isfinite(self.max_cost_usd)
                or self.max_cost_usd < 0.0
            ):
                raise ValueError("max_cost_usd must be a finite number >= 0.0")
            if any(not math.isfinite(i.llm.estimated_cost_usd) for i in self._recorded):
                raise TapeAssertionError(
                    "Live cost circuit-breaker tripped: observed non-finite recorded cost."
                )
            recorded_cost = sum(i.llm.estimated_cost_usd for i in self._recorded)
            if not math.isfinite(recorded_cost) or (
                (self.max_cost_usd == 0.0 and recorded_count > 0)
                or (recorded_cost > 0.0 and round(recorded_cost, 8) >= self.max_cost_usd)
            ):
                raise TapeAssertionError(
                    f"Live cost circuit-breaker tripped: recorded ${recorded_cost:.6f} "
                    f"(limit: max_cost_usd=${self.max_cost_usd:.6f})."
                )

    def _check_recording_guardrails(self) -> None:
        if self.max_interactions is not None or self.max_cost_usd is not None:
            with self._lock:
                self._check_recording_guardrails_locked(include_inflight=True)

    def _acquire_recording_slot(self) -> bool:
        """Atomically check recording guardrails and reserve one in-flight recording slot."""
        if not self._is_recording:
            return False
        with self._lock:
            self._check_recording_guardrails_locked(include_inflight=True)
            self._inflight_recordings += 1
            return True

    def _release_recording_slot(self) -> None:
        """Release a reserved in-flight recording slot without recording an interaction."""
        with self._lock:
            if self._inflight_recordings > 0:
                self._inflight_recordings -= 1

    def _match_or_acquire_slot(
        self, recorded_req: RecordedRequest
    ) -> tuple[Interaction | None, bool]:
        """Match replay queue or atomically acquire a live recording slot."""
        if self.fork_at is not None:
            return self._pop_replay_or_fork_slot(recorded_req, acquire_slot=True)
        if not self._is_replaying:
            return None, self._acquire_recording_slot()
        if self._is_recording:
            try:
                return self._pop_replay_interaction(recorded_req), False
            except UnmatchedRequestError:
                return None, self._acquire_recording_slot()
        return self._pop_replay_interaction(recorded_req), False

    def _match_replay_or_none(self, recorded_req: RecordedRequest) -> Interaction | None:
        """Return matched replay Interaction, None if recording/new_episodes miss, or raise."""
        if self.fork_at is not None:
            matched, _ = self._pop_replay_or_fork_slot(recorded_req, acquire_slot=False)
            return matched
        if not self._is_replaying:
            if self._is_recording:
                self._check_recording_guardrails()
            return None
        if self._is_recording:
            try:
                return self._pop_replay_interaction(recorded_req)
            except UnmatchedRequestError:
                self._check_recording_guardrails()
                return None
        return self._pop_replay_interaction(recorded_req)
