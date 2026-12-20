"""Report replay health, metrics and assertions, and reset playback."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

from rhinotape._server.state import _ReplayState
from rhinotape.cassette import Cassette
from rhinotape.models import (
    CorruptCassetteError,
    Interaction,
    TapeMode,
)

_VALID_ASSERT_KEYS = frozenset(
    {
        "call_count",
        "max_tokens",
        "max_cost_usd",
        "max_latency_ms",
        "no_errors",
        "tool_called",
        "no_tool_called",
        "tool_sequence",
        "text_contains",
        "no_unused_interactions",
    }
)


def _serialize_interaction_detail(
    inter: Interaction,
    *,
    index: int | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "method": inter.request.method,
        "url": inter.request.url,
        "status_code": inter.response.status_code,
        "latency_ms": round(inter.latency_ms, 2) if math.isfinite(inter.latency_ms) else 0.0,
        "provider": inter.llm.provider,
        "model": inter.llm.model,
        "usage": inter.llm.usage.to_dict(),
        "estimated_cost_usd": round(inter.llm.estimated_cost_usd, 8)
        if math.isfinite(inter.llm.estimated_cost_usd)
        else 0.0,
        "tool_calls": [tc.to_dict() for tc in inter.llm.tool_calls],
        "text": inter.llm.text,
        "thinking": inter.llm.thinking,
        "is_stream": inter.llm.is_stream,
        "request_headers": dict(inter.request.headers),
        "request_body": inter.request.body,
        "response_headers": dict(inter.response.headers),
        "response_body": inter.response.body,
        "body_encoding": inter.response.body_encoding,
        "stream_chunks": (
            list(inter.response.stream_chunks) if inter.response.stream_chunks is not None else None
        ),
    }
    if index is not None:
        payload["index"] = index
    if source is not None:
        payload["source"] = source
    return payload


class _ReplayStatus(_ReplayState):
    def health_payload(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "mode": self.mode.value,
                "loaded_interactions": self._loaded_count,
                "active_cassette": (
                    str(self._active_cassette_path)
                    if self._active_cassette_path is not None
                    else None
                ),
            }

    def _readiness_response(self) -> tuple[int, dict[str, bool]]:
        with self._lock:
            # Empty, explicitly loaded sources count. Serving a replay does not unset readiness.
            ready = (
                self._httpd is not None
                and not self._stop_event.is_set()
                and self._replay_source_loaded
            )
        return (200 if ready else 503), {"ready": ready}

    def _metrics_text(self) -> str:
        """Snapshot session gauges without scanning replay or usage history."""
        with self._lock:
            values = (
                ("loaded_interactions", "Interactions loaded in this session.", self._loaded_count),
                (
                    "served_requests",
                    "Requests served in this session, matching JSON stats.",
                    self._served_count,
                ),
                (
                    "unmatched_requests",
                    "Unmatched replay requests in this session.",
                    self._unmatched_count,
                ),
                (
                    "recorded_interactions",
                    "Interactions recorded in this session.",
                    len(self._recorded),
                ),
            )
        lines: list[str] = []
        for suffix, description, value in values:
            name = f"rhinotape_{suffix}"
            lines.extend(
                (f"# HELP {name} {description}", f"# TYPE {name} gauge", f"{name} {value}")
            )
        return "\n".join(lines) + "\n"

    def stats(self) -> dict[str, Any]:
        """Return live server replay/record counters and LLM usage summary."""
        with self._lock:
            fork_reached = (
                self.fork_at is not None and len(self._fork_replayed_prefix) >= self.fork_at
            )
            return {
                "loaded_interactions": self._loaded_count,
                "served_requests": self._served_count,
                "unmatched_requests": self._unmatched_count,
                "recorded_interactions": len(self._recorded),
                "fork_at": self.fork_at,
                "fork_reached": fork_reached,
                "fork_prefix_count": len(self._fork_replayed_prefix),
                "fork_live_count": len(self._recorded) if self.fork_at is not None else 0,
                "total_tokens": sum(i.llm.usage.total_tokens for i in self._observed_interactions),
                "estimated_cost_usd": round(
                    sum(
                        i.llm.estimated_cost_usd
                        for i in self._observed_interactions
                        if math.isfinite(i.llm.estimated_cost_usd)
                    ),
                    8,
                ),
                "tool_calls": [
                    tc.name for i in self._observed_interactions for tc in i.llm.tool_calls
                ],
            }

    def reset(self) -> dict[str, Any]:
        """Reset replay queues, counters, and observed interactions."""
        reload_path: Path | None = None
        with self._lock:
            should_reload_disk = (not self._is_replaying) or (
                bool(self._recorded) and self.auto_save
            )
            if (
                self.fork_at is None
                and should_reload_disk
                and self.mode in {TapeMode.ONCE, TapeMode.NEW_EPISODES}
                and self._active_cassette_path is not None
                and self._active_cassette_path.is_file()
            ):
                reload_path = self._active_cassette_path

        reloaded_cassette = (
            Cassette.load(reload_path, encryption_key=self.encryption_key)
            if reload_path is not None
            else None
        )

        with self._lock:
            initial = self._initial_interactions
            fingerprints: list[str] | None = self._initial_fps
            recording_source_indices = self._recording_source_indices
            if self.fork_at is not None:
                initial = copy.deepcopy(self._fork_source_prefix)
                fingerprints = list(self._fork_source_fps)
            elif reloaded_cassette is not None:
                reloaded_inters = list(reloaded_cassette.interactions)
                if recording_source_indices is not None:
                    # Keep the other directory tapes available after resetting replay.
                    initial = []
                    fingerprints = []
                    for index, (interaction, fp) in enumerate(
                        zip(self._initial_interactions, self._initial_fps, strict=True)
                    ):
                        if index not in recording_source_indices:
                            initial.append(interaction)
                            fingerprints.append(fp)
                    start = recording_source_indices.start
                    try:
                        reloaded_fps, _ = self._build_queues_locked(reloaded_inters)
                    except ValueError as exc:
                        raise CorruptCassetteError(
                            "Could not fingerprint requests in the cassette."
                        ) from exc
                    initial[start:start] = reloaded_inters
                    fingerprints[start:start] = reloaded_fps
                    recording_source_indices = range(start, start + len(reloaded_inters))
                else:
                    initial = reloaded_inters
                    fingerprints = None
            elif self.mode is TapeMode.RECORD:
                initial = []
                fingerprints = []

            # Validate the candidate queues before changing the active replay or counters.
            try:
                initial_fps, queues = self._build_queues_locked(initial, fingerprints)
            except ValueError as exc:
                raise CorruptCassetteError(
                    "Could not fingerprint requests in the cassette."
                ) from exc

            if self.fork_at is not None:
                self._encoded_resp_cache.clear()
                self._existing_metadata = copy.deepcopy(self._fork_source_metadata)
                self._fork_replayed_prefix.clear()
                self._is_replaying = self.fork_at > 0
                self._is_recording = True
            elif reloaded_cassette is not None:
                self._encoded_resp_cache.clear()
                if recording_source_indices is None:
                    self._existing_metadata = dict(reloaded_cassette.metadata)
                self._recording_source_indices = recording_source_indices
                self._is_replaying = True
                self._is_recording = self.mode is TapeMode.NEW_EPISODES
            elif self.mode is TapeMode.RECORD:
                self._encoded_resp_cache.clear()
                self._is_replaying = False
                self._is_recording = True
            self._initial_interactions = initial
            self._initial_fps = initial_fps
            self._queues = queues
            self._recorded.clear()
            self._observed_interactions.clear()
            self._consumed_indices.clear()
            self._served_count = 0
            self._unmatched_count = 0
            self._dirty = False
            self._loaded_count = len(initial)
            if reloaded_cassette is not None:
                self._replay_source_loaded = True
            elif self.mode is TapeMode.RECORD:
                self._replay_source_loaded = False
            loaded_after = self._loaded_count
        self._publish_event("reset", {"type": "reset", "loaded_interactions": loaded_after})
        return {"status": "reset", "loaded_interactions": loaded_after}

    def interactions_summary(self) -> dict[str, Any]:
        with self._lock:
            snapshot = list(self._observed_interactions)
            loaded_snapshot = list(self._initial_interactions)
        items = [_serialize_interaction_detail(inter) for inter in snapshot]
        loaded_items = [
            _serialize_interaction_detail(inter, index=idx)
            for idx, inter in enumerate(loaded_snapshot)
        ]
        return {"interactions": items, "loaded": loaded_items}

    def evaluate_assertions(self, spec: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        unknown = [k for k in spec if k not in _VALID_ASSERT_KEYS]
        if unknown:
            return (
                400,
                {
                    "ok": False,
                    "error": "invalid_assertion_spec",
                    "failures": [f"Unknown assertion key(s): {sorted(unknown)}"],
                },
            )

        # Validate assertion parameter types & finite bounds up front
        if "call_count" in spec:
            v = spec["call_count"]
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                return (
                    400,
                    {"ok": False, "failures": ["call_count must be an integer >= 0."]},
                )
        if "max_tokens" in spec:
            v = spec["max_tokens"]
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                return (
                    400,
                    {"ok": False, "failures": ["max_tokens must be an integer >= 0."]},
                )
        if "max_cost_usd" in spec:
            v = spec["max_cost_usd"]
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v < 0.0
            ):
                return (
                    400,
                    {"ok": False, "failures": ["max_cost_usd must be a finite number >= 0.0."]},
                )
        if "max_latency_ms" in spec:
            v = spec["max_latency_ms"]
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v < 0.0
            ):
                return (
                    400,
                    {
                        "ok": False,
                        "failures": ["max_latency_ms must be a finite number >= 0.0."],
                    },
                )
        for bool_key in ("no_errors", "no_unused_interactions"):
            if bool_key in spec and not isinstance(spec[bool_key], bool):
                return (
                    400,
                    {"ok": False, "failures": [f"{bool_key} must be a boolean."]},
                )
        for str_or_list_key in ("tool_called", "no_tool_called", "text_contains"):
            if str_or_list_key in spec:
                v = spec[str_or_list_key]
                if not isinstance(v, str) and not (
                    isinstance(v, list) and all(isinstance(x, str) for x in v)
                ):
                    return (
                        400,
                        {
                            "ok": False,
                            "failures": [f"{str_or_list_key} must be a string or list of strings."],
                        },
                    )
        if "tool_sequence" in spec:
            v = spec["tool_sequence"]
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                return (
                    400,
                    {"ok": False, "failures": ["tool_sequence must be a list of strings."]},
                )

        with self._lock:
            observed = list(self._observed_interactions)
            total_initial = len(self._initial_interactions)
            consumed_count = len(self._consumed_indices)
            is_replaying = self._is_replaying or (self.fork_at is not None)

        failures: list[str] = []
        observed_tools = [tc.name for i in observed for tc in i.llm.tool_calls]

        if "call_count" in spec:
            expected_calls = int(spec["call_count"])
            if len(observed) != expected_calls:
                failures.append(
                    f"call_count: expected {expected_calls} call(s), observed {len(observed)}."
                )

        if "max_tokens" in spec:
            max_tok = int(spec["max_tokens"])
            actual_tok = sum(i.llm.usage.total_tokens for i in observed)
            if actual_tok > max_tok:
                failures.append(f"max_tokens: used {actual_tok} tokens (limit: {max_tok}).")

        if "max_cost_usd" in spec:
            max_usd = float(spec["max_cost_usd"])
            if any(not math.isfinite(i.llm.estimated_cost_usd) for i in observed):
                failures.append("max_cost_usd: observed non-finite interaction cost.")
            else:
                actual_cost = sum(i.llm.estimated_cost_usd for i in observed)
                if not math.isfinite(actual_cost) or round(actual_cost, 8) > max_usd:
                    failures.append(
                        f"max_cost_usd: estimated ${actual_cost:.6f} exceeded limit ${max_usd:.6f}."
                    )

        if "max_latency_ms" in spec:
            max_ms = float(spec["max_latency_ms"])
            if any(not math.isfinite(i.latency_ms) for i in observed):
                failures.append("max_latency_ms: observed non-finite interaction latency.")
            else:
                slow = [i.latency_ms for i in observed if i.latency_ms > max_ms]
                if slow:
                    failures.append(
                        f"max_latency_ms: slowest call took {max(slow):.2f}ms "
                        f"(limit: {max_ms:.2f}ms)."
                    )

        if spec.get("no_errors") is True:
            failed_http = [
                f"{i.request.method} {i.request.url} -> {i.response.status_code}"
                for i in observed
                if i.response.status_code >= 400
            ]
            if failed_http:
                failures.append(f"no_errors: observed HTTP error(s): {failed_http}.")

        if "tool_called" in spec:
            raw_tc = spec["tool_called"]
            req_tools = [raw_tc] if isinstance(raw_tc, str) else list(raw_tc)
            for tname in req_tools:
                if tname not in observed_tools:
                    failures.append(
                        f"tool_called: expected tool {tname!r} to be called, "
                        f"observed {observed_tools}."
                    )

        if "no_tool_called" in spec:
            raw_ntc = spec["no_tool_called"]
            forbidden = [raw_ntc] if isinstance(raw_ntc, str) else list(raw_ntc)
            for tname in forbidden:
                cnt = sum(1 for n in observed_tools if n == tname)
                if cnt > 0:
                    failures.append(
                        f"no_tool_called: expected tool {tname!r} NOT to be called, "
                        f"but it was called {cnt} time(s)."
                    )

        if "tool_sequence" in spec:
            expected_seq = list(spec["tool_sequence"])
            if observed_tools != expected_seq:
                failures.append(f"tool_sequence: expected {expected_seq}, got {observed_tools}.")

        if "text_contains" in spec:
            raw_txt = spec["text_contains"]
            needles = [raw_txt] if isinstance(raw_txt, str) else list(raw_txt)
            texts = [i.llm.text for i in observed if i.llm.text]
            for needle in needles:
                if not any(needle in t for t in texts):
                    failures.append(
                        f"text_contains: expected response text containing {needle!r}, "
                        f"observed {texts!r}."
                    )

        if spec.get("no_unused_interactions") is True and is_replaying:
            remaining = max(0, total_initial - consumed_count)
            if remaining > 0:
                failures.append(
                    f"no_unused_interactions: {remaining} recorded interaction(s) unused."
                )

        if failures:
            return 400, {"ok": False, "failures": failures}
        return 200, {"ok": True, "failures": []}
