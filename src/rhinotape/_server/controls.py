"""Apply live fault injection settings and interaction patches."""

from __future__ import annotations

import copy
import json
import math
import random
from typing import Any

from rhinotape._server.state import _default_chaos_state, _ReplayState
from rhinotape._server.status import _serialize_interaction_detail
from rhinotape.models import (
    Interaction,
    RecordedResponse,
)
from rhinotape.parsers import parse_llm_interaction

_VALID_CHAOS_KEYS = frozenset(
    {
        "enabled",
        "fail_status",
        "fail_rate",
        "seed",
        "extra_latency_ms",
        "corrupt_json",
        "truncate_stream_chunks",
    }
)
_VALID_PATCH_KEYS = frozenset({"status_code", "body", "headers", "latency_ms"})


class _LiveControls(_ReplayState):
    def chaos_state(self) -> dict[str, Any]:
        """Return a snapshot of the active live chaos configuration."""
        with self._lock:
            return dict(self._chaos)

    def update_chaos(self, spec: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Validate and atomically replace live chaos configuration."""
        unknown = [k for k in spec if k not in _VALID_CHAOS_KEYS]
        if unknown:
            return (
                400,
                {
                    "error": "invalid_chaos_config",
                    "detail": f"Unknown chaos key(s): {sorted(unknown)}",
                },
            )

        enabled = spec.get("enabled", True)
        if not isinstance(enabled, bool):
            return 400, {"error": "invalid_chaos_config", "detail": "enabled must be a boolean."}

        fail_status = spec.get("fail_status", None)
        if fail_status is not None and (
            isinstance(fail_status, bool)
            or not isinstance(fail_status, int)
            or not (400 <= fail_status <= 599)
        ):
            return (
                400,
                {
                    "error": "invalid_chaos_config",
                    "detail": "fail_status must be an integer in 400..599 or null.",
                },
            )

        raw_rate = spec.get("fail_rate", 1.0)
        if (
            isinstance(raw_rate, bool)
            or not isinstance(raw_rate, (int, float))
            or not math.isfinite(raw_rate)
            or not (0.0 <= float(raw_rate) <= 1.0)
        ):
            return (
                400,
                {
                    "error": "invalid_chaos_config",
                    "detail": "fail_rate must be a finite float between 0.0 and 1.0.",
                },
            )
        fail_rate = float(raw_rate)

        seed = spec.get("seed", None)
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            return (
                400,
                {"error": "invalid_chaos_config", "detail": "seed must be an integer or null."},
            )

        raw_lat = spec.get("extra_latency_ms", 0.0)
        if (
            isinstance(raw_lat, bool)
            or not isinstance(raw_lat, (int, float))
            or not math.isfinite(raw_lat)
            or float(raw_lat) < 0.0
        ):
            return (
                400,
                {
                    "error": "invalid_chaos_config",
                    "detail": "extra_latency_ms must be a finite float >= 0.0.",
                },
            )
        extra_latency_ms = float(raw_lat)

        corrupt_json = spec.get("corrupt_json", False)
        if not isinstance(corrupt_json, bool):
            return (
                400,
                {"error": "invalid_chaos_config", "detail": "corrupt_json must be a boolean."},
            )

        trunc = spec.get("truncate_stream_chunks", None)
        if trunc is not None and (
            isinstance(trunc, bool) or not isinstance(trunc, int) or trunc < 0
        ):
            return (
                400,
                {
                    "error": "invalid_chaos_config",
                    "detail": "truncate_stream_chunks must be an integer >= 0 or null.",
                },
            )

        new_state: dict[str, Any] = {
            "enabled": enabled,
            "fail_status": fail_status,
            "fail_rate": fail_rate,
            "seed": seed,
            "extra_latency_ms": extra_latency_ms,
            "corrupt_json": corrupt_json,
            "truncate_stream_chunks": trunc,
        }
        with self._lock:
            self._chaos = dict(new_state)
            self._chaos_rng = random.Random(seed)
        self._publish_event("chaos", {"type": "chaos", "chaos": new_state})
        return 200, new_state

    def reset_chaos(self) -> dict[str, Any]:
        """Reset and disable live chaos configuration."""
        clean = _default_chaos_state()
        with self._lock:
            self._chaos = dict(clean)
            self._chaos_rng = random.Random()
        self._publish_event("chaos", {"type": "chaos", "chaos": clean})
        return clean

    def _sample_chaos_action(self) -> dict[str, Any]:
        with self._lock:
            cfg = self._chaos
            if not cfg["enabled"]:
                return {"enabled": False}
            fail_status: int | None = cfg["fail_status"]
            chosen_fail: int | None = None
            if fail_status is not None:
                rate = float(cfg["fail_rate"])
                if rate >= 1.0 or (rate > 0.0 and self._chaos_rng.random() < rate):
                    chosen_fail = fail_status
            return {
                "enabled": True,
                "fail_status": chosen_fail,
                "extra_latency_ms": float(cfg["extra_latency_ms"]),
                "corrupt_json": bool(cfg["corrupt_json"]),
                "truncate_stream_chunks": cfg["truncate_stream_chunks"],
            }

    def patch_interaction(self, index: int, spec: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Patch a loaded cassette interaction in memory without modifying source file on disk."""
        unknown = [k for k in spec if k not in _VALID_PATCH_KEYS]
        if unknown:
            return (
                400,
                {
                    "error": "invalid_patch_payload",
                    "detail": f"Unknown patch field(s): {sorted(unknown)}",
                },
            )

        if "status_code" in spec:
            sc = spec["status_code"]
            if isinstance(sc, bool) or not isinstance(sc, int) or not (100 <= sc <= 599):
                return (
                    400,
                    {
                        "error": "invalid_patch_payload",
                        "detail": "status_code must be an integer in 100..599.",
                    },
                )

        if "latency_ms" in spec:
            lat = spec["latency_ms"]
            if (
                isinstance(lat, bool)
                or not isinstance(lat, (int, float))
                or not math.isfinite(lat)
                or float(lat) < 0.0
            ):
                return (
                    400,
                    {
                        "error": "invalid_patch_payload",
                        "detail": "latency_ms must be a finite float >= 0.0.",
                    },
                )

        if "headers" in spec:
            hdrs = spec["headers"]
            if not isinstance(hdrs, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in hdrs.items()
            ):
                return (
                    400,
                    {
                        "error": "invalid_patch_payload",
                        "detail": "headers must be a JSON object mapping string keys to strings.",
                    },
                )
            for hk, hv in hdrs.items():
                if (
                    not hk
                    or any(ch in hk for ch in " \t\r\n:")
                    or any(ord(ch) < 32 or ord(ch) == 127 for ch in hk)
                    or "\r" in hv
                    or "\n" in hv
                ):
                    return (
                        400,
                        {
                            "error": "invalid_patch_payload",
                            "detail": "headers contain invalid characters or CRLF sequences.",
                        },
                    )

        with self._lock:
            if index < 0 or index >= len(self._initial_interactions):
                return 404, {"error": "interaction_not_found", "index": index}
            orig = self._initial_interactions[index]

        new_status = (
            int(spec["status_code"]) if "status_code" in spec else orig.response.status_code
        )
        new_latency = float(spec["latency_ms"]) if "latency_ms" in spec else orig.latency_ms
        new_headers = dict(spec["headers"]) if "headers" in spec else dict(orig.response.headers)

        if "body" in spec:
            raw_new_body = spec["body"]
            new_chunks: tuple[str, ...] | None = None
            new_delays: tuple[float, ...] | None = None
            if raw_new_body is None:
                new_body: Any = None
                new_encoding = "empty"
            elif isinstance(raw_new_body, str):
                new_body = raw_new_body
                new_encoding = "text"
            else:
                try:
                    json.dumps(raw_new_body, allow_nan=False)
                except (TypeError, ValueError):
                    return (
                        400,
                        {
                            "error": "invalid_patch_payload",
                            "detail": "body must be valid JSON-serializable data.",
                        },
                    )
                new_body = copy.deepcopy(raw_new_body)
                new_encoding = "json"
            if "headers" not in spec:
                ct_keys = [k for k in new_headers if k.lower() == "content-type"]
                for k in ct_keys:
                    del new_headers[k]
                if new_encoding == "json":
                    new_headers["content-type"] = "application/json"
                elif new_encoding == "text":
                    new_headers["content-type"] = "text/plain; charset=utf-8"
        else:
            new_body = orig.response.body
            new_encoding = orig.response.body_encoding
            new_chunks = orig.response.stream_chunks
            new_delays = orig.response.chunk_delays_ms

        ct = ""
        for k, v in new_headers.items():
            if k.lower() == "content-type":
                ct = v
                break
        new_llm = parse_llm_interaction(
            url=orig.request.url,
            request_body=orig.request.body,
            response_body=None if new_chunks is not None else new_body,
            custom_pricing=self.custom_pricing,
            stream_chunks=new_chunks,
            content_type=ct,
        )
        patched = Interaction(
            request=orig.request,
            response=RecordedResponse(
                status_code=new_status,
                headers=new_headers,
                body=new_body,
                body_encoding=new_encoding,
                stream_chunks=new_chunks,
                chunk_delays_ms=new_delays,
            ),
            latency_ms=new_latency,
            llm=new_llm,
        )

        with self._lock:
            if index < 0 or index >= len(self._initial_interactions):
                return 404, {"error": "interaction_not_found", "index": index}
            old_resp = self._initial_interactions[index].response
            self._encoded_resp_cache.pop(id(old_resp), None)
            self._initial_interactions[index] = patched
            fp = (
                self._initial_fps[index]
                if index < len(self._initial_fps)
                else self._compute_interaction_fp(patched)
            )
            q = self._queues[fp]
            found_in_queue = False
            for pos, (orig_idx, _old_inter) in enumerate(q):
                if orig_idx == index:
                    q[pos] = (orig_idx, patched)
                    found_in_queue = True
                    break
            if not found_in_queue:
                q.append((index, patched))
                self._consumed_indices.discard(index)

        serialized = _serialize_interaction_detail(patched, index=index)
        self._publish_event(
            "patch",
            {
                "type": "patch",
                "index": index,
                "status_code": patched.response.status_code,
                "interaction": serialized,
            },
        )
        return 200, {"status": "patched", "index": index, "interaction": serialized}
