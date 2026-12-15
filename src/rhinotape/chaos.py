"""Composable chaos/fault-injection hooks for TapeSession(..., on_replay=...)."""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Callable
from typing import Any

from rhinotape.models import Interaction
from rhinotape.session import replace_response

ReplayHook = Callable[[Interaction, int], Interaction | None]


def _require_non_neg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


def _require_finite_probability(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0], got {value!r}")
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0], got {value!r}")
    return float(value)


def _require_finite_non_neg(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0.0, got {value!r}")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0.0, got {value!r}")
    return float(value)


def _clone_fault_body(body: Any) -> Any:
    if isinstance(body, (dict, list)):
        return copy.deepcopy(body)
    return body


def _merge_fault_headers(
    orig_headers: dict[str, str],
    extra_headers: dict[str, str] | None,
    body: Any,
) -> dict[str, str]:
    merged: dict[str, str] = {}
    key_map: dict[str, str] = {}
    for k, v in orig_headers.items():
        low = k.lower()
        if low in key_map:
            del merged[key_map[low]]
        key_map[low] = k
        merged[k] = v

    explicit_ct = False
    if extra_headers:
        for k, v in extra_headers.items():
            low = k.lower()
            if low == "content-type":
                explicit_ct = True
            if low in key_map:
                del merged[key_map[low]]
            key_map[low] = k
            merged[k] = v

    if isinstance(body, (dict, list)) and not explicit_ct:
        if "content-type" in key_map:
            del merged[key_map["content-type"]]
        merged["content-type"] = "application/json"
    return merged


def fail_nth(
    n: int,
    *,
    status_code: int = 429,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> ReplayHook:
    """Return an on_replay hook that fails the 0-based `n`-th replayed call."""
    _require_non_neg_int(n, "n")
    err_body = (
        {"error": {"message": f"Injected HTTP {status_code} fault on call {n}"}}
        if body is None
        else body
    )

    def _hook(interaction: Interaction, call_index: int) -> Interaction | None:
        if call_index != n:
            return None
        call_body = _clone_fault_body(err_body)
        return replace_response(
            interaction,
            status_code=status_code,
            body=call_body,
            headers=_merge_fault_headers(interaction.response.headers, headers, call_body),
        )

    return _hook


def fail_first(
    k: int,
    *,
    status_code: int = 503,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> ReplayHook:
    """Return an on_replay hook that fails the first `k` replayed calls (0..k-1)."""
    _require_non_neg_int(k, "k")
    err_body = (
        {"error": {"message": f"Injected HTTP {status_code} transient fault"}}
        if body is None
        else body
    )

    def _hook(interaction: Interaction, call_index: int) -> Interaction | None:
        if call_index >= k:
            return None
        call_body = _clone_fault_body(err_body)
        return replace_response(
            interaction,
            status_code=status_code,
            body=call_body,
            headers=_merge_fault_headers(interaction.response.headers, headers, call_body),
        )

    return _hook


def inject_latency(extra_ms: float, *, nth: int | None = None) -> ReplayHook:
    """Return an on_replay hook that adds `extra_ms` to interaction latency_ms."""
    if (
        isinstance(extra_ms, bool)
        or not isinstance(extra_ms, (int, float))
        or not math.isfinite(extra_ms)
        or extra_ms < 0.0
    ):
        raise ValueError("extra_ms must be a finite number >= 0.0")
    if nth is not None:
        _require_non_neg_int(nth, "nth")

    def _hook(interaction: Interaction, call_index: int) -> Interaction | None:
        if nth is not None and call_index != nth:
            return None
        return replace_response(interaction, latency_ms=interaction.latency_ms + extra_ms)

    return _hook


def corrupt_json_body(
    nth: int | None = None,
    *,
    payload: str = '{"choices":[{"message":',
) -> ReplayHook:
    """Return an on_replay hook that replaces the response body with malformed JSON text."""
    if nth is not None:
        _require_non_neg_int(nth, "nth")

    def _hook(interaction: Interaction, call_index: int) -> Interaction | None:
        if nth is not None and call_index != nth:
            return None
        return replace_response(interaction, body=payload)

    return _hook


def truncate_stream(max_chunks: int, *, nth: int | None = None) -> ReplayHook:
    """Return an on_replay hook that truncates SSE stream_chunks to at most `max_chunks`."""
    _require_non_neg_int(max_chunks, "max_chunks")
    if nth is not None:
        _require_non_neg_int(nth, "nth")

    def _hook(interaction: Interaction, call_index: int) -> Interaction | None:
        if nth is not None and call_index != nth:
            return None
        chunks = interaction.response.stream_chunks
        if chunks is None:
            return None
        return replace_response(interaction, stream_chunks=chunks[:max_chunks])

    return _hook


def chain_replay_hooks(*hooks: ReplayHook) -> ReplayHook:
    """Compose multiple on_replay hooks sequentially, feeding transformed Interactions forward."""

    def _hook(interaction: Interaction, call_index: int) -> Interaction | None:
        current = interaction
        changed = False
        for hook in hooks:
            result = hook(current, call_index)
            if result is not None:
                current = result
                changed = True
        return current if changed else None

    return _hook


def fail_randomly(
    probability: float,
    *,
    status_code: int = 503,
    seed: int | None = None,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> ReplayHook:
    """Return an on_replay hook that fails replayed calls with given `probability`.

    Uses a dedicated `random.Random(seed)` instance (never mutating global `random` state).
    Validates `0.0 <= probability <= 1.0` (finite). Fails replayed calls with `status_code`
    when `rng.random() < probability`.
    """
    _require_finite_probability(probability, "probability")
    rng = random.Random(seed)
    err_body = (
        {"error": {"message": f"Injected HTTP {status_code} random fault"}}
        if body is None
        else body
    )

    def _hook(interaction: Interaction, call_index: int) -> Interaction | None:
        if rng.random() >= probability:
            return None
        call_body = _clone_fault_body(err_body)
        return replace_response(
            interaction,
            status_code=status_code,
            body=call_body,
            headers=_merge_fault_headers(interaction.response.headers, headers, call_body),
        )

    return _hook


def simulate_rate_limit(
    *,
    retry_after: int = 2,
    nth: int | None = None,
    first_k: int | None = None,
    provider: str = "openai",
) -> ReplayHook:
    """Return an on_replay hook that injects HTTP 429 with realistic rate-limit headers.

    - `retry_after`: seconds for `Retry-After` header (default 2)
    - `nth`: if set, only fail the 0-based `nth` replayed call
    - `first_k`: if set, fail the first `k` replayed calls (0..k-1)
    - `provider`: one of "openai", "anthropic", or "generic" (default "openai")

    Injects headers: `Retry-After`, `x-ratelimit-remaining-requests: "0"`,
    and provider-shaped JSON error payload.
    """
    _require_non_neg_int(retry_after, "retry_after")
    if nth is not None:
        _require_non_neg_int(nth, "nth")
    if first_k is not None:
        _require_non_neg_int(first_k, "first_k")
    if provider not in ("openai", "anthropic", "generic"):
        raise ValueError(f"provider must be 'openai', 'anthropic', or 'generic', got {provider!r}")

    def _make_error_body() -> dict[str, Any]:
        if provider == "openai":
            return {
                "error": {
                    "message": "Rate limit exceeded. Please try again later.",
                    "type": "rate_limit_error",
                    "param": None,
                    "code": "rate_limit_exceeded",
                }
            }
        if provider == "anthropic":
            return {
                "type": "error",
                "error": {
                    "type": "rate_limit_error",
                    "message": "Rate limit exceeded. Please try again later.",
                },
            }
        # generic
        return {
            "error": {
                "message": "Rate limit exceeded. Please try again later.",
            }
        }

    def _hook(interaction: Interaction, call_index: int) -> Interaction | None:
        # Check nth/first_k conditions
        if nth is not None and call_index != nth:
            return None
        if first_k is not None and call_index >= first_k:
            return None

        err_body = _make_error_body()
        headers = {
            "Retry-After": str(retry_after),
            "x-ratelimit-remaining-requests": "0",
            "x-ratelimit-reset-requests": str(retry_after),
        }
        return replace_response(
            interaction,
            status_code=429,
            body=err_body,
            headers=_merge_fault_headers(interaction.response.headers, headers, err_body),
        )

    return _hook


def inject_jitter(
    min_ms: float,
    max_ms: float,
    *,
    seed: int | None = None,
    nth: int | None = None,
) -> ReplayHook:
    """Return an on_replay hook that adds deterministic random delay in [min_ms, max_ms].

    Uses `random.Random(seed)` to generate jitter (never mutating global `random` state).
    Validates finite `0.0 <= min_ms <= max_ms`. Adds jitter to `interaction.latency_ms`.
    """
    min_ms = _require_finite_non_neg(min_ms, "min_ms")
    max_ms = _require_finite_non_neg(max_ms, "max_ms")
    if min_ms > max_ms:
        raise ValueError(f"min_ms ({min_ms}) must be <= max_ms ({max_ms})")
    if nth is not None:
        _require_non_neg_int(nth, "nth")

    rng = random.Random(seed)

    def _hook(interaction: Interaction, call_index: int) -> Interaction | None:
        if nth is not None and call_index != nth:
            return None
        jitter = rng.uniform(min_ms, max_ms)
        return replace_response(interaction, latency_ms=interaction.latency_ms + jitter)

    return _hook
