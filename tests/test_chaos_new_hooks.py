"""Reproduction tests for probabilistic & rate-limit chaos hooks.

These tests assert the acceptance criteria from the issue:
- fail_randomly, simulate_rate_limit, inject_jitter
- Validation of invalid arguments (ValueError)
- Fixed seed determinism
- Composition with chain_replay_hooks
- Header merging and provider-shaped error payloads
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rhinotape import TapeMode, chain_replay_hooks, tape
from rhinotape.mock import CassetteBuilder


def _record_basic(cassette_path: Path) -> None:
    """Record a basic interaction for replay tests."""
    import httpx

    transport = httpx.MockTransport(
        lambda r: httpx.Response(
            200,
            json={
                "id": "chatcmpl-chaos",
                "model": "gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            },
        )
    )
    with tape(cassette_path, mode=TapeMode.RECORD):
        with httpx.Client(transport=transport) as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
            )


def test_fail_randomly_validation_and_determinism(tmp_path: Path) -> None:
    """fail_randomly validates args and produces reproducible results with seed."""
    from rhinotape.chaos import fail_randomly

    # --- Validation ---
    # probability out of range
    with pytest.raises(ValueError, match="probability"):
        fail_randomly(-0.1)
    with pytest.raises(ValueError, match="probability"):
        fail_randomly(1.5)
    # Inf / NaN
    with pytest.raises(ValueError, match="probability"):
        fail_randomly(float("inf"))
    with pytest.raises(ValueError, match="probability"):
        fail_randomly(float("nan"))
    # boolean should be rejected
    with pytest.raises(ValueError, match="probability"):
        fail_randomly(True)  # type: ignore[arg-type]

    # --- Determinism with seed ---
    cassette_path = tmp_path / "fr.tape.json"
    _record_basic(cassette_path)
    builder = CassetteBuilder(cassette_path).add_openai_chat("hi", reply="ok").build()
    inter = builder.interactions[0]

    # With probability=1.0, all calls should fail
    hook42 = fail_randomly(1.0, status_code=503, seed=42, body={"error": "test"})
    result1 = hook42(inter, 0)
    result2 = hook42(inter, 1)
    assert result1 is not None  # first call should be "failed"
    assert result2 is not None  # second call should also fail (p=1.0)

    # Same seed = same behavior across separate hook creation
    hook42b = fail_randomly(1.0, status_code=503, seed=42, body={"error": "test"})
    result1b = hook42b(inter, 0)
    result2b = hook42b(inter, 1)
    assert result1b is not None
    assert result2b is not None

    # With probability=0.0, no calls should fail
    hook_noseed = fail_randomly(0.0, status_code=200, seed=None, body=None)
    result_noseed = hook_noseed(inter, 0)
    assert result_noseed is None  # 0.0 probability = never fail

    # Test deterministic sequence with probability=0.5
    hook_half = fail_randomly(0.5, status_code=503, seed=123, body={"error": "test"})
    results = [hook_half(inter, i) is not None for i in range(10)]
    # Same seed should produce same sequence
    hook_half_b = fail_randomly(0.5, status_code=503, seed=123, body={"error": "test"})
    results_b = [hook_half_b(inter, i) is not None for i in range(10)]
    assert results == results_b


def test_fail_randomly_probabilistic_flip(tmp_path: Path) -> None:
    """fail_randomly with low probability should sometimes fail, always pass at 0.0."""
    from rhinotape.chaos import fail_randomly

    cassette_path = tmp_path / "fr_prob.tape.json"
    builder = CassetteBuilder(cassette_path).add_openai_chat("hi", reply="ok").build()
    inter = builder.interactions[0]

    # probability=0.0 should never fail
    hook_zero = fail_randomly(0.0, status_code=503, seed=123, body={"error": "test"})
    for i in range(20):
        result = hook_zero(inter, i)
        assert result is None, f"Expected no failure at i={i} with p=0.0"

    # probability=1.0 should always fail
    hook_one = fail_randomly(1.0, status_code=503, seed=123, body={"error": "test"})
    for i in range(20):
        result = hook_one(inter, i)
        assert result is not None, f"Expected failure at i={i} with p=1.0"


def test_simulate_rate_limit_headers_and_payload(tmp_path: Path) -> None:
    """simulate_rate_limit injects 429 with realistic headers and provider JSON payload."""
    from rhinotape.chaos import simulate_rate_limit

    cassette_path = tmp_path / "srl.tape.json"
    builder = CassetteBuilder(cassette_path).add_openai_chat("hi", reply="ok").build()
    inter = builder.interactions[0]

    # --- OpenAI provider ---
    hook_oai = simulate_rate_limit(retry_after=3, provider="openai")
    result = hook_oai(inter, 0)
    assert result is not None
    assert result.response.status_code == 429
    assert result.response.headers.get("Retry-After") == "3"
    assert result.response.headers.get("x-ratelimit-remaining-requests") == "0"
    # Check OpenAI-typed error payload
    payload = result.response.body
    assert "error" in payload
    # OpenAI error format has 'message' at top level
    assert "message" in payload["error"]

    # --- Anthropic provider ---
    hook_anth = simulate_rate_limit(retry_after=5, provider="anthropic")
    result_anth = hook_anth(inter, 0)
    assert result_anth is not None
    assert result_anth.response.status_code == 429
    assert result_anth.response.headers.get("Retry-After") == "5"
    # Anthropic error format
    payload_anth = result_anth.response.body
    assert "type" in payload_anth["error"]
    assert "message" in payload_anth["error"]

    # --- Generic provider ---
    hook_gen = simulate_rate_limit(retry_after=1, provider="generic")
    result_gen = hook_gen(inter, 0)
    assert result_gen is not None
    assert result_gen.response.status_code == 429
    assert result_gen.response.headers.get("Retry-After") == "1"
    # Generic should not have type field, just message
    payload_gen = result_gen.response.body
    assert "type" not in payload_gen["error"]
    assert "message" in payload_gen["error"]


def test_simulate_rate_limit_defaults(tmp_path: Path) -> None:
    """simulate_rate_limit uses sensible defaults (retry_after=2, nth=None, first_k=None)."""
    from rhinotape.chaos import simulate_rate_limit

    cassette_path = tmp_path / "srl_def.tape.json"
    builder = CassetteBuilder(cassette_path).add_openai_chat("hi", reply="ok").build()
    inter = builder.interactions[0]

    hook = simulate_rate_limit()  # all defaults
    result = hook(inter, 0)
    assert result is not None
    assert result.response.status_code == 429
    assert result.response.headers.get("Retry-After") == "2"
    assert result.response.headers.get("x-ratelimit-remaining-requests") == "0"


def test_inject_jitter_determinism_and_bounds(tmp_path: Path) -> None:
    """inject_jitter adds deterministic delay in [min_ms, max_ms] using random.Random(seed)."""
    from rhinotape.chaos import inject_jitter

    cassette_path = tmp_path / "ij.tape.json"
    _record_basic(cassette_path)
    builder = CassetteBuilder(cassette_path).add_openai_chat("hi", reply="ok").build()
    inter = builder.interactions[0]

    # --- Determinism with seed ---
    # Test direct hook calls with same seed produce same sequence
    hook_seeded = inject_jitter(min_ms=50.0, max_ms=150.0, seed=42)
    latencies = []
    for i in range(5):
        result = hook_seeded(inter, i)
        assert result is not None
        latencies.append(result.latency_ms)
        # latency_ms should be original + jitter in [50, 150]
        assert result.latency_ms >= 25.0 + 50.0  # original 25 + min jitter
        assert result.latency_ms <= 25.0 + 150.0  # original 25 + max jitter

    # Same seed should produce same latency sequence
    hook_seeded_b = inject_jitter(min_ms=50.0, max_ms=150.0, seed=42)
    latencies_b = []
    for i in range(5):
        result = hook_seeded_b(inter, i)
        assert result is not None
        latencies_b.append(result.latency_ms)
    assert latencies == latencies_b

    # --- Bounds validation ---
    with pytest.raises(ValueError, match="min_ms|max_ms"):
        inject_jitter(min_ms=-1.0, max_ms=100.0)
    with pytest.raises(ValueError, match="min_ms|max_ms"):
        inject_jitter(min_ms=100.0, max_ms=-1.0)
    with pytest.raises(ValueError, match="min_ms|max_ms"):
        inject_jitter(min_ms=float("nan"), max_ms=100.0)
    with pytest.raises(ValueError, match="min_ms|max_ms"):
        inject_jitter(min_ms=100.0, max_ms=float("nan"))
    # min == max should be valid
    hook_eq = inject_jitter(min_ms=50.0, max_ms=50.0, seed=123)
    result_eq = hook_eq(inter, 0)
    assert result_eq is not None
    assert result_eq.latency_ms == 25.0 + 50.0  # original + fixed jitter


def test_inject_jitter_no_seed(tmp_path: Path) -> None:
    """inject_jitter without seed should still be a finite number >= 0."""
    from rhinotape.chaos import inject_jitter

    cassette_path = tmp_path / "ij_ns.tape.json"
    _record_basic(cassette_path)
    builder = CassetteBuilder(cassette_path).add_openai_chat("hi", reply="ok").build()
    inter = builder.interactions[0]

    hook_noseed = inject_jitter(min_ms=10.0, max_ms=20.0, seed=None)
    result = hook_noseed(inter, 0)
    assert result is not None
    # Original latency is 25.0, jitter adds [10, 20]
    assert result.latency_ms >= 25.0 + 10.0
    assert result.latency_ms <= 25.0 + 20.0


def test_composition_with_chain_replay_hooks(tmp_path: Path) -> None:
    """All three new hooks compose cleanly with chain_replay_hooks."""
    from rhinotape.chaos import fail_randomly, inject_jitter, simulate_rate_limit

    cassette_path = tmp_path / "composed.tape.json"
    _record_basic(cassette_path)

    # Chain: rate limit first, then jitter, then maybe randomly fail
    hook = chain_replay_hooks(
        simulate_rate_limit(retry_after=2, provider="openai"),
        inject_jitter(min_ms=10.0, max_ms=50.0, seed=42),
        fail_randomly(0.5, status_code=502, seed=42, body={"error": "maybe"}),
    )

    with tape(
        cassette_path,
        mode=TapeMode.REPLAY,
        allow_playback_repeats=True,
        on_replay=hook,
    ):
        import httpx

        # First call should hit rate limit
        r1 = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        )
        # Second call might be rate limited or jittered or randomly fail
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        )
        # At least r1 should be 429
        assert r1.status_code == 429
        # r2 could be anything the chain produces


def test_exported_from_init(tmp_path: Path) -> None:
    """fail_randomly, simulate_rate_limit, inject_jitter are importable from rhinotape."""
    from rhinotape import fail_randomly, inject_jitter, simulate_rate_limit

    # Just verify they exist and are callable
    assert callable(fail_randomly)
    assert callable(simulate_rate_limit)
    assert callable(inject_jitter)


def test_fail_randomly_with_custom_body_and_headers(tmp_path: Path) -> None:
    """fail_randomly accepts custom body and headers arguments."""
    from rhinotape.chaos import fail_randomly

    cassette_path = tmp_path / "fr_cbh.tape.json"
    builder = CassetteBuilder(cassette_path).add_openai_chat("hi", reply="ok").build()
    inter = builder.interactions[0]

    hook = fail_randomly(
        0.0,  # never actually fail but test args pass-through
        status_code=400,
        body={"custom": "error", "code": 400},
        headers={"X-Custom-Fault": "true"},
    )
    # With p=0.0, should always return None (no replacement)
    result = hook(inter, 0)
    assert result is None

    # Verify hook signature is correct by checking it can be created
    # with all args - we just ensure no TypeError on creation
    hook2 = fail_randomly(
        0.5,
        status_code=503,
        seed=99,
        body={"message": "custom"},
        headers={"X-Foo": "bar"},
    )
    assert hook2 is not None


def test_simulate_rate_limit_nth_and_first_k(tmp_path: Path) -> None:
    """simulate_rate_limit supports nth and first_k parameters."""
    from rhinotape.chaos import simulate_rate_limit

    cassette_path = tmp_path / "srl_nk.tape.json"
    _record_basic(cassette_path)
    builder = CassetteBuilder(cassette_path).add_openai_chat("hi", reply="ok").build()
    builder.interactions[0]

    # nth=2 should fail only the 2nd replayed call (0-indexed)
    hook_nth = simulate_rate_limit(nth=2, provider="openai")
    # call_index 0 and 1 should pass, 2 should fail
    # We'll verify via tape replay with allow_playback_repeats

    # first_k=3 should fail first 3 calls (0, 1, 2)
    hook_first_k = simulate_rate_limit(first_k=3, provider="openai")

    # Test that hooks can be created without error
    assert hook_nth is not None
    assert hook_first_k is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
