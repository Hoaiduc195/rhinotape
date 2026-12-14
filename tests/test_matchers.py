"""Tests for match presets, ignore_json_array_order, and composable RequestMatchers."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from rhinotape import (
    MATCH_PATH_AND_BODY,
    MATCH_RELAXED,
    MATCH_STRICT,
    RecordedRequest,
    TapeMode,
    match_all,
    match_any,
    match_header_equals,
    match_json_regex,
    match_json_subset,
    match_method,
    match_not,
    match_path,
    match_query_param,
    match_url_regex,
    normalize_json_array_order,
    tape,
)


def request(
    *,
    method: str = "POST",
    url: str = "https://api.openai.com/v1/chat/completions",
    headers: dict[str, str] | None = None,
    body: object = None,
) -> RecordedRequest:
    return RecordedRequest(
        method=method,
        url=url,
        headers=headers or {},
        body=body,
        fingerprint="fp",
    )


def _req(
    *,
    method: str = "POST",
    url: str = "https://api.openai.com/v1/chat/completions",
    headers: dict[str, str] | None = None,
    body: object = None,
) -> RecordedRequest:
    return RecordedRequest(
        method=method,
        url=url,
        headers=headers or {},
        body=body,
        fingerprint="fp",
    )


def test_match_presets_and_normalize_json_array_order(tmp_path: Path) -> None:
    assert MATCH_STRICT == ("method", "url", "body", "headers")
    assert MATCH_RELAXED == ("method", "path")
    assert MATCH_PATH_AND_BODY == ("method", "path", "body")

    body_a = {"model": "gpt-4o", "tools": [{"name": "b"}, {"name": "a"}]}
    body_b = {"model": "gpt-4o", "tools": [{"name": "a"}, {"name": "b"}]}
    assert normalize_json_array_order(body_a, ["tools"]) == normalize_json_array_order(
        body_b, ["tools"]
    )
    # Original input is not mutated
    assert body_a["tools"] == [{"name": "b"}, {"name": "a"}]

    cassette_path = tmp_path / "tools_order.tape.json"
    transport = httpx.MockTransport(
        lambda r: httpx.Response(
            200,
            json={
                "id": "1",
                "model": "gpt-4o",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            },
        )
    )
    with tape(cassette_path, mode=TapeMode.RECORD, ignore_json_array_order=["tools"]):
        with httpx.Client(transport=transport) as client:
            client.post("https://api.openai.com/v1/chat/completions", json=body_a)

    with tape(cassette_path, mode=TapeMode.REPLAY, ignore_json_array_order=["tools"]) as session:
        with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
            resp = client.post("https://api.openai.com/v1/chat/completions", json=body_b)
            assert resp.status_code == 200
            assert session.call_count == 1


def test_composable_matchers_unit() -> None:
    inc = _req(
        headers={"X-Tenant": "Acme", "Content-Type": "application/json"},
        body={
            "model": "gpt-4o",
            "temperature": 0.7,
            "messages": [{"role": "user", "content": "Order #12345 status?"}],
        },
    )
    rec = _req(
        url="https://proxy.local/v1/chat/completions",
        headers={"x-tenant": "acme"},
        body={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Order #99999 status?"}],
        },
    )

    assert match_method()(rec, inc)
    assert match_path()(rec, inc)
    assert match_json_subset(["model"])(rec, inc)
    assert not match_json_subset(["model", "temperature"])(rec, inc)
    assert match_json_regex("messages.0.content", r"Order #\d+")(rec, inc)
    assert not match_json_regex("messages.0.content", r"Invoice #\d+")(rec, inc)
    assert match_header_equals("x-tenant")(rec, inc)
    assert match_header_equals("x-tenant", "ACME")(rec, inc)
    assert not match_header_equals("x-tenant", "ACME", case_sensitive=True)(rec, inc)

    combined = match_all(
        match_method(),
        match_path(),
        match_json_subset(["model"]),
        match_json_regex("messages.0.content", r"Order #\d+"),
        match_header_equals("x-tenant"),
    )
    assert combined(rec, inc)
    assert match_any(match_json_subset(["temperature"]), match_path())(rec, inc)
    assert not match_any(match_json_subset(["temperature"]))(rec, inc)


@pytest.mark.parametrize(
    "recorded_body,incoming_body,keys,expected",
    [
        ("plain text", {"other": 1}, ["model"], False),
        (None, None, ["model"], False),
        ({}, {}, ["model"], False),
        ({"model": None}, {}, ["model"], False),
        ({}, {"model": None}, ["model"], False),
        ({"model": None}, {"model": None}, ["model"], True),
        ({"model": "a"}, {"model": "a"}, ["model"], True),
        ({"model": "a"}, {"model": "b"}, ["model"], False),
        ({"model": "a"}, {"model": "a"}, ["model", "missing"], False),
        ({"nested": {}}, {"nested": {}}, ["nested.value"], False),
        ({"items": []}, {"items": []}, ["items.0.id"], False),
        ({"items": [{"id": 1}]}, {"items": []}, ["items.0.id"], False),
        ({"items": [{"id": None}]}, {"items": [{"id": None}]}, ["items.0.id"], True),
        ({"item": {"id": 1}}, {"item": {"id": 1, "extra": 2}}, ["item"], False),
        ({"value": True}, {"value": 1}, ["value"], True),
        ({}, {}, [], True),
    ],
)
def test_match_json_subset_selected_paths(
    recorded_body: object, incoming_body: object, keys: list[str], expected: bool
) -> None:
    assert match_json_subset(keys)(_req(body=recorded_body), _req(body=incoming_body)) is expected


@pytest.mark.parametrize(
    "recorded_body,incoming_body,expected",
    [
        ([{"id": 1}], [{"id": 1, "extra": 2}], True),
        ({"items": [{"id": 1}]}, {"items": [{"id": 1, "extra": 2}]}, True),
        ([[{"id": 1}]], [[{"id": 1, "extra": 2}]], True),
        ([{"item": {"id": 1}}], [{"item": {"id": 1, "extra": 2}}], True),
        ([{"id": 1}], [{"id": 2, "extra": 2}], False),
        ([{"id": 1}], [{}], False),
        ([{"id": 1}, {"id": 2}], [{"id": 2}, {"id": 1}], False),
        ([{"id": 1}], [{"id": 1}, {"id": 2}], False),
        ([{"id": 1}, {"id": 2}], [{"id": 1}], False),
        ([], [], True),
        ([], [{}], False),
        ([1, 2], [1, 2], True),
        ([1, 2], [1, 3], False),
        ([True], [1], True),
        ([None], [None], True),
        ([{"id": 1}], {"id": 1}, False),
        ([1], "1", False),
    ],
)
def test_match_json_subset_lists_are_recursive_ordered_and_equal_length(
    recorded_body: object, incoming_body: object, expected: bool
) -> None:
    assert match_json_subset()(_req(body=recorded_body), _req(body=incoming_body)) is expected


def test_match_json_subset_end_to_end_in_tape_session(tmp_path: Path) -> None:
    cassette_path = tmp_path / "subset_e2e.tape.json"
    transport = httpx.MockTransport(
        lambda r: httpx.Response(
            200,
            json={
                "id": "1",
                "model": "gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": "subset ok"}}],
            },
        )
    )
    with tape(cassette_path, mode=TapeMode.RECORD):
        with httpx.Client(transport=transport) as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )

    # Extra fields at the root and inside messages do not change the recorded subset.
    with tape(cassette_path, mode=TapeMode.REPLAY, custom_matcher=match_json_subset()) as session:
        with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi", "name": "caller"}],
                    "trace_id": "abc-123",
                    "temperature": 0.2,
                },
            )
            assert resp.status_code == 200
            assert session.call_count == 1


def test_composable_matchers_with_tape_session(tmp_path: Path) -> None:
    cassette_path = tmp_path / "matcher.tape.json"
    transport = httpx.MockTransport(
        lambda r: httpx.Response(
            200,
            json={
                "id": "1",
                "model": "gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": "matched"}}],
            },
        )
    )
    with tape(cassette_path, mode=TapeMode.RECORD):
        with httpx.Client(transport=transport) as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "ticket-1"}],
                },
            )

    matcher = match_all(
        match_method(),
        match_path(),
        match_json_subset(["model"]),
        match_json_regex("messages.0.content", r"^ticket-\d+$"),
    )
    with tape(cassette_path, mode=TapeMode.REPLAY, custom_matcher=matcher) as session:
        with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "ticket-42"}],
                },
            )
            assert resp.status_code == 200
            assert session.call_count == 1


# =============================================================================
# Reproduction tests for issue: Add match_not(), match_query_param(), match_url_regex()
# and Cohere preamble stripping in match_without_system_prompt()
# =============================================================================


def test_match_not_exists():
    """match_not() should exist and negate a matcher's result."""

    rec = request(body={"model": "gpt-4o"})
    inc = request(body={"model": "gpt-4o"})

    # match_not should negate the inner matcher
    assert match_not(match_method())(rec, inc) is False
    assert match_not(match_path())(rec, inc) is False

    # Different paths: match_path returns False, so match_not(match_path()) is True
    rec_diff_path = request(url="https://api.openai.com/v1/chat/completions")
    inc_diff_path = request(url="https://api.anthropic.com/v1/messages")
    assert match_not(match_path())(rec_diff_path, inc_diff_path) is True


def test_match_query_param_exists():
    """match_query_param() should match URL query parameters."""

    rec = request(url="https://api.openai.com/v1/chat?tenant=acme&version=1")
    inc = request(url="https://api.openai.com/v1/chat?tenant=acme&version=1")
    inc_diff = request(url="https://api.openai.com/v1/chat?tenant=other&version=2")

    # Match exact query param value
    assert match_query_param("tenant", "acme")(rec, inc) is True
    assert match_query_param("tenant", "acme")(rec, inc_diff) is False

    # Match query param existence without value check - both must have the param
    assert match_query_param("tenant")(rec, inc) is True
    assert match_query_param("tenant")(rec, inc_diff) is True  # Both have tenant param
    assert match_query_param("missing")(rec, inc) is False


def test_match_url_regex_exists():
    """match_url_regex() should match URL patterns using regex."""

    rec = request(url="https://api.openai.com/v1/models/gpt-4o/chat/completions")
    inc = request(url="https://api.openai.com/v1/models/gpt-4o/chat/completions")
    inc_diff = request(url="https://api.anthropic.com/v1/messages")

    # Match URL with regex pattern
    assert match_url_regex(r"/models/[^/]+/chat/completions")(rec, inc) is True
    assert match_url_regex(r"/models/[^/]+/chat/completions")(rec, inc_diff) is False

    # Case-insensitive matching
    assert (
        match_url_regex(r"/MODELS/[^/]+/CHAT/COMPLETIONS", case_sensitive=False)(rec, inc) is True
    )


def test_match_not_composition():
    """match_not() should compose with match_all and match_any."""

    rec = request(url="https://api.openai.com/v1/chat/completions")
    inc = request(url="https://api.openai.com/v1/chat/completions")

    # match_not composed with match_all
    assert (
        match_all(
            match_not(match_method()),  # This will be False since methods match
            match_path(),
        )(rec, inc)
        is False
    )

    # match_not composed with match_any
    assert (
        match_any(
            match_not(match_path()),  # This will be False since paths match
            match_method(),
        )(rec, inc)
        is True
    )


def test_match_query_param_with_match_all():
    """match_query_param() should compose with other matchers."""

    rec = request(url="https://api.openai.com/v1/chat?tenant=acme", body={"model": "gpt-4o"})
    inc = request(url="https://api.openai.com/v1/chat?tenant=acme", body={"model": "gpt-4o"})
    inc_diff = request(url="https://api.openai.com/v1/chat?tenant=acme", body={"model": "gpt-3.5"})

    combined = match_all(match_query_param("tenant", "acme"), match_json_subset(["model"]))
    assert combined(rec, inc) is True
    assert combined(rec, inc_diff) is False


def test_match_url_regex_with_match_any():
    """match_url_regex() should compose with match_any."""

    openai_req = request(url="https://api.openai.com/v1/chat/completions")
    anthropic_req = request(url="https://api.anthropic.com/v1/messages")

    combined = match_any(
        match_url_regex(r"openai"),
        match_url_regex(r"anthropic"),
    )
    assert combined(openai_req, openai_req) is True
    assert combined(anthropic_req, anthropic_req) is True


# =============================================================================
# Reproduction tests for Cohere/Gemini system-prompt stripping in match_without_system_prompt()
# =============================================================================


def test_match_without_system_prompt_strips_cohere_preamble():
    """match_without_system_prompt() should strip Cohere's 'preamble' field."""
    from rhinotape import match_without_system_prompt

    # Cohere-style request with preamble
    cohere_with_preamble = request(
        body={
            "preamble": "You are a helpful assistant",
            "prompt": "What is 2+2?",
        }
    )
    cohere_without_preamble = request(
        body={
            "prompt": "What is 2+2?",
        }
    )

    # Both should match after stripping preamble
    assert match_without_system_prompt()(cohere_with_preamble, cohere_without_preamble) is True


def test_match_without_system_prompt_strips_gemini_system_instruction():
    """match_without_system_prompt() should strip Gemini REST's 'system_instruction' field."""
    from rhinotape import match_without_system_prompt

    # Gemini-style request with system_instruction
    gemini_with_sys_inst = request(
        body={
            "system_instruction": {"parts": [{"text": "You are a helpful assistant"}]},
            "contents": [{"role": "user", "parts": ["What is 2+2?"]}],
        }
    )
    gemini_without_sys_inst = request(
        body={
            "contents": [{"role": "user", "parts": ["What is 2+2?"]}],
        }
    )

    # Both should match after stripping system_instruction
    assert match_without_system_prompt()(gemini_with_sys_inst, gemini_without_sys_inst) is True


def test_match_without_system_prompt_strips_all_system_fields():
    """match_without_system_prompt() should strip all system-related fields including preamble."""
    from rhinotape import match_without_system_prompt

    # Request with all system fields
    full_request = request(
        body={
            "system": "System prompt 1",
            "instructions": "System prompt 2",
            "systemInstruction": {"parts": [{"text": "System prompt 3"}]},
            "preamble": "System prompt 4",
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )
    minimal_request = request(
        body={
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )

    # Both should match after stripping all system fields
    assert match_without_system_prompt()(full_request, minimal_request) is True


def test_match_without_system_prompt_strips_system_from_messages():
    """match_without_system_prompt() should strip system-role messages from message arrays."""
    from rhinotape import match_without_system_prompt

    # Request with system message in messages array
    with_system_msg = request(
        body={
            "messages": [
                {"role": "system", "content": "Be brief"},
                {"role": "user", "content": "Hello"},
            ],
        }
    )
    without_system_msg = request(
        body={
            "messages": [
                {"role": "user", "content": "Hello"},
            ],
        }
    )

    # Both should match after stripping system-role messages
    assert match_without_system_prompt()(with_system_msg, without_system_msg) is True


def test_match_without_system_prompt_strips_developer_role():
    """match_without_system_prompt() should strip developer-role messages as system messages."""
    from rhinotape import match_without_system_prompt

    with_developer_msg = request(
        body={
            "messages": [
                {"role": "developer", "content": "You are a tester"},
                {"role": "user", "content": "Hello"},
            ],
        }
    )
    without_developer_msg = request(
        body={
            "messages": [
                {"role": "user", "content": "Hello"},
            ],
        }
    )

    # Both should match after stripping developer-role messages
    assert match_without_system_prompt()(with_developer_msg, without_developer_msg) is True
