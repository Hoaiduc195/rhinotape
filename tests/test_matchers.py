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
from rhinotape.matchers import match_system_prompt, match_without_system_prompt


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


def test_match_not_composition() -> None:
    """match_not() should negate a wrapped matcher using _req."""
    matcher = match_not(match_method())
    assert matcher(_req(method="GET"), _req(method="POST"))
    assert not matcher(_req(method="GET"), _req(method="GET"))


def test_match_url_regex_with_match_any() -> None:
    """match_url_regex() should match URLs by regex and compose with match_any."""
    matcher = match_any(
        match_url_regex(r"^https://api\.example\.com/v\d+/users$"),
        match_url_regex(r"/health$"),
    )
    assert matcher(
        _req(url="https://api.example.com/v2/users"),
        _req(url="https://api.example.com/v2/users"),
    )
    assert not matcher(
        _req(url="https://api.example.com/v2/orders"),
        _req(url="https://api.example.com/v2/orders"),
    )


def test_match_query_param_with_match_all() -> None:
    """match_query_param() should compose cleanly with match_all."""
    matcher = match_all(
        match_method(),
        match_query_param("page", "2"),
    )
    assert matcher(
        _req(method="GET", url="https://example.com/items?page=2&limit=10"),
        _req(method="GET", url="https://example.com/items?page=2&limit=50"),
    )


def test_match_query_param_decoding_and_edge_cases() -> None:
    """match_query_param() handles %20/+ spaces, encoded names, blanks, and duplicates."""
    m_space = match_query_param("q", "hello world")
    assert m_space(
        _req(url="https://example.com/search?q=hello%20world"),
        _req(url="https://example.com/search?q=hello%20world"),
    )
    assert m_space(
        _req(url="https://example.com/search?q=hello+world"),
        _req(url="https://example.com/search?q=hello+world"),
    )
    assert m_space(
        _req(url="https://example.com/search?q=hello%20world"),
        _req(url="https://example.com/search?q=hello+world"),
    )

    m_enc_name = match_query_param("user name", "alice smith")
    assert m_enc_name(
        _req(url="https://example.com/profile?user%20name=alice%20smith"),
        _req(url="https://example.com/profile?user+name=alice+smith"),
    )

    assert match_query_param("tag", "b")(
        _req(url="https://example.com/items?tag=a&tag=b"),
        _req(url="https://example.com/items?tag=a&tag=b"),
    )
    assert not match_query_param("tag", "c")(
        _req(url="https://example.com/items?tag=a&tag=b"),
        _req(url="https://example.com/items?tag=a&tag=b"),
    )

    m_blank = match_query_param("q", "")
    assert m_blank(
        _req(url="https://example.com/search?q="),
        _req(url="https://example.com/search?q="),
    )
    assert not m_blank(
        _req(url="https://example.com/search?q=nonempty"),
        _req(url="https://example.com/search?q=nonempty"),
    )

    m_presence = match_query_param("q", None)
    assert m_presence(
        _req(url="https://example.com/search?q="),
        _req(url="https://example.com/search?q=anything"),
    )
    assert not m_presence(
        _req(url="https://example.com/search?other=1"),
        _req(url="https://example.com/search?other=1"),
    )


def test_match_system_prompt_gemini_snake_case() -> None:
    """match_system_prompt() should extract Gemini snake_case system_instruction."""
    matcher = match_system_prompt()
    rec = _req(
        method="POST",
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent",
        body={"system_instruction": {"parts": [{"text": "You are a helpful coding assistant."}]}},
    )
    inc = _req(
        method="POST",
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent",
        body={"system_instruction": {"parts": [{"text": "You are a helpful coding assistant."}]}},
    )
    mismatch = _req(
        method="POST",
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent",
        body={"system_instruction": {"parts": [{"text": "Different instructions."}]}},
    )
    assert matcher(rec, inc)
    assert not matcher(rec, mismatch)


def test_match_without_system_prompt_strips_gemini_snake_case() -> None:
    """match_without_system_prompt() ignores Gemini snake_case system_instruction."""
    matcher = match_without_system_prompt()
    rec = _req(
        method="POST",
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent",
        body={
            "system_instruction": {"parts": [{"text": "Prompt A"}]},
            "contents": [{"parts": [{"text": "Hello"}]}],
        },
    )
    inc = _req(
        method="POST",
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent",
        body={
            "system_instruction": {"parts": [{"text": "Prompt B"}]},
            "contents": [{"parts": [{"text": "Hello"}]}],
        },
    )
    assert matcher(rec, inc)
