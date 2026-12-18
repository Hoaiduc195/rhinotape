"""Security & performance regression tests for scrubbing, SSE redaction, SARIF, and HTML."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from rhinotape import (
    CassetteBuilder,
    RecordedRequest,
    build_verify_sarif,
    render_html_report,
    resolve_pii_patterns,
)
from rhinotape.parsers import parse_sse_events, redact_stream_chunks
from rhinotape.scrubbing import (
    BUILTIN_SECRET_PATTERNS,
    REDACTED,
    find_closest_request,
    format_request_diff,
    normalize_json_array_order,
    redact_body,
    redact_text,
    scrub_url,
    strip_ignored_fields,
)


def test_pem_private_key_redacts_entire_key_body() -> None:
    pem = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEpAIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7M\n"
        "ABCD1234567890+/==\n"
        "-----END RSA PRIVATE KEY-----"
    )
    pats = [p for _, p in BUILTIN_SECRET_PATTERNS]
    out = redact_text(pem, pats)
    assert out == REDACTED
    assert "MIIEpAIBAAKCAQEA" not in out
    assert "END RSA PRIVATE KEY" not in out

    # JSON-escaped variant too
    escaped = pem.replace("\n", "\\n")
    assert redact_text(escaped, pats) == REDACTED


def test_bearer_colon_basic_and_gcp_oauth_secret_patterns() -> None:
    pats = [p for _, p in BUILTIN_SECRET_PATTERNS]
    assert "secret999" not in redact_text("Bearer keyid12345:secret999888777", pats)
    assert "dXNlcjpwYXNz" not in redact_text("Basic dXNlcjpwYXNzd29yZDEyMzQ1Ng==", pats)
    assert "ya29." not in redact_text("token=ya29.a0AfB_byC1234567890abcdefXYZ", pats)


def test_scrub_url_fragments_semicolons_azure_and_whitespace() -> None:
    u1 = "https://app.example.com/cb#access_token=tok123&api_key=k999&tab=main"
    s1 = scrub_url(u1)
    assert "tok123" not in s1
    assert "k999" not in s1
    assert "tab=main" in s1

    u2 = "https://aoai.openai.azure.com/chat?api-key=azsecret&subscription-key=subsecret"
    s2 = scrub_url(u2)
    assert "azsecret" not in s2
    assert "subsecret" not in s2

    u3 = "  https://user:pass@api.example.com/v1?foo=1;api_key=semiSecret&%20token=wsSecret"
    s3 = scrub_url(u3)
    assert "pass" not in s3
    assert "semiSecret" not in s3
    assert "wsSecret" not in s3


def test_redact_body_scrubs_dict_keys_and_handles_verbose_regex_and_unicode_digits() -> None:
    pats = resolve_pii_patterns("email")
    body = {"alice@example.com": {"contact": "bob@example.com"}}
    redacted = redact_body(body, redact_patterns=pats)
    assert "alice@example.com" not in json.dumps(redacted)
    assert "bob@example.com" not in json.dumps(redacted)

    # re.VERBOSE comment must not swallow subsequent patterns
    vpats = [
        re.compile("secret_one # trailing comment", re.VERBOSE),
        re.compile("\nsecret_two\n", re.VERBOSE),
    ]
    out = redact_text("secret_one and secret_two", vpats)
    assert out == f"{REDACTED} and {REDACTED}"

    # Unicode superscript digit must not raise ValueError
    assert strip_ignored_fields([{"a": 1}], ["²"]) == [{"a": 1}]
    assert redact_body([{"a": 1}], redact_fields=["²"]) == [{"a": 1}]


def test_normalize_json_array_order_nested_root_and_escaped_dots() -> None:
    b1 = {"tools": [{"name": "a", "req": ["x", "y"]}, {"name": "a", "req": ["x", "z"]}]}
    b2 = {"tools": [{"name": "a", "req": ["x", "z"]}, {"name": "a", "req": ["y", "x"]}]}
    assert normalize_json_array_order(b1, ["tools", "tools.*.req"]) == normalize_json_array_order(
        b2, ["tools", "tools.*.req"]
    )
    assert normalize_json_array_order([3, 1, 2], ["$"]) == [1, 2, 3]
    assert strip_ignored_fields({"trace.id": "123", "keep": 1}, [r"trace\.id"]) == {"keep": 1}


def test_redact_stream_chunks_preserves_json_catches_newline_and_split_delta_secrets() -> None:
    email_pats = resolve_pii_patterns("email")
    secret_pats = tuple(p for _, p in BUILTIN_SECRET_PATTERNS)

    # 1. \n before email must NOT produce invalid JSON escape \[REDACTED]
    c1 = ['data: {"choices": [{"delta": {"content": "Hello\\nalice@example.com"}}]}\n\n']
    r1 = redact_stream_chunks(c1, email_pats)
    assert len(r1) == 1
    events1 = parse_sse_events("".join(r1))
    assert len(events1) == 1
    assert isinstance(events1[0][1], dict)
    assert events1[0][1]["choices"][0]["delta"]["content"] == f"Hello\n{REDACTED}"

    # 2. \n before API key inside JSON string must be caught (previously bypassed \b/lookbehind)
    c2 = [
        'data: {"choices":[{"delta":{"content":'
        '"Key:\\nsk-ant-api03-123456789012345678901234"}}]}\n\n'
    ]
    r2 = redact_stream_chunks(c2, secret_pats)
    assert "sk-ant-api03-" not in "".join(r2)
    events2 = parse_sse_events("".join(r2))
    assert events2[0][1]["choices"][0]["delta"]["content"] == f"Key:\n{REDACTED}"

    # 3. Secret split across two JSON SSE delta chunks must be caught and remain valid JSON
    c3 = [
        'data: {"choices":[{"delta":{"content":"sk-ant-api03-"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"123456789012345678901234"}}]}\n\n',
    ]
    r3 = redact_stream_chunks(c3, secret_pats)
    assert len(r3) == 2
    assert "sk-ant-api03-" not in "".join(r3)
    assert "123456789012345678901234" not in "".join(r3)
    events3 = parse_sse_events("".join(r3))
    assert all(isinstance(ev[1], dict) for ev in events3)

    # 4. Custom greedy regex must NOT eat closing JSON braces
    c4 = ['data: {"choices":[{"delta":{"content":"secret: top_value"}}]}\n\n']
    r4 = redact_stream_chunks(c4, [re.compile(r"secret:\s*.+")])
    events4 = parse_sse_events("".join(r4))
    assert events4[0][1]["choices"][0]["delta"]["content"] == REDACTED

    # 5. Empty chunk with zero-width regex must NOT raise IndexError
    assert redact_stream_chunks([""], [re.compile(r"^")]) == [""]

    # 6. redact_fields works on streaming chunks
    r6 = redact_stream_chunks(
        ['data: {"id":"req-1","choices":[{"delta":{"content":"hi"}}]}\n\n'],
        (),
        redact_fields=["id"],
    )
    events6 = parse_sse_events("".join(r6))
    assert events6[0][1]["id"] == REDACTED


def test_find_closest_request_fast_on_large_payloads() -> None:
    large_a = '{"item": "value", "flag": true}, ' * 800
    cands = [
        RecordedRequest("POST", "https://api.openai.com/v1/chat", {}, {"m": "A" + large_a}, "f1"),
        RecordedRequest("POST", "https://api.openai.com/v1/chat", {}, {"m": "Z" * 1000}, "f2"),
    ]
    inc = RecordedRequest("POST", "https://api.openai.com/v1/chat", {}, {"m": "B" + large_a}, "f3")
    t0 = time.perf_counter()
    closest = find_closest_request(inc, cands)
    diff = format_request_diff(inc, cands)
    dt = time.perf_counter() - t0
    assert closest is cands[0]
    assert "Changed JSON fields" in diff
    assert dt < 1.0


def test_sarif_uris_external_paths_and_html_csp(tmp_path: Path) -> None:
    ext_file = tmp_path / "my dir" / "a#b?c.tape.json"
    doc = build_verify_sarif(
        schema_errors=[{"path": str(ext_file), "error": "bad"}],
        stale_findings=[{"path": "", "age_days": 99, "max_age": "30d"}],
    )
    results = doc["runs"][0]["results"]
    loc0 = results[0]["locations"][0]["physicalLocation"]["artifactLocation"]
    assert loc0["uri"].startswith("file://")
    assert "uriBaseId" not in loc0
    assert "%23" in loc0["uri"] and "%3F" in loc0["uri"] and "%20" in loc0["uri"]
    assert "locations" not in results[1]

    rules_by_id = {r["id"]: r for r in doc["runs"][0]["tool"]["driver"]["rules"]}
    assert rules_by_id["RHINO004"]["defaultConfiguration"]["level"] == "error"

    cas = CassetteBuilder(tmp_path / "c.tape.json").add_openai_chat("hi", reply="ok").build()
    html_out = render_html_report([cas])
    assert "Content-Security-Policy" in html_out
