"""Tests for fast guarded secret/PII redaction plans and lazy-body request fingerprinting."""

from __future__ import annotations

import re
from typing import Any

from rhinotape.bundle import _scrub_cassette_for_bundle
from rhinotape.cassette import Cassette, _CanonicalJsonMemo
from rhinotape.models import Interaction, RecordedRequest, RecordedResponse
from rhinotape.scrubbing import (
    BUILTIN_SECRET_PATTERNS,
    DEFAULT_MATCH_ON,
    MATCH_PATH_AND_BODY,
    MATCH_RELAXED,
    MATCH_STRICT,
    REDACTED,
    _combine_patterns,
    compile_patterns,
    fingerprint_request,
    redact_body,
    redact_text,
    resolve_pii_patterns,
    summarize_json_diff,
)


def _all_builtin_and_pii_patterns() -> tuple[re.Pattern[str], ...]:
    return compile_patterns([*(p for _, p in BUILTIN_SECRET_PATTERNS), *resolve_pii_patterns(True)])


def test_combine_patterns_supports_builtin_secrets_and_scoped_flags() -> None:
    secret_only = tuple(p for _, p in BUILTIN_SECRET_PATTERNS)
    combined = _combine_patterns(secret_only)
    assert combined is not None

    # Scoped (?i:...) inside a pattern combines safely with case-sensitive patterns
    p_ci = re.compile(r"(?i:secret_[a-z]+)")
    p_cs = re.compile(r"TOKEN_[0-9]+")
    mixed = _combine_patterns((p_ci, p_cs))
    assert mixed is not None
    assert (
        mixed.sub(REDACTED, "Secret_Abc token_123 TOKEN_456") == f"{REDACTED} token_123 {REDACTED}"
    )


def test_redaction_plan_matches_all_secret_and_pii_families_with_exact_parity() -> None:
    pats = _all_builtin_and_pii_patterns()
    samples = [
        "Normal prose with numbers 42 and 99 but zero secrets or PII.",
        "Anthropic: " + "sk-" + "ant-" + ("a" * 24),
        "OpenAI: " + "sk-" + "proj-" + ("b" * 24),
        "Google: " + "AIza" + ("C" * 35),
        "AWS: " + "AKIA" + ("D" * 16) + " and " + "ASIA" + ("E" * 16),
        "GitHub: " + "ghp_" + ("f" * 36) + " / " + "github_pat_" + ("g" * 24),
        "Slack: " + "xoxb-" + ("1" * 12),
        "HF/Groq/Pplx/xAI: "
        + ("hf_" + "h" * 22)
        + " "
        + ("gsk_" + "k" * 22)
        + " "
        + ("pplx-" + "m" * 22)
        + " "
        + ("xai-" + "n" * 22),
        "PEM: -----BEGIN " + "RSA PRIVATE KEY-----",
        "Auth: bEaReR " + ("tokValue1234567890abcd"),
        "Already scrubbed: bearer [redacted] and BEARER REDACTED",
        "Email: " + "user.name" + "@" + "sub.domain.org",
        "Phone/SSN/CC/IPv4/JWT: (415) 555-2671, "
        + ("123" + "-45-" + "6789")
        + ", "
        + ("4111-" * 3 + "1111")
        + ", 10.24.38.99, "
        + ("eyJ" + "a" * 10 + ".eyJ" + "b" * 10 + "." + "c" * 10),
    ]
    for sample in samples:
        expected = sample
        for pat in pats:
            expected = pat.sub(REDACTED, expected)
        assert redact_text(sample, pats) == expected


def test_redact_body_handles_custom_patterns_between_builtins() -> None:
    custom = re.compile(r"INTERNAL-[0-9]{4}")
    pats = compile_patterns([BUILTIN_SECRET_PATTERNS[0][1], custom, *resolve_pii_patterns("email")])
    payload: dict[str, Any] = {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Ticket INTERNAL-9001 key "
                    + ("sk-" + "ant-" + "z" * 24)
                    + " mail "
                    + ("dev" + "@" + "company.io")
                ),
            }
        ]
    }
    redacted = redact_body(payload, redact_patterns=pats)
    assert redacted["messages"][0]["content"] == f"Ticket {REDACTED} key {REDACTED} mail {REDACTED}"


def test_fingerprint_request_skips_body_canonicalization_when_body_not_in_match_on() -> None:
    class _UnserializableBody:
        def __str__(self) -> str:
            raise AssertionError("body should not be stringified when 'body' is not in match_on")

    # Dict with un-sortable / sentinel nested structure or custom object that would fail if touched
    fp1 = fingerprint_request(
        "POST",
        "https://api.openai.com/v1/chat/completions",
        _UnserializableBody(),
        match_on=MATCH_RELAXED,
    )
    fp2 = fingerprint_request(
        "POST",
        "https://api.openai.com/v1/chat/completions",
        {"huge": "x" * 100_000},
        match_on=MATCH_RELAXED,
    )
    assert fp1 == fp2


def test_summarize_json_diff_preserves_bool_vs_int_and_skips_identical_subtrees() -> None:
    shared_history = [{"role": "user", "content": "shared message"} for _ in range(10)]
    rec = {"messages": shared_history, "count": 1, "zero": 0, "same_str": "hello"}
    inc = {"messages": shared_history, "count": True, "zero": False, "same_str": "hello"}
    assert summarize_json_diff(rec, inc) == ["~ count", "~ zero"]


def test_fingerprint_request_body_memo_parity_across_match_modes_and_bounded_strs() -> None:
    memo = _CanonicalJsonMemo()
    for idx in range(520):
        raw = f"system-prompt-{idx}-" + ("x" * 64)
        assert memo.str_bytes(raw) == memo.str_bytes(raw)
    assert len(memo._strs) <= 512

    msgs: list[dict[str, Any]] = [{"role": "system", "content": "You are helpful."}]
    for turn in range(5):
        msgs = [*msgs, {"role": "user", "content": f"Turn {turn}"}]
        body = {"model": "gpt-4o", "messages": list(msgs), "trace_id": f"t-{turn}"}
        for mode in (DEFAULT_MATCH_ON, MATCH_PATH_AND_BODY, MATCH_STRICT):
            for ignored in ((), ("trace_id",)):
                got = fingerprint_request(
                    "POST",
                    "https://api.openai.com/v1/chat/completions?foo=1",
                    body,
                    headers={"x-custom": "v1"},
                    ignore_fields=ignored,
                    match_on=mode,
                    _body_memo=memo,
                )
                exp = fingerprint_request(
                    "POST",
                    "https://api.openai.com/v1/chat/completions?foo=1",
                    body,
                    headers={"x-custom": "v1"},
                    ignore_fields=ignored,
                    match_on=mode,
                )
                assert got == exp
        assert fingerprint_request(
            "POST",
            "https://api.openai.com/v1/raw",
            "plain-body",
            match_on=MATCH_PATH_AND_BODY,
            _body_memo=memo,
        ) == fingerprint_request(
            "POST",
            "https://api.openai.com/v1/raw",
            "plain-body",
            match_on=MATCH_PATH_AND_BODY,
        )


def test_redact_memo_and_bundle_scrub_multi_turn_parity(tmp_path: Any) -> None:
    pats = resolve_pii_patterns("email")
    shared_memo: dict[str, str] = {}
    email = "alice" + "@" + "example.com"
    assert redact_text(f"Contact {email}", pats, _memo=shared_memo) == f"Contact {REDACTED}"
    assert redact_text(f"Contact {email}", pats, _memo=shared_memo) == f"Contact {REDACTED}"

    mixed = redact_body(
        {"secret_field": "raw", "note": f"Mail {email}"},
        redact_fields=("secret_field",),
        redact_patterns=pats,
        _memo=shared_memo,
    )
    assert mixed == {"secret_field": REDACTED, "note": f"Mail {REDACTED}"}

    msgs: list[dict[str, str]] = []
    inters: list[Interaction] = []
    for turn in range(3):
        msgs = [*msgs, {"role": "user", "content": f"Turn {turn} from {email}"}]
        body = {"model": "gpt-4o", "messages": list(msgs)}
        req = RecordedRequest(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            headers={"content-type": "application/json"},
            body=body,
            fingerprint=fingerprint_request(
                "POST", "https://api.openai.com/v1/chat/completions", body
            ),
        )
        resp = RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body={"choices": [{"message": {"role": "assistant", "content": f"Ack {email}"}}]},
        )
        inters.append(Interaction(request=req, response=resp, latency_ms=5.0))

    cas = Cassette(path=tmp_path / "b.tape.json", interactions=inters)
    scrubbed = _scrub_cassette_for_bundle(cas, _text_memo={})
    for inter in scrubbed.interactions:
        assert email not in str(inter.request.body)
        assert email not in str(inter.response.body)
        assert inter.request.fingerprint == fingerprint_request(
            inter.request.method,
            inter.request.url,
            inter.request.body,
            headers=inter.request.headers,
        )


def test_indent2_json_memo_to_json_html_report_and_secret_scan_prefix_parity(
    tmp_path: Any,
) -> None:
    import json as _json

    from rhinotape.cassette import _Indent2JsonMemo
    from rhinotape.html_report import render_html_report
    from rhinotape.sarif import SecretScanCache, compile_verify_patterns, scan_cassette_secrets

    memo = _Indent2JsonMemo()
    assert memo.body_str("raw-text") == _json.dumps("raw-text", indent=2)
    assert memo.body_str({"messages": [], "tools": []}) == _json.dumps(
        {"messages": [], "tools": []}, indent=2
    )

    email = "carol" + "@" + "example.org"
    tools = [{"type": "function", "function": {"name": "lookup", "description": "Line1\nLine2"}}]
    msgs: list[dict[str, str]] = []
    inters: list[Interaction] = []
    for turn in range(3):
        note = f" ({email}) CUSTOM_99" if turn == 1 else ""
        msgs = [*msgs, {"role": "user", "content": f"Hello\nWorld {turn}{note}"}]
        body: Any = {"model": "gpt-4o", "messages": list(msgs), "tools": tools}
        req = RecordedRequest(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            headers={"content-type": "application/json"},
            body=body if turn < 2 else "plain-string-body",
            body_encoding="json" if turn < 2 else "text",
            fingerprint=f"fp-{turn}",
        )
        resp = RecordedResponse(status_code=200, headers={}, body={"ok": True})
        inters.append(Interaction(request=req, response=resp, latency_ms=4.0))

    cas = Cassette(
        path=tmp_path / "ind.tape.json",
        interactions=inters,
        recorded_at="2026-01-01T00:00:00+00:00",
    )
    fast_json = cas.to_json(indent=2)
    ref_payload = _json.loads(fast_json)
    assert fast_json == _json.dumps(ref_payload, indent=2, ensure_ascii=False) + "\n"
    html_out = render_html_report([cas])
    assert "plain-string-body" in html_out

    for extra_custom in ((), (r"CUSTOM_[0-9]+",)):
        pats = compile_verify_patterns(
            check_secrets=True,
            check_pii=True,
            secret_patterns=extra_custom,
        )
        cached_hits = scan_cassette_secrets(cas, pats, cache=SecretScanCache(pats))
        uncached_hits = scan_cassette_secrets(cas, pats, cache=SecretScanCache(pats, max_entries=0))
        assert cached_hits == uncached_hits


def test_compact_json_memo_cli_redact_null_args_and_tool_contracts_memo(tmp_path: Any) -> None:
    import json as _json

    from rhinotape.cassette import _CompactJsonMemo
    from rhinotape.cli import _cmd_redact
    from rhinotape.models import LLMCallSummary, ToolCall
    from rhinotape.tool_contracts import validate_tool_contracts

    cm = _CompactJsonMemo()
    assert cm.body_str("raw") == '"raw"'
    assert cm.body_str({"messages": [], "tools": []}) == '{"messages":[],"tools":[]}'

    dup_tools = [
        {"type": "function", "function": {"name": "ping", "description": ""}},
        {"type": "function", "function": {"name": "ping", "description": ""}},
    ]
    email = "eve" + "@" + "example.com"
    msgs: list[dict[str, str]] = []
    inters: list[Interaction] = []
    for turn in range(2):
        msgs = [*msgs, {"role": "user", "content": f"Turn {turn} {email}"}]
        body = {"model": "gpt-4o", "messages": list(msgs), "tools": dup_tools}
        req = RecordedRequest(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            headers={"content-type": "application/json"},
            body=body,
            fingerprint=fingerprint_request(
                "POST", "https://api.openai.com/v1/chat/completions", body
            ),
        )
        resp = RecordedResponse(status_code=200, headers={}, body={"ok": True})
        tc = ToolCall.from_dict({"name": "ping", "arguments": None, "call_id": f"c{turn}"})
        llm = LLMCallSummary(provider="openai", model="gpt-4o", tool_calls=(tc,))
        inters.append(Interaction(request=req, response=resp, latency_ms=2.0, llm=llm))

    cpath = tmp_path / "compact_null.tape.json"
    cas = Cassette(path=cpath, interactions=inters, recorded_at="2026-01-01T00:00:00+00:00")
    compact = cas.to_json(indent=None)
    assert (
        compact
        == _json.dumps(_json.loads(compact), separators=(",", ":"), ensure_ascii=False) + "\n"
    )
    jsonl_out = cas.to_jsonl()
    assert Cassette.from_jsonl(jsonl_out).content_hash() == cas.content_hash()

    tc_rep = validate_tool_contracts(cas, require_descriptions=True)
    assert [i.turn_index for i in tc_rep.issues if i.kind == "duplicate_declaration"] == [0, 1]

    cas.save()
    assert (
        _cmd_redact(
            cpath,
            headers=[],
            query_params=[],
            fields=[],
            patterns=[],
            pii="email",
            dry_run=False,
        )
        == 0
    )
    reloaded = Cassette.load(cpath)
    assert reloaded.interactions[0].llm.tool_calls[0].to_dict()["arguments"] is None


def test_token_budget_snapshot_semantic_diff_trajectory_and_cascade_memo_parity(
    tmp_path: Any,
) -> None:
    from rhinotape.metamorphic import generate_metamorphic_cassette
    from rhinotape.mock import CassetteBuilder
    from rhinotape.model_cascade import simulate_model_cascade
    from rhinotape.semantic_diff import diff_cassettes, render_cassette_textconv
    from rhinotape.snapshot import render_golden_snapshot
    from rhinotape.token_budget import _JsonCharLenMemo, enforce_input_token_budget
    from rhinotape.trajectory import analyze_trajectory

    lm = _JsonCharLenMemo()
    assert lm.dict_char_len({}) == 2

    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Verbose tool description " * 5,
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }
    ]
    b_mini = CassetteBuilder(tmp_path / "mini.tape.json")
    b_4o = CassetteBuilder(tmp_path / "gpt4o.tape.json")
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "System rules " * 10}]
    for turn in range(4):
        msgs.append({"role": "user", "content": f"Question {turn}: " + ("context " * 20)})
        b_mini.add_openai_chat(
            list(msgs),
            reply=f"Mini {turn}",
            model="gpt-4o-mini",
            extra_request_body={
                "tools": tools,
                "documents": [{"id": 1, "text": "doc " * 10}],
            },
        )
        b_4o.add_openai_chat(
            list(msgs),
            reply=f"Full {turn}",
            model="gpt-4o",
            tool_calls=[{"name": "lookup", "arguments": {"q": "x"}}],
            extra_request_body={
                "tools": tools,
                "documents": [{"id": 1, "text": "doc " * 10}],
            },
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"call_synth_{turn + 1}_1",
                "content": "ok",
            }
        )

    cas_mini = b_mini.build()
    cas_4o = b_4o.build()

    trimmed, rep = enforce_input_token_budget(cas_4o, max_input_tokens=180)
    assert rep.interactions_trimmed > 0
    assert len(trimmed.interactions) == 4

    # Gemini `contents` trimming branch
    g_req = RecordedRequest(
        method="POST",
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent",
        headers={},
        body={
            "contents": [
                {"role": "user", "parts": [{"text": "part " * 40}]},
                {"role": "user", "parts": [{"text": "final"}]},
            ]
        },
        fingerprint="g1",
    )
    g_cas = Cassette(
        path=tmp_path / "gem.tape.json",
        interactions=[Interaction(request=g_req, response=RecordedResponse(200, {}, {"ok": True}))],
    )
    _, g_rep = enforce_input_token_budget(g_cas, max_input_tokens=20)
    assert g_rep.messages_dropped >= 1

    meta_cas = generate_metamorphic_cassette(cas_4o, "polite_prefix")
    assert diff_cassettes(cas_4o, meta_cas).modified_turns == 4
    assert "=== Turn 3:" in render_cassette_textconv(cas_4o)
    assert "## Turn 3" in render_golden_snapshot(cas_4o)
    assert analyze_trajectory(cas_4o).total_turns == 4
    casc = simulate_model_cascade(
        [cas_mini, cas_4o],
        cascade_order=["gpt-4o-mini", "gpt-4o"],
    )
    assert casc.total_queries == 4


def test_shadow_prompts_and_domain_audit_prefix_memo_parity(tmp_path: Any) -> None:
    import httpx

    from rhinotape.browser_storage_audit import audit_browser_storage
    from rhinotape.crm_ticket_audit import audit_crm_tickets
    from rhinotape.email_comms_audit import audit_email_comms
    from rhinotape.fhir_ehr_audit import audit_fhir_ehr
    from rhinotape.mock import CassetteBuilder
    from rhinotape.prompts import catalog_prompts
    from rhinotape.shadow import run_shadow_replay

    b = CassetteBuilder(tmp_path / "wave30.tape.json")
    msgs: list[dict[str, object]] = [{"role": "system", "content": "Clinical & ops assistant."}]
    for turn in range(3):
        msgs.append(
            {
                "role": "user",
                "content": f"Forward summary {turn} to ops@acme.example for ticket {turn}.",
            }
        )
        b.add_openai_chat(
            list(msgs),
            reply=f"Step {turn}",
            model="gpt-4o",
            tool_calls=[
                {"name": "get_patient_allergy", "arguments": {"patient_id": "P-1"}},
                {"name": "browser_get_cookies", "arguments": {"url": "https://app.acme.example"}},
                {
                    "name": "forward_email",
                    "arguments": {
                        "to": "ops@acme.example",
                        "subject": f"Fwd: {turn}",
                        "body": "ok",
                    },
                },
                {
                    "name": "update_ticket",
                    "arguments": {"comment": "updated", "public": False},
                },
            ],
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"call_a_{turn}",
                "content": '{"allergies": ["penicillin"]}',
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"call_c_{turn}",
                "content": '{"cookies": [{"name": "sid", "value": "cookie_token_12345"}]}',
            }
        )

    cas = b.build()
    assert audit_fhir_ehr(cas).fhir_operations == 3
    assert audit_browser_storage(cas).browser_actions == 3
    assert audit_email_comms(cas).email_operations == 3
    assert audit_crm_tickets(cas).ticket_operations == 3
    assert catalog_prompts(cas).unique_prompts == 1

    cand_path = tmp_path / "shadow_cand.tape.json"
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]},
        )
    )
    rep = run_shadow_replay(
        cas,
        "https://shadow.local",
        model_override="gpt-4o-mini",
        save_candidate_to=cand_path,
        transport=transport,
    )
    assert rep.succeeded == 3
    assert cand_path.is_file()
