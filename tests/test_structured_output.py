"""Tests for structured JSON output pathology auditor and deterministic JSON repair."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_structured_outputs,
    render_structured_markdown,
    render_structured_text,
    repair_json_text,
    tape,
)
from rhinotape.cli import main


def test_clean_strict_json_outputs_pass(tmp_path: Path) -> None:
    cas = tmp_path / "clean_json.tape.json"
    CassetteBuilder().add_openai_chat(
        "Emit payload",
        reply='{"status": "ok", "count": 3}',
        extra_request_body={"response_format": {"type": "json_object"}},
    ).save(cas)

    rep = audit_structured_outputs(cas)
    assert rep.passed is True
    assert rep.structured_turns == 1
    assert rep.clean_turns == 1
    assert rep.repairable_turns == 0
    assert rep.unrecoverable_turns == 0
    assert "Structured Output JSON Audit: PASS" in render_structured_text(rep)


def test_repair_json_text_fixes_fences_prose_python_literals_commas_and_truncation() -> None:
    raw = 'Sure, here is your JSON:\n```json\n{"active": True, "note": "None", "items": [1, 2,\n```'
    # Wait: test fenced + python literals + trailing comma, plus truncated separately
    fenced_messy = '```json\n{"active": True, "empty": None, "tags": ["a", "b",]}\n```'
    obj1, steps1 = repair_json_text(fenced_messy)
    assert obj1 == {"active": True, "empty": None, "tags": ["a", "b"]}
    assert set(steps1) == {
        "strip_markdown_fence",
        "replace_python_literals",
        "remove_trailing_commas",
    }

    prose_wrapped = 'Sure! Here is the result:\n{"score": 99} Let me know if needed.'
    obj2, steps2 = repair_json_text(prose_wrapped)
    assert obj2 == {"score": 99}
    assert steps2 == ("strip_prose_wrapper",)

    trunc = '{"items": [1, 2'
    obj3, steps3 = repair_json_text(trunc)
    assert obj3 == {"items": [1, 2]}
    assert steps3 == ("close_truncated_delimiters",)
    _ = raw


def test_audit_structured_outputs_flags_str001_through_str004(tmp_path: Path) -> None:
    cas = tmp_path / "pathologies.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat(
        "Fence",
        reply='```json\n{"a": 1}\n```',
        extra_request_body={"response_format": {"type": "json_object"}},
    )
    b.add_openai_chat(
        "Prose",
        reply='Here is the JSON:\n{"b": 2}',
        extra_request_body={"response_format": {"type": "json_object"}},
    )
    b.add_openai_chat(
        "Truncated",
        reply='{"items": [10, 20',
        extra_request_body={"response_format": {"type": "json_object"}},
    )
    b.add_openai_chat(
        "TrailingComma",
        reply='{"ok": True,}',
        extra_request_body={"response_format": {"type": "json_schema"}},
    )
    b.save(cas)

    rep = audit_structured_outputs(cas)
    assert rep.passed is False
    assert rep.structured_turns == 4
    assert rep.repairable_turns == 4
    assert [i.rule_id for i in rep.issues] == ["STR001", "STR002", "STR003", "STR004"]
    assert "## Structured Output JSON Audit: `FAIL`" in render_structured_markdown(rep)


def test_session_assert_clean_structured_outputs_pass_and_fail(tmp_path: Path) -> None:
    ok_cas = tmp_path / "ok_struct.tape.json"
    CassetteBuilder().add_openai_chat(
        "JSON",
        reply='{"x": 1}',
        extra_request_body={"response_format": {"type": "json_object"}},
    ).save(ok_cas)

    with tape(ok_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_ok:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "JSON"}]},
            )
        s_ok.assert_clean_structured_outputs()

    bad_cas = tmp_path / "bad_struct.tape.json"
    CassetteBuilder().add_openai_chat("Prose", reply="Plain prose not json").save(bad_cas)

    with tape(bad_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_bad:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Prose"}]},
            )
        with pytest.raises(TapeAssertionError, match="STR004"):
            s_bad.assert_clean_structured_outputs(check_all_turns=True)


def test_structured_audit_cli_and_all_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas = tmp_path / "cli_str.tape.json"
    CassetteBuilder().add_openai_chat(
        "Schema",
        reply='```json\n{"k": 1}\n```',
        extra_request_body={"response_format": {"type": "json_object"}},
    ).save(cas)

    assert main(["structured-audit", str(cas), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "STR001"

    assert main(["structured-audit", str(cas), "--warn-only"]) == 0
    _ = capsys.readouterr()

    for sym in (
        "StructuredOutputIssue",
        "StructuredOutputReport",
        "audit_structured_outputs",
        "render_structured_markdown",
        "render_structured_text",
        "repair_json_text",
    ):
        assert sym in rhinotape.__all__


@pytest.mark.parametrize(
    ("provider", "declaration"),
    [
        ("responses", {"text": {"format": {"type": "json_object"}}}),
        ("responses", {"text": {"format": {"type": "json_schema", "schema": {}}}}),
        ("gemini", {"generation_config": {"response_mime_type": "application/json"}}),
        ("gemini", {"generation_config": {"response_schema": {}}}),
        ("gemini", {"generationConfig": {"responseSchema": {}}}),
        ("ollama", {"format": "json"}),
        ("ollama", {"format": {}}),
    ],
)
@pytest.mark.parametrize("reply", ['{"ok": true}', '```json\n{"ok": true}\n```', "invalid"])
def test_audit_provider_json_declarations(
    provider: str, declaration: dict[str, object], reply: str
) -> None:
    builder = CassetteBuilder()
    add = {
        "responses": builder.add_openai_responses,
        "gemini": builder.add_gemini_generate,
        "ollama": builder.add_ollama_chat,
    }[provider]
    add("Emit JSON", reply=reply, extra_request_body=declaration)
    report = audit_structured_outputs(builder.build())
    assert report.structured_turns == 1
    assert report.passed is (reply == '{"ok": true}')
    assert report.clean_turns == int(reply == '{"ok": true}')
    assert report.repairable_turns == int(reply.startswith("```"))
    assert report.unrecoverable_turns == int(reply == "invalid")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('Sure [JSON]: {"answer": 42}', {"answer": 42}),
        ('Result [1]: {"ok": true}', {"ok": True}),
        ('Sure [JSON]: [{"ok": true}]', [{"ok": True}]),
        ('Sure [JSON}: {"ok": true}', {"ok": True}),
        ('Sure [JSON]: {"ok": True,}', {"ok": True}),
        ('Sure [JSON]: {"items": [1, 2', {"items": [1, 2]}),
        (
            'Result [1]: [{"text": "escaped \\" } ]", "items": [1]}] done',
            [{"text": 'escaped " } ]', "items": [1]}],
        ),
    ],
)
def test_repair_skips_bracketed_prose(raw: str, expected: object) -> None:
    parsed, steps = repair_json_text(raw)
    assert parsed == expected
    assert "strip_prose_wrapper" in steps


@pytest.mark.parametrize(
    "raw",
    ['[{"ok": true}]', 'Result: [{"ok": True,}] done', 'Result: [{"ok": true}'],
)
def test_repair_preserves_outer_array(raw: str) -> None:
    assert repair_json_text(raw)[0] == [{"ok": True}]


@pytest.mark.parametrize("raw", ['Result: [invalid, {"ok": true}]', 'Result: [{"ok": true}] }'])
def test_repair_does_not_extract_inner_objects(raw: str) -> None:
    if raw.endswith(" }"):
        assert repair_json_text(raw)[0] == [{"ok": True}]
    else:
        with pytest.raises(ValueError, match="Unrecoverable JSON syntax error"):
            repair_json_text(raw)


def test_bracketed_prefix_respects_truncation_option() -> None:
    with pytest.raises(ValueError, match="Unrecoverable JSON syntax error"):
        repair_json_text('Sure [JSON]: {"items": [1, 2', close_truncated=False)


@pytest.mark.parametrize(
    "declaration",
    [
        {},
        {"text": {"format": {"type": "text"}}},
        {"text": "json"},
        {"generation_config": {"response_mime_type": "text/plain"}},
        {"generation_config": "json"},
        {"format": "xml"},
        {"format": None},
        {"format": []},
    ],
)
def test_audit_ignores_non_json_declarations(declaration: dict[str, object]) -> None:
    cassette = (
        CassetteBuilder()
        .add_openai_chat("Plain text", reply="not JSON", extra_request_body=declaration)
        .build()
    )
    report = audit_structured_outputs(cassette)
    assert report.structured_turns == 0
    assert report.passed


@pytest.mark.parametrize("value", [None, True, 0, 1.5, '[JSON] } \\"', [], {}, [1, {"a": []}]])
@pytest.mark.parametrize("wrapper", ["array", "object"])
def test_repair_preserves_serialized_nested_json(value: object, wrapper: str) -> None:
    payload = [value, {"nested": value}] if wrapper == "array" else {"value": value}
    encoded = json.dumps(payload)
    assert repair_json_text(encoded) == (payload, ())
    assert repair_json_text(f"Here [JSON]: {encoded} Done.") == (
        payload,
        ("strip_prose_wrapper",),
    )


def test_responses_declaration_is_audited_by_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cassette = tmp_path / "responses.tape.json"
    (
        CassetteBuilder()
        .add_openai_responses(
            "Emit JSON",
            reply="invalid",
            extra_request_body={"text": {"format": {"type": "json_object"}}},
        )
        .save(cassette)
    )
    assert main(["structured-audit", str(cassette), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["structured_turns"] == 1
    assert report["unrecoverable_turns"] == 1


@pytest.mark.parametrize(
    "raw",
    [
        'Result: {"bad": [1}, "nested": {"ok": true}}',
        'Result: [invalid, {"bad": [1}, {"ok": true}]',
    ],
)
@pytest.mark.parametrize("close_truncated", [True, False])
def test_repair_rejects_mismatched_outer_containers(raw: str, close_truncated: bool) -> None:
    with pytest.raises(ValueError, match="Unrecoverable JSON syntax error"):
        repair_json_text(raw, close_truncated=close_truncated)
