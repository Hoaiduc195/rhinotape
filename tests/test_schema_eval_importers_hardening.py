"""Regression tests for Phase 8: JSON Schema validator, eval runner, and importers."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from rhinotape import (
    EVENTSTREAM_CONTENT_TYPE,
    CassetteBuilder,
    encode_eventstream_stream,
    import_from_har,
    import_from_jsonl,
    import_from_otel,
    run_eval_suite,
    validate_json_schema,
)


def test_jsonschema_bigint_exact_multiple_of_tuple_items_unique_and_formats() -> None:
    # 1. Exact >53-bit integer comparisons and 10**400 (no float truncation or OverflowError)
    big1 = (1 << 60) + 1
    big2 = (1 << 60) + 2
    assert validate_json_schema(big1, {"type": "integer", "minimum": big2}) != []
    assert validate_json_schema(big2, {"type": "integer", "minimum": big1}) == []
    assert validate_json_schema(big1, {"const": big2}) != []
    huge = 10**400
    assert validate_json_schema(huge, {"type": "number", "multipleOf": 10}) == []
    assert validate_json_schema(huge + 1, {"type": "number", "multipleOf": 10}) != []
    assert validate_json_schema(0.3, {"type": "number", "multipleOf": 0.1}) == []

    # 2. Draft-07 tuple items: list + additionalItems
    tuple_schema = {
        "type": "array",
        "items": [{"type": "string"}, {"type": "integer"}],
        "additionalItems": False,
    }
    assert validate_json_schema(["ok", 42], tuple_schema) == []
    assert validate_json_schema(["ok", 42, "extra"], tuple_schema) != []
    assert validate_json_schema(["ok", "not-int"], tuple_schema) != []

    # 3. uniqueItems string canonical key injection does not false-collide
    assert validate_json_schema(["a,str:b", "a"], {"uniqueItems": True}) == []
    assert validate_json_schema(["a", "a"], {"uniqueItems": True}) != []

    # 4. Formats reject trailing newline and impossible calendar dates
    assert validate_json_schema("a@b.com\n", {"format": "email"}, check_formats=True) != []
    assert (
        validate_json_schema("2026-02-30T12:00:00Z", {"format": "date-time"}, check_formats=True)
        != []
    )
    assert (
        validate_json_schema("2026-02-28T12:00:00Z", {"format": "date-time"}, check_formats=True)
        == []
    )

    # 5. Malformed subschemas and bool keyword values fail cleanly with ValueError
    with pytest.raises(ValueError):
        validate_json_schema("x", {"allOf": ["not-a-schema"]})
    with pytest.raises(ValueError):
        validate_json_schema("x", {"minLength": True})
    with pytest.raises(ValueError):
        validate_json_schema(5, {"multipleOf": 0})


def test_eval_runner_brackets_in_path_and_nonfinite_json(tmp_path: Path) -> None:
    # Directory and filename containing '[' must not break glob or literal lookup
    bracket_dir = tmp_path / "suite[v1]"
    bracket_dir.mkdir()
    lit_tape = bracket_dir / "test_case[0].tape.json"
    CassetteBuilder(lit_tape).add_openai_chat("q", reply='{"ok": true}').save()

    nan_tape = bracket_dir / "nan_case.tape.json"
    CassetteBuilder(nan_tape).add_openai_chat("q", reply='{"val": NaN}').save()

    report = run_eval_suite(
        {
            "name": "bracket-test",
            "cases": [
                {
                    "name": "literal-bracket",
                    "cassette": "test_case[0].tape.json",
                    "json_output": True,
                },
                {"name": "glob-in-bracket-dir", "cassette": "*.tape.json", "min_calls": 1},
                {"name": "reject-nan", "cassette": "nan_case.tape.json", "json_output": True},
            ],
        },
        base_dir=bracket_dir,
    )
    by_name = {r.name: r for r in report.results}
    assert by_name["literal-bracket"].passed is True
    assert by_name["reject-nan"].passed is False
    assert any("Non-finite" in f for f in by_name["reject-nan"].failures)
    # Glob inside directory with '[' found both cassettes
    glob_results = [r for r in report.results if r.name.startswith("glob-in-bracket-dir")]
    assert len(glob_results) == 2
    assert all(r.passed for r in glob_results)


def test_importers_har_otel_and_jsonl_hardening(tmp_path: Path) -> None:
    # 1. HAR: skips aborted status=0, strict base64 fallback, decodes binary EventStream
    wire = encode_eventstream_stream(
        [
            ("messageStart", {"role": "assistant"}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "har-bedrock"}}),
            ("metadata", {"usage": {"inputTokens": 5, "outputTokens": 2}}),
        ]
    )
    har_doc = {
        "log": {
            "entries": [
                {
                    "request": {
                        "method": "GET",
                        "url": "https://example.com/aborted",
                        "headers": [],
                    },
                    "response": {"status": 0, "headers": [], "content": {}},
                },
                {
                    "request": {
                        "method": "POST",
                        "url": "https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.nova-lite-v1:0/converse-stream",
                        "headers": [],
                    },
                    "response": {
                        "status": 200,
                        "headers": [{"name": "Content-Type", "value": EVENTSTREAM_CONTENT_TYPE}],
                        "content": {
                            "encoding": "base64",
                            "text": base64.b64encode(wire).decode("ascii"),
                        },
                    },
                    "time": 12.5,
                },
                {
                    "request": {
                        "method": "GET",
                        "url": "https://example.com/badb64",
                        "headers": [],
                    },
                    "response": {
                        "status": 200,
                        "headers": [{"name": "Content-Type", "value": "text/plain"}],
                        "content": {"encoding": "base64", "text": "!!!not-base64!!!"},
                    },
                },
            ]
        }
    }
    har_cass = import_from_har(har_doc, output_path=tmp_path / "har.tape.json")
    assert len(har_cass.interactions) == 2
    assert har_cass.interactions[0].llm.provider == "bedrock"
    assert har_cass.interactions[0].llm.text == "har-bedrock"
    assert har_cass.interactions[1].response.body_encoding == "text"

    # 2. OTLP: plain-text gen_ai.completion feeds synthesizer (preserving usage/model),
    #    filter_llm_only skips non-LLM DB spans, arrayValue/kvlistValue parsed safely
    otel_doc = {
        "spans": [
            {
                "name": "SELECT users",
                "attributes": [{"key": "db.system", "value": {"stringValue": "postgresql"}}],
            },
            {
                "name": "llm.call",
                "attributes": [
                    {"key": "gen_ai.system", "value": {"stringValue": "openai"}},
                    {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o-mini"}},
                    {"key": "gen_ai.completion", "value": {"stringValue": "Plain completion text"}},
                    {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "50"}},
                    {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "25"}},
                    {
                        "key": "custom.tags",
                        "value": {"arrayValue": {"values": [{"stringValue": "a"}]}},
                    },
                ],
            },
        ]
    }
    otel_cass = import_from_otel(
        otel_doc, output_path=tmp_path / "otel.tape.json", filter_llm_only=True
    )
    assert len(otel_cass.interactions) == 1
    assert otel_cass.interactions[0].llm.model == "gpt-4o-mini"
    assert otel_cass.interactions[0].llm.text == "Plain completion text"
    assert otel_cass.interactions[0].llm.usage.input_tokens == 50
    assert otel_cass.interactions[0].llm.usage.output_tokens == 25

    # 3. JSONL: OpenAI Batch API failed row imported with HTTP error status (not 200)
    batch_err_jsonl = (
        json.dumps(
            {
                "id": "batch_req_err",
                "custom_id": "req-fail",
                "response": None,
                "error": {"code": "rate_limit_exceeded", "message": "Too many requests"},
            }
        )
        + "\n"
    )
    jsonl_cass = import_from_jsonl(batch_err_jsonl, output_path=tmp_path / "batch_err.tape.json")
    assert len(jsonl_cass.interactions) == 1
    assert jsonl_cass.interactions[0].response.status_code == 429
