"""Tests for context-window utilization, prompt composition, and truncation inspection."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    TapeAssertionError,
    TapeMode,
    inspect_context_window,
    resolve_context_window,
    tape,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_resolve_context_window_aliases_and_custom() -> None:
    assert resolve_context_window("gpt-4o-2024-11-20") == 128_000
    assert resolve_context_window("claude-3-7-sonnet-20250219") == 200_000
    assert resolve_context_window("models/gemini-2.5-pro") == 1_048_576
    assert resolve_context_window("us.anthropic.claude-sonnet-4-20250514-v1:0") == 200_000
    assert (
        resolve_context_window("custom-model-v1", custom_limits={"custom-model": 32_768}) == 32_768
    )
    assert resolve_context_window(None, default_limit=64_000) == 64_000


def test_resolve_context_window_fine_tune_lookup_order() -> None:
    bare = "ft:gpt-4o-mini-2024-07-18:org:suffix:id"
    prefixed = f"openai/{bare}"
    base = {"gpt-4o-mini": 1024}
    assert resolve_context_window(bare, custom_limits={bare: 8192}) == 8192
    assert resolve_context_window(prefixed, custom_limits={bare: 8192}) == 8192
    limits = {**base, bare: 8192, prefixed: 4096}
    assert resolve_context_window(prefixed, custom_limits=limits) == 4096
    assert resolve_context_window(prefixed, custom_limits={**base, bare: 8192}) == 8192
    assert resolve_context_window(prefixed, custom_limits=base) == 1024


def test_inspect_context_composition_growth_and_truncation(tmp_path: Path) -> None:
    cas_path = tmp_path / "agent_run.tape.json"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_docs",
                "description": "Search production engineering docs and runbooks",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }
    ]
    builder = CassetteBuilder(cas_path)
    builder.add_openai_chat(
        [
            {"role": "system", "content": "You are a concise production assistant."},
            {"role": "user", "content": "Hello"},
        ],
        reply="Hi! How can I help?",
        model="gpt-4o",
        input_tokens=120,
        output_tokens=20,
        extra_request_body={"tools": tools},
    )
    builder.add_openai_chat(
        [
            {"role": "system", "content": "You are a concise production assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi! How can I help?"},
            {"role": "user", "content": "Summarize the incident"},
        ],
        reply="Sure, looking into it.",
        model="gpt-4o",
        input_tokens=260,
        output_tokens=40,
        extra_request_body={"tools": tools},
    )
    builder.add_openai_chat(
        [
            {"role": "system", "content": "You are a concise production assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi! How can I help?"},
            {"role": "user", "content": "Summarize the incident"},
            {"role": "assistant", "content": "Sure, looking into it. " * 25},
            {"role": "user", "content": "Write full postmortem"},
        ],
        reply="Truncated start...",
        model="gpt-4o",
        input_tokens=420,
        output_tokens=16_384,
        extra_request_body={"tools": tools},
    )
    cas = builder.build()
    last = cas.interactions[2]
    assert isinstance(last.response.body, dict)
    trunc_body = dict(last.response.body)
    trunc_choices = [dict(c) for c in trunc_body["choices"]]
    trunc_choices[0]["finish_reason"] = "length"
    trunc_body["choices"] = trunc_choices
    cas.interactions[2] = replace(last, response=replace(last.response, body=trunc_body))
    cas.save()

    report = inspect_context_window(cas_path, warn_utilization=0.10)
    assert report.total_turns == 3
    assert report.has_truncation is True
    assert report.truncated_turns == (2,)
    assert report.turns[0].system_tokens > 0
    assert report.turns[0].tool_schema_tokens > 0
    assert report.turns[0].user_tokens > 0
    assert report.turns[2].history_tokens > report.turns[0].history_tokens
    assert report.turns[2].finish_reason == "length"
    assert report.peak_total_tokens == 16_804
    assert any("without compaction" in w for w in report.warnings)


def test_inspect_streaming_anthropic_and_session_assertions(tmp_path: Path) -> None:
    cas_path = tmp_path / "stream_trunc.tape.json"
    builder = CassetteBuilder(cas_path)
    builder.add_anthropic_message(
        "Write an essay",
        reply="Part",
        system="Be thorough.",
        model="claude-3-7-sonnet-20250219",
        input_tokens=100,
        output_tokens=4096,
        stream=True,
    )
    cas = builder.build()
    chunks = (
        'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1"}}\n\n',
        "event: content_block_delta\n"
        'data: {"type":"content_block_delta","delta":{"text":"Part"}}\n\n',
        "event: message_delta\n"
        'data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"}}\n\n',
    )
    inter0 = cas.interactions[0]
    cas.interactions[0] = replace(
        inter0,
        response=replace(inter0.response, stream_chunks=chunks, body_encoding="stream", body=None),
    )
    cas.save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.anthropic.com/v1/messages",
                json={"model": "claude-3-7-sonnet-20250219", "messages": []},
            )
        with pytest.raises(TapeAssertionError, match="max_tokens"):
            session.assert_no_truncated_outputs()

    ok_path = tmp_path / "ok.tape.json"
    ok_builder = CassetteBuilder(ok_path)
    ok_builder.add_openai_chat(
        "Ping",
        reply="Pong",
        model="gpt-4o",
        input_tokens=500,
        output_tokens=50,
    )
    ok_cas = ok_builder.build()
    ok_cas.save()

    with tape(ok_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Ping"}]},
            )
        session.assert_no_truncated_outputs()
        session.assert_context_utilization_under(0.10)
        with pytest.raises(TapeAssertionError, match="utilization"):
            session.assert_context_utilization_under(0.001)


def test_context_cli_json_and_gates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_ctx.tape.json"
    builder = CassetteBuilder(cas_path)
    builder.add_gemini_generate(
        "Explain caching",
        reply="Partial output",
        model="gemini-2.5-flash",
        input_tokens=1_000,
        output_tokens=500,
    )
    cas = builder.build()
    inter = cas.interactions[0]
    assert isinstance(inter.response.body, dict)
    body = dict(inter.response.body)
    cands = [dict(c) for c in body["candidates"]]
    cands[0]["finishReason"] = "MAX_TOKENS"
    body["candidates"] = cands
    cas.interactions[0] = replace(inter, response=replace(inter.response, body=body))
    cas.save()

    rc = main(["context", str(cas_path), "--json", "--fail-on-truncated"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["truncated_turns"] == [0]
    assert payload["turns"][0]["finish_reason"] == "MAX_TOKENS"

    md_path = tmp_path / "ctx.md"
    rc_ok = main(["context", str(cas_path), "--markdown", "-o", str(md_path)])
    assert rc_ok == 0
    md_text = md_path.read_text(encoding="utf-8")
    assert "## Context Window Inspection" in md_text
    assert "| 0 | gemini-2.5-flash |" in md_text
    assert "inspect_context_window" in rhinotape.__all__


def test_segment_chars_memo_matches_unmemoized_across_growing_turns() -> None:
    from rhinotape.context_window import _extract_segment_chars, _SegmentCharsMemo

    memo = _SegmentCharsMemo()
    tools = [{"type": "function", "function": {"name": "t1", "parameters": {}}}]
    msgs = [
        {"role": "system", "content": "System rules"},
        {"role": "user", "content": "First question"},
    ]
    b1 = {"messages": list(msgs), "tools": tools}
    b2 = {
        "messages": [
            *msgs,
            {"role": "assistant", "content": "Reply 1"},
            {"role": "user", "content": "Second question"},
        ],
        "tools": tools,
    }
    for body in (b1, b2):
        assert _extract_segment_chars(body, memo) == _extract_segment_chars(body, None)


def test_context_window_directory_mode_resets_input_delta_and_reverse_sse_finish_reason(
    tmp_path: Path,
) -> None:
    suite_dir = tmp_path / "ctx_suite"
    suite_dir.mkdir()

    ca_path = suite_dir / "01_first.tape.json"
    ba = CassetteBuilder(ca_path)
    ba.add_openai_chat("T0", reply="R0", input_tokens=1_000, output_tokens=50)
    ba.add_openai_chat(
        [
            {"role": "user", "content": "T0"},
            {"role": "assistant", "content": "R0"},
            {"role": "user", "content": "T1"},
        ],
        reply="R1",
        input_tokens=5_000,
        output_tokens=50,
    )
    ba.build().save()

    cb_path = suite_dir / "02_second.tape.json"
    bb = CassetteBuilder(cb_path)
    bb.add_openai_chat("Fresh session", reply="Cut off", input_tokens=400, output_tokens=100)
    cb = bb.build()
    sse_chunks = (
        'data: {"id":"1","choices":[{"index":0,"delta":{"content":"Cut "}}]}\n\n',
        'data: {"id":"1","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\n',
        "data: [DONE]\n\n",
    )
    cb.interactions[0] = replace(
        cb.interactions[0],
        response=replace(cb.interactions[0].response, body=None, stream_chunks=sse_chunks),
    )
    cb.save()

    rep = inspect_context_window(suite_dir)
    assert len(rep.turns) == 3
    assert rep.turns[1].input_delta_tokens == 4_000
    assert rep.turns[2].input_delta_tokens == 0
    assert rep.turns[2].finish_reason == "length"
    assert rep.turns[2].truncated is True
    assert not any("Context growth" in w for w in rep.warnings)
