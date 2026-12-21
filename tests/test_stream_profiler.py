"""Tests for SSE streaming fidelity, inter-chunk jitter, stall, and framing profiler."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    StreamProfileReport,
    TapeAssertionError,
    TapeMode,
    profile_streams,
    render_stream_profile_markdown,
    tape,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_healthy_openai_stream_profile(tmp_path: Path) -> None:
    cas_path = tmp_path / "healthy_stream.tape.json"
    cas = (
        CassetteBuilder(cas_path)
        .add_openai_chat("Stream hello", reply="Hello streaming world!", stream=True)
        .build()
    )
    inter = cas.interactions[0]
    assert inter.response.stream_chunks is not None
    delays = tuple(25.0 for _ in inter.response.stream_chunks)
    cas.interactions[0] = replace(
        inter,
        response=replace(inter.response, chunk_delays_ms=delays),
    )
    cas.save()

    rep = profile_streams(cas_path, stall_threshold_ms=200.0, max_ttft_ms=100.0)
    assert isinstance(rep, StreamProfileReport)
    assert rep.passed is True
    assert rep.stream_calls == 1
    assert rep.total_stalls == 0
    assert rep.malformed_frames == 0
    assert rep.missing_terminators == 0
    assert rep.turns[0].p95_gap_ms == 25.0
    assert "PASS" in render_stream_profile_markdown(rep)


def test_unicode_line_separators_in_json_strings_are_not_frame_breaks() -> None:
    # str.splitlines() treats U+2028/U+2029/U+0085 as line breaks; only CR/LF/CRLF may be.
    from rhinotape.stream_profile import _inspect_sse_framing

    for sep in ("\u2028", "\u2029", "\u0085"):
        delta = {"choices": [{"delta": {"content": f"a{sep}b"}}]}
        frame = "data: " + json.dumps(delta, ensure_ascii=False) + "\n\n"
        result = _inspect_sse_framing([frame, "data: [DONE]\n\n"])
        assert result == (0, False), f"separator {sep!r}: {result}"


@pytest.mark.parametrize("sep", ["\u2028", "\u2029", "\u0085"])
@pytest.mark.parametrize("ensure_ascii", [False, True], ids=["literal", "escaped"])
def test_unicode_separator_variants_profile_clean_through_strict_cli(
    tmp_path: Path, sep: str, ensure_ascii: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "unicode_stream.tape.json"
    cas = CassetteBuilder(cas_path).add_openai_chat("Unicode", reply="Hi", stream=True).build()
    inter = cas.interactions[0]
    delta = {"choices": [{"index": 0, "delta": {"content": f"a{sep}b"}, "finish_reason": None}]}
    frame = "data: " + json.dumps(delta, ensure_ascii=ensure_ascii) + "\n\n"
    cas.interactions[0] = replace(
        inter,
        response=replace(
            inter.response,
            stream_chunks=(frame, "data: [DONE]\n\n"),
            chunk_delays_ms=None,
        ),
    )
    cas.save()

    rep = profile_streams(cas_path)
    assert rep.malformed_frames == 0
    assert rep.missing_terminators == 0
    assert rep.passed is True

    assert main(["stream-profile", str(cas_path), "--strict"]) == 0
    capsys.readouterr()


def test_unicode_separator_split_across_transport_chunks_is_not_malformed() -> None:
    from rhinotape.stream_profile import _inspect_sse_framing

    for sep in ("\u2028", "\u2029", "\u0085"):
        delta = {"choices": [{"delta": {"content": f"a{sep}b"}}]}
        frame = "data: " + json.dumps(delta, ensure_ascii=False) + "\n\n"
        at = frame.index(sep)
        # Cut immediately before and after the separator, so it sits alone in a chunk.
        chunks = [frame[:at], frame[at : at + 1], frame[at + 1 :], "data: [DONE]\n\n"]
        assert _inspect_sse_framing(chunks) == (0, False), f"separator {sep!r}"


def test_event_split_across_chunks_with_malformed_json_is_still_malformed() -> None:
    from rhinotape.stream_profile import _inspect_sse_framing

    chunks = [
        'data: {"choices":[{"index":0,"delta":{"content":"a"',
        "\n\ndata: [DONE]\n\n",
    ]
    assert _inspect_sse_framing(chunks) == (1, False)


def test_event_split_across_chunks_without_terminator_is_truncated() -> None:
    from rhinotape.stream_profile import _inspect_sse_framing

    frame = 'data: {"choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\n'
    assert _inspect_sse_framing([frame[:20], frame[20:]]) == (0, True)


def test_detects_mid_stream_stall_and_session_assertion(tmp_path: Path) -> None:
    cas_path = tmp_path / "stall_stream.tape.json"
    cas = (
        CassetteBuilder(cas_path)
        .add_openai_chat("Tell story", reply="Once upon a time", stream=True)
        .build()
    )
    inter = cas.interactions[0]
    assert inter.response.stream_chunks is not None
    delays = [20.0 for _ in inter.response.stream_chunks]
    if len(delays) >= 3:
        delays[2] = 950.0
    cas.interactions[0] = replace(
        inter,
        response=replace(inter.response, chunk_delays_ms=tuple(delays)),
    )
    cas.save()

    rep = profile_streams(cas_path, stall_threshold_ms=400.0)
    assert rep.passed is False
    assert rep.total_stalls >= 1
    assert rep.turns[0].max_gap_ms == 950.0

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Tell story"}]},
            )
        with pytest.raises(TapeAssertionError, match="stall"):
            session.assert_no_stream_stalls(max_gap_ms=400.0)


def test_detects_malformed_sse_and_missing_terminator(tmp_path: Path) -> None:
    cas_path = tmp_path / "broken_stream.tape.json"
    cas = CassetteBuilder(cas_path).add_openai_chat("Broken", reply="Partial", stream=True).build()
    inter = cas.interactions[0]
    broken_chunks = (
        'data: {"choices":[{"index":0,"delta":{"content":"Par"},"finish_reason":null}]}\n\n',
        "data: {broken_json\n\n",
    )
    cas.interactions[0] = replace(
        inter,
        response=replace(inter.response, stream_chunks=broken_chunks, chunk_delays_ms=(15.0, 30.0)),
    )
    cas.save()

    rep = profile_streams(cas_path)
    assert rep.passed is False
    assert rep.malformed_frames == 1
    assert rep.missing_terminators == 1


def test_stream_profile_cli_json_and_strict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_stream.tape.json"
    cas = CassetteBuilder(cas_path).add_openai_chat("Cut off", reply="Hi", stream=True).build()
    inter = cas.interactions[0]
    cas.interactions[0] = replace(
        inter,
        response=replace(
            inter.response,
            stream_chunks=('data: {"choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\n',),
            chunk_delays_ms=(80.0,),
        ),
    )
    cas.save()

    rc_warn = main(["stream-profile", str(cas_path), "--json"])
    assert rc_warn == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["missing_terminators"] == 1

    rc_strict = main(["stream-profile", str(cas_path), "--strict"])
    assert rc_strict == 1
    assert "profile_streams" in rhinotape.__all__


# Builder fixtures exercise the public profiler with complete and truncated streams.
@pytest.mark.parametrize("method", ["add_openai_responses", "add_cohere_chat"])
def test_provider_stream_completion_and_truncation(method: str) -> None:
    builder = CassetteBuilder()
    getattr(builder, method)("Hello", reply="Hello world", stream=True)
    cas = builder.build()
    assert profile_streams(cas).passed
    inter = cas.interactions[0]
    chunks = inter.response.stream_chunks
    assert chunks is not None and len(chunks) > 1
    cas.interactions[0] = replace(
        inter, response=replace(inter.response, stream_chunks=chunks[:-1], chunk_delays_ms=None)
    )
    report = profile_streams(cas)
    assert report.missing_terminators == 1
    assert not report.passed


@pytest.mark.parametrize(
    "event", ["response.completed", "response.failed", "response.incomplete", "message-end"]
)
@pytest.mark.parametrize("form", ["event", "data"])
def test_terminal_event_forms(event: str, form: str) -> None:
    # A terminal event can be carried by the SSE name or by its JSON type.
    from rhinotape.stream_profile import _inspect_sse_framing

    frame = f"event: {event}\n\n" if form == "event" else f'data: {{"type":"{event}"}}\n\n'
    assert _inspect_sse_framing([frame]) == (0, False)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("response.created", "response.completed"),
        ("response.output_text.delta", "response.failed"),
        ("response.output_text.delta", "response.incomplete"),
        ("message-start", "message-end"),
        ("content-delta", "message-end"),
    ],
)
@pytest.mark.parametrize("form", ["event", "data"])
def test_terminal_events_distinguish_complete_and_truncated_streams(
    start: str, end: str, form: str
) -> None:
    from rhinotape.stream_profile import _inspect_sse_framing

    def frame(event: str) -> str:
        if form == "event":
            return f"event: {event}\ndata: {{}}\n\n"
        return f'data: {{"type": "{event}"}}\n\n'

    stream = frame(start) + frame(end)
    # Network chunks need not align with event or JSON boundaries.
    chunks = [stream[:9], stream[9:25], stream[25:]]
    assert _inspect_sse_framing(chunks) == (0, False)
    assert _inspect_sse_framing([frame(start)]) == (0, True)


def test_terminal_event_does_not_hide_malformed_frame() -> None:
    # A clean end marker must not conceal a malformed earlier frame.
    from rhinotape.stream_profile import _inspect_sse_framing

    assert _inspect_sse_framing(
        ["data: {bad json}\n\n", 'data: {"type":"response.completed"}\n\n']
    ) == (1, False)


@pytest.mark.parametrize("event", ["tool-call-start", "tool-call-delta", "tool-call-end"])
def test_cohere_tool_event_without_message_end_is_truncated(event: str) -> None:
    from rhinotape.stream_profile import _inspect_sse_framing

    assert _inspect_sse_framing([f"event: {event}\n\n"]) == (0, True)


def _stream_with_gaps(*gaps: float) -> rhinotape.Interaction:
    cas = CassetteBuilder().add_openai_chat("Hello", reply="Hi", stream=True).build()
    inter = cas.interactions[0]
    chunks = ('data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n',) * len(gaps)
    response = replace(
        inter.response,
        stream_chunks=(*chunks, "data: [DONE]\n\n"),
        chunk_delays_ms=(700.0, *gaps),
    )
    return replace(inter, response=response)


def test_p95_gap_budget_uses_all_gaps_across_turns() -> None:
    turns = [_stream_with_gaps(10.0, 20.0), _stream_with_gaps(200.0)]
    # The first delay of each turn is excluded. The p95 of [10, 20, 200] is 182.
    report = profile_streams(turns, max_p95_gap_ms=181.99)
    assert report.p95_gap_ms == 182.0
    assert not report.passed
    assert report.total_stalls == 0
    assert len(report.issues) == 1
    assert "182" in report.issues[0] and "181.99" in report.issues[0]

    assert profile_streams(turns, max_p95_gap_ms=182.0).passed
    assert profile_streams(turns, max_p95_gap_ms=183.0).passed
    assert profile_streams(turns).passed


def test_p95_gap_budget_skips_missing_timing() -> None:
    inter = _stream_with_gaps(200.0)
    untimed = replace(inter, response=replace(inter.response, chunk_delays_ms=None))
    assert profile_streams([untimed], max_p95_gap_ms=0).passed
    assert not profile_streams([untimed, inter], max_p95_gap_ms=0).passed


@pytest.mark.parametrize("limit", [-1, float("nan"), float("inf"), float("-inf"), True, "150"])
def test_invalid_p95_gap_budget(limit: object) -> None:
    with pytest.raises(ValueError, match="max_p95_gap_ms"):
        profile_streams([], max_p95_gap_ms=limit)


def test_p95_gap_budget_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "steady.tape.json"
    rhinotape.Cassette(path=path, interactions=[_stream_with_gaps(200.0, 200.0)]).save()
    args = ["stream-profile", str(path), "--stall-ms", "500", "--max-p95-gap-ms", "150"]
    assert main([*args, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["p95_gap_ms"] == 200.0
    assert payload["total_stalls"] == 0
    assert payload["passed"] is False
    assert "150" in payload["issues"][0]
    assert main([*args, "--strict"]) == 1
    assert main(["stream-profile", str(path), "--max-p95-gap-ms", "200", "--strict"]) == 0


@pytest.mark.parametrize("limit", ["-1", "nan", "inf"])
def test_invalid_p95_gap_budget_cli(limit: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["stream-profile", "unused.tape.json", "--max-p95-gap-ms", limit]) == 1
    assert "--max-p95-gap-ms" in capsys.readouterr().err
