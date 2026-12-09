"""Tests for reasoning/thinking token efficiency, starvation, and circular loops."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    ReasoningReport,
    TapeAssertionError,
    TapeMode,
    analyze_reasoning,
    render_reasoning_markdown,
    render_reasoning_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_healthy_vs_overthinking_and_starved_output(tmp_path: Path) -> None:
    cas_path = tmp_path / "reasoning_mix.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat(
        "Compute 2+2",
        reply="2+2 equals 4 cleanly.",
        model="o3",
        thinking="Adding two small integers gives 4.",
        input_tokens=20,
        output_tokens=60,
        reasoning_tokens=30,
    )
    b.add_openai_chat(
        "Solve halting problem",
        reply="",
        model="o3",
        thinking=("Wait maybe try induction again on every step. " * 6),
        input_tokens=40,
        output_tokens=500,
        reasoning_tokens=500,
    )
    b.build().save()

    rep = analyze_reasoning(cas_path, max_reasoning_share=0.70, min_tokens_for_ratio=50)
    assert isinstance(rep, ReasoningReport)
    assert rep.passed is False
    assert rep.turns[0].reasoning_share == pytest.approx(0.5)
    assert rep.starved_turns == (1,)
    assert rep.overthinking_turns == (1,)
    assert rep.loop_turns == (1,)
    assert "Reasoning Efficiency" in render_reasoning_markdown(rep)


def test_session_assert_reasoning_efficiency(tmp_path: Path) -> None:
    ok_path = tmp_path / "reason_ok.tape.json"
    CassetteBuilder(ok_path).add_openai_chat(
        "Short puzzle",
        reply="The answer is clearly forty-two.",
        model="o4-mini",
        thinking="Simple deduction yields 42.",
        input_tokens=20,
        output_tokens=50,
        reasoning_tokens=20,
    ).build().save()

    with tape(ok_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "o4-mini",
                    "messages": [{"role": "user", "content": "Short puzzle"}],
                },
            )
        session.assert_reasoning_efficiency(max_reasoning_share=0.80)

    bad_path = tmp_path / "reason_bad.tape.json"
    CassetteBuilder(bad_path).add_anthropic_message(
        "Stuck",
        reply="Yes.",
        model="claude-3-7-sonnet",
        thinking=("Let me double check that step from first principles carefully. " * 12),
        input_tokens=30,
        output_tokens=220,
    ).build().save()

    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.anthropic.com/v1/messages",
                json={"model": "claude-3-7-sonnet", "messages": []},
            )
        with pytest.raises(TapeAssertionError, match="(overthinking|circular thinking)"):
            session.assert_reasoning_efficiency(max_reasoning_share=0.50)


def test_reasoning_cli_json_and_strict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_reason.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Hard question",
        reply="",
        model="o3",
        thinking="Checking...",
        output_tokens=150,
        reasoning_tokens=150,
    ).build().save()

    rc_json = main(["reasoning", str(cas_path), "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["starved_turns"] == [0]
    assert payload["passed"] is False

    rc_strict = main(["reasoning", str(cas_path), "--strict"])
    assert rc_strict == 1
    assert "analyze_reasoning" in rhinotape.__all__


def test_extended_thinking_without_reasoning_tokens_does_not_double_count(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "anthropic_overthink.tape.json")
        .add_anthropic_message(
            "What is 6 * 7?",
            reply="42",
            model="claude-3-7-sonnet",
            thinking=" ".join(f"Step {i}: analyzing prime factors." for i in range(150)),
            input_tokens=20,
            output_tokens=1800,
        )
        .build()
    )
    rep = analyze_reasoning(cas, max_reasoning_share=0.85)
    turn = rep.turns[0]
    assert turn.reasoning_tokens > 1000
    assert turn.visible_output_tokens <= 10
    assert turn.reasoning_share > 0.85
    assert turn.overthinking is True
    assert rep.overthinking_turns == (0,)
    assert rep.passed is False


def test_extended_thinking_small_output_tokens_clamps_visible_coherently(tmp_path: Path) -> None:
    cas_visible_only = (
        CassetteBuilder(tmp_path / "visible_only_usage.tape.json")
        .add_anthropic_message(
            "Summarize briefly.",
            reply="42",
            model="claude-3-7-sonnet",
            thinking=" ".join(f"Thought {i}: considering details." for i in range(60)),
            input_tokens=15,
            output_tokens=10,
        )
        .build()
    )
    rep = analyze_reasoning(cas_visible_only, max_reasoning_share=0.85)
    assert rep.turns[0].visible_output_tokens == 1
    assert rep.turns[0].reasoning_tokens > 400
    assert rep.turns[0].overthinking is True
    assert rep.passed is False

    cas_plain = (
        CassetteBuilder(tmp_path / "plain_reply.tape.json")
        .add_anthropic_message(
            "Say hi",
            reply="Hello there!",
            model="claude-sonnet-4",
            thinking=None,
            input_tokens=10,
            output_tokens=42,
        )
        .build()
    )
    rep_plain = analyze_reasoning(cas_plain)
    assert rep_plain.turns[0].reasoning_tokens == 0
    assert rep_plain.turns[0].visible_output_tokens == 42
    assert rep_plain.passed is True

    cas_tool_only = (
        CassetteBuilder(tmp_path / "tool_only_thinking.tape.json")
        .add_anthropic_message(
            "Run lookup",
            reply="",
            tool_calls=[{"name": "lookup", "arguments": {"id": "abc"}}],
            model="claude-3-7-sonnet",
            thinking=" ".join(f"Step {i}: checking tool parameters carefully." for i in range(60)),
            input_tokens=20,
            output_tokens=620,
        )
        .build()
    )
    rep_tool = analyze_reasoning(cas_tool_only, max_reasoning_share=0.85)
    assert rep_tool.turns[0].visible_output_tokens < 620
    assert rep_tool.turns[0].reasoning_share > 0.85
    assert rep_tool.turns[0].overthinking is True


def test_max_loop_score_validation_and_render_threshold(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "loop_threshold.tape.json")
        .add_openai_chat(
            "Repeat check",
            reply="Done.",
            model="o3",
            thinking=("Wait let me verify the exact same intermediate step again. " * 6),
            input_tokens=20,
            output_tokens=120,
            reasoning_tokens=110,
        )
        .build()
    )

    for bad_score in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_loop_score"):
            analyze_reasoning(cas, max_loop_score=bad_score)
    with pytest.raises(ValueError, match="max_loop_score"):
        analyze_reasoning(cas, max_loop_score=True)  # type: ignore[arg-type]

    # Raised max_loop_score should suppress loop warnings and text LOOP= flag.
    rep_high = analyze_reasoning(cas, max_reasoning_share=0.99, max_loop_score=0.95)
    assert rep_high.loop_turns == ()
    assert "LOOP=" not in render_reasoning_text(rep_high)

    # Lowered max_loop_score should trigger loop detection and LOOP= flag.
    rep_low = analyze_reasoning(cas, max_reasoning_share=0.99, max_loop_score=0.20)
    assert rep_low.loop_turns == (0,)
    assert "LOOP=" in render_reasoning_text(rep_low)
