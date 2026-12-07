"""Tests for O(N log N) bisect LCP FinOps cache analysis and C-accelerated prefix cache audit."""

from __future__ import annotations

import os
from pathlib import Path

from rhinotape import CassetteBuilder
from rhinotape.finops import _shared_prefix_len, analyze_finops
from rhinotape.models import Interaction, RecordedRequest, RecordedResponse
from rhinotape.parsers import parse_llm_interaction
from rhinotape.prefix_optimizer import (
    _common_prefix_len,
    _extract_prefix_sections,
    _SectionMemo,
    analyze_prefix_cache,
)
from rhinotape.taxonomy import _classify_turn


def test_finops_bisect_lcp_matches_brute_force_across_interleaved_prefixes(tmp_path: Path) -> None:
    cass_path = tmp_path / "interleaved.tape.json"
    sys_alpha = "Alpha system instructions " + ("A" * 5000)
    sys_beta = "Beta system instructions " + ("B" * 5000)
    sys_alpha_ext = sys_alpha + " extended subgroup " + ("C" * 1200)

    builder = CassetteBuilder(cass_path)
    # Interleave distinct prefixes out of order to test both bisect neighbors
    for idx, sys_prompt in enumerate(
        [sys_beta, sys_alpha, sys_alpha_ext, sys_beta, sys_alpha, sys_alpha_ext]
    ):
        builder.add_openai_chat(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Turn {idx} question"},
            ],
            reply=f"Answer {idx}",
            model="gpt-4o",
            input_tokens=2000,
            output_tokens=25,
        )
    builder.save()

    report = analyze_finops(cass_path, min_prefix_tokens=512)
    assert report.total_calls == 6
    assert len(report.opportunities) == 1
    opp = report.opportunities[0]
    assert opp.repeated_calls == 4
    assert opp.estimated_prefix_tokens >= 1200
    assert opp.estimated_savings_usd > 0.0


def test_prefix_optimizer_detects_timestamp_uuid_and_stable_turns(tmp_path: Path) -> None:
    cass_path = tmp_path / "prefix_turns.tape.json"
    builder = CassetteBuilder(cass_path)
    builder.add_openai_chat(
        [
            {"role": "system", "content": "Static header at 2026-01-01T10:00:00Z"},
            {"role": "user", "content": "Hello"},
        ],
        reply="Hi",
        model="gpt-4o",
    )
    builder.add_openai_chat(
        [
            {"role": "system", "content": "Static header at 2026-01-01T10:05:00Z"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Next"},
        ],
        reply="Done",
        model="gpt-4o",
    )
    builder.save()

    report = analyze_prefix_cache(cass_path)
    assert report.total_llm_turns == 2
    assert report.comparable_turn_pairs == 1
    assert report.prefix_bust_count == 1
    assert report.events[0].divergence_section == "system"
    assert report.events[0].volatile_kind == "timestamp"


def test_binary_search_prefix_len_and_section_memo_boundaries() -> None:
    pairs = [
        ("", ""),
        ("", "abc"),
        ("abc", ""),
        ("x", "y"),
        ("abc", "abc"),
        ("abc", "abcdef"),
        ("abcdef", "abc"),
    ]
    base = "P" * 131
    for k in range(len(base) + 1):
        pairs.append((base, base[:k] + "Q" + base[k:]))
    for a, b in pairs:
        expected = len(os.path.commonprefix((a, b)))
        assert _shared_prefix_len(a, b) == expected
        assert _common_prefix_len(a, b) == expected

    memo = _SectionMemo()
    msgs_t1 = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "ok"}]
    msgs_t2 = [*msgs_t1, {"role": "user", "content": "second"}]
    for top_sys in ("Top-level Anthropic system", None):
        for msgs in (msgs_t1, msgs_t2):
            body = {"system": top_sys, "messages": msgs, "tools": [{"name": "t1"}]}
            if top_sys is None:
                del body["system"]
            assert _extract_prefix_sections(body, memo) == _extract_prefix_sections(body, None)


def test_taxonomy_lazy_tool_orchestration_length_boundary() -> None:
    url = "https://api.openai.com/v1/chat/completions"

    def _make_turn(prompt_chars: int, num_tools: int) -> Interaction:
        req_body = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "a" * prompt_chars}],
        }
        tcs = [
            {
                "id": f"c_{i}",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }
            for i in range(num_tools)
        ]
        resp_body = {
            "id": "cmpl-1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "", "tool_calls": tcs},
                    "finish_reason": "tool_calls",
                }
            ],
        }
        return Interaction(
            request=RecordedRequest(
                method="POST", url=url, headers={}, body=req_body, fingerprint="fp"
            ),
            response=RecordedResponse(status_code=200, headers={}, body=resp_body),
            latency_ms=1.0,
            llm=parse_llm_interaction(url, req_body, resp_body),
        )

    assert _classify_turn(_make_turn(1499, 2)) == ("tool_orchestration", "standard")
    assert _classify_turn(_make_turn(1500, 2)) == ("tool_orchestration", "frontier")
    assert _classify_turn(_make_turn(10, 3)) == ("tool_orchestration", "frontier")
