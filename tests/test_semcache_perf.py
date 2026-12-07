from __future__ import annotations

from pathlib import Path

from rhinotape.mock import CassetteBuilder
from rhinotape.semcache import simulate_semantic_cache


def test_semcache_o1_exact_index_eviction_and_jaccard_bounds(tmp_path: Path) -> None:
    builder = CassetteBuilder(tmp_path / "semcache.tape.json")
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    builder.add_openai_chat(
        "Summarize Q3 infrastructure spend",
        reply="$12k",
        extra_request_body={"tools": tools},
    )
    builder.add_openai_chat(
        "Summarize Q3 infrastructure spend",
        reply="$12k",
        extra_request_body={"tools": tools},
    )
    builder.add_openai_chat(
        "Summarize Q3 infrastructure spending report",
        reply="$12k",
        extra_request_body={"tools": tools},
    )
    builder.add_openai_chat(
        "Completely unrelated cooking recipe for sourdough bread",
        reply="Mix flour and water.",
        extra_request_body={"tools": tools},
    )
    # Test LRU eviction removes stale exact_index entry cleanly
    cas = builder.build()
    rep = simulate_semantic_cache(cas, similarity_threshold=0.65, max_entries=2)
    assert rep.total_calls == 4
    assert rep.exact_hits == 1
    assert rep.semantic_hits == 1
    assert rep.misses == 2
    assert rep.collision_risks == 0

    evict_b = CassetteBuilder(tmp_path / "evict.tape.json")
    evict_b.add_openai_chat("Prompt alpha", reply="A")
    evict_b.add_openai_chat("Prompt beta", reply="B")
    evict_b.add_openai_chat("Prompt alpha", reply="A")
    evict_rep = simulate_semantic_cache(evict_b.build(), max_entries=1, exact_only=True)
    assert evict_rep.exact_hits == 0
    assert evict_rep.misses == 3


def test_semcache_multiturn_prefix_boundary_trigrams_and_reloaded_tools(tmp_path: Path) -> None:
    from rhinotape.cassette import Cassette
    from rhinotape.matchers import normalize_dynamic_prompt
    from rhinotape.semcache import _extract_prompt_text, _trigrams

    tape_path = tmp_path / "multiturn_semcache.tape.json"
    builder = CassetteBuilder(tape_path)
    tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
    msgs_a = [
        {"role": "system", "content": "A"},
        {"role": "user", "content": "B"},
        {"role": "assistant", "content": "Order 42 status"},
        {"role": "user", "content": "Check invoice 99 delivery estimate now"},
    ]
    msgs_b = [
        *msgs_a[:-1],
        {"role": "user", "content": "Check invoice 99 delivery estimate today"},
    ]
    builder.add_openai_chat(msgs_a, reply="Tomorrow", extra_request_body={"tools": tools})
    builder.add_openai_chat(msgs_b, reply="Tomorrow", extra_request_body={"tools": tools})
    builder.save(tape_path)

    loaded = Cassette.load(tape_path)
    assert (
        loaded.interactions[0].request.body["tools"]
        is not (loaded.interactions[1].request.body["tools"])
    )
    rep = simulate_semantic_cache(loaded, similarity_threshold=0.7)
    assert rep.semantic_hits == 1
    assert rep.collision_risks == 0

    g0 = _trigrams(
        normalize_dynamic_prompt(_extract_prompt_text(loaded.interactions[0].request.body))
    )
    g1 = _trigrams(
        normalize_dynamic_prompt(_extract_prompt_text(loaded.interactions[1].request.body))
    )
    expected_sim = round(len(g0 & g1) / len(g0 | g1), 4)
    assert round(rep.entries[1].similarity, 4) == expected_sim
