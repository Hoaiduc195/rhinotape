"""Tests for cross-provider cassette dialect transpiler."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    Cassette,
    TranspileSummary,
    transpile_cassette,
    transpile_interaction,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder
from rhinotape.parsers import parse_llm_interaction
from rhinotape.scrubbing import fingerprint_request


def test_transpile_openai_to_anthropic_and_gemini_preserves_semantics(tmp_path: Path) -> None:
    src_path = tmp_path / "openai_src.tape.json"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_quote",
                "description": "Fetch stock quote",
                "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}},
            },
        }
    ]
    b = CassetteBuilder(src_path)
    b.add_openai_chat(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Price of ACME?"},
        ],
        reply="",
        model="gpt-4o",
        tool_calls=[{"name": "get_quote", "arguments": {"ticker": "ACME"}}],
        input_tokens=40,
        output_tokens=15,
        extra_request_body={"tools": tools},
    )
    b.add_openai_chat(
        "Tool result: $42.50",
        reply="ACME trades at $42.50.",
        model="gpt-4o",
        input_tokens=60,
        output_tokens=12,
    )
    src_cas = b.build()
    src_cas.save()

    ant_cas = transpile_cassette(
        src_path,
        target_provider="anthropic",
        output_path=tmp_path / "ant.tape.json",
    )
    assert ant_cas.interactions[0].llm.provider == "anthropic"
    assert ant_cas.interactions[0].llm.tool_calls[0].name == "get_quote"
    assert ant_cas.interactions[0].request.body["system"] == "Be concise."
    assert ant_cas.interactions[1].llm.text == "ACME trades at $42.50."
    assert ant_cas.interactions[0].llm.usage.input_tokens == 40

    gem_cas = transpile_cassette(
        ant_cas,
        target_provider="gemini",
        target_model="gemini-2.5-pro",
        output_path=tmp_path / "gem.tape.json",
    )
    assert gem_cas.interactions[0].llm.provider == "gemini"
    assert gem_cas.interactions[0].llm.model == "gemini-2.5-pro"
    assert gem_cas.interactions[0].llm.tool_calls[0].name == "get_quote"
    assert gem_cas.interactions[0].llm.tool_calls[0].arguments == {"ticker": "ACME"}
    assert Cassette.load(tmp_path / "gem.tape.json").validate() == []


def test_roundtrip_gemini_back_to_openai_and_error_handling(tmp_path: Path) -> None:
    b = CassetteBuilder(tmp_path / "gem_src.tape.json")
    b.add_gemini_generate("Explain TLS", reply="TLS encrypts transport.", model="gemini-2.5-flash")
    b.add_gemini_generate("Fail call", reply="Bad request", status_code=400)
    cas = b.build()

    oai_0 = transpile_interaction(cas.interactions[0], target_provider="openai")
    oai_1 = transpile_interaction(cas.interactions[1], target_provider="openai")
    assert oai_0.llm.provider == "openai"
    assert oai_0.llm.text == "TLS encrypts transport."
    assert oai_1.response.status_code == 400
    assert "error" in oai_1.response.body

    with pytest.raises(ValueError, match="Unsupported target_provider"):
        transpile_interaction(cas.interactions[0], target_provider="unknown-llm")


def test_transpile_cli_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "cli_src.tape.json"
    out = tmp_path / "cli_out.tape.json"
    CassetteBuilder(src).add_anthropic_message(
        "Hello", reply="World", system="Act helpful."
    ).build().save()

    rc = main(["transpile", str(src), "-o", str(out), "--to", "openai", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    summary = TranspileSummary(**payload)
    assert summary.target_provider == "openai"
    assert summary.interactions_transpiled == 1
    loaded = Cassette.load(out)
    assert loaded.interactions[0].llm.text == "World"
    assert "transpile_cassette" in rhinotape.__all__


def test_transpile_parallel_tool_turns_coalesce_roles_and_preserve_names_ids(
    tmp_path: Path,
) -> None:
    builder = CassetteBuilder(tmp_path / "ant_parallel.tape.json")
    builder.add_anthropic_message(
        [
            {"role": "user", "content": "Weather in NYC and SFO?"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "get_weather",
                        "input": {"city": "NYC"},
                    },
                    {
                        "type": "tool_use",
                        "id": "t2",
                        "name": "get_weather",
                        "input": {"city": "SFO"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "72F sunny"},
                    {"type": "tool_result", "tool_use_id": "t2", "content": "65F foggy"},
                    {"type": "text", "text": "Which city is warmer?"},
                ],
            },
        ],
        system="Be concise.",
        reply="NYC is warmer at 72F.",
    )
    ant_src = builder.build().interactions[0]

    # Anthropic -> Gemini: single coalesced trailing user turn, exact tool name preserved
    gem = transpile_interaction(ant_src, target_provider="gemini")
    gem_contents = gem.request.body["contents"]
    assert [c["role"] for c in gem_contents] == ["user", "model", "user"]
    gem_user_parts = gem_contents[2]["parts"]
    assert len(gem_user_parts) == 3
    assert gem_user_parts[0]["functionResponse"]["name"] == "get_weather"
    assert gem_user_parts[1]["functionResponse"]["name"] == "get_weather"
    assert gem_user_parts[2] == {"text": "Which city is warmer?"}

    # Gemini -> OpenAI: distinct sequential call IDs paired across assistant and tool turns
    oai = transpile_interaction(gem, target_provider="openai")
    oai_msgs = oai.request.body["messages"]
    assert [m["role"] for m in oai_msgs] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
    ]
    assistant_ids = [tc["id"] for tc in oai_msgs[2]["tool_calls"]]
    assert assistant_ids == ["call_1", "call_2"]
    assert [tc["function"]["name"] for tc in oai_msgs[2]["tool_calls"]] == [
        "get_weather",
        "get_weather",
    ]
    assert [oai_msgs[3]["tool_call_id"], oai_msgs[4]["tool_call_id"]] == ["call_1", "call_2"]
    assert oai_msgs[5]["content"] == "Which city is warmer?"

    # OpenAI -> Anthropic and Gemini -> Anthropic: no adjacent user roles, single text stays str
    for src_inter in (oai, gem):
        ant_rt = transpile_interaction(src_inter, target_provider="anthropic")
        ant_msgs = ant_rt.request.body["messages"]
        assert [m["role"] for m in ant_msgs] == ["user", "assistant", "user"]
        assert ant_msgs[0]["content"] == "Weather in NYC and SFO?"
        assert [b["type"] for b in ant_msgs[2]["content"]] == [
            "tool_result",
            "tool_result",
            "text",
        ]
        assert [
            ant_msgs[2]["content"][0]["tool_use_id"],
            ant_msgs[2]["content"][1]["tool_use_id"],
        ] == [
            "call_1",
            "call_2",
        ]
        assert ant_msgs[2]["content"][2]["text"] == "Which city is warmer?"

    # OpenAI -> Gemini: tool_name resolved via assistant tool_calls even when role=tool lacks name
    gem_from_oai = transpile_interaction(oai, target_provider="gemini")
    assert [c["role"] for c in gem_from_oai.request.body["contents"]] == ["user", "model", "user"]
    assert [
        p["functionResponse"]["name"] for p in gem_from_oai.request.body["contents"][2]["parts"][:2]
    ] == ["get_weather", "get_weather"]


def test_transpile_openai_responses_list_input_and_tools(tmp_path: Path) -> None:
    resp_tools = [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Fetch city weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    ]
    builder = CassetteBuilder(tmp_path / "responses_src.tape.json")
    builder.add_openai_responses(
        [{"role": "user", "content": "Explain QUIC"}],
        reply="QUIC multiplexes streams over UDP.",
        model="gpt-4.1-mini",
        extra_request_body={"instructions": "Use plain English."},
    )
    builder.add_openai_responses(
        [
            {"role": "user", "content": "Compare NYC and SFO weather."},
            {
                "type": "function_call",
                "call_id": "t1",
                "name": "get_weather",
                "arguments": '{"city": "NYC"}',
            },
            {
                "type": "function_call",
                "call_id": "t2",
                "name": "get_weather",
                "arguments": '{"city": "SFO"}',
            },
            {"type": "function_call_output", "call_id": "t1", "output": "72F"},
            {"type": "function_call_output", "call_id": "t2", "output": "65F"},
            {"role": "user", "content": [{"type": "input_text", "text": "Summarize briefly."}]},
        ],
        reply="NYC is 72F and SFO is 65F.",
        model="gpt-4.1-mini",
        extra_request_body={"instructions": "Use plain English.", "tools": resp_tools},
    )
    src_cas = builder.build()

    oai_cas = transpile_cassette(
        src_cas, target_provider="openai", output_path=tmp_path / "resp_to_oai.tape.json"
    )
    assert oai_cas.interactions[0].request.body["messages"] == [
        {"role": "system", "content": "Use plain English."},
        {"role": "user", "content": "Explain QUIC"},
    ]
    oai_m1 = oai_cas.interactions[1].request.body["messages"]
    assert [m["role"] for m in oai_m1] == ["system", "user", "assistant", "tool", "tool", "user"]
    assert [tc["id"] for tc in oai_m1[2]["tool_calls"]] == ["t1", "t2"]
    assert [oai_m1[3]["content"], oai_m1[4]["content"]] == ["72F", "65F"]
    assert oai_m1[5]["content"] == "Summarize briefly."
    assert oai_cas.interactions[1].request.body["tools"][0]["function"]["name"] == "get_weather"
    assert oai_cas.validate() == []

    ant_cas = transpile_cassette(
        src_cas, target_provider="anthropic", output_path=tmp_path / "resp_to_ant.tape.json"
    )
    assert ant_cas.interactions[0].request.body["system"] == "Use plain English."
    assert ant_cas.interactions[0].request.body["messages"] == [
        {"role": "user", "content": "Explain QUIC"}
    ]
    ant_m1 = ant_cas.interactions[1].request.body["messages"]
    assert [m["role"] for m in ant_m1] == ["user", "assistant", "user"]
    assert [b["id"] for b in ant_m1[1]["content"]] == ["t1", "t2"]
    assert ant_m1[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "t1", "content": "72F"},
        {"type": "tool_result", "tool_use_id": "t2", "content": "65F"},
        {"type": "text", "text": "Summarize briefly."},
    ]
    assert ant_cas.interactions[1].request.body["tools"][0]["name"] == "get_weather"
    assert ant_cas.validate() == []

    gem_cas = transpile_cassette(
        src_cas, target_provider="gemini", output_path=tmp_path / "resp_to_gem.tape.json"
    )
    assert gem_cas.interactions[0].request.body["systemInstruction"] == {
        "parts": [{"text": "Use plain English."}]
    }
    assert gem_cas.interactions[0].request.body["contents"] == [
        {"role": "user", "parts": [{"text": "Explain QUIC"}]}
    ]
    gem_c1 = gem_cas.interactions[1].request.body["contents"]
    assert [c["role"] for c in gem_c1] == ["user", "model", "user"]
    assert gem_c1[2]["parts"] == [
        {"functionResponse": {"name": "get_weather", "response": {"content": "72F"}}},
        {"functionResponse": {"name": "get_weather", "response": {"content": "65F"}}},
        {"text": "Summarize briefly."},
    ]
    assert (
        gem_cas.interactions[1].request.body["tools"][0]["functionDeclarations"][0]["name"]
        == "get_weather"
    )
    assert gem_cas.validate() == []


def test_transpile_cassette_multiturn_memo_matches_unmemoized_interactions(tmp_path: Path) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_order",
                "description": "Fetch order status",
                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
            },
        }
    ]
    builder = CassetteBuilder(tmp_path / "mt_oai.tape.json")
    msgs: list[dict[str, object]] = [{"role": "system", "content": "Support bot."}]
    for i in range(4):
        msgs.append({"role": "user", "content": f"Check order #{i}"})
        builder.add_openai_chat(
            [dict(m) for m in msgs],
            reply=f"Order #{i} shipped.",
            model="gpt-4o-mini",
            extra_request_body={"tools": tools},
        )
        msgs.append({"role": "assistant", "content": f"Order #{i} shipped."})
    src = builder.build()

    for target in ("anthropic", "gemini", "openai", "bedrock"):
        memoized = transpile_cassette(src, target_provider=target)
        expected = [
            transpile_interaction(inter, target_provider=target) for inter in src.interactions
        ]
        assert [i.to_dict() for i in memoized.interactions] == [i.to_dict() for i in expected]
        if target == "openai":
            assert (
                memoized.interactions[0].request.body["tools"][0]["function"]
                is not memoized.interactions[1].request.body["tools"][0]["function"]
            )


def test_bedrock_parallel_tools_roundtrip_and_replay_fingerprints() -> None:
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    tool = {"name": "weather", "description": "Local weather", "parameters": schema}
    extra = {"tools": [{"type": "function", "function": tool}]}
    messages = [
        {"role": "system", "content": "Use the readings."},
        {"role": "user", "content": "Compare Paris and Tokyo."},
    ]
    calls = [
        {"id": "a", "name": "weather", "arguments": {"city": "Paris"}},
        {"id": "b", "name": "weather", "arguments": {"city": "Tokyo"}},
    ]
    builder = CassetteBuilder()
    builder.add_openai_chat(messages, tool_calls=calls, extra_request_body=extra)
    assistant = builder.build().interactions[0].response.body["choices"][0]["message"]
    builder.add_openai_chat(
        [
            *messages,
            assistant,
            {"role": "tool", "tool_call_id": "b", "content": "24°C"},
            {"role": "tool", "tool_call_id": "a", "content": "18°C"},
            {"role": "user", "content": "Which city is warmer?"},
        ],
        reply="Tokyo.",
        extra_request_body=extra,
    )
    src = builder.build()
    bedrock = transpile_cassette(src, target_provider="bedrock")
    first, second = bedrock.interactions
    assert first.request.url.endswith("/model/amazon.nova-lite-v1%3A0/converse")
    assert first.request.body["system"] == [{"text": "Use the readings."}]
    assert first.request.body["toolConfig"]["tools"] == [
        {
            "toolSpec": {
                "name": "weather",
                "description": "Local weather",
                "inputSchema": {"json": schema},
            }
        }
    ]
    assert first.response.body["stopReason"] == "tool_use"
    assert first.llm.tool_calls == src.interactions[0].llm.tool_calls
    history = second.request.body["messages"]
    assert [m["role"] for m in history] == ["user", "assistant", "user"]
    assert history[1] == first.response.body["output"]["message"]
    assert history[2]["content"] == [
        {"toolResult": {"toolUseId": "b", "content": [{"text": "24°C"}]}},
        {"toolResult": {"toolUseId": "a", "content": [{"text": "18°C"}]}},
        {"text": "Which city is warmer?"},
    ]
    assert second.llm.text == "Tokyo."
    assert second.response.body["stopReason"] == "end_turn"
    for inter in bedrock.interactions:
        req = inter.request
        assert req.fingerprint == fingerprint_request(
            "POST", req.url, req.body, headers=req.headers
        )

    back = transpile_cassette(bedrock, target_provider="openai")
    assert back.interactions[0].request.body["tools"] == extra["tools"]
    assert (
        back.interactions[1].request.body["messages"]
        == src.interactions[1].request.body["messages"]
    )

    # Name-only matching would assign Tokyo's reading to Paris on the return trip.
    gemini = transpile_cassette(bedrock, target_provider="gemini")
    restored = transpile_cassette(gemini, target_provider="bedrock")
    by_id = {tc.call_id: tc.arguments for tc in restored.interactions[0].llm.tool_calls}
    results = restored.interactions[1].request.body["messages"][2]["content"]
    assert [by_id[r["toolResult"]["toolUseId"]] for r in results[:2]] == [
        {"city": "Tokyo"},
        {"city": "Paris"},
    ]
    assert restored.interactions[0].llm.tool_calls == first.llm.tool_calls
    gem_call = gemini.interactions[0]
    streamed = parse_llm_interaction(
        gem_call.request.url,
        gem_call.request.body,
        None,
        stream_chunks=[f"data: {json.dumps(gem_call.response.body)}\n\n"],
    )
    assert streamed.tool_calls == first.llm.tool_calls


def test_native_bedrock_results_and_tool_schema_survive_cached_history() -> None:
    schema = {"type": "object", "required": ["q"]}
    spec = {"name": "lookup", "inputSchema": {"json": schema}}
    extra = {
        "system": [{"text": "Cite sources."}],
        "toolConfig": {"tools": [{"toolSpec": spec}, {"cachePoint": {"type": "default"}}]},
    }
    use = {"toolUseId": "ref", "name": "lookup", "input": {"q": "café"}}
    history = [
        {"role": "user", "content": [{"text": "Find a source."}]},
        {"role": "assistant", "content": [{"text": "Looking."}, {"toolUse": use}]},
    ]
    result = {"toolUseId": "ref", "content": [{"json": {"hits": ["café"]}}, {"text": "Page 3"}]}
    builder = CassetteBuilder()
    builder.add_bedrock_converse(history, extra_request_body=extra)
    builder.add_bedrock_converse(
        [*history, {"role": "user", "content": [{"toolResult": result}]}],
        reply="Page 3.",
        extra_request_body=extra,
    )
    source = builder.build()
    anthropic = transpile_cassette(source, target_provider="anthropic").interactions[1]
    assert anthropic.request.body["system"] == "Cite sources."
    assert anthropic.request.body["tools"][0]["input_schema"] == schema
    msgs = anthropic.request.body["messages"]
    assert msgs[1]["content"][1] == {
        "type": "tool_use",
        "id": "ref",
        "name": "lookup",
        "input": {"q": "café"},
    }
    assert msgs[2]["content"][0]["tool_use_id"] == "ref"
    assert msgs[2]["content"][0]["content"].splitlines() == ['{"hits": ["café"]}', "Page 3"]
    gem = transpile_cassette(source, target_provider="gemini").interactions[1]
    assert gem.request.body["contents"][2]["parts"][0]["functionResponse"]["name"] == "lookup"
    assert gem.request.body["tools"][0]["functionDeclarations"][0]["parameters"] == schema
    native = transpile_cassette(source, target_provider="bedrock").interactions[1]
    assert native.request.body["messages"][2]["content"] == [{"toolResult": result}]


def test_bedrock_tool_error_roundtrips_through_anthropic() -> None:
    use = {"toolUseId": "t1", "name": "lookup", "input": {}}
    result = {"toolUseId": "t1", "status": "error", "content": [{"text": "Timed out"}]}
    src = (
        CassetteBuilder()
        .add_bedrock_converse(
            [
                {"role": "user", "content": [{"text": "Find a source."}]},
                {"role": "assistant", "content": [{"toolUse": use}]},
                {"role": "user", "content": [{"toolResult": result}]},
            ],
            model="us.anthropic.claude-sonnet-4-20250514-v1:0",
            reply="Retry later.",
        )
        .build()
        .interactions[0]
    )
    ant = transpile_interaction(src, target_provider="anthropic")
    assert ant.llm.model == "claude-sonnet-4"
    assert ant.request.body["messages"][2]["content"][0]["is_error"] is True
    back = transpile_interaction(ant, target_provider="bedrock")
    assert back.request.body["messages"] == src.request.body["messages"]


@pytest.mark.parametrize("target", ["openai", "anthropic", "gemini", "bedrock"])
def test_gemini_thoughts_stay_out_of_visible_history(target: str) -> None:
    parts = [
        {"text": "private reasoning", "thought": True},
        {"text": "Checking availability.", "thought": False},
        {"functionCall": {"name": "inventory", "args": {"sku": 42}}},
    ]
    result = {"functionResponse": {"name": "inventory", "response": {"count": 7}}}
    builder = CassetteBuilder()
    builder.add_gemini_generate(
        [
            {"role": "user", "parts": [{"text": "In stock?"}]},
            {"role": "model", "parts": parts},
            {"role": "user", "parts": [result]},
        ],
        reply="Seven left.",
    )
    src = builder.build().interactions[0]
    converted = transpile_interaction(src, target_provider=target)
    visible = json.dumps(converted.request.body)
    assert "private reasoning" not in visible
    assert "Checking availability." in visible
    assert "private reasoning" in json.dumps(src.request.body)
    if target == "bedrock":
        messages = converted.request.body["messages"]
        use = messages[1]["content"][1]["toolUse"]
        output = messages[2]["content"][0]["toolResult"]
        assert use["toolUseId"] == output["toolUseId"]
        assert output["content"] == [{"json": {"count": 7}}]
        restored = transpile_interaction(converted, target_provider="gemini")
        fn = restored.request.body["contents"][2]["parts"][0]["functionResponse"]
        assert fn["response"] == {"count": 7}


def test_bedrock_assigns_fresh_ids_after_idless_gemini_history() -> None:
    builder = CassetteBuilder()
    builder.add_gemini_generate(
        [
            {"role": "user", "parts": [{"text": "Check both items."}]},
            {"role": "model", "parts": [{"functionCall": {"name": "check", "args": {"n": 1}}}]},
            {
                "role": "user",
                "parts": [{"functionResponse": {"name": "check", "response": {"ok": True}}}],
            },
        ],
        tool_calls=[{"name": "check", "arguments": {"n": 2}}],
        stream=True,
    )
    inter = transpile_cassette(builder.build(), target_provider="bedrock").interactions[0]
    assert inter.request.body["messages"][1]["content"][0]["toolUse"]["toolUseId"] == "call_1"
    assert inter.llm.tool_calls[0].call_id == "call_2"


def test_bedrock_cli_model_path_usage_and_reasoning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "source.tape.json"
    out = tmp_path / "bedrock.tape.json"
    builder = CassetteBuilder(src)
    builder.add_anthropic_message(
        "Summarize.",
        reply="Done.",
        thinking="Notes",
        input_tokens=15,
        output_tokens=4,
        cached_input_tokens=7,
        cache_creation_tokens=3,
    )
    original = builder.build()
    original.save()
    model = "arn:aws:bedrock:us-east-1:123456789012:inference-profile/example-v1:0"
    assert (
        main(["transpile", str(src), "-o", str(out), "--to", "bedrock", "--model", model, "--json"])
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["target_provider"] == "bedrock"
    assert summary["target_model"] == model
    loaded = Cassette.load(out)
    assert loaded.validate() == []
    inter = loaded.interactions[0]
    assert inter.request.url.endswith("inference-profile%2Fexample-v1%3A0/converse")
    assert inter.llm.provider == "bedrock"
    assert inter.llm.model == model
    assert inter.llm.text == "Done."
    assert inter.llm.thinking == "Notes"
    assert inter.llm.usage == original.interactions[0].llm.usage
    assert inter.response.body["usage"]["totalTokens"] == inter.llm.usage.total_tokens
    back = tmp_path / "restored.tape.json"
    assert main(["transpile", str(out), "-o", str(back), "--to", "anthropic"]) == 0
    restored = Cassette.load(back).interactions[0]
    assert restored.llm.text == "Done."
    assert restored.llm.thinking == "Notes"
    assert restored.llm.usage == original.interactions[0].llm.usage


def test_bedrock_error_keeps_http_status() -> None:
    src = CassetteBuilder().add_openai_chat("Unavailable", status_code=503).build()
    converted = transpile_interaction(src.interactions[0], target_provider="bedrock")
    assert converted.response.status_code == 503
    assert "503" in converted.response.body["message"]
    assert "output" not in converted.response.body
