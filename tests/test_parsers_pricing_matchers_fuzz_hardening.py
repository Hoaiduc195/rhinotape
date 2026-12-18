"""Regression tests for Phase 7: parsers, pricing, matchers, heal, fuzz, chaos, compare, mock."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rhinotape import (
    CassetteBuilder,
    Interaction,
    ModelPrice,
    RecordedRequest,
    RecordedResponse,
    compare_cassettes,
    corrupt_json_body,
    estimate_cost_usd,
    fail_first,
    fail_nth,
    fuzz_cassette,
    fuzz_tool_arguments,
    inject_latency,
    inject_prompt_injection,
    load_pricing_file,
    match_json_subset,
    match_model,
    match_user_messages,
    match_without_system_prompt,
    rehash_cassette,
    truncate_stream,
)
from rhinotape.compare import _md_escape
from rhinotape.parsers import parse_llm_interaction


def test_parsers_provider_compat_multichoice_responses_and_gemini_array() -> None:
    # 1. Gemini OpenAI-compat endpoint routed to OpenAI parser
    s_gem_oai = parse_llm_interaction(
        url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        request_body={"model": "gemini-2.5-flash"},
        response_body={
            "model": "gemini-2.5-flash",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )
    assert s_gem_oai.provider == "openai"
    assert s_gem_oai.text == "hi"

    # 2. Vertex AI Anthropic endpoint routed to Anthropic parser
    s_vert_ant = parse_llm_interaction(
        url="https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/l/publishers/anthropic/models/claude-sonnet-4:rawPredict",
        request_body={"model": "claude-sonnet-4"},
        response_body={
            "type": "message",
            "content": [{"type": "text", "text": "hello vertex"}],
            "usage": {"input_tokens": 12, "output_tokens": 4},
        },
    )
    assert s_vert_ant.provider == "anthropic"
    assert s_vert_ant.text == "hello vertex"

    # 3. Cohere OpenAI-compat endpoint routed to OpenAI parser
    s_coh_oai = parse_llm_interaction(
        url="https://api.cohere.ai/compatibility/v1/chat/completions",
        request_body={"model": "command-a"},
        response_body={"choices": [{"message": {"content": "compat"}}]},
    )
    assert s_coh_oai.provider == "openai"
    assert s_coh_oai.text == "compat"

    # 4. Bedrock non-streaming InvokeModel Anthropic wrapper
    s_br_inv = parse_llm_interaction(
        url="https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-sonnet-4-5-20250929-v1%3A0/invoke",
        request_body={},
        response_body={
            "type": "message",
            "content": [{"type": "text", "text": "invoked"}],
            "usage": {"input_tokens": 20, "output_tokens": 5},
        },
    )
    assert s_br_inv.provider == "bedrock"
    assert s_br_inv.model == "anthropic.claude-sonnet-4-5-20250929-v1:0"
    assert s_br_inv.text == "invoked"
    assert s_br_inv.estimated_cost_usd > 0.0

    # 5. OpenAI SSE multi-choice separation (n=2 does not mash choices together)
    sse_multi = (
        'data: {"choices":[{"index":0,"delta":{"content":"A1"}},'
        '{"index":1,"delta":{"content":"B1"}}]}\n\n',
        'data: {"choices":[{"index":0,"delta":{"content":"A2"}},'
        '{"index":1,"delta":{"content":"B2"}}]}\n\n',
        "data: [DONE]\n\n",
    )
    s_multi = parse_llm_interaction(
        url="https://api.openai.com/v1/chat/completions",
        request_body={"model": "gpt-5-mini"},
        response_body=None,
        stream_chunks=sse_multi,
        content_type="text/event-stream",
    )
    assert s_multi.text == "A1A2\nB1B2"

    # 6. OpenAI Responses API delta-only function_call & reasoning_text.delta
    sse_resp = (
        'data: {"type":"response.output_item.added",'
        '"item":{"id":"fc_1","type":"function_call","name":"search","call_id":"call_9"}}\n\n',
        'data: {"type":"response.reasoning_text.delta","delta":"ponder"}\n\n',
        'data: {"type":"response.function_call_arguments.delta",'
        '"item_id":"fc_1","delta":"{\\"q\\":"}\n\n',
        'data: {"type":"response.function_call_arguments.delta",'
        '"item_id":"fc_1","delta":"\\"hi\\"}"}\n\n',
    )
    s_resp = parse_llm_interaction(
        url="https://api.openai.com/v1/responses",
        request_body={"model": "gpt-5"},
        response_body=None,
        stream_chunks=sse_resp,
        content_type="text/event-stream",
    )
    assert s_resp.thinking == "ponder"
    assert len(s_resp.tool_calls) == 1
    assert s_resp.tool_calls[0].name == "search"
    assert s_resp.tool_calls[0].arguments == {"q": "hi"}

    # 7. Default Gemini JSON-array streaming (without ?alt=sse)
    s_gem_arr = parse_llm_interaction(
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-3-flash:streamGenerateContent",
        request_body={},
        response_body=[
            {"candidates": [{"index": 0, "content": {"parts": [{"text": "Hello "}]}}]},
            {
                "candidates": [{"index": 0, "content": {"parts": [{"text": "Gemini 3"}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 4},
            },
        ],
    )
    assert s_gem_arr.provider == "gemini"
    assert s_gem_arr.is_stream is True
    assert s_gem_arr.text == "Hello Gemini 3"
    assert s_gem_arr.estimated_cost_usd > 0.0

    # 8. Ollama NDJSON behind custom proxy without ndjson content-type & with UTF-8 BOM
    s_ol_proxy = parse_llm_interaction(
        url="https://proxy.internal/llm",
        request_body={"model": "llama3"},
        response_body=None,
        stream_chunks=(
            '\ufeff{"model":"llama3","message":{"content":"hi "},"done":false}\n',
            '{"model":"llama3","message":{"content":"there"},"done":true,"prompt_eval_count":8,"eval_count":2}\n',
        ),
        content_type="text/event-stream",
    )
    assert s_ol_proxy.provider == "ollama"
    assert s_ol_proxy.text == "hi there"


def test_pricing_2025_2026_models_openrouter_slugs_and_overflow(tmp_path: Path) -> None:
    # 2025-2026 models & OpenRouter dot-versioned Claude slugs
    for model_id in (
        "gpt-5",
        "gpt-5-mini",
        "gpt-5.2",
        "o3-pro",
        "claude-opus-4-6",
        "claude-sonnet-4-5",
        "claude-haiku-4-5",
        "anthropic/claude-3.5-sonnet",
        "anthropic/claude-3.7-sonnet",
        "gemini-3-pro",
        "gemini-3-flash",
        "deepseek-r1",
        "grok-4",
        "nova-premier",
    ):
        assert estimate_cost_usd(model_id, 1000, 500) > 0.0

    # Negative token counts clamped to 0 (no negative cost)
    assert ModelPrice(10.0, 20.0).compute(-500, -100) == 0.0

    # Empty key and huge int overflow rejected cleanly
    empty_key = tmp_path / "empty_key.json"
    empty_key.write_text('{"  ": {"input_per_million": 1, "output_per_million": 2}}')
    with pytest.raises(ValueError, match="non-empty"):
        load_pricing_file(empty_key)

    huge_int = tmp_path / "huge.json"
    huge_int.write_text(
        '{"m": {"input_per_million": ' + ("9" * 400) + ', "output_per_million": 1}}'
    )
    with pytest.raises(ValueError, match="Invalid numeric price"):
        load_pricing_file(huge_int)


def test_matchers_and_heal_hardening(tmp_path: Path) -> None:
    def _req(body: Any, url: str = "https://api.openai.com/v1/chat/completions") -> RecordedRequest:
        return RecordedRequest(method="POST", url=url, headers={}, body=body, fingerprint="fp")

    # Strict bool/int equality in match_json_subset(strict_types=True) & match_without_system_prompt
    assert match_json_subset(strict_types=True)(_req({"n": 1}), _req({"n": True})) is False
    assert match_json_subset(["n"], strict_types=True)(_req({"n": 0}), _req({"n": False})) is False
    assert match_without_system_prompt()(_req({"n": 1}), _req({"n": True})) is False

    # match_user_messages must NOT match two requests with zero user turns ([] == [])
    sys_a = _req({"messages": [{"role": "system", "content": "sys A"}]})
    sys_b = _req({"messages": [{"role": "system", "content": "sys B"}]})
    assert match_user_messages()(sys_a, sys_b) is False

    # Azure OpenAI deployment URL extracted by match_model
    az_a = _req({}, url="https://myres.openai.azure.com/openai/deployments/gpt-4o/chat/completions")
    az_b = _req({}, url="https://other.openai.azure.com/openai/deployments/gpt-4o/chat/completions")
    assert match_model("gpt-4o")(az_a, az_b) is True

    # Cohere preamble & Gemini snake_case system_instruction stripped by match_without_system_prompt
    c1 = _req({"preamble": "Be brief", "message": "hi"})
    c2 = _req({"preamble": "Be verbose", "message": "hi"})
    assert match_without_system_prompt()(c1, c2) is True

    # rehash_cassette strips stale signature when fingerprints change
    cass = CassetteBuilder(tmp_path / "sig.tape.json").add_openai_chat("hi", reply="ok").build()
    cass.sign("secret-key")
    assert "signature" in cass.metadata
    updated, changed = rehash_cassette(cass, ignore_fields=("model",))
    assert changed == 1
    assert "signature" not in updated.metadata


def test_fuzz_chaos_compare_and_mock_hardening(tmp_path: Path) -> None:
    # 1. Bedrock SSE prompt injection + tool argument fuzzing
    br_cass = (
        CassetteBuilder(tmp_path / "br.tape.json.enc")
        .add_bedrock_converse("hi", reply="original", stream=True)
        .build()
    )
    br_cass.sign("k")
    fuzzed_list = fuzz_cassette(br_cass, payloads=["INJECTED"], position="append")
    assert fuzzed_list[0].path.name.endswith(".tape.json.enc")
    assert "signature" not in fuzzed_list[0].metadata
    assert "INJECTED" in fuzzed_list[0].interactions[0].llm.text

    # OpenAI Responses SSE tool fuzzing resolves name from output_item.added when .done omits name
    resp_sse_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://api.openai.com/v1/responses",
            headers={},
            body={"model": "gpt-5"},
            fingerprint="f",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            body_encoding="stream",
            stream_chunks=(
                'data: {"type":"response.output_item.added",'
                '"item":{"id":"fc_1","type":"function_call","name":"get_weather"}}\n\n',
                'data: {"type":"response.function_call_arguments.done",'
                '"item_id":"fc_1","arguments":"{\\"city\\":\\"Paris\\"}"}\n\n',
            ),
        ),
    )
    hook = fuzz_tool_arguments({"city": "Injected"}, tool_name="get_weather")
    mutated = hook(resp_sse_inter, 0)
    assert mutated is not None
    assert mutated.llm.tool_calls[0].arguments == {"city": "Injected"}

    # 2. Chaos rejects bools, invalid status codes, and strips stale headers
    with pytest.raises(ValueError):
        fail_nth(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fail_first(1, status_code=999)
    with pytest.raises(ValueError):
        inject_latency(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        truncate_stream(False)  # type: ignore[arg-type]

    sse_inter = (
        CassetteBuilder().add_openai_chat("hi", reply="hello", stream=True).build().interactions[0]
    )
    corrupted = corrupt_json_body()(sse_inter, 0)
    assert corrupted is not None
    assert corrupted.response.headers.get("content-type") == "application/json"

    # 3. Compare handles >10KB compact JSON without similarity cliff + escapes backslash in Markdown
    big_a = json.dumps({"items": [f"item_{i}" for i in range(1500)]}, separators=(",", ":"))
    big_b = json.dumps(
        {"items": [f"item_{i}" for i in range(1499)] + ["item_CHANGED"]}, separators=(",", ":")
    )
    assert len(big_a) > 10_000
    p_a = tmp_path / "big_a.tape.json"
    p_b = tmp_path / "big_b.tape.json"
    CassetteBuilder(p_a).add_openai_chat("q", reply=big_a).save()
    CassetteBuilder(p_b).add_openai_chat("q", reply=big_b).save()
    rep = compare_cassettes(p_a, p_b)
    assert rep.pairs[0].text_similarity > 0.95
    assert _md_escape("a\\|b`c") == "a\\\\\\|b\\`c"

    # 4. Mock builder keeps request body stream flag consistent with stream=False
    non_stream = (
        CassetteBuilder()
        .add_openai_chat("hi", reply="ok", stream=False, extra_request_body={"stream": True})
        .add_anthropic_message("hi", reply="ok", stream=False, extra_request_body={"stream": True})
        .build()
    )
    assert non_stream.interactions[0].request.body["stream"] is False
    assert non_stream.interactions[1].request.body["stream"] is False
    assert inject_prompt_injection("X")(non_stream.interactions[0], 0) is not None
