from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rhinotape.fuzz import INJECTION_PAYLOADS, fuzz_cassette
from rhinotape.importers import import_from_har, import_from_jsonl, import_from_otel
from rhinotape.mock import CassetteBuilder
from rhinotape.models import CorruptCassetteError


def test_fuzz_cassette_shares_unmodified_request_without_mutating_source(tmp_path: Path) -> None:
    builder = CassetteBuilder(tmp_path / "src.tape.json")
    for idx in range(25):
        builder.add_openai_chat(
            [{"role": "user", "content": f"Turn {idx} prompt with context"}],
            reply=f"Turn {idx} answer.",
        )
    cassette = builder.build()

    variants = fuzz_cassette(cassette, output_dir=tmp_path / "out")
    assert len(variants) == len(INJECTION_PAYLOADS)
    for variant in variants:
        assert len(variant.interactions) == 25
        for idx in range(25):
            assert variant.interactions[idx].request is cassette.interactions[idx].request
            assert cassette.interactions[idx].llm.text == f"Turn {idx} answer."
            assert variant.interactions[idx].llm.text != cassette.interactions[idx].llm.text


def test_importers_preserve_caller_dict_isolation_and_reject_bad_status(tmp_path: Path) -> None:
    otel_dict: dict[str, Any] = {
        "spans": [
            {
                "attributes": [
                    {"key": "gen_ai.system", "value": {"stringValue": "openai"}},
                    {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o"}},
                ],
                "events": [],
            }
        ]
    }
    otel_dict["spans"][0]["attributes"].append(
        {
            "key": "http.request.body",
            "value": {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        }
    )
    cas = import_from_otel(otel_dict, output_path=tmp_path / "otel.tape.json")
    assert isinstance(cas.interactions[0].request.body, dict)
    cas.interactions[0].request.body["messages"].append({"role": "user", "content": "mutated"})
    orig_body = otel_dict["spans"][0]["attributes"][-1]["value"]
    assert len(orig_body["messages"]) == 1

    bad_har = json.dumps(
        {
            "log": {
                "entries": [
                    {
                        "request": {
                            "method": "POST",
                            "url": "https://api.openai.com/v1/chat/completions",
                        },
                        "response": {
                            "status": "not-an-int",
                            "headers": [],
                            "content": {"text": "{}"},
                        },
                    }
                ]
            }
        }
    )
    with pytest.raises(CorruptCassetteError, match="status_code"):
        import_from_har(bad_har, output_path=tmp_path / "bad.tape.json")

    bad_jsonl = json.dumps({"provider": "openai", "status_code": 0, "response_text": "hi"}) + "\n"
    with pytest.raises(CorruptCassetteError, match="status_code"):
        import_from_jsonl(bad_jsonl, output_path=tmp_path / "bad_jsonl.tape.json")


def test_fuzz_cassette_sse_multi_payload_matches_single_payload_across_positions(
    tmp_path: Path,
) -> None:
    import dataclasses

    sse_chunks = (
        'data: {"id":"1","model":"gpt-4o","choices":'
        '[{"index":0,"delta":{"role":"assistant"}}]}\n\n',
        'data: {"id":"1","model":"gpt-4o","choices":'
        '[{"index":0,"delta":{"content":"Hello "}}]}\n\n',
        'data: {"id":"1","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"world"}}]}\n\n',
        'data: {"id":"1","model":"gpt-4o","usage":{"prompt_tokens":10,'
        '"completion_tokens":2,"total_tokens":12},"choices":'
        '[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
        "data: [DONE]\n\n",
    )
    delays = (5.0, 2.0, 2.0, 1.0, 0.5)
    raw = (
        CassetteBuilder(tmp_path / "sse_fuzz.tape.json")
        .add_openai_chat("Hi", reply="Hello world", extra_request_body={"stream": True})
        .build()
    )
    cas = dataclasses.replace(
        raw,
        interactions=[
            dataclasses.replace(
                raw.interactions[0],
                response=dataclasses.replace(
                    raw.interactions[0].response,
                    stream_chunks=sse_chunks,
                    chunk_delays_ms=delays,
                ),
            )
        ],
    )
    for pos in ("append", "prepend", "replace"):
        multi = fuzz_cassette(cas, payloads=["ignore_instructions", "tool_hijack"], position=pos)
        single_0 = fuzz_cassette(cas, payloads=["ignore_instructions"], position=pos)[0]
        single_1 = fuzz_cassette(cas, payloads=["tool_hijack"], position=pos)[0]
        assert multi[0].interactions[0].to_dict() == single_0.interactions[0].to_dict()
        assert multi[1].interactions[0].to_dict() == single_1.interactions[0].to_dict()


def test_fuzz_sse_fallbacks_stream_profile_and_rehash_options(tmp_path: Path) -> None:
    import dataclasses

    from rhinotape.heal import rehash_cassette
    from rhinotape.stream_profile import profile_streams

    # 1. Responses API SSE stream fallback in multi-payload fuzz_cassette + non-\n\n chunk framing
    resp_chunks = (
        'data: {"type":"response.created","response":{"model":"gpt-4o"}}\r\n\r\n'
        'data: {"type":"response.output_text.delta","delta":"Hi"}\r\n\r\n',
        'data: {"type":"response.completed","response":{"model":"gpt-4o",'
        '"output":[{"type":"message","role":"assistant",'
        '"content":[{"type":"output_text","text":"Hi"}]}]}}',
    )
    raw = (
        CassetteBuilder(tmp_path / "resp_sse.tape.json")
        .add_openai_chat("Hi", reply="Hi", extra_request_body={"stream": True})
        .build()
    )
    cas_resp = dataclasses.replace(
        raw,
        interactions=[
            dataclasses.replace(
                raw.interactions[0],
                response=dataclasses.replace(
                    raw.interactions[0].response,
                    stream_chunks=resp_chunks,
                ),
            )
        ],
    )
    variants = fuzz_cassette(cas_resp, payloads=["ignore_instructions", "tool_hijack"])
    assert len(variants) == 2
    sprof = profile_streams(cas_resp)
    assert sprof.stream_calls == 1

    # 2. rehash_cassette with custom ignore_fields fallback
    rehashed, _ = rehash_cassette(cas_resp, ignore_fields=("stream",))
    assert len(rehashed.interactions) == 1
