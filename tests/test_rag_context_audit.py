"""Tests for RAG chunk redundancy, utilization, and lost-in-the-middle auditing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    RAGAuditReport,
    TapeAssertionError,
    TapeMode,
    audit_rag_context,
    render_rag_audit_markdown,
    tape,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_rag_redundancy_utilization_and_lost_in_middle(tmp_path: Path) -> None:
    cas_path = tmp_path / "rag_lost.tape.json"
    b = CassetteBuilder(cas_path)
    docs_payload = json.dumps(
        {
            "results": [
                {
                    "text": (
                        "Postgres connection pooling uses pgbouncer transaction mode "
                        "with max_client_conn 500."
                    )
                },
                {
                    "text": (
                        "Redis Sentinel quorum requires three nodes in separate availability zones."
                    )
                },
                {
                    "text": (
                        "Kafka consumer group rebalancing commits partition offsets "
                        "every five seconds."
                    )
                },
                {
                    "text": (
                        "Postgres connection pooling uses pgbouncer transaction mode "
                        "with max_client_conn 500."
                    )
                },
            ]
        }
    )
    b.add_openai_chat(
        [
            {"role": "user", "content": "Summarize infra sizing"},
            {"role": "tool", "tool_call_id": "tc1", "content": docs_payload},
        ],
        reply="We configure pgbouncer transaction pooling at max_client_conn 500.",
    )
    b.build().save()

    rep = audit_rag_context(cas_path, max_duplicate_ratio=0.20, min_utilization_ratio=0.40)
    assert isinstance(rep, RAGAuditReport)
    assert rep.rag_turns == 1
    assert rep.total_chunks == 4
    assert rep.duplicate_chunks == 1
    assert rep.duplicate_ratio == pytest.approx(0.25)
    assert rep.lost_in_middle_detected is True
    assert rep.middle_utilization == 0.0
    assert rep.top_utilization == 1.0
    assert rep.bottom_utilization == 1.0
    assert rep.passed is False
    assert "RAG Context Audit" in render_rag_audit_markdown(rep)


def test_follow_ups_do_not_dilute_utilization() -> None:
    b = CassetteBuilder()
    doc = "Postgres pgbouncer transaction pooling uses max_client_conn 500."
    history = [
        {"role": "user", "content": "How is pgbouncer configured?"},
        {"role": "tool", "tool_call_id": "tc1", "content": json.dumps({"results": [doc]})},
    ]
    b.add_openai_chat(history, reply=doc)
    history.append({"role": "assistant", "content": doc})
    for i in range(4):
        history.append({"role": "user", "content": f"Thanks, follow-up {i}"})
        b.add_openai_chat(history, reply="Happy to help!")
        history.append({"role": "assistant", "content": "Happy to help!"})

    report = audit_rag_context(b.build(), min_utilization_ratio=0.5)
    assert report.rag_turns == report.total_chunks == report.utilized_chunks == 1
    assert report.utilization_ratio == 1.0
    assert report.wasted_tokens_estimate == 0
    assert report.passed


def test_trimmed_history_and_fresh_call_with_identical_results() -> None:
    b = CassetteBuilder()
    doc = "Redis Sentinel requires three independent nodes."
    first = {"role": "tool", "tool_call_id": "first", "content": doc}
    b.add_openai_chat([{"role": "user", "content": "How many?"}, first], reply=doc)
    # The old call moved when the client trimmed the prompt. Only the new call counts.
    b.add_openai_chat([first, {**first, "tool_call_id": "second"}], reply="No idea.")

    report = audit_rag_context(b.build().interactions)
    assert [c.turn_index for c in report.chunks] == [0, 1]
    assert report.utilized_chunks == 1
    assert report.duplicate_chunks == 0


def test_intermediate_tool_call_waits_for_the_grounded_answer() -> None:
    b = CassetteBuilder()
    first = {"role": "tool", "tool_call_id": "a", "content": "Redis Sentinel quorum"}
    second = {"role": "tool", "tool_call_id": "b", "content": "Kafka partition offsets"}
    b.add_openai_chat(
        [first], reply="Checking further.", tool_calls=[{"name": "lookup", "id": "b"}]
    )
    # A client can send only the latest result instead of replaying the first.
    b.add_openai_chat([second], reply="Redis Sentinel quorum and Kafka partition offsets.")

    report = audit_rag_context(b.build())
    assert report.rag_turns == 1
    assert report.utilized_chunks == 2
    assert [(c.turn_index, c.chunk_index) for c in report.chunks] == [(1, 0), (1, 1)]


def test_directory_resets_history_pending_results_and_turn_indices(tmp_path: Path) -> None:
    doc = "Postgres transaction pooling"
    result = {"role": "tool", "tool_call_id": "same", "content": doc}
    for name in ("a", "b"):
        b = CassetteBuilder(tmp_path / f"{name}.tape.json")
        b.add_openai_chat([result], reply=doc)
        if name == "a":
            b.add_openai_chat(
                "<context>Unanswered evidence</context>", tool_calls=[{"name": "lookup"}]
            )
        b.build().save()

    report = audit_rag_context(tmp_path)
    assert [c.turn_index for c in report.chunks] == [0, 0]
    assert report.rag_turns == report.utilized_chunks == 2


def test_responses_function_output_and_xml_input_history() -> None:
    b = CassetteBuilder()
    output = {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": json.dumps({"documents": [{"text": "Redis quorum"}]}),
    }
    block = {"type": "input_text", "text": "<document>Kafka offsets</document>"}
    inputs = [
        output,
        {"role": "user", "content": "<context>Postgres pooling</context>"},
        {"type": "message", "role": "user", "content": [block]},
    ]
    reply = "Redis quorum, Postgres pooling and <document>Kafka offsets</document>."
    b.add_openai_responses(inputs, reply=reply)
    echo = {"role": "assistant", "content": [{"type": "output_text", "text": reply}]}
    b.add_openai_responses(
        [*inputs, echo, {"role": "user", "content": "Thanks!"}], reply="Welcome."
    )

    report = audit_rag_context(b.build())
    assert report.rag_turns == 1
    assert report.total_chunks == report.utilized_chunks == 3
    assert [c.turn_index for c in report.chunks] == [0, 0, 0]


def test_replayed_xml_and_documents_keep_new_duplicates() -> None:
    b = CassetteBuilder()
    doc = "Redis memory eviction policy"
    context = "<context>Kafka partition offsets</context>"
    extra = {"documents": [doc, doc], "instructions": context}
    b.add_openai_chat("Summarize", reply=context, extra_request_body=extra)
    b.add_openai_chat(
        [
            {"role": "user", "content": "Summarize"},
            {"role": "assistant", "content": context},
            {"role": "user", "content": "Thanks"},
        ],
        reply="Welcome.",
        extra_request_body=extra,
    )

    report = audit_rag_context(b.build())
    assert report.rag_turns == 1
    assert report.total_chunks == 3
    assert report.duplicate_chunks == 1
    assert report.utilized_chunks == 1


def test_anthropic_and_gemini_history_preserves_new_occurrences() -> None:
    b = CassetteBuilder()
    doc = "Redis replication backlog"
    result = {"type": "tool_result", "tool_use_id": "lookup", "content": doc}
    msg = {"role": "user", "content": [result]}
    b.add_anthropic_message([msg], reply=doc)
    b.add_anthropic_message([msg, {"role": "user", "content": "Thanks"}], reply="OK")
    part = {"functionResponse": {"name": "search", "response": {"results": [doc]}}}
    item = {"role": "user", "parts": [part]}
    reply = f"<document>{doc}</document>"
    b.add_gemini_generate([item], reply=reply)
    # No call ID. The same result appended after the model reply is a fresh retrieval.
    b.add_gemini_generate([item, {"role": "model", "parts": [{"text": reply}]}, item], reply=doc)

    report = audit_rag_context(b.build())
    assert [c.turn_index for c in report.chunks] == [0, 2, 3]
    assert report.utilized_chunks == 3


def test_xml_context_chunks_and_session_assertion(tmp_path: Path) -> None:
    cas_path = tmp_path / "rag_xml.tape.json"
    b = CassetteBuilder(cas_path)
    prompt = (
        "<document>Rate limits apply per workspace billing tier every minute.</document>\n"
        "<document>Circuit breakers trip after five consecutive upstream timeouts.</document>\n"
        "<document>Backoff waits jittered milliseconds before retrying failed calls.</document>"
    )
    b.add_openai_chat(
        prompt,
        reply=(
            "Rate limits apply per workspace billing tier, circuit breakers trip after "
            "consecutive upstream timeouts, and retries use jittered millisecond backoff."
        ),
    )
    b.build().save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": prompt}]},
            )
        session.assert_rag_health(max_duplicate_ratio=0.10, min_utilization_ratio=0.60)

    bad_path = tmp_path / "rag_bad_sess.tape.json"
    b2 = CassetteBuilder(bad_path)
    b2.add_openai_chat(
        "q",
        reply="totally off topic short answer",
        extra_request_body={
            "documents": [
                {"text": "Distributed microservice observability pipeline"},
                {"text": "Distributed microservice observability pipeline"},
            ]
        },
    )
    b2.build().save()
    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "q"}]},
            )
        with pytest.raises(TapeAssertionError, match="Duplicate chunk ratio"):
            session.assert_rag_health(max_duplicate_ratio=0.10, min_utilization_ratio=0.10)


def test_rag_audit_cli_json_and_strict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_rag.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat(
        "Question",
        reply="Unrelated short answer.",
        extra_request_body={
            "documents": [
                {"text": "Distributed tracing exports OpenTelemetry spans over OTLP gRPC."},
                {"text": "Distributed tracing exports OpenTelemetry spans over OTLP gRPC."},
            ]
        },
    )
    b.build().save()

    rc = main(["rag-audit", str(cas_path), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["duplicate_chunks"] == 1
    assert payload["utilized_chunks"] == 0
    assert payload["passed"] is False

    rc_strict = main(["rag-audit", str(cas_path), "--strict", "--min-utilization", "0.5"])
    assert rc_strict == 1
    assert "audit_rag_context" in rhinotape.__all__
