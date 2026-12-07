"""Tests for OpenAPI 3.1.0 schema inference and contract generation from cassettes."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    OPENAPI_SPEC_VERSION,
    generate_openapi_spec,
    infer_schema_from_samples,
    render_openapi_json,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder
from rhinotape.models import Interaction, RecordedRequest, RecordedResponse


def test_infer_schema_from_samples_merges_required_optional_and_numeric() -> None:
    schema = infer_schema_from_samples(
        [
            {"id": 1, "score": 10, "tags": ["a"], "active": True},
            {"id": 2, "score": 9.5, "tags": ["b"], "active": False, "nickname": "neo"},
        ]
    )
    assert schema["type"] == "object"
    assert schema["required"] == ["active", "id", "score", "tags"]
    assert schema["properties"]["id"] == {"type": "integer"}
    assert schema["properties"]["score"] == {"type": "number"}
    assert schema["properties"]["active"] == {"type": "boolean"}
    assert schema["properties"]["tags"] == {"type": "array", "items": {"type": "string"}}
    assert schema["properties"]["nickname"] == {"type": "string"}


def test_generate_openapi_spec_paths_auth_query_and_sse(tmp_path: Path) -> None:
    cas_path = tmp_path / "api_contract.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat(
        "Say hi",
        reply="Hello",
        url="https://api.openai.com/v1/chat/completions?api-version=2025",
    )
    b.add_anthropic_message("Stream", reply="Streaming...", stream=True)
    cas = b.build()
    i0 = cas.interactions[0]
    hdr0 = dict(i0.request.headers)
    hdr0["authorization"] = "Bearer sk-placeholder"
    cas.interactions[0] = replace(i0, request=replace(i0.request, headers=hdr0))
    i1 = cas.interactions[1]
    hdr1 = dict(i1.request.headers)
    hdr1["x-api-key"] = "ant-placeholder"
    cas.interactions[1] = replace(i1, request=replace(i1.request, headers=hdr1))
    cas.save()

    spec = generate_openapi_spec(cas_path, title="Agent Gateway", version="2.1.0")
    assert spec["openapi"] == OPENAPI_SPEC_VERSION == "3.1.0"
    assert spec["info"] == {"title": "Agent Gateway", "version": "2.1.0"}
    assert "bearerAuth" in spec["components"]["securitySchemes"]
    assert "apiKeyAuth" in spec["components"]["securitySchemes"]

    chat_op = spec["paths"]["/v1/chat/completions"]["post"]
    assert chat_op["parameters"][0]["name"] == "api-version"
    assert "application/json" in chat_op["requestBody"]["content"]
    assert "application/json" in chat_op["responses"]["200"]["content"]

    ant_op = spec["paths"]["/v1/messages"]["post"]
    assert "text/event-stream" in ant_op["responses"]["200"]["content"]
    assert json.loads(render_openapi_json(spec))["openapi"] == "3.1.0"


def test_openapi_cli_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_openapi.tape.json"
    CassetteBuilder(cas_path).add_gemini_generate("Hi", reply="There").build().save()

    out_file = tmp_path / "openapi.json"
    rc = main(
        [
            "openapi",
            str(cas_path),
            "--title",
            "Gemini API",
            "--spec-version",
            "0.5.0",
            "-o",
            str(out_file),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["info"] == {"title": "Gemini API", "version": "0.5.0"}
    assert written["openapi"] == "3.1.0"
    assert "generate_openapi_spec" in rhinotape.__all__


def _record(
    path: str, *, method: str = "GET", headers: dict[str, str] | None = None, status: int = 200
) -> Interaction:
    return Interaction(
        request=RecordedRequest(method, "https://example.test" + path, headers or {}, None, "test"),
        response=RecordedResponse(status, {}, None),
    )


def test_parameterized_paths_merge_samples_and_keep_literal_routes() -> None:
    records = [
        _record("/v1/threads/thread_abc123/runs?limit=2"),
        _record("/v1/threads/thread_xyz789/runs", status=404),
        _record("/v1/threads/latest/runs"),
        _record("/v1/threads/thread_abc123/runs", method="POST", status=201),
    ]
    assert len(generate_openapi_spec(records)["paths"]) == 3
    paths = generate_openapi_spec(records, parameterize_paths=True)["paths"]
    assert set(paths) == {"/v1/threads/{thread_id}/runs", "/v1/threads/latest/runs"}
    get = paths["/v1/threads/{thread_id}/runs"]["get"]
    assert set(get["responses"]) == {"200", "404"}
    assert get["parameters"] == [
        {"name": "thread_id", "in": "path", "required": True, "schema": {"type": "string"}},
        {"name": "limit", "in": "query", "required": False, "schema": {"type": "string"}},
    ]
    post = paths["/v1/threads/{thread_id}/runs"]["post"]
    assert post["parameters"] == get["parameters"][:1]
    assert set(post["responses"]) == {"201"}
    assert "parameters" not in paths["/v1/threads/latest/runs"]["get"]


@pytest.mark.parametrize("token", ["thread_abc", "run_abc", "file_abc", "resp_abc", "msg_abc"])
def test_different_id_formats_at_one_position_share_a_template(token: str) -> None:
    records = [_record("/items/" + token), _record("/items/37")]
    paths = generate_openapi_spec(records, parameterize_paths=True)["paths"]
    assert paths == generate_openapi_spec(records[::-1], parameterize_paths=True)["paths"]
    assert list(paths) == ["/items/{item_id}"]
    assert paths["/items/{item_id}"]["get"]["parameters"] == [
        {
            "name": "item_id",
            "in": "path",
            "required": True,
            "schema": {"type": ["integer", "string"]},
        }
    ]


def test_repeated_resource_names_and_distinct_operation_ids() -> None:
    records = [_record("/users/11/users/22"), _record("/users/user_id/users/user_id_2")]
    paths = generate_openapi_spec(records, parameterize_paths=True)["paths"]
    operation = paths["/users/{user_id}/users/{user_id_2}"]["get"]
    assert [p["name"] for p in operation["parameters"]] == ["user_id", "user_id_2"]
    literal = paths["/users/user_id/users/user_id_2"]["get"]
    assert operation["operationId"] != literal["operationId"]


def test_signed_integer_ids_share_the_unsigned_route() -> None:
    paths = generate_openapi_spec(
        [_record("/rooms/-42"), _record("/rooms/0"), _record("/rooms/12.5")],
        parameterize_paths=True,
    )["paths"]
    assert set(paths) == {"/rooms/{room_id}", "/rooms/12.5"}
    assert paths["/rooms/{room_id}"]["get"]["parameters"][0]["schema"] == {"type": "integer"}


def test_hyphenated_action_routes_remain_distinct_from_provider_ids() -> None:
    records = [_record("/jobs/run-history"), _record("/jobs/run-status"), _record("/jobs/run_abc")]
    paths = generate_openapi_spec(records, parameterize_paths=True)["paths"]
    assert set(paths) == {"/jobs/run-history", "/jobs/run-status", "/jobs/{job_id}"}


def test_provider_key_schemes_belong_to_the_observed_operations() -> None:
    records = [
        _record("/one", headers={"X-Goog-Api-Key": "example"}),
        _record("/one", headers={"x-goog-api-key": "example"}),
        _record("/one", method="POST", headers={"API-KEY": "example"}),
        _record("/two"),
    ]
    spec = generate_openapi_spec(records)
    assert spec["components"]["securitySchemes"] == {
        "googApiKeyAuth": {"type": "apiKey", "in": "header", "name": "x-goog-api-key"},
        "azureApiKeyAuth": {"type": "apiKey", "in": "header", "name": "api-key"},
    }
    assert spec["paths"]["/one"]["get"]["security"] == [{"googApiKeyAuth": []}]
    assert spec["paths"]["/one"]["post"]["security"] == [{"azureApiKeyAuth": []}]
    assert "security" not in spec["paths"]["/two"]["get"]


def test_openapi_cli_parameterizes_nested_uuid_and_integer(tmp_path: Path) -> None:
    cassette = tmp_path / "nested.tape.json"
    url = "https://example.test/users/550e8400-e29b-41d4-a716-446655440000/orders/42"
    CassetteBuilder(cassette).add_openai_chat("Hi", reply="Hi", url=url).build().save()
    output = tmp_path / "nested.json"
    assert main(["openapi", str(cassette), "--parameterize-paths", "-o", str(output)]) == 0
    paths = json.loads(output.read_text())["paths"]
    assert paths["/users/{user_id}/orders/{order_id}"]["post"]["parameters"] == [
        {
            "name": "user_id",
            "in": "path",
            "required": True,
            "schema": {"type": "string", "format": "uuid"},
        },
        {"name": "order_id", "in": "path", "required": True, "schema": {"type": "integer"}},
    ]
