"""Tests for sanitized cURL, HAR 1.2, and standalone httpx reproducer exporters."""

from __future__ import annotations

import ast
import json
import re
import shlex
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import httpx
import pytest

import rhinotape
from rhinotape import (
    TapeMode,
    TapeSession,
    export_to_curl,
    export_to_har,
    export_to_httpx_script,
    import_from_har,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder
from rhinotape.scrubbing import REDACTED


def test_export_curl_and_httpx_scrub_secrets_and_parse_cleanly(tmp_path: Path) -> None:
    cas_path = tmp_path / "secret_repro.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat(
        "My secret key is sk-proj-abcdefghijklmnopqrstuvwxyz123456",
        reply="Received.",
        stream=True,
    )
    cas = b.build()
    inter = cas.interactions[0]
    hdrs = dict(inter.request.headers)
    hdrs["Authorization"] = "Bearer sk-live-secret-token-value-9999999999"
    cas.interactions[0] = replace(inter, request=replace(inter.request, headers=hdrs))
    cas.save()

    curl_script = export_to_curl(cas_path)
    assert "sk-live-secret-token-value" not in curl_script
    assert "sk-proj-abcdefghijklmnopqrstuvwxyz123456" not in curl_script
    assert "OPENAI_API_KEY" in curl_script
    assert "--no-buffer" in curl_script
    assert REDACTED in curl_script

    py_script = export_to_httpx_script(cas_path)
    ast.parse(py_script)
    assert "sk-live-secret-token-value" not in py_script
    assert "sk-proj-abcdefghijklmnopqrstuvwxyz123456" not in py_script
    assert "httpx.Client" in py_script


def test_export_har_roundtrips_through_import_from_har(tmp_path: Path) -> None:
    cas_path = tmp_path / "roundtrip.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat("Hello HAR", reply="HAR reply", model="gpt-4o")
    b.add_anthropic_message("Stream HAR", reply="Streamed chunk", stream=True)
    b.build().save()

    har_all = export_to_har(cas_path)
    assert har_all["log"]["version"] == "1.2"
    assert len(har_all["log"]["entries"]) == 2

    reimported = import_from_har(har_all, output_path=tmp_path / "reimported.tape.json")
    assert len(reimported.interactions) == 2
    assert reimported.interactions[0].llm.provider == "openai"
    assert reimported.interactions[0].llm.text == "HAR reply"
    assert reimported.interactions[1].llm.provider == "anthropic"
    assert reimported.interactions[1].llm.is_stream is True

    har_turn1 = export_to_har(cas_path, turn=1)
    assert len(har_turn1["log"]["entries"]) == 1


def test_turn_bounds_and_repro_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_repro.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("Ping", reply="Pong").build().save()

    with pytest.raises(IndexError):
        export_to_curl(cas_path, turn=5)

    rc = main(["repro", str(cas_path), "--format", "har"])
    assert rc == 0
    har_json = json.loads(capsys.readouterr().out)
    assert har_json["log"]["entries"][0]["response"]["status"] == 200

    out_py = tmp_path / "repro.py"
    rc_py = main(["repro", str(cas_path), "--format", "httpx", "-o", str(out_py)])
    assert rc_py == 0
    ast.parse(out_py.read_text(encoding="utf-8"))
    assert "export_to_curl" in rhinotape.__all__


def test_export_curl_prevents_newline_comment_breakout_and_shell_injection() -> None:
    cas = (
        CassetteBuilder(Path("/tmp/evil\ntouch /tmp/pwned_path\rrm -rf /\x00name.tape.json"))
        .add_openai_chat("hello", reply="world")
        .build()
    )
    inter = cas.interactions[0]
    req = replace(
        inter.request,
        method="POST\r\necho INJECTED_METHOD; $(id)\x00",
        url="https://api.example.com/v1/chat\r\necho INJECTED_URL\x00?q='$(id)'",
        headers={
            "\r\nAuthorization\n\x00": "Bearer dummy\necho INJECTED_AUTH",
            'X-Evil"\n$(echo INJECTED_KEY)`id`': "val'\"\r\necho INJECTED_VAL\x00$(id)",
        },
        body="line1\x00'$(echo INJECTED_BODY)'",
    )
    cas.interactions[0] = replace(inter, request=req)

    curl_script = export_to_curl(cas)
    assert "\x00" not in curl_script
    assert "\r" not in curl_script

    non_comment_lines: list[str] = []
    for line in curl_script.splitlines():
        if not line or line.startswith("#"):
            continue
        assert line in {"set -euo pipefail", "curl \\"} or line.startswith("  ")
        non_comment_lines.append(line)

    unquoted_shell = re.sub(r"\\'|'[^']*'", "", "\n".join(non_comment_lines))
    for marker in (
        "INJECTED_METHOD",
        "INJECTED_URL",
        "INJECTED_AUTH",
        "INJECTED_KEY",
        "INJECTED_VAL",
        "INJECTED_BODY",
        "pwned_path",
        "$(",
        "`",
    ):
        assert marker not in unquoted_shell

    tokens = shlex.split(curl_script, comments=True)
    assert tokens[:3] == ["set", "-euo", "pipefail"]
    assert tokens[3] == "curl"
    if sys.platform != "win32":
        subprocess.run(["bash", "-n"], input=curl_script, text=True, check=True)

        harness = 'curl() { printf "%s\\n" "$@"; }\n' + curl_script
        proc = subprocess.run(
            ["/bin/bash", "-c", harness],
            env={"OPENAI_API_KEY": "stub-env-val"},
            capture_output=True,
            text=True,
            check=True,
        )
        argv_lines = proc.stdout.splitlines()
        assert "Authorization: Bearer stub-env-val" in argv_lines
        assert "line1'$(echo INJECTED_BODY)'" in argv_lines


def test_export_httpx_prevents_comment_code_injection_and_nul_bytes() -> None:
    cas = (
        CassetteBuilder(
            Path(
                "/tmp/evil\n    os.system('echo PWNED_PATH')\r"
                "    raise RuntimeError('CR_BREAKOUT')\x00/repro.tape.json"
            )
        )
        .add_openai_chat("hello", reply="world")
        .build()
    )
    inter = cas.interactions[0]
    req = replace(
        inter.request,
        method="POST\nraise RuntimeError('METHOD')",
        url=(
            "https://api.example.com/v1/chat\n"
            "        os.system('echo PWNED_URL')\r"
            "        raise RuntimeError('URL_CR')\x00/end"
        ),
        headers={"X-Hdr\nEvil": "val\r\n\x00evil"},
    )
    cas.interactions[0] = replace(inter, request=req)

    py_code = export_to_httpx_script(cas)
    assert "\x00" not in py_code
    compile(py_code, "<repro>", "exec")

    tree = ast.parse(py_code)
    main_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
    assert len(main_defs) == 1
    assert len(main_defs[0].body) == 1
    with_stmt = main_defs[0].body[0]
    assert isinstance(with_stmt, ast.With)
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Raise)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr != "system"


def test_export_har_preserves_case_insensitive_content_type() -> None:
    b = CassetteBuilder(Path("har_ci.tape.json"))
    b.add_openai_chat("t0", reply="r0")
    b.add_openai_chat("t1", reply="r1")
    b.add_openai_chat("t2", reply="r2")
    cas = b.build()

    i0, i1, i2 = cas.interactions
    cas.interactions[0] = replace(
        i0,
        request=replace(
            i0.request,
            headers={"Content-Type": "text/plain; charset=utf-8"},
            body="hello plain",
        ),
        response=replace(
            i0.response,
            headers={"Content-Type": "text/markdown; charset=utf-8"},
            body="# Title",
        ),
    )
    cas.interactions[1] = replace(
        i1,
        request=replace(
            i1.request,
            headers={"CONTENT-TYPE": "application/x-www-form-urlencoded"},
            body="a=1&b=2",
        ),
        response=replace(
            i1.response,
            headers={"cOnTeNt-TyPe": "application/problem+json"},
            body=None,
        ),
    )
    cas.interactions[2] = replace(
        i2,
        request=replace(
            i2.request,
            headers={"Content-Type": "application/vnd.api+json"},
            body={"data": 1},
        ),
        response=replace(
            i2.response,
            headers={"Content-Type": "application/vnd.api+json"},
            body={"ok": True},
        ),
    )

    entries = export_to_har(cas)["log"]["entries"]
    assert entries[0]["request"]["postData"]["mimeType"] == "text/plain; charset=utf-8"
    assert entries[0]["response"]["content"]["mimeType"] == "text/markdown; charset=utf-8"
    assert entries[1]["request"]["postData"]["mimeType"] == "application/x-www-form-urlencoded"
    assert entries[1]["response"]["content"]["mimeType"] == "application/problem+json"
    assert entries[2]["request"]["postData"]["mimeType"] == "application/vnd.api+json"
    assert entries[2]["response"]["content"]["mimeType"] == "application/vnd.api+json"


@pytest.mark.parametrize(
    ("endpoint", "variable"),
    [
        ("https://API.DEEPSEEK.COM:443", "DEEPSEEK_API_KEY"),
        ("https://api.groq.com:0443", "GROQ_API_KEY"),
        ("https://api.groq.com", "GROQ_API_KEY"),
        ("https://api.mistral.ai", "MISTRAL_API_KEY"),
        ("https://openrouter.ai", "OPENROUTER_API_KEY"),
        ("https://api.together.xyz", "TOGETHER_API_KEY"),
        ("https://api.cohere.com", "CO_API_KEY"),
        ("https://api.openai.com", "OPENAI_API_KEY"),
        ("https://gateway.example", "OPENAI_API_KEY"),
        ("https://api.groq.com:8443", "OPENAI_API_KEY"),
        ("http://api.groq.com", "OPENAI_API_KEY"),
    ],
)
def test_repro_bearer_variable_depends_on_endpoint(endpoint: str, variable: str) -> None:
    tape = CassetteBuilder().add_openai_chat("Hello", reply="Hi").build()
    turn = tape.interactions[0]
    headers = {"Authorization": "Bearer example", "x-api-key": REDACTED}
    tape.interactions[0] = replace(
        turn, request=replace(turn.request, url=endpoint + "/v1/chat", headers=headers)
    )
    for script in (export_to_curl(tape), export_to_httpx_script(tape)):
        assert variable in script
        assert "ANTHROPIC_API_KEY" in script
        assert "Bearer example" not in script


def test_curl_preserves_default_on_an_unparseable_url() -> None:
    tape = CassetteBuilder().add_openai_chat("Hello", reply="Hi").build()
    turn = tape.interactions[0]
    tape.interactions[0] = replace(
        turn,
        request=replace(turn.request, url="https://[", headers={"authorization": REDACTED}),
    )
    assert "OPENAI_API_KEY" in export_to_curl(tape)


def test_repro_keeps_explicit_non_bearer_authorization_on_legacy_default() -> None:
    tape = CassetteBuilder().add_openai_chat("Hello", reply="Hi").build()
    turn = tape.interactions[0]
    tape.interactions[0] = replace(
        turn,
        request=replace(
            turn.request, url="https://api.groq.com/", headers={"Authorization": "Basic example"}
        ),
    )
    for script in (export_to_curl(tape), export_to_httpx_script(tape)):
        assert "OPENAI_API_KEY" in script
        assert "GROQ_API_KEY" not in script


def test_har_query_with_repeated_blank_and_encoded_fields() -> None:
    tape = CassetteBuilder().add_openai_chat("Hello", reply="Hi").build()
    turn = tape.interactions[0]
    url = "https://example.org/chat?tag=two&mode=&tag=one&q=caf%C3%A9+%26+tea#part"
    tape.interactions[0] = replace(turn, request=replace(turn.request, url=url))
    request = export_to_har(tape)["log"]["entries"][0]["request"]
    assert request["url"] == url
    assert request["queryString"] == [
        {"name": "tag", "value": "two"},
        {"name": "mode", "value": ""},
        {"name": "tag", "value": "one"},
        {"name": "q", "value": "café & tea"},
    ]

    url += "?not-a-parameter"
    url = url.replace("?tag=two", "?api_key=example&tag=two")
    tape.interactions[0] = replace(turn, request=replace(turn.request, url=url))
    request = export_to_har(tape)["log"]["entries"][0]["request"]
    pairs = [(field["name"], field["value"]) for field in request["queryString"]]
    assert pairs[0] == ("api_key", REDACTED)
    assert parse_qsl(urlsplit(request["url"]).query, keep_blank_values=True) == pairs
    assert urlsplit(request["url"]).fragment == "part?not-a-parameter"


def test_har_redacts_patterns_after_query_decoding() -> None:
    tape = CassetteBuilder().add_openai_chat("Hello", reply="Hi").build()
    turn = tape.interactions[0]
    url = "https://example.org/chat?q=sk%2Dproj%2Dabcdefghijklmnopqrstuvwxyz123456"
    tape.interactions[0] = replace(turn, request=replace(turn.request, url=url))
    request = export_to_har(tape)["log"]["entries"][0]["request"]
    assert request["queryString"] == [{"name": "q", "value": REDACTED}]
    assert parse_qsl(urlsplit(request["url"]).query) == [("q", REDACTED)]


def test_har_keeps_original_spelling_of_unaffected_query_fields() -> None:
    tape = CassetteBuilder().add_openai_chat("Hello", reply="Hi").build()
    turn = tape.interactions[0]
    url = "https://example.org/chat?label=caf%E9&&draft&token#section"
    tape.interactions[0] = replace(turn, request=replace(turn.request, url=url))
    request = export_to_har(tape)["log"]["entries"][0]["request"]
    assert request["url"] == url.replace("&token#", "&token=%5BREDACTED%5D#")
    assert request["queryString"] == [
        {"name": "label", "value": "caf\ufffd"},
        {"name": "draft", "value": ""},
        {"name": "token", "value": REDACTED},
    ]


def test_har_applies_text_redaction_to_recorded_and_decoded_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("rhinotape.export_repro._SECRET_PATTERNS", (re.compile(r"\bBLUE\b"),))
    tape = CassetteBuilder().add_openai_chat("Hello", reply="Hi").build()
    turn = tape.interactions[0]
    url = "https://example.org/chat?paint=BLUE%61&%42LUE=green&note=bluebird"
    tape.interactions[0] = replace(turn, request=replace(turn.request, url=url))
    request = export_to_har(tape)["log"]["entries"][0]["request"]
    pairs = [("paint", REDACTED + "a"), (REDACTED, "green"), ("note", "bluebird")]
    assert [(x["name"], x["value"]) for x in request["queryString"]] == pairs
    assert parse_qsl(urlsplit(request["url"]).query) == pairs


def test_har_masks_whole_field_when_two_spellings_match_different_spans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "rhinotape.export_repro._SECRET_PATTERNS", (re.compile(r"\bBLUE(?:GREEN)?\b"),)
    )
    tape = CassetteBuilder().add_openai_chat("Hello", reply="Hi").build()
    turn = tape.interactions[0]
    url = "https://example.org/?mixed=BLUE%47REEN&plain=BLUEGREEN&note=green"
    tape.interactions[0] = replace(turn, request=replace(turn.request, url=url))
    request = export_to_har(tape)["log"]["entries"][0]["request"]
    pairs = [("mixed", REDACTED), ("plain", REDACTED), ("note", "green")]
    assert [(x["name"], x["value"]) for x in request["queryString"]] == pairs
    assert parse_qsl(urlsplit(request["url"]).query) == pairs


def test_repro_cli_exports_a_recorded_provider_request(tmp_path: Path) -> None:
    path = tmp_path / "provider.tape.json"
    response = {"choices": [{"message": {"role": "assistant", "content": "hello"}}]}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=response))
    with TapeSession(path, mode=TapeMode.RECORD), httpx.Client(transport=transport) as client:
        client.post(
            "https://api.groq.com/openai/v1/chat/completions?stream=false",
            headers={"Authorization": "Bearer example"},
            json={"model": "example", "messages": [{"role": "user", "content": "hi"}]},
        )
    for fmt in ("curl", "httpx", "har"):
        output = tmp_path / fmt
        assert main(["repro", str(path), "--format", fmt, "-o", str(output)]) == 0
        rendered = output.read_text(encoding="utf-8")
        if fmt == "har":
            request = json.loads(rendered)["log"]["entries"][0]["request"]
            assert request["queryString"] == [{"name": "stream", "value": "false"}]
        else:
            assert "GROQ_API_KEY" in rendered
            assert "OPENAI_API_KEY" not in rendered
