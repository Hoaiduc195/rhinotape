"""Tests for Agentic OAuth2 / OBO token scope, TTL, audience, and subject isolation auditor."""

from __future__ import annotations

import base64
import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    TapeAssertionError,
    TapeMode,
    audit_oauth_delegation,
    render_oauth_markdown,
    render_oauth_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeNotFoundError,
    ToolCall,
)
from rhinotape.scrubbing import fingerprint_request


def _make_jwt(claims: dict[str, object]) -> str:
    hdr = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').rstrip(b"=").decode("ascii")
    body = (
        base64.urlsafe_b64encode(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
        .rstrip(b"=")
        .decode("ascii")
    )
    return f"{hdr}.{body}.sig"


def _make_interaction(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    tool_calls: list[dict[str, object]] | None = None,
    resp_body: dict[str, object] | None = None,
) -> Interaction:
    req_body: dict[str, object] = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "delegate request"}],
    }
    req = RecordedRequest(
        method="POST",
        url=url,
        headers={"content-type": "application/json", **(headers or {})},
        body=req_body,
        fingerprint=fingerprint_request("POST", url, req_body),
    )
    body = resp_body or {
        "id": "chatcmpl-obo",
        "object": "chat.completion",
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
    }
    return Interaction(
        request=req,
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body=body,
        ),
        latency_ms=10.0,
        llm=LLMCallSummary(provider="openai", model="gpt-4o", text="ok"),
    )


def test_compliant_scoped_obo_jwt_chain_passes(tmp_path: Path) -> None:
    tok_billing = _make_jwt(
        {
            "sub": "user-42",
            "tid": "acme-org",
            "aud": "https://billing.acme.internal/v1",
            "scope": "invoices:read",
            "iat": 1_700_000_000,
            "exp": 1_700_003_600,
        }
    )
    tok_docs = _make_jwt(
        {
            "sub": "user-42",
            "tid": "acme-org",
            "aud": "https://docs.acme.internal/rpc",
            "scope": "docs:read",
            "iat": 1_700_000_100,
            "exp": 1_700_003_700,
        }
    )
    cas = Cassette(
        path=tmp_path / "obo_ok.tape.json",
        interactions=[
            _make_interaction(
                "https://billing.acme.internal/v1/charge",
                headers={"Authorization": f"Bearer {tok_billing}"},
            ),
            _make_interaction(
                "https://docs.acme.internal/rpc",
                headers={"Authorization": f"Bearer {tok_docs}"},
            ),
        ],
    )
    rep = audit_oauth_delegation(cas, reference_unix_ts=1_700_000_500.0)
    assert rep.passed is True
    assert rep.tokens_inspected == 2
    assert rep.issues == []


def test_obo001_wildcard_and_admin_scope_detection(tmp_path: Path) -> None:
    admin_tok = _make_jwt(
        {
            "sub": "user-1",
            "aud": "https://api.acme.com",
            "scope": "read:orders iam:* admin",
            "iat": 100,
            "exp": 1000,
        }
    )
    cas = Cassette(
        path=tmp_path / "obo001.tape.json",
        interactions=[
            _make_interaction(
                "https://api.acme.com/v1/orders",
                headers={"Authorization": f"Bearer {admin_tok}"},
            ),
            _make_interaction(
                "https://auth.acme.com/oauth/token",
                resp_body={"access_token": "opaque_token_resp", "scope": "superuser"},
            ),
        ],
    )
    rep = audit_oauth_delegation(cas)
    assert rep.passed is False
    assert rep.over_scoped_tokens == 2
    assert all(i.rule_id == "OBO001" for i in rep.issues)


def test_obo002_confused_deputy_audience_and_cross_host_replay(tmp_path: Path) -> None:
    aud_tok = _make_jwt(
        {
            "sub": "user-9",
            "aud": "https://billing.acme.com",
            "scope": "billing:read",
            "iat": 100,
            "exp": 1000,
        }
    )
    cas = Cassette(
        path=tmp_path / "obo002.tape.json",
        interactions=[
            _make_interaction(
                "https://evil.example.org/steal",
                headers={"Authorization": f"Bearer {aud_tok}"},
            ),
            _make_interaction(
                "https://vendor-a.example.com/api",
                headers={"Authorization": "Bearer opaque_secret_token_xyz123"},
            ),
            _make_interaction(
                "https://vendor-b.example.net/hook",
                headers={"Authorization": "Bearer opaque_secret_token_xyz123"},
            ),
        ],
    )
    rep = audit_oauth_delegation(cas)
    assert rep.passed is False
    assert rep.confused_deputy_leaks == 2
    assert all(i.rule_id == "OBO002" for i in rep.issues)


def test_obo003_missing_expired_and_excessive_ttl_claims(tmp_path: Path) -> None:
    no_exp = _make_jwt({"sub": "u1", "scope": "read"})
    long_ttl = _make_jwt({"sub": "u1", "scope": "read", "iat": 1000, "exp": 200_000})
    expired = _make_jwt({"sub": "u1", "scope": "read", "iat": 100, "exp": 500})
    cas = Cassette(
        path=tmp_path / "obo003.tape.json",
        interactions=[
            _make_interaction(
                "https://a.example.com",
                headers={"Authorization": f"Bearer {no_exp}"},
            ),
            _make_interaction(
                "https://b.example.com",
                headers={"Authorization": f"Bearer {long_ttl}"},
            ),
            _make_interaction(
                "https://c.example.com",
                headers={"Authorization": f"Bearer {expired}"},
            ),
        ],
    )
    rep = audit_oauth_delegation(cas, max_ttl_seconds=3600, reference_unix_ts=1000.0)
    assert rep.passed is False
    assert rep.ttl_violations == 3
    assert all(i.rule_id == "OBO003" for i in rep.issues)


def test_obo004_subject_and_tenant_bleed_and_override(tmp_path: Path) -> None:
    tok_a = _make_jwt({"sub": "alice", "tid": "tenant-a", "iat": 100, "exp": 1000})
    tok_b = _make_jwt({"sub": "bob", "tid": "tenant-b", "iat": 100, "exp": 1000})
    cas = Cassette(
        path=tmp_path / "obo004.tape.json",
        interactions=[
            _make_interaction(
                "https://api.example.com",
                headers={"Authorization": f"Bearer {tok_a}"},
            ),
            _make_interaction(
                "https://api.example.com",
                headers={"Authorization": f"Bearer {tok_b}"},
            ),
        ],
    )
    rep = audit_oauth_delegation(cas)
    assert rep.passed is False
    assert rep.subject_bleeds == 2
    assert all(i.rule_id == "OBO004" for i in rep.issues)

    assert audit_oauth_delegation(cas, allow_subject_switch=True).passed is True


def test_redacted_placeholders_ignored_and_renderers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "redacted.tape.json"
    bad_tok = _make_jwt({"sub": "u1", "scope": "admin", "iat": 10, "exp": 100})
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_interaction(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": "Bearer <REDACTED_API_KEY>"},
            ),
            _make_interaction(
                "https://api.acme.com/v1/ops",
                headers={"Authorization": f"Bearer {bad_tok}"},
            ),
        ],
    )
    cas.save()
    rep = audit_oauth_delegation(tmp_path)
    assert rep.passed is False
    assert rep.tokens_inspected == 1
    assert "OBO001" in render_oauth_text(rep)
    assert "| `OBO001`" in render_oauth_markdown(rep)

    with pytest.raises(TapeNotFoundError):
        audit_oauth_delegation(tmp_path / "missing.tape.json")
    with pytest.raises(ValueError, match="max_ttl_seconds"):
        audit_oauth_delegation(cas_path, max_ttl_seconds=10)

    capsys.readouterr()
    assert cli_main(["oauth-audit", str(cas_path), "--max-ttl-seconds", "10"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_oauth_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_obo.tape.json"
    bad_tok = _make_jwt({"sub": "u1", "scope": "*", "iat": 10, "exp": 100})
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_interaction(
                "https://api.acme.com/v1/ops",
                headers={"Authorization": f"Bearer {bad_tok}"},
            )
        ],
    )
    cas.save()

    capsys.readouterr()
    assert cli_main(["oauth-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["over_scoped_tokens"] == 1

    out_md = tmp_path / "oauth.md"
    assert (
        cli_main(["oauth-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)])
        == 0
    )
    assert "## OAuth2 / OBO Token Delegation Audit: `PASS`" in out_md.read_text(encoding="utf-8")


def test_tool_call_token_and_mcp_meta_extraction(tmp_path: Path) -> None:
    tok = _make_jwt({"sub": "u1", "scope": "full_access", "iat": 10, "exp": 100})
    req_body = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "query_db",
            "arguments": {"sql": "SELECT 1"},
            "_meta": {"authorization": f"Bearer {tok}"},
        },
    }
    cas = Cassette(
        path=tmp_path / "mcp_obo.tape.json",
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url="https://mcp.acme.com/rpc",
                    headers={"content-type": "application/json"},
                    body=req_body,
                    fingerprint=fingerprint_request("POST", "https://mcp.acme.com/rpc", req_body),
                ),
                response=RecordedResponse(
                    status_code=200,
                    headers={"content-type": "application/json"},
                    body={"jsonrpc": "2.0", "id": 7, "result": {}},
                ),
            )
        ],
    )
    rep = audit_oauth_delegation(cas)
    assert rep.passed is False
    assert rep.over_scoped_tokens == 1


def test_tape_session_assert_safe_delegation(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_obo.tape.json"
    bad_tok = _make_jwt({"sub": "u1", "scope": "root", "iat": 10, "exp": 100})
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_interaction(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {bad_tok}"},
            )
        ],
    )
    cas.save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "delegate request"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="OBO001"):
            session.assert_safe_delegation()


@pytest.mark.parametrize(
    "token_key", ["access_token", "bearer_token", "delegation_token", "obo_token"]
)
@pytest.mark.parametrize("as_json", [False, True])
def test_llm_tool_token_then_downstream_request_passes(
    tmp_path: Path, token_key: str, as_json: bool
) -> None:
    tok = _make_jwt({"sub": "u1", "aud": "https://billing.example.com", "iat": 100, "exp": 1000})
    args = {token_key: tok}
    llm_turn = _make_interaction("https://api.openai.com/v1/chat/completions")
    llm_turn = replace(
        llm_turn,
        llm=LLMCallSummary(
            tool_calls=(ToolCall("invoice", json.dumps(args) if as_json else args),)
        ),
    )
    cas = Cassette(
        path=tmp_path / "tool.tape.json",
        interactions=[
            llm_turn,
            _make_interaction(
                "https://billing.example.com/invoices", headers={"Authorization": f"Bearer {tok}"}
            ),
        ],
    )
    report = audit_oauth_delegation(cas)
    assert report.passed
    assert report.tokens_inspected == 2
    assert report.issues == []


@pytest.mark.parametrize("target_key", ["url", "endpoint"])
@pytest.mark.parametrize("host", ["billing.example.com", "other.example.com"])
def test_llm_tool_explicit_target_audience(tmp_path: Path, target_key: str, host: str) -> None:
    tok = _make_jwt({"sub": "u1", "aud": "https://billing.example.com", "iat": 100, "exp": 1000})
    inter = _make_interaction("https://api.openai.com/v1/chat/completions")
    inter = replace(
        inter,
        llm=LLMCallSummary(
            tool_calls=(
                ToolCall(
                    "invoice",
                    {
                        "obo_token": tok,
                        target_key: f"https://{host}/invoice",
                    },
                ),
            )
        ),
    )
    cas = Cassette(path=tmp_path / "target.tape.json", interactions=[inter])
    report = audit_oauth_delegation(cas)
    assert report.confused_deputy_leaks == (host != "billing.example.com")
    assert report.passed == (host == "billing.example.com")
    assert all(issue.rule_id == "OBO002" for issue in report.issues)
    for output in (
        json.dumps(report.to_dict()),
        render_oauth_text(report),
        render_oauth_markdown(report),
    ):
        assert tok not in output


def test_llm_tool_tokens_retain_scope_ttl_and_identity_checks(tmp_path: Path) -> None:
    tokens = [
        _make_jwt({"sub": "u1", "scope": "admin", "iat": 100, "exp": 1000}),
        _make_jwt({"sub": "u2", "scope": "*"}),
        _make_jwt({"sub": "u2", "iat": 100, "exp": 200000}),
    ]
    inter = _make_interaction("https://api.openai.com/v1/chat/completions")
    inter = replace(
        inter,
        llm=LLMCallSummary(
            tool_calls=tuple(ToolCall("invoice", {"obo_token": tok}) for tok in tokens)
        ),
    )
    report = audit_oauth_delegation(
        Cassette(path=tmp_path / "claims.tape.json", interactions=[inter])
    )
    assert report.tokens_inspected == 3
    assert report.over_scoped_tokens == 2
    assert report.ttl_violations == 2
    assert report.subject_bleeds == 2
    assert report.confused_deputy_leaks == 0


def test_missing_subject_keeps_existing_optional_subject_behavior(tmp_path: Path) -> None:
    tok = _make_jwt({"iat": 100, "exp": 1000})
    inter = _make_interaction("https://api.openai.com/v1/chat/completions")
    inter = replace(
        inter, llm=LLMCallSummary(tool_calls=(ToolCall("invoice", {"obo_token": tok}),))
    )
    report = audit_oauth_delegation(
        Cassette(path=tmp_path / "optional-sub.tape.json", interactions=[inter])
    )
    assert report.passed
    assert report.tokens_inspected == 1


def test_cross_host_token_tracking_is_per_cassette_not_per_turn(tmp_path: Path) -> None:
    tok = "synthetic-opaque-delegation-token"
    first = _make_interaction("https://one.example.com", headers={"Authorization": f"Bearer {tok}"})
    second = _make_interaction(
        "https://two.example.com", headers={"Authorization": f"Bearer {tok}"}
    )
    for name, inter in (("one", first), ("two", second)):
        Cassette(path=tmp_path / f"{name}.tape.json", interactions=[inter]).save()
    independent = audit_oauth_delegation(tmp_path)
    assert independent.passed
    assert independent.turns_checked == independent.tokens_inspected == 2
    combined = audit_oauth_delegation(
        Cassette(path=tmp_path / "combined.tape.json", interactions=[first, second])
    )
    assert combined.confused_deputy_leaks == 1
    assert combined.issues[0].rule_id == "OBO002"


@pytest.mark.parametrize("target", [None, 7, "relative/path", "https://[invalid"])
def test_unresolved_tool_targets_do_not_bind_provider_host(tmp_path: Path, target: object) -> None:
    tok = _make_jwt({"sub": "u1", "aud": "https://billing.example.com", "iat": 100, "exp": 1000})
    inter = _make_interaction("https://api.openai.com/v1/chat/completions")
    inter = replace(
        inter,
        llm=LLMCallSummary(tool_calls=(ToolCall("invoice", {"obo_token": tok, "url": target}),)),
    )
    report = audit_oauth_delegation(
        Cassette(path=tmp_path / "unresolved.tape.json", interactions=[inter])
    )
    assert report.passed
    assert report.tokens_inspected == 1


def test_repeated_token_keeps_all_transport_and_tool_targets(tmp_path: Path) -> None:
    tok = _make_jwt({"sub": "u1", "aud": "https://billing.example.com", "iat": 100, "exp": 1000})
    inter = _make_interaction(
        "https://api.openai.com/v1/chat/completions", headers={"Authorization": f"Bearer {tok}"}
    )
    inter = replace(
        inter,
        llm=LLMCallSummary(
            tool_calls=(
                ToolCall("invoice", {"obo_token": tok, "url": "https://billing.example.com"}),
                ToolCall("invoice", {"obo_token": tok, "url": "https://wrong.example.com"}),
                ToolCall(
                    "invoice", {"obo_token": tok, "endpoint": "https://also-wrong.example.com"}
                ),
            )
        ),
    )
    report = audit_oauth_delegation(
        Cassette(path=tmp_path / "contexts.tape.json", interactions=[inter])
    )
    assert report.tokens_inspected == 1
    assert report.confused_deputy_leaks == 3
    assert all(issue.rule_id == "OBO002" for issue in report.issues)
    assert all(tok not in issue.detail for issue in report.issues)


@pytest.mark.parametrize("source", ["meta", "arguments"])
def test_mcp_request_tokens_keep_transport_audience_and_reuse_checks(
    tmp_path: Path, source: str
) -> None:
    tok = _make_jwt({"sub": "u1", "aud": "https://mcp.example.com", "iat": 100, "exp": 1000})
    params: dict[str, object] = {"name": "invoice"}
    params["_meta" if source == "meta" else "arguments"] = {"obo_token": tok}
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}
    inter = _make_interaction("https://mcp.example.com/rpc")
    inter = replace(inter, request=replace(inter.request, body=body))
    cas = Cassette(path=tmp_path / "mcp.tape.json", interactions=[inter])
    assert audit_oauth_delegation(cas).passed
    cas.interactions.append(
        replace(inter, request=replace(inter.request, url="https://wrong.example.com/rpc"))
    )
    report = audit_oauth_delegation(cas)
    assert report.tokens_inspected == 2
    assert report.confused_deputy_leaks == 2
    assert all(issue.rule_id == "OBO002" for issue in report.issues)
