"""Selective scoring and per-run scan behavior for the production doctor."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

import rhinotape.doctor as doctor
from rhinotape import Cassette, run_doctor
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_secret_hits_count_occurrences_not_patterns_or_unique_strings(tmp_path: Path) -> None:
    # Two matching patterns on the same leaf still count as a single finding.
    repeated = "context " * 2_000 + "admin@corp.example 192.0.2.15"
    turn = (
        CassetteBuilder(tmp_path / "base.tape.json")
        .add_openai_chat("Hi", reply="ok")
        .build()
        .interactions[0]
    )
    turn = replace(
        turn,
        request=replace(
            turn.request,
            url="https://example.org/?user=admin@corp.example",
            headers={"X-Contact": repeated},
            body={"history": [{"prompt": repeated}, [repeated]], repeated: "clean"},
        ),
        response=replace(
            turn.response,
            headers={"X-Contact": repeated},
            body={"reply": [repeated, "clean"]},
        ),
    )
    stream = replace(
        turn,
        response=replace(
            turn.response, body=None, body_encoding="stream", stream_chunks=(repeated, repeated)
        ),
    )
    assert doctor._count_secrets_and_pii([turn, turn, stream]) == 6 + 6 + 7


def test_protocol_scans_only_run_on_matching_cassettes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = CassetteBuilder(tmp_path / "plain.tape.json").add_openai_chat("Hi", reply="ok").build()
    plain.save()
    turn = plain.interactions[0]
    rpc = [{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}]
    mcp = replace(turn, request=replace(turn.request, body=rpc))
    Cassette(path=tmp_path / "rpc.tape.json", interactions=[turn, mcp]).save()
    stream = replace(
        turn,
        response=replace(
            turn.response, body=None, body_encoding="stream", stream_chunks=("data: {bad}\n\n",)
        ),
    )
    Cassette(path=tmp_path / "sse.tape.json", interactions=[turn, stream]).save()

    audit = Mock(wraps=doctor.audit_mcp_security)
    profile = Mock(wraps=doctor.profile_streams)
    monkeypatch.setattr(doctor, "audit_mcp_security", audit)
    monkeypatch.setattr(doctor, "profile_streams", profile)
    report = run_doctor(tmp_path)
    assert report.cassettes_checked == 3
    assert report.total_calls == 5
    assert [c.args[0].path.name for c in audit.call_args_list] == ["rpc.tape.json"]
    assert [c.args[0].path.name for c in profile.call_args_list] == ["sse.tape.json"]
    pillars = {c.pillar: c for c in report.checks}
    assert pillars["streaming_fidelity"].findings > 0
    assert pillars["mcp_security"].status == "pass"


def test_skipping_pillars_avoids_work_and_preserves_the_critical_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cas = (
        CassetteBuilder(tmp_path / "retry.tape.json")
        .add_openai_chat("admin@corp.example", reply="Busy", status_code=429)
        .build()
    )
    guardrails = Mock(side_effect=AssertionError("skipped scanner ran"))
    monkeypatch.setattr(doctor, "scan_guardrails", guardrails)
    skip = iter(["output_guardrails", "upstream_reliability", "output_guardrails"])
    report = run_doctor(cas, min_score=0, skip_pillars=skip)
    assert not report.passed
    assert len(report.checks) == 6
    assert report.overall_score == round((75 - 20 * 0.5) / 75 * 100, 2)
    assert "upstream_reliability" in doctor.render_doctor_text(report)
    assert "output_guardrails" in doctor.render_doctor_markdown(report)
    assert set(report.to_dict()["skipped_pillars"]) == {"output_guardrails", "upstream_reliability"}


def test_cannot_skip_unknown_or_all_pillars(tmp_path: Path) -> None:
    cas = CassetteBuilder(tmp_path / "empty.tape.json").add_openai_chat("Hi", reply="ok").build()
    baseline = run_doctor(cas)
    assert "skipped_pillars" not in baseline.to_dict()
    with pytest.raises(ValueError, match="typo"):
        run_doctor(cas, skip_pillars=["typo"])
    with pytest.raises(ValueError, match="at least one"):
        run_doctor(cas, skip_pillars=[check.pillar for check in baseline.checks])


def test_each_pillar_can_run_on_its_own(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "single.tape.json")
        .add_openai_chat("hello", reply="Busy", status_code=429)
        .build()
    )
    checks = run_doctor(cas).checks
    for kept in checks:
        skipped = [c.pillar for c in checks if c != kept]
        report = run_doctor(cas, skip_pillars=skipped)
        assert report.checks == (kept,)
        assert report.overall_score == kept.score
        assert report.passed == (kept.status == "pass")


def test_cli_repeatable_skip_for_fault_injection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "retry.tape.json"
    CassetteBuilder(path).add_openai_chat(
        "test retry", reply="Busy", status_code=503
    ).build().save()
    args = ["doctor", str(path), "--min-score", "100", "--json"]
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["overall_score"] == 90
    skipped = ["upstream_reliability", "model_lifecycle"]
    assert main([*args, "--skip-pillar", skipped[0], "--skip-pillar", skipped[1]]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["overall_score"] == 100
    assert set(payload["skipped_pillars"]) == set(skipped)
    assert len(payload["checks"]) == 6
    assert all(c["pillar"] not in skipped for c in payload["checks"])
    assert main([*args, "--skip-pillar", "unknown", "--warn-only"]) == 1
    assert "unknown" in capsys.readouterr().err
