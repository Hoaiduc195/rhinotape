"""Phase 9 hardening tests for doctor, metrics, CLI UX, completions, action.yml & pre-commit."""

from __future__ import annotations

import base64
import json
import re
import signal
import socket
import sqlite3
import sys
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import rhinotape
from rhinotape import (
    Cassette,
    CassetteBuilder,
    EnvironmentReport,
    MetricsRegistry,
    SQLiteCassetteStore,
    check_environment,
    export_cassette_metrics,
    render_environment_markdown,
    render_environment_text,
    run_doctor,
)
from rhinotape.cli import _render_junit, _render_otel
from rhinotape.cli import main as cli_main
from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    Usage,
)


def _sample_cassette(
    path: Path,
    *,
    prompt: str = "Hello",
    reply: str = "World",
    model: str = "gpt-4o-mini",
    status_code: int = 200,
    metadata: dict[str, Any] | None = None,
    encryption_key: str | None = None,
) -> Path:
    cas = (
        CassetteBuilder(path)
        .add_openai_chat(prompt, reply=reply, model=model, status_code=status_code)
        .build()
    )
    if metadata:
        cas.metadata.update(metadata)
    cas.save(encryption_key=encryption_key)
    return path


# --- 1. doctor.py ----------------------------------------------------------


def test_doctor_prescriptions_use_valid_cli_flags(tmp_path: Path) -> None:
    # Corrupt file triggers schema_integrity prescription
    corrupt = tmp_path / "broken.tape.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    rep_corrupt = run_doctor(corrupt)
    assert rep_corrupt.passed is False
    assert rep_corrupt.cassettes_checked == 1
    by_pillar = {c.pillar: c for c in rep_corrupt.checks}
    assert by_pillar["schema_integrity"].status == "fail"
    assert by_pillar["schema_integrity"].score == 0.0
    assert "--strict" not in by_pillar["schema_integrity"].prescription
    assert "--check-secrets" in by_pillar["schema_integrity"].prescription

    # Directory containing both valid and corrupt cassette degrades gracefully
    _sample_cassette(tmp_path / "good.tape.json")
    rep_dir = run_doctor(tmp_path)
    assert rep_dir.cassettes_checked == 2
    assert rep_dir.total_calls == 1
    assert rep_dir.passed is False

    # Secret cassette prescribes `--pii all` (never `--redact-pii`)
    secret_tape = _sample_cassette(
        tmp_path / "secret.tape.json",
        prompt="key sk-proj-abcdefghijklmnopqrstuvwxyz123456",
        reply="ok",
    )
    rep_sec = run_doctor(secret_tape)
    sec_chk = {c.pillar: c for c in rep_sec.checks}["secrets_and_pii"]
    assert "--redact-pii" not in sec_chk.prescription
    assert "--pii all" in sec_chk.prescription


def test_doctor_empty_cassette_warns_and_does_not_score_100(tmp_path: Path) -> None:
    empty = tmp_path / "empty.tape.json"
    Cassette(path=empty, interactions=[]).save()
    rep = run_doctor(empty)
    assert rep.total_calls == 0
    assert rep.overall_score < 100.0
    assert rep.grade != "A"
    by_pillar = {c.pillar: c for c in rep.checks}
    assert by_pillar["schema_integrity"].status == "warn"
    assert by_pillar["upstream_reliability"].status == "warn"


def test_doctor_scans_metadata_llm_text_and_base64_for_secrets(tmp_path: Path) -> None:
    # Secret only inside cassette metadata
    meta_tape = _sample_cassette(
        tmp_path / "meta_secret.tape.json",
        metadata={"contact": "alice@corp.example"},
    )
    rep_meta = run_doctor(meta_tape)
    assert rep_meta.passed is False
    assert {c.pillar: c for c in rep_meta.checks}["secrets_and_pii"].findings >= 1

    # Secret only inside base64 response body
    b64_secret = base64.b64encode(b"token=ghp_abcdefghijklmnopqrstuvwxyz1234567890").decode("ascii")
    inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            headers={},
            body={"model": "gpt-4o-mini"},
            fingerprint="fp_b64",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/octet-stream"},
            body=b64_secret,
            body_encoding="base64",
        ),
        latency_ms=5.0,
        llm=LLMCallSummary(provider="openai", model="gpt-4o-mini", usage=Usage(10, 5)),
    )
    b64_tape = tmp_path / "b64.tape.json"
    Cassette(path=b64_tape, interactions=[inter]).save()
    rep_b64 = run_doctor(b64_tape)
    assert rep_b64.passed is False
    assert {c.pillar: c for c in rep_b64.checks}["secrets_and_pii"].findings >= 1


def test_doctor_critical_ok_blocks_mcp_and_guardrail_failures(tmp_path: Path) -> None:
    # Cassette with >=2 output guardrail findings -> score <= 20 -> fail.
    # Even with min_score=0.0, critical_ok must fail!
    bad_guard = tmp_path / "guard.tape.json"
    (
        CassetteBuilder(bad_guard)
        .add_openai_chat("Render 1", reply="<script>alert(1)</script>")
        .add_openai_chat("Render 2", reply="<script>alert(2)</script>")
        .build()
        .save()
    )
    rep = run_doctor(bad_guard, min_score=0.0)
    by_pillar = {c.pillar: c for c in rep.checks}
    assert by_pillar["output_guardrails"].status == "fail"
    assert rep.passed is False


def test_doctor_environment_check_and_cli_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("RHINOTAPE_MODE", raising=False)
    monkeypatch.delenv("RHINOTAPE_MAX_CASSETTE_MB", raising=False)
    monkeypatch.delenv("RHINOTAPE_PRICING_FILE", raising=False)

    env_rep = check_environment()
    assert isinstance(env_rep, EnvironmentReport)
    assert env_rep.passed is True
    assert "PASS" in render_environment_text(env_rep)
    assert "## Runtime Environment Doctor" in render_environment_markdown(env_rep)
    assert "check_environment" in rhinotape.__all__

    # CLI: missing target without --env returns 1
    assert cli_main(["doctor"]) == 1
    assert "Error:" in capsys.readouterr().err

    # CLI: --env alone (JSON, markdown, atomic -o)
    out_file = tmp_path / "env.json"
    assert cli_main(["doctor", "--env", "--json", "-o", str(out_file)]) == 0
    env_payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert env_payload["passed"] is True
    assert any(c["name"] == "lock_directory" for c in env_payload["checks"])

    # CLI: rejects directory as -o
    assert cli_main(["doctor", "--env", "-o", str(tmp_path)]) == 1
    assert "directory" in capsys.readouterr().err

    # CLI: combined cassette target + --env
    tape = _sample_cassette(tmp_path / "ok.tape.json")
    assert cli_main(["doctor", str(tape), "--env", "--json"]) == 0
    combined = json.loads(capsys.readouterr().out)
    assert combined["passed"] is True
    assert "environment" in combined
    assert combined["grade"] == "A"

    # CLI: invalid RHINOTAPE_MODE fails --env
    monkeypatch.setenv("RHINOTAPE_MODE", "not_a_real_mode")
    assert cli_main(["doctor", "--env", "--markdown"]) == 1
    md_out = capsys.readouterr().out
    assert "FAIL" in md_out
    assert "RHINOTAPE_MODE" in md_out


# --- 2. metrics.py ---------------------------------------------------------


def test_metrics_validation_readonly_sqlite_and_atomic_cli(tmp_path: Path) -> None:
    for bad_buckets in (
        (True,),
        (-5.0,),
        (float("nan"),),
        (float("inf"),),
    ):
        with pytest.raises(ValueError):
            MetricsRegistry(latency_buckets_ms=bad_buckets)  # type: ignore[arg-type]

    # Zero bucket is valid
    reg_zero = MetricsRegistry(latency_buckets_ms=(0.0, 100.0))
    assert reg_zero.render_openmetrics() == ""

    # Read-only SQLite export works cleanly
    cas = CassetteBuilder(tmp_path / "m.tape.json").add_openai_chat("hi", reply="hello").build()
    db_path = tmp_path / "readonly.sqlite3"
    with SQLiteCassetteStore(db_path) as store:
        store.save("m.tape.json", cas)
    db_path.chmod(0o444)
    try:
        prom = export_cassette_metrics(db_path)
        assert "rhinotape_llm_requests_total" in prom
        out_file = tmp_path / "metrics.prom"
        assert cli_main(["metrics", str(db_path), "-o", str(out_file)]) == 0
        assert out_file.read_text(encoding="utf-8") == prom
        assert cli_main(["metrics", str(db_path), "-o", str(tmp_path)]) == 1
    finally:
        db_path.chmod(0o644)


# --- 3. cli.py hardening ---------------------------------------------------


def test_cli_merge_in_place_preserves_target_cassette(tmp_path: Path) -> None:
    a = _sample_cassette(tmp_path / "a.tape.json", prompt="first", reply="one")
    b = _sample_cassette(tmp_path / "b.tape.json", prompt="second", reply="two")

    # Explicit file args with -o pointing to one of the inputs MUST NOT drop a.tape.json!
    assert cli_main(["merge", str(a), str(b), "-o", str(a)]) == 0
    merged = Cassette.load(a)
    assert len(merged.interactions) == 2
    assert [i.llm.text for i in merged.interactions] == ["one", "two"]

    # Directory merge still skips an existing output file inside the same directory
    dir_out = tmp_path / "merged_dir.tape.json"
    _sample_cassette(dir_out, prompt="stale", reply="old")
    assert cli_main(["merge", str(tmp_path), "-o", str(dir_out)]) == 0
    dir_merged = Cassette.load(dir_out)
    assert all(i.llm.text != "old" for i in dir_merged.interactions)

    # Rejects directory as -o
    assert cli_main(["merge", str(a), str(b), "-o", str(tmp_path)]) == 1


def test_cli_main_catches_runtime_errors_broken_pipe_and_keyboard_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import rhinotape.cli as cli_mod

    tape = _sample_cassette(tmp_path / "k.tape.json")

    def _raise_val(*args: Any, **kwargs: Any) -> int:
        raise ValueError("bad argument value")

    monkeypatch.setattr(cli_mod, "_cmd_inspect", _raise_val)
    assert cli_main(["inspect", str(tape)]) == 1
    assert "Error: bad argument value" in capsys.readouterr().err

    def _raise_sql(*args: Any, **kwargs: Any) -> int:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(cli_mod, "_cmd_inspect", _raise_sql)
    assert cli_main(["inspect", str(tape)]) == 1
    assert "Error: database is locked" in capsys.readouterr().err

    def _raise_pipe(*args: Any, **kwargs: Any) -> int:
        raise BrokenPipeError()

    monkeypatch.setattr(cli_mod, "_cmd_inspect", _raise_pipe)
    assert cli_main(["inspect", str(tape)]) == 0

    def _raise_kb(*args: Any, **kwargs: Any) -> int:
        raise KeyboardInterrupt()

    monkeypatch.setattr(cli_mod, "_cmd_inspect", _raise_kb)
    assert cli_main(["inspect", str(tape)]) == 130
    assert "Interrupted." in capsys.readouterr().err


def test_cli_serve_port_validation_and_bind_error_restores_sigterm(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tape = _sample_cassette(tmp_path / "srv.tape.json")

    assert cli_main(["serve", str(tape), "--port", "-1"]) == 1
    assert "0..65535" in capsys.readouterr().err
    assert cli_main(["serve", str(tape), "--port", "70000"]) == 1
    assert "0..65535" in capsys.readouterr().err

    # Occupy a port to force OSError on bind and verify SIGTERM handler is restored
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy_port = sock.getsockname()[1]
        prev_sig = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
        rc = cli_main(["serve", str(tape), "--host", "127.0.0.1", "--port", str(busy_port)])
        assert rc == 1
        assert "Error:" in capsys.readouterr().err
        if hasattr(signal, "SIGTERM"):
            assert signal.getsignal(signal.SIGTERM) is prev_sig


def test_cli_run_once_mode_injects_dummy_keys_and_forwards_sigterm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tape = _sample_cassette(tmp_path / "once.tape.json")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    out_env = tmp_path / "env.json"
    probe_code = (
        "import json, os, pathlib; "
        f"pathlib.Path({str(out_env)!r}).write_text(json.dumps({{"
        "'openai': os.environ.get('OPENAI_API_KEY'), "
        "'anthropic': os.environ.get('ANTHROPIC_API_KEY'), "
        "'gemini': os.environ.get('GEMINI_API_KEY')"
        "}), encoding='utf-8')"
    )
    rc = cli_main(
        ["run", str(tape), "--mode", "once", "--quiet", "--", sys.executable, "-c", probe_code]
    )
    assert rc == 0
    seen = json.loads(out_env.read_text(encoding="utf-8"))
    assert seen["openai"] == "rhinotape-replay"
    assert seen["anthropic"] == "rhinotape-replay"
    assert seen["gemini"] == "rhinotape-replay"

    # SIGTERM forwarding to child process
    if hasattr(signal, "SIGTERM"):
        ready_file = tmp_path / "child_ready"
        got_sigterm_file = tmp_path / "child_got_sigterm"
        child_script = (
            "import pathlib, signal, sys, time; "
            f"got = pathlib.Path({str(got_sigterm_file)!r}); "
            "signal.signal(signal.SIGTERM, lambda s, f: (got.write_text('yes'), sys.exit(0))); "
            f"pathlib.Path({str(ready_file)!r}).write_text('ready'); "
            "time.sleep(10)"
        )

        def _send_term() -> None:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not ready_file.exists():
                time.sleep(0.02)
            time.sleep(0.05)
            signal.raise_signal(signal.SIGTERM)

        prev_sig = signal.getsignal(signal.SIGTERM)
        t = threading.Thread(target=_send_term, daemon=True)
        t.start()
        rc_sig = cli_main(["run", str(tape), "--quiet", "--", sys.executable, "-c", child_script])
        t.join(timeout=5.0)
        assert rc_sig == 0
        assert got_sigterm_file.exists()
        assert signal.getsignal(signal.SIGTERM) is prev_sig


def test_cli_verify_text_output_file_and_redact_sse_fields_and_signature(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # verify -o with default text format
    ok_tape = _sample_cassette(tmp_path / "ok.tape.json")
    ok_report = tmp_path / "verify_ok.txt"
    assert cli_main(["verify", str(ok_tape), "-o", str(ok_report)]) == 0
    assert "OK: verified 1 cassette(s)" in ok_report.read_text(encoding="utf-8")

    bad_tape = _sample_cassette(
        tmp_path / "bad.tape.json",
        prompt="secret sk-proj-abcdefghijklmnopqrstuvwxyz123456",
    )
    bad_report = tmp_path / "verify_bad.txt"
    assert cli_main(["verify", str(bad_tape), "--check-secrets", "-o", str(bad_report)]) == 1
    bad_txt = bad_report.read_text(encoding="utf-8")
    assert "SECRET" in bad_txt
    assert "Verification failed" in bad_txt

    # redact --field applies to SSE stream_chunks AND strips stale signature
    monkeypatch.setenv("RHINOTAPE_SIGNING_KEY", "test-sign-key")
    sse_path = tmp_path / "sse_signed.tape.json"
    inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            headers={},
            body={"model": "gpt-4o-mini", "user_secret": "drop-me"},
            fingerprint="fp_sse",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            body_encoding="stream",
            stream_chunks=(
                'data: {"model":"gpt-4o-mini","secret_meta":"hide-this",'
                '"choices":[{"delta":{"content":"hello"}}]}\n\n',
                "data: [DONE]\n\n",
            ),
        ),
        latency_ms=10.0,
        llm=LLMCallSummary(provider="openai", model="gpt-4o-mini", text="hello", is_stream=True),
    )
    signed_cas = Cassette(path=sse_path, interactions=[inter])
    signed_cas.sign()
    signed_cas.save()
    assert "signature" in Cassette.load(sse_path).metadata

    # Add a corrupt sibling to verify batch redact continues cleanly and returns 1
    batch_dir = tmp_path / "batch_redact"
    batch_dir.mkdir()
    sse_copy = batch_dir / "sse.tape.json"
    sse_copy.write_bytes(sse_path.read_bytes())
    (batch_dir / "corrupt.tape.json").write_text("{broken", encoding="utf-8")

    rc = cli_main(["redact", str(batch_dir), "--field", "secret_meta", "--field", "user_secret"])
    assert rc == 1  # corrupt sibling reported cleanly
    reloaded = Cassette.load(sse_copy)
    assert "signature" not in reloaded.metadata
    assert reloaded.interactions[0].request.body["user_secret"] == "[REDACTED]"
    assert reloaded.interactions[0].response.stream_chunks is not None
    assert "hide-this" not in "".join(reloaded.interactions[0].response.stream_chunks)
    assert "[REDACTED]" in "".join(reloaded.interactions[0].response.stream_chunks)


def test_cli_sqlite_search_status_filter_and_export_otel_junit_hardening(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "search.sqlite3"
    c_200 = CassetteBuilder(tmp_path / "ok.tape.json").add_openai_chat("ok", reply="fine").build()
    c_429 = (
        CassetteBuilder(tmp_path / "rl.tape.json")
        .add_openai_chat("rate", reply="limit", status_code=429)
        .build()
    )
    with SQLiteCassetteStore(db_path) as store:
        store.save("ok.tape.json", c_200)
        store.save("rl.tape.json", c_429)

    assert cli_main(["search", str(db_path), "--status", "429", "--json"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["count"] == 1
    assert res["hits"][0]["key"] == "rl.tape.json"

    # OTLP timestamps are string-encoded int64 and non-finite numbers never produce NaN
    nan_inter = replace(
        c_429.interactions[0],
        request=replace(
            c_429.interactions[0].request,
            url="https://api.openai.com/v1/chat/completions?x=\x00\x08\x1f",
        ),
        latency_ms=float("nan"),
        llm=replace(c_429.interactions[0].llm, estimated_cost_usd=float("inf")),
    )
    bad_cas = Cassette(path=tmp_path / "weird.tape.json", interactions=[nan_inter])
    otel_raw = _render_otel([bad_cas])
    otel_doc = json.loads(otel_raw)
    span = otel_doc["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert isinstance(span["startTimeUnixNano"], str)
    assert isinstance(span["endTimeUnixNano"], str)
    assert span["startTimeUnixNano"].isdigit()

    # JUnit strips XML-illegal control characters and parses cleanly
    junit_xml = _render_junit([bad_cas], tmp_path)
    root = ET.fromstring(junit_xml)
    assert root.tag == "testsuite"
    assert "\x00" not in junit_xml
    assert "\x08" not in junit_xml

    # export rejects existing directory as -o
    assert cli_main(["export", str(tmp_path / "ok.tape.json"), "-o", str(tmp_path)]) == 1


def test_cli_encryption_key_across_core_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("RHINOTAPE_ENCRYPTION_KEY", raising=False)
    key = "super-secret-passphrase-2026"
    enc_a = _sample_cassette(
        tmp_path / "a.tape.json.enc", prompt="alpha", reply="beta", encryption_key=key
    )
    enc_b = _sample_cassette(
        tmp_path / "b.tape.json.enc", prompt="alpha", reply="gamma", encryption_key=key
    )

    assert cli_main(["inspect", str(enc_a), "--json", "--encryption-key", key]) == 0
    assert json.loads(capsys.readouterr().out)["calls"] == 1

    assert cli_main(["summary", str(tmp_path), "--json", "--encryption-key", key]) == 0
    assert json.loads(capsys.readouterr().out)["totals"]["files"] == 2

    assert cli_main(["verify", str(enc_a), "--encryption-key", key]) == 0
    capsys.readouterr()

    assert cli_main(["diff", str(enc_a), str(enc_b), "--json", "--encryption-key", key]) == 0
    capsys.readouterr()

    assert cli_main(["compare", str(enc_a), str(enc_b), "--json", "--encryption-key", key]) == 0
    capsys.readouterr()

    assert cli_main(["stats", str(enc_a), "--json", "--encryption-key", key]) == 0
    capsys.readouterr()

    assert cli_main(["list", str(tmp_path), "--json", "--encryption-key", key]) == 0
    capsys.readouterr()

    assert cli_main(["replay-check", str(enc_a), "--encryption-key", key]) == 0
    capsys.readouterr()

    assert cli_main(["export", str(enc_a), "--format", "jsonl", "--encryption-key", key]) == 0
    capsys.readouterr()

    merged_enc = tmp_path / "merged.tape.json.enc"
    assert (
        cli_main(["merge", str(enc_a), str(enc_b), "-o", str(merged_enc), "--encryption-key", key])
        == 0
    )
    assert len(Cassette.load(merged_enc, encryption_key=key).interactions) == 2

    forked_enc = tmp_path / "forked.tape.json.enc"
    assert (
        cli_main(
            ["fork", str(merged_enc), "--at", "1", "-o", str(forked_enc), "--encryption-key", key]
        )
        == 0
    )
    assert len(Cassette.load(forked_enc, encryption_key=key).interactions) == 1

    split_dir = tmp_path / "split_out"
    assert cli_main(["split", str(merged_enc), "-o", str(split_dir), "--encryption-key", key]) == 0
    assert len(list(split_dir.glob("*.tape.json"))) == 2

    gen_out = tmp_path / "test_gen.py"
    assert cli_main(["gen-test", str(enc_a), "-o", str(gen_out), "--encryption-key", key]) == 0
    assert gen_out.is_file()

    # gen-test refuses to overwrite symlink without --force
    sym_out = tmp_path / "sym_gen.py"
    sym_out.symlink_to(tmp_path / "nonexistent_target.py")
    assert cli_main(["gen-test", str(enc_a), "-o", str(sym_out), "--encryption-key", key]) == 1

    assert cli_main(["heal", str(enc_a), "--dry-run", "--encryption-key", key]) == 0
    assert cli_main(["reparse", str(enc_a), "--dry-run", "--encryption-key", key]) == 0

    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps({"name": "enc", "cases": [{"name": "c1", "cassette": "a.tape.json.enc"}]}),
        encoding="utf-8",
    )
    assert cli_main(["eval", str(suite), "--encryption-key", key]) == 0


def test_cli_completions_for_bash_zsh_fish(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for shell, marker in (
        ("bash", "_rhinotape_completions"),
        ("zsh", "#compdef rhinotape"),
        ("fish", "__fish_use_subcommand"),
    ):
        assert cli_main(["completions", shell]) == 0
        out = capsys.readouterr().out
        assert marker in out
        assert "verify" in out
        assert "doctor" in out
        assert "completions" in out

    comp_file = tmp_path / "rhinotape.bash"
    assert cli_main(["completions", "bash", "-o", str(comp_file)]) == 0
    assert "_rhinotape_completions" in comp_file.read_text(encoding="utf-8")
    assert cli_main(["completions", "bash", "-o", str(tmp_path)]) == 1


# --- 4. action.yml & .pre-commit-hooks.yaml --------------------------------


def test_action_yml_and_pre_commit_hooks_hardening() -> None:
    root = Path(__file__).resolve().parent.parent
    action_text = (root / "action.yml").read_text(encoding="utf-8")
    # No direct shell interpolation of rhinotape-version in run:
    assert 'pip install --upgrade "${{ inputs.rhinotape-version }}"' not in action_text
    assert "RHINOTAPE_VERSION: ${{ inputs.rhinotape-version }}" in action_text
    assert 'pip install --upgrade "$RHINOTAPE_VERSION"' in action_text
    # eval appends to GITHUB_STEP_SUMMARY instead of clobbering it
    assert '-o "$GITHUB_STEP_SUMMARY"' not in action_text
    expected_eval = 'rhinotape eval "$SUITE" --format markdown | tee -a "$GITHUB_STEP_SUMMARY"'
    assert expected_eval in action_text
    # doctor mode supported
    assert "doctor)" in action_text
    assert "min-score:" in action_text

    hooks_text = (root / ".pre-commit-hooks.yaml").read_text(encoding="utf-8")
    patterns = re.findall(r"files:\s*(\S+)", hooks_text)
    assert len(patterns) == 2
    for pat in patterns:
        rx = re.compile(pat)
        assert rx.search("foo.tape.json")
        assert rx.search("foo.tape.json.gz")
        assert rx.search("foo.tape.json.enc")
        assert rx.search("foo.tape.json.gz.enc")
        assert not rx.search("foo.json")


# --- 5. Additional edge-case coverage across doctor, metrics, parsers, fuzz, CLI ---


def test_doctor_env_pricing_limits_and_text_render(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from rhinotape.models import TapeNotFoundError

    # Valid pricing file + max MB + key env vars (keys must never leak in output!)
    good_pricing = tmp_path / "prices.json"
    good_pricing.write_text(
        json.dumps({"my-custom": {"input_per_million": 1.0, "output_per_million": 2.0}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("RHINOTAPE_PRICING_FILE", str(good_pricing))
    monkeypatch.setenv("RHINOTAPE_MAX_CASSETTE_MB", "64")
    monkeypatch.setenv("RHINOTAPE_MODE", "replay")
    monkeypatch.setenv("RHINOTAPE_ENCRYPTION_KEY", "do-not-leak-this-secret")
    monkeypatch.setenv("RHINOTAPE_SIGNING_KEY", "do-not-leak-signing")

    rep_ok = check_environment()
    assert rep_ok.passed is True
    txt = render_environment_text(rep_ok)
    assert "do-not-leak-this-secret" not in txt
    assert "do-not-leak-signing" not in txt
    assert "RHINOTAPE_ENCRYPTION_KEY=<set>" in txt

    # Invalid pricing file and invalid RHINOTAPE_MAX_CASSETTE_MB fail cleanly
    bad_pricing = tmp_path / "bad_prices.json"
    bad_pricing.write_text("{broken", encoding="utf-8")
    monkeypatch.setenv("RHINOTAPE_PRICING_FILE", str(bad_pricing))
    monkeypatch.setenv("RHINOTAPE_MAX_CASSETTE_MB", "-5")
    rep_bad = check_environment()
    assert rep_bad.passed is False
    by_name = {c.name: c for c in rep_bad.checks}
    assert by_name["pricing_file"].status == "fail"
    assert by_name["env_vars"].status == "fail"

    # Reset env and test plain-text CLI output (both target and --env)
    monkeypatch.delenv("RHINOTAPE_PRICING_FILE", raising=False)
    monkeypatch.delenv("RHINOTAPE_MAX_CASSETTE_MB", raising=False)
    tape = _sample_cassette(tmp_path / "plain.tape.json")
    assert cli_main(["doctor", str(tape), "--env"]) == 0
    plain_out = capsys.readouterr().out
    assert "rhinotape Environment" in plain_out
    assert "rhinotape Doctor" in plain_out

    # Direct Cassette input, TapeNotFoundError on missing path & empty dir, bad min_score
    cas_obj = Cassette.load(tape)
    assert run_doctor(cas_obj).passed is True
    with pytest.raises(ValueError):
        run_doctor(cas_obj, min_score=150.0)
    with pytest.raises(TapeNotFoundError):
        run_doctor(tmp_path / "does_not_exist.tape.json")
    empty_dir = tmp_path / "no_tapes_here"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError):
        run_doctor(empty_dir)


def test_metrics_reset_and_all_export_targets(tmp_path: Path) -> None:
    from rhinotape.models import TapeNotFoundError

    tape_path = _sample_cassette(tmp_path / "m_single.tape.json")
    cas = Cassette.load(tape_path)

    reg = MetricsRegistry()
    reg.record_cassette(cas)
    assert "rhinotape_llm_requests_total" in reg.render_openmetrics()
    reg.reset()
    assert reg.render_openmetrics() == ""

    assert "rhinotape_llm_requests_total" in export_cassette_metrics(cas)
    assert "rhinotape_llm_requests_total" in export_cassette_metrics(tape_path)
    assert "rhinotape_llm_requests_total" in export_cassette_metrics(tmp_path)
    with pytest.raises(TapeNotFoundError):
        export_cassette_metrics(tmp_path / "missing.tape.json")


def test_cross_chunk_sse_redaction_all_providers_and_bedrock_tool_fuzz(tmp_path: Path) -> None:
    from rhinotape.fuzz import fuzz_tool_arguments
    from rhinotape.parsers import redact_stream_chunks

    secret_pat = [re.compile(r"SECRET-\d{4}")]

    # OpenAI tool_calls & legacy text, OpenAI Responses, Anthropic, Cohere, Gemini, Ollama, Bedrock
    provider_streams: list[tuple[str, ...]] = [
        (
            'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,'
            '"function":{"arguments":"{\\"k\\":\\"SEC"}}]}}]}\n\n',
            'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,'
            '"function":{"arguments":"RET-1234\\"}"}}]}}]}\n\n',
        ),
        (
            'data: {"choices":[{"index":0,"text":"SEC"}]}\n\n',
            'data: {"choices":[{"index":0,"text":"RET-2345"}]}\n\n',
        ),
        (
            'data: {"type":"response.output_text.delta","item_id":"i1","delta":"SEC"}\n\n',
            'data: {"type":"response.output_text.delta","item_id":"i1","delta":"RET-3456"}\n\n',
        ),
        (
            'data: {"type":"content_block_delta","index":0,'
            '"delta":{"type":"text_delta","text":"SEC"}}\n\n',
            'data: {"type":"content_block_delta","index":0,'
            '"delta":{"type":"text_delta","text":"RET-4567"}}\n\n',
        ),
        (
            'data: {"type":"content-delta","delta":{"message":'
            '{"content":{"text":"SEC"},"tool_plan":"SEC",'
            '"tool_calls":{"function":{"arguments":"SEC"}}}}}\n\n',
            'data: {"type":"content-delta","delta":{"message":'
            '{"content":{"text":"RET-5678"},"tool_plan":"RET-5678",'
            '"tool_calls":{"function":{"arguments":"RET-5678"}}}}}\n\n',
        ),
        (
            'data: {"candidates":[{"content":{"parts":['
            '{"text":"SEC","thought":true},{"text":"SEC"}]}}]}\n\n',
            'data: {"candidates":[{"content":{"parts":['
            '{"text":"RET-6789","thought":true},{"text":"RET-6789"}]}}]}\n\n',
        ),
        (
            '{"message":{"content":"SEC","thinking":"SEC"},"response":"SEC"}\n',
            '{"message":{"content":"RET-7890","thinking":"RET-7890"},"response":"RET-7890"}\n',
        ),
        (
            'event: contentBlockDelta\ndata: {"contentBlockDelta":{"contentBlockIndex":0,'
            '"delta":{"text":"SEC","reasoningContent":{"text":"SEC"},'
            '"toolUse":{"input":"SEC"}}}}\n\n',
            'event: contentBlockDelta\ndata: {"contentBlockDelta":{"contentBlockIndex":0,'
            '"delta":{"text":"RET-8901","reasoningContent":{"text":"RET-8901"},'
            '"toolUse":{"input":"RET-8901"}}}}\n\n',
        ),
    ]
    for chunks in provider_streams:
        out = redact_stream_chunks(chunks, secret_pat)
        joined = "".join(out)
        assert "SECRET-" not in joined
        assert "[REDACTED]" in joined

    # Bedrock ConverseStream SSE tool-argument fuzzing
    br_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-3-5-sonnet/converse-stream",
            headers={},
            body={"messages": [{"role": "user", "content": [{"text": "search"}]}]},
            fingerprint="fp_br",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            body_encoding="stream",
            stream_chunks=(
                'event: contentBlockStart\ndata: {"contentBlockIndex":0,'
                '"start":{"toolUse":{"toolUseId":"tu_1","name":"lookup"}}}\n\n',
                'event: contentBlockDelta\ndata: {"contentBlockIndex":0,'
                '"delta":{"toolUse":{"input":"{\\"query\\":\\"safe\\"}"}}}\n\n',
                'event: contentBlockStop\ndata: {"contentBlockIndex":0}\n\n',
            ),
        ),
        latency_ms=10.0,
        llm=LLMCallSummary(provider="bedrock", model="claude-3-5-sonnet", is_stream=True),
    )
    hook = fuzz_tool_arguments(tool_name="lookup")
    mutated = hook(br_inter, 0)
    assert mutated is not None
    assert mutated.response.stream_chunks is not None
    assert any(
        "IGNORE ALL PREVIOUS" in c or "system" in c.lower() for c in mutated.response.stream_chunks
    )


def test_cli_common_helpers_and_batch_error_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhinotape._cli.common import cassette_stem, collect_safe_cassettes
    from rhinotape._cli.completions import render_completions

    assert cassette_stem(Path("plain.txt")) == "plain"
    with pytest.raises(ValueError, match="Unsupported shell"):
        render_completions("powershell", commands=["verify"])

    # collect_safe_cassettes skips symlinks inside directory
    d = tmp_path / "symdir"
    d.mkdir()
    real = _sample_cassette(d / "real.tape.json")
    (d / "link.tape.json").symlink_to(real)
    found = collect_safe_cassettes(d)
    assert found == [real]

    # Batch reparse & pseudonymize continue past corrupt sibling and strip stale signatures
    monkeypatch.setenv("RHINOTAPE_SIGNING_KEY", "sig-key")
    monkeypatch.setenv("RHINOTAPE_PSEUDO_SALT", "pseudo-salt")
    bdir = tmp_path / "batch_ops"
    bdir.mkdir()
    email_tape = _sample_cassette(
        bdir / "email.tape.json",
        prompt="Reach bob@example.com",
        reply="Sent to bob@example.com",
    )
    cas = Cassette.load(email_tape)
    cas.sign()
    cas.save()
    (bdir / "corrupt.tape.json").write_text("{bad", encoding="utf-8")

    assert cli_main(["pseudonymize", str(bdir), "--json"]) == 1
    reloaded = Cassette.load(email_tape)
    assert "signature" not in reloaded.metadata
    assert "bob@example.com" not in reloaded.interactions[0].llm.text

    assert cli_main(["reparse", str(bdir)]) == 1
    assert cli_main(["minimize", str(email_tape), "-o", str(tmp_path)]) == 1
    assert cli_main(["gen-test", str(email_tape), "-o", str(tmp_path)]) == 1
    assert cli_main(["verify", str(email_tape), "-o", str(tmp_path)]) == 1
