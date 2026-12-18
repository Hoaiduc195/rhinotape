"""Unified 8-pillar production readiness health scorecard and environment diagnostics."""

from __future__ import annotations

import base64
import binascii
import importlib.metadata
import json
import math
import os
import sys
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape._cli.common import write_text_atomic
from rhinotape._filelock import _ensure_secure_lock_dir
from rhinotape._version import __version__
from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.context_window import inspect_context_window
from rhinotape.guardrails import scan_guardrails
from rhinotape.mcp_audit import audit_mcp_security
from rhinotape.models import TapeError, TapeMode, TapeNotFoundError
from rhinotape.pricing import PRICING_FILE_ENV, get_deprecation_notice, load_pricing_file
from rhinotape.scrubbing import BUILTIN_SECRET_PATTERNS, resolve_pii_patterns
from rhinotape.stream_profile import profile_streams

__all__ = [
    "DoctorCheckResult",
    "DoctorReport",
    "EnvironmentCheck",
    "EnvironmentReport",
    "check_environment",
    "render_doctor_markdown",
    "render_doctor_text",
    "render_environment_markdown",
    "render_environment_text",
    "run_doctor",
]

_MAX_B64_SCAN_CHARS = 2 * 1024 * 1024
_OPTIONAL_PACKAGES: tuple[str, ...] = (
    "requests",
    "aiohttp",
    "botocore",
    "websockets",
    "zstandard",
    "brotli",
    "cryptography",
    "pytest",
)


@dataclass(frozen=True)
class EnvironmentCheck:
    """Single runtime environment diagnostic item."""

    name: str
    status: str  # "ok" | "warn" | "fail"
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class EnvironmentReport:
    """Runtime environment health report for production deployments."""

    python_version: str
    rhinotape_version: str
    checks: tuple[EnvironmentCheck, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "python_version": self.python_version,
            "rhinotape_version": self.rhinotape_version,
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
        }


def check_environment() -> EnvironmentReport:
    """Inspect Python runtime, dependencies, lock directory, and RHINOTAPE_* env vars."""
    checks: list[EnvironmentCheck] = []
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks.append(
        EnvironmentCheck(
            name="python_version",
            status="ok" if sys.version_info >= (3, 10) else "fail",
            detail=f"Python {py_ver} (requires >=3.10)",
        )
    )

    try:
        httpx_ver = importlib.metadata.version("httpx")
        checks.append(EnvironmentCheck(name="httpx", status="ok", detail=f"httpx {httpx_ver}"))
    except importlib.metadata.PackageNotFoundError:
        checks.append(
            EnvironmentCheck(name="httpx", status="fail", detail="httpx package is not installed")
        )

    installed_opts: list[str] = []
    missing_opts: list[str] = []
    for pkg in _OPTIONAL_PACKAGES:
        try:
            ver = importlib.metadata.version(pkg)
            installed_opts.append(f"{pkg}=={ver}")
        except importlib.metadata.PackageNotFoundError:
            missing_opts.append(pkg)
    opt_detail = (
        f"installed=[{', '.join(installed_opts) or 'none'}]; "
        f"not_installed=[{', '.join(missing_opts) or 'none'}]"
    )
    checks.append(EnvironmentCheck(name="optional_adapters", status="ok", detail=opt_detail))

    try:
        ldir = _ensure_secure_lock_dir()
        fd, probe_path = tempfile.mkstemp(prefix=".doctor-probe-", dir=str(ldir))
        try:
            os.close(fd)
        finally:
            try:
                os.unlink(probe_path)
            except OSError:
                pass
        checks.append(
            EnvironmentCheck(name="lock_directory", status="ok", detail=f"writable ({ldir})")
        )
    except OSError as exc:
        checks.append(
            EnvironmentCheck(name="lock_directory", status="fail", detail=f"not writable: {exc}")
        )

    pricing_env = os.environ.get(PRICING_FILE_ENV, "").strip()
    if pricing_env:
        try:
            loaded = load_pricing_file(pricing_env)
            checks.append(
                EnvironmentCheck(
                    name="pricing_file",
                    status="ok",
                    detail=f"loaded {len(loaded)} override(s) from {pricing_env}",
                )
            )
        except (OSError, ValueError) as exc:
            checks.append(
                EnvironmentCheck(
                    name="pricing_file",
                    status="fail",
                    detail=f"invalid {PRICING_FILE_ENV}: {exc}",
                )
            )
    else:
        checks.append(
            EnvironmentCheck(
                name="pricing_file",
                status="ok",
                detail="using built-in pricing table",
            )
        )

    env_issues: list[str] = []
    env_notes: list[str] = []
    raw_mode = os.environ.get("RHINOTAPE_MODE", "").strip()
    if raw_mode:
        try:
            TapeMode.coerce(raw_mode)
            env_notes.append(f"RHINOTAPE_MODE={raw_mode}")
        except ValueError as exc:
            env_issues.append(f"RHINOTAPE_MODE: {exc}")
    raw_max_mb = os.environ.get("RHINOTAPE_MAX_CASSETTE_MB", "").strip()
    if raw_max_mb:
        try:
            parsed_mb = float(raw_max_mb)
            if not math.isfinite(parsed_mb) or parsed_mb <= 0.0:
                raise ValueError("must be > 0")
            env_notes.append(f"RHINOTAPE_MAX_CASSETTE_MB={parsed_mb:g}")
        except ValueError as exc:
            env_issues.append(f"RHINOTAPE_MAX_CASSETTE_MB: {exc}")
    for key_var in ("RHINOTAPE_ENCRYPTION_KEY", "RHINOTAPE_SIGNING_KEY"):
        if os.environ.get(key_var):
            env_notes.append(f"{key_var}=<set>")
    if env_issues:
        checks.append(
            EnvironmentCheck(name="env_vars", status="fail", detail="; ".join(env_issues))
        )
    else:
        checks.append(
            EnvironmentCheck(
                name="env_vars",
                status="ok",
                detail=", ".join(env_notes) if env_notes else "default environment configuration",
            )
        )

    passed = all(c.status != "fail" for c in checks)
    return EnvironmentReport(
        python_version=py_ver,
        rhinotape_version=__version__,
        checks=tuple(checks),
        passed=passed,
    )


def render_environment_text(report: EnvironmentReport) -> str:
    """Render concise plain-text runtime environment diagnostics."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"rhinotape Environment [{status} | rhinotape {report.rhinotape_version} | "
        f"Python {report.python_version}]"
    ]
    for chk in report.checks:
        lines.append(f"  [{chk.status.upper():4s}] {chk.name:<18s} {chk.detail}")
    return "\n".join(lines) + "\n"


def render_environment_markdown(report: EnvironmentReport) -> str:
    """Render GFM Markdown runtime environment diagnostics."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Runtime Environment Doctor (`rhinotape {report.rhinotape_version}`) — {status}",
        "",
        "| Check | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for chk in report.checks:
        detail = chk.detail.replace("|", "\\|")
        lines.append(f"| {chk.name} | {chk.status.upper()} | {detail} |")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class DoctorCheckResult:
    """Single weighted pillar score and remediation prescription."""

    pillar: str
    weight: float
    score: float
    status: str  # "pass" | "warn" | "fail"
    findings: int
    prescription: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pillar": self.pillar,
            "weight": self.weight,
            "score": round(self.score, 2),
            "status": self.status,
            "findings": self.findings,
            "prescription": self.prescription,
        }


@dataclass(frozen=True)
class DoctorReport:
    """Composite production readiness scorecard across 8 reliability & safety pillars."""

    target: str
    cassettes_checked: int
    total_calls: int
    overall_score: float
    grade: str
    checks: tuple[DoctorCheckResult, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "cassettes_checked": self.cassettes_checked,
            "total_calls": self.total_calls,
            "overall_score": round(self.overall_score, 2),
            "grade": self.grade,
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
        }


def _iter_strings(node: Any) -> Iterable[str]:
    if isinstance(node, str):
        if node:
            yield node
    elif isinstance(node, dict):
        for val in node.values():
            yield from _iter_strings(val)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _iter_strings(item)


def _decode_b64_scan_text(body: Any) -> str | None:
    if not isinstance(body, str) or not body or len(body) > _MAX_B64_SCAN_CHARS:
        return None
    try:
        raw = base64.b64decode(body, validate=False)
    except (binascii.Error, ValueError):
        return None
    return raw.decode("utf-8", errors="replace") if raw else None


def _count_secrets_and_pii(cassettes: Sequence[Cassette]) -> int:
    secret_res = [pat for _, pat in BUILTIN_SECRET_PATTERNS]
    pii_res = list(resolve_pii_patterns("all"))
    all_res = [*secret_res, *pii_res]
    hits = 0
    for cas in cassettes:
        if cas.metadata:
            for text in _iter_strings(cas.metadata):
                for regex in all_res:
                    if regex.search(text):
                        hits += 1
                        break
        for inter in cas.interactions:
            texts: list[str] = [
                inter.request.url,
                *inter.request.headers.values(),
                *inter.response.headers.values(),
            ]
            texts.extend(_iter_strings(inter.request.body))
            if inter.request.body_encoding == "base64":
                decoded_req = _decode_b64_scan_text(inter.request.body)
                if decoded_req:
                    texts.append(decoded_req)
            texts.extend(_iter_strings(inter.response.body))
            if inter.response.body_encoding == "base64":
                decoded_resp = _decode_b64_scan_text(inter.response.body)
                if decoded_resp:
                    texts.append(decoded_resp)
            if inter.response.stream_chunks is not None:
                texts.extend(inter.response.stream_chunks)
            if inter.llm.text:
                texts.append(inter.llm.text)
            if inter.llm.thinking:
                texts.append(inter.llm.thinking)
            for text in texts:
                for regex in all_res:
                    if regex.search(text):
                        hits += 1
                        break
    return hits


def _grade_for_score(score: float) -> str:
    if score >= 90.0:
        return "A"
    if score >= 80.0:
        return "B"
    if score >= 70.0:
        return "C"
    if score >= 60.0:
        return "D"
    return "F"


def run_doctor(
    target: Cassette | Path | str,
    *,
    min_score: float = 80.0,
    encryption_key: str | None = None,
) -> DoctorReport:
    """Evaluate 8 weighted production readiness pillars on cassette(s)."""
    ms_obj: object = min_score
    if isinstance(ms_obj, bool) or not math.isfinite(min_score) or not (0.0 <= min_score <= 100.0):
        raise ValueError("min_score must be in [0.0, 100.0].")

    cassettes: list[Cassette] = []
    load_errors = 0
    if isinstance(target, Cassette):
        label = str(target.path)
        cassettes = [target]
    else:
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette target not found: {path}")
        label = str(path)
        if path.is_file():
            try:
                cassettes = [Cassette.load(path, encryption_key=encryption_key)]
            except TapeError:
                load_errors = 1
        else:
            files = sorted(iter_cassette_files(path))
            if not files:
                raise TapeNotFoundError(f"No cassette files found under {path}")
            for fp in files:
                try:
                    cassettes.append(Cassette.load(fp, encryption_key=encryption_key))
                except TapeError:
                    load_errors += 1

    cassettes_checked = len(cassettes) + load_errors
    all_inters = [inter for cas in cassettes for inter in cas.interactions]
    total_calls = len(all_inters)

    schema_issues = load_errors + sum(len(cas.validate()) for cas in cassettes)
    if schema_issues > 0:
        schema_score, schema_status, schema_findings = 0.0, "fail", schema_issues
        schema_rx = f"Run rhinotape verify {label} --check-secrets --check-pii."
    elif total_calls == 0:
        schema_score, schema_status, schema_findings = 50.0, "warn", 1
        schema_rx = "Cassette(s) contain 0 recorded interactions; record realistic LLM traffic."
    else:
        schema_score, schema_status, schema_findings = 100.0, "pass", 0
        schema_rx = "OK"
    check_schema = DoctorCheckResult(
        pillar="schema_integrity",
        weight=15.0,
        score=schema_score,
        status=schema_status,
        findings=schema_findings,
        prescription=schema_rx,
    )

    sec_hits = _count_secrets_and_pii(cassettes)
    sec_score = max(0.0, 100.0 - 50.0 * sec_hits)
    check_secrets = DoctorCheckResult(
        pillar="secrets_and_pii",
        weight=20.0,
        score=sec_score,
        status="pass" if sec_hits == 0 else "fail",
        findings=sec_hits,
        prescription=("OK" if sec_hits == 0 else f"Run rhinotape redact {label} --pii all."),
    )

    guard_hits = sum(len(scan_guardrails(cas).findings) for cas in cassettes)
    guard_score = max(0.0, 100.0 - 40.0 * guard_hits)
    check_guardrails = DoctorCheckResult(
        pillar="output_guardrails",
        weight=15.0,
        score=guard_score,
        status="pass" if guard_hits == 0 else ("warn" if guard_score >= 50.0 else "fail"),
        findings=guard_hits,
        prescription="OK" if guard_hits == 0 else f"Inspect via rhinotape guardrails {label}.",
    )

    mcp_hits = sum(len(audit_mcp_security(cas).findings) for cas in cassettes)
    mcp_score = 100.0 if mcp_hits == 0 else 0.0
    check_mcp = DoctorCheckResult(
        pillar="mcp_security",
        weight=10.0,
        score=mcp_score,
        status="pass" if mcp_hits == 0 else "fail",
        findings=mcp_hits,
        prescription="OK" if mcp_hits == 0 else f"Run rhinotape mcp-audit {label}.",
    )

    ctx_reps = [inspect_context_window(cas) for cas in cassettes]
    trunc_count = sum(len(r.truncated_turns) for r in ctx_reps)
    peak_util = max((r.peak_utilization for r in ctx_reps), default=0.0)
    if trunc_count > 0:
        ctx_score, ctx_status = 20.0, "fail"
        ctx_rx = f"Increase max_tokens or run rhinotape compact-history {label} -o <out>."
    elif peak_util >= 0.90:
        ctx_score, ctx_status = 60.0, "warn"
        ctx_rx = f"High context utilization ({peak_util:.1%}); inspect via rhinotape context."
    else:
        ctx_score, ctx_status = 100.0, "pass"
        ctx_rx = "OK"
    check_ctx = DoctorCheckResult(
        pillar="context_and_truncation",
        weight=10.0,
        score=ctx_score,
        status=ctx_status,
        findings=trunc_count,
        prescription=ctx_rx,
    )

    stream_reps = [profile_streams(cas) for cas in cassettes]
    stream_issues = sum(len(r.issues) for r in stream_reps)
    stream_score = 100.0 if stream_issues == 0 else 40.0
    check_stream = DoctorCheckResult(
        pillar="streaming_fidelity",
        weight=10.0,
        score=stream_score,
        status="pass" if stream_issues == 0 else "warn",
        findings=stream_issues,
        prescription="OK" if stream_issues == 0 else f"Run rhinotape stream-profile {label}.",
    )

    dep_count = sum(
        1 for inter in all_inters if get_deprecation_notice(inter.llm.model) is not None
    )
    dep_score = 100.0 if dep_count == 0 else 40.0
    check_lifecycle = DoctorCheckResult(
        pillar="model_lifecycle",
        weight=10.0,
        score=dep_score,
        status="pass" if dep_count == 0 else "warn",
        findings=dep_count,
        prescription=(
            "OK" if dep_count == 0 else "Migrate deprecated models and re-record cassettes."
        ),
    )

    err_calls = sum(1 for inter in all_inters if inter.response.status_code >= 400)
    err_rate = (err_calls / total_calls) if total_calls > 0 else 0.0
    if total_calls == 0 and schema_issues == 0:
        rel_score, rel_status = 50.0, "warn"
        rel_rx = "No interactions recorded; verify end-to-end traffic."
    elif err_calls == 0:
        rel_score, rel_status = 100.0, "pass"
        rel_rx = "OK"
    elif err_rate <= 0.05:
        rel_score, rel_status = 60.0, "warn"
        rel_rx = f"Low error rate ({err_rate:.1%}); verify retry/failover via rhinotape failover."
    else:
        rel_score, rel_status = 0.0, "fail"
        rel_rx = f"Error rate {err_rate:.1%} exceeds 5%; investigate upstream failures."
    check_reliability = DoctorCheckResult(
        pillar="upstream_reliability",
        weight=10.0,
        score=rel_score,
        status=rel_status,
        findings=err_calls,
        prescription=rel_rx,
    )

    checks = (
        check_schema,
        check_secrets,
        check_guardrails,
        check_mcp,
        check_ctx,
        check_stream,
        check_lifecycle,
        check_reliability,
    )
    total_w = sum(c.weight for c in checks)
    overall = round(sum(c.weight * c.score for c in checks) / total_w, 2) if total_w > 0 else 0.0
    grade = _grade_for_score(overall)
    critical_ok = all(
        c.status != "fail"
        for c in checks
        if c.pillar in {"schema_integrity", "secrets_and_pii", "mcp_security", "output_guardrails"}
    )
    passed = overall >= min_score and critical_ok

    return DoctorReport(
        target=label,
        cassettes_checked=cassettes_checked,
        total_calls=total_calls,
        overall_score=overall,
        grade=grade,
        checks=checks,
        passed=passed,
    )


def render_doctor_text(report: DoctorReport) -> str:
    """Render concise plain-text 8-pillar production readiness scorecard."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"rhinotape Doctor [{status} | Grade {report.grade} | {report.overall_score:.1f}/100]: "
        f"{report.target}",
        f"Cassettes: {report.cassettes_checked} | Calls: {report.total_calls}",
    ]
    for chk in report.checks:
        lines.append(
            f"  [{chk.status.upper():4s}] {chk.pillar:<22s} score={chk.score:5.1f} "
            f"(w={chk.weight:4.1f}, findings={chk.findings}) -> {chk.prescription}"
        )
    return "\n".join(lines) + "\n"


def render_doctor_markdown(report: DoctorReport) -> str:
    """Render GFM Markdown 8-pillar production readiness report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Production Readiness Doctor (`{report.target}`) — {status} "
        f"(Grade {report.grade}, {report.overall_score:.1f}/100)",
        "",
        f"- **Cassettes / Calls:** {report.cassettes_checked} / {report.total_calls}",
        "",
        "| Pillar | Weight | Score | Status | Findings | Prescription |",
        "| --- | ---: | ---: | --- | ---: | --- |",
    ]
    for chk in report.checks:
        rx = chk.prescription.replace("|", "\\|")
        lines.append(
            f"| {chk.pillar} | {chk.weight:.0f} | {chk.score:.1f} | "
            f"{chk.status.upper()} | {chk.findings} | {rx} |"
        )
    return "\n".join(lines) + "\n"


def run_doctor_cli(
    target: Path | None = None,
    *,
    min_score: float = 80.0,
    warn_only: bool = False,
    check_env: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape doctor` CLI subcommand."""
    if output is not None and output.exists() and output.is_dir():
        print(f"Error: output path is an existing directory: {output}", file=sys.stderr)
        return 1
    if target is None and not check_env:
        print("Error: specify a cassette file/directory or pass --env.", file=sys.stderr)
        return 1

    env_report = check_environment() if check_env else None
    cas_report = (
        run_doctor(target, min_score=min_score, encryption_key=encryption_key)
        if target is not None
        else None
    )

    if as_json:
        if cas_report is not None and env_report is not None:
            payload: dict[str, Any] = {
                **cas_report.to_dict(),
                "environment": env_report.to_dict(),
                "passed": cas_report.passed and env_report.passed,
            }
        elif cas_report is not None:
            payload = cas_report.to_dict()
        else:
            assert env_report is not None
            payload = env_report.to_dict()
        rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        parts: list[str] = []
        if env_report is not None:
            parts.append(render_environment_markdown(env_report))
        if cas_report is not None:
            parts.append(render_doctor_markdown(cas_report))
        rendered = "\n".join(parts)
    else:
        parts = []
        if env_report is not None:
            parts.append(render_environment_text(env_report))
        if cas_report is not None:
            parts.append(render_doctor_text(cas_report))
        rendered = "\n".join(parts)

    if output is not None:
        write_text_atomic(output, rendered)
    else:
        print(rendered, end="")

    passed = (cas_report.passed if cas_report is not None else True) and (
        env_report.passed if env_report is not None else True
    )
    if warn_only or passed:
        return 0
    return 1
