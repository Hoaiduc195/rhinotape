"""Unified 8-pillar production readiness health scorecard and prescriptions."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.context_window import inspect_context_window
from rhinotape.guardrails import scan_guardrails
from rhinotape.mcp import is_mcp_jsonrpc_body
from rhinotape.mcp_audit import audit_mcp_security
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.pricing import get_deprecation_notice
from rhinotape.sarif import SecretScanCache, compile_verify_patterns
from rhinotape.stream_profile import profile_streams

__all__ = [
    "DoctorCheckResult",
    "DoctorReport",
    "render_doctor_markdown",
    "render_doctor_text",
    "run_doctor",
]


_PILLARS = (
    "schema_integrity",
    "secrets_and_pii",
    "output_guardrails",
    "mcp_security",
    "context_and_truncation",
    "streaming_fidelity",
    "model_lifecycle",
    "upstream_reliability",
)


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
    skipped_pillars: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        result = {
            "target": self.target,
            "cassettes_checked": self.cassettes_checked,
            "total_calls": self.total_calls,
            "overall_score": round(self.overall_score, 2),
            "grade": self.grade,
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
        }
        if self.skipped_pillars:
            result["skipped_pillars"] = list(self.skipped_pillars)
        return result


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


def _count_secrets_and_pii(interactions: list[Interaction]) -> int:
    scanner = SecretScanCache(compile_verify_patterns(check_secrets=True, check_pii=True))
    hits = 0
    for inter in interactions:
        texts = chain(
            (inter.request.url,),
            inter.request.headers.values(),
            inter.response.headers.values(),
            _iter_strings(inter.request.body),
            _iter_strings(inter.response.body),
            inter.response.stream_chunks or (),
        )
        # Count each occurrence once, even if the cache returns several pattern names.
        hits += sum(1 for text in texts if scanner.scan_string(text))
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
    skip_pillars: Iterable[str] = (),
) -> DoctorReport:
    """Evaluate readiness using the relative weights of the enabled pillars.

    For fault-injection cassettes, skip upstream_reliability to leave the other
    checks and their pass thresholds in force. At least one pillar must remain.
    """
    ms_obj: object = min_score
    if isinstance(ms_obj, bool) or not math.isfinite(min_score) or not (0.0 <= min_score <= 100.0):
        raise ValueError("min_score must be in [0.0, 100.0].")

    skipped = frozenset([skip_pillars] if isinstance(skip_pillars, str) else skip_pillars)
    unknown = skipped.difference(_PILLARS)
    if unknown:
        raise ValueError(
            f"Unknown doctor pillar(s): {', '.join(sorted(unknown))}. "
            f"Expected one of: {', '.join(_PILLARS)}."
        )
    if len(skipped) == len(_PILLARS):
        raise ValueError("Keep at least one doctor pillar enabled.")

    if isinstance(target, Cassette):
        label = str(target.path)
        cassettes = [target]
    else:
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette target not found: {path}")
        label = str(path)
        if path.is_file():
            cassettes = [Cassette.load(path, encryption_key=encryption_key)]
        else:
            files = sorted(iter_cassette_files(path))
            if not files:
                raise TapeNotFoundError(f"No cassette files found under {path}")
            cassettes = [Cassette.load(fp, encryption_key=encryption_key) for fp in files]
    return _evaluate_doctor(label, cassettes, min_score=min_score, skip_pillars=skipped)


def _evaluate_doctor(
    label: str,
    cassettes: Sequence[Cassette],
    *,
    min_score: float = 80.0,
    guardrail_findings_total: int | None = None,
    skip_pillars: frozenset[str] = frozenset(),
) -> DoctorReport:
    """Evaluate 8 weighted readiness pillars on pre-loaded cassette objects."""
    all_inters = [inter for cas in cassettes for inter in cas.interactions]
    checks = tuple(
        _iter_checks(
            label,
            cassettes,
            all_inters,
            skip_pillars=skip_pillars,
            guardrail_findings_total=guardrail_findings_total,
        )
    )
    total_w = sum(c.weight for c in checks)
    overall = round(sum(c.weight * c.score for c in checks) / total_w, 2) if total_w > 0 else 0.0
    grade = _grade_for_score(overall)
    critical_ok = all(
        c.status != "fail" for c in checks if c.pillar in {"schema_integrity", "secrets_and_pii"}
    )
    passed = overall >= min_score and critical_ok

    return DoctorReport(
        target=label,
        cassettes_checked=len(cassettes),
        total_calls=len(all_inters),
        overall_score=overall,
        grade=grade,
        checks=checks,
        passed=passed,
        skipped_pillars=tuple(name for name in _PILLARS if name in skip_pillars),
    )


def _iter_checks(
    label: str,
    cassettes: Sequence[Cassette],
    all_inters: list[Interaction],
    *,
    skip_pillars: frozenset[str],
    guardrail_findings_total: int | None,
) -> Iterable[DoctorCheckResult]:
    """Only run the scanners needed for the selected pillars."""
    if "schema_integrity" not in skip_pillars:
        schema_issues = sum(len(cas.validate()) for cas in cassettes)
        schema_score = 100.0 if schema_issues == 0 else 0.0
        yield DoctorCheckResult(
            pillar="schema_integrity",
            weight=15.0,
            score=schema_score,
            status="pass" if schema_issues == 0 else "fail",
            findings=schema_issues,
            prescription="OK" if schema_issues == 0 else f"Run rhinotape verify {label} --strict.",
        )

    if "secrets_and_pii" not in skip_pillars:
        sec_hits = _count_secrets_and_pii(all_inters)
        sec_score = max(0.0, 100.0 - 50.0 * sec_hits)
        yield DoctorCheckResult(
            pillar="secrets_and_pii",
            weight=20.0,
            score=sec_score,
            status="pass" if sec_hits == 0 else "fail",
            findings=sec_hits,
            prescription=("OK" if sec_hits == 0 else f"Run rhinotape redact {label} --pii all."),
        )

    if "output_guardrails" not in skip_pillars:
        guard_hits = (
            guardrail_findings_total
            if guardrail_findings_total is not None
            else sum(len(scan_guardrails(cas).findings) for cas in cassettes)
        )
        guard_score = max(0.0, 100.0 - 40.0 * guard_hits)
        yield DoctorCheckResult(
            pillar="output_guardrails",
            weight=15.0,
            score=guard_score,
            status="pass" if guard_hits == 0 else ("warn" if guard_score >= 50.0 else "fail"),
            findings=guard_hits,
            prescription="OK" if guard_hits == 0 else f"Inspect via rhinotape guardrails {label}.",
        )

    if "mcp_security" not in skip_pillars:
        mcp_hits = sum(
            len(audit_mcp_security(cas).findings)
            for cas in cassettes
            if any(is_mcp_jsonrpc_body(i.request.body) for i in cas.interactions)
        )
        mcp_score = 100.0 if mcp_hits == 0 else 0.0
        yield DoctorCheckResult(
            pillar="mcp_security",
            weight=10.0,
            score=mcp_score,
            status="pass" if mcp_hits == 0 else "fail",
            findings=mcp_hits,
            prescription="OK" if mcp_hits == 0 else f"Run rhinotape mcp-audit {label}.",
        )

    if "context_and_truncation" not in skip_pillars:
        ctx_reps = [inspect_context_window(cas) for cas in cassettes]
        trunc_count = sum(len(r.truncated_turns) for r in ctx_reps)
        peak_util = max((r.peak_utilization for r in ctx_reps), default=0.0)
        if trunc_count > 0:
            ctx_score, ctx_status = 20.0, "fail"
            ctx_rx = f"Increase max_tokens or run rhinotape compact-history on {label}."
        elif peak_util >= 0.90:
            ctx_score, ctx_status = 60.0, "warn"
            ctx_rx = f"High context utilization ({peak_util:.1%}); inspect via rhinotape context."
        else:
            ctx_score, ctx_status = 100.0, "pass"
            ctx_rx = "OK"
        yield DoctorCheckResult(
            pillar="context_and_truncation",
            weight=10.0,
            score=ctx_score,
            status=ctx_status,
            findings=trunc_count,
            prescription=ctx_rx,
        )

    if "streaming_fidelity" not in skip_pillars:
        stream_issues = sum(
            len(profile_streams(cas).issues)
            for cas in cassettes
            if any(i.response.stream_chunks is not None for i in cas.interactions)
        )
        stream_score = 100.0 if stream_issues == 0 else 40.0
        yield DoctorCheckResult(
            pillar="streaming_fidelity",
            weight=10.0,
            score=stream_score,
            status="pass" if stream_issues == 0 else "warn",
            findings=stream_issues,
            prescription="OK" if stream_issues == 0 else f"Run rhinotape stream-profile {label}.",
        )

    if "model_lifecycle" not in skip_pillars:
        dep_count = sum(
            1 for inter in all_inters if get_deprecation_notice(inter.llm.model) is not None
        )
        dep_score = 100.0 if dep_count == 0 else 40.0
        yield DoctorCheckResult(
            pillar="model_lifecycle",
            weight=10.0,
            score=dep_score,
            status="pass" if dep_count == 0 else "warn",
            findings=dep_count,
            prescription=(
                "OK" if dep_count == 0 else "Migrate deprecated models and re-record cassettes."
            ),
        )

    if "upstream_reliability" not in skip_pillars:
        total_calls = len(all_inters)
        err_calls = sum(1 for inter in all_inters if inter.response.status_code >= 400)
        err_rate = (err_calls / total_calls) if total_calls > 0 else 0.0
        if err_calls == 0:
            rel_score, rel_status = 100.0, "pass"
            rel_rx = "OK"
        elif err_rate <= 0.05:
            rel_score, rel_status = 60.0, "warn"
            rel_rx = (
                f"Low error rate ({err_rate:.1%}); verify retry/failover via rhinotape failover."
            )
        else:
            rel_score, rel_status = 0.0, "fail"
            rel_rx = f"Error rate {err_rate:.1%} exceeds 5%; investigate upstream failures."
        yield DoctorCheckResult(
            pillar="upstream_reliability",
            weight=10.0,
            score=rel_score,
            status=rel_status,
            findings=err_calls,
            prescription=rel_rx,
        )


def render_doctor_text(report: DoctorReport) -> str:
    """Render concise plain-text 8-pillar production readiness scorecard."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"rhinotape Doctor [{status} | Grade {report.grade} | {report.overall_score:.1f}/100]: "
        f"{report.target}",
        f"Cassettes: {report.cassettes_checked} | Calls: {report.total_calls}",
    ]
    if report.skipped_pillars:
        lines.append(f"Skipped pillars: {', '.join(report.skipped_pillars)}")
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
    ]
    if report.skipped_pillars:
        lines.append(f"- **Skipped pillars:** {', '.join(report.skipped_pillars)}")
    lines.extend(
        [
            "",
            "| Pillar | Weight | Score | Status | Findings | Prescription |",
            "| --- | ---: | ---: | --- | ---: | --- |",
        ]
    )
    for chk in report.checks:
        rx = chk.prescription.replace("|", "\\|")
        lines.append(
            f"| {chk.pillar} | {chk.weight:.0f} | {chk.score:.1f} | "
            f"{chk.status.upper()} | {chk.findings} | {rx} |"
        )
    return "\n".join(lines) + "\n"


def run_doctor_cli(
    target: Path,
    *,
    min_score: float = 80.0,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
    skip_pillars: Iterable[str] = (),
) -> int:
    """Execute `rhinotape doctor` CLI subcommand."""
    try:
        report = run_doctor(
            target, min_score=min_score, encryption_key=encryption_key, skip_pillars=skip_pillars
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_doctor_markdown(report)
    else:
        rendered = render_doctor_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if warn_only or report.passed:
        return 0
    return 1
