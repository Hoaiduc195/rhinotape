"""Stateful conversation and OpenAI /v1/responses chain lineage auditor."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, RecordedResponse, TapeNotFoundError
from rhinotape.parsers import parse_sse_events

__all__ = [
    "ResponsesAuditIssue",
    "ResponsesAuditReport",
    "audit_responses_chain",
    "render_responses_markdown",
    "render_responses_text",
]

_ROLE_NAMES = frozenset({"user", "assistant", "system", "developer"})
_CALL_TYPES = ("function_call", "custom_tool_call")
_OUTPUT_TYPES = tuple(f"{kind}_output" for kind in _CALL_TYPES)
_Call = tuple[str, str]  # (expected output type, call_id)


@dataclass(frozen=True)
class ResponsesAuditIssue:
    """Single /v1/responses chain, call_id pairing, history-bloat, or status defect."""

    turn_index: int
    rule_id: str
    severity: str
    response_id: str | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize Responses audit issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "response_id": self.response_id,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ResponsesAuditReport:
    """Aggregated /v1/responses stateful chain and tool pairing audit report."""

    turns_checked: int
    responses_checked: int
    broken_chains: int
    unmatched_calls: int
    redundant_histories: int
    incomplete_responses: int
    issues: list[ResponsesAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize Responses audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "responses_checked": self.responses_checked,
            "broken_chains": self.broken_chains,
            "unmatched_calls": self.unmatched_calls,
            "redundant_histories": self.redundant_histories,
            "incomplete_responses": self.incomplete_responses,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Responses audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _is_responses_interaction(inter: Interaction) -> bool:
    req_path = urlsplit(inter.request.url).path.rstrip("/").lower()
    if req_path.endswith("/responses"):
        return True
    if isinstance(inter.response.body, Mapping) and inter.response.body.get("object") == "response":
        return True
    if isinstance(inter.request.body, Mapping):
        if "previous_response_id" in inter.request.body:
            return True
        raw_input = inter.request.body.get("input")
        if isinstance(raw_input, list) and any(
            isinstance(x, Mapping) and x.get("type") in _OUTPUT_TYPES for x in raw_input
        ):
            return True
    return False


def _tool_call(item: object) -> _Call | None:
    if not isinstance(item, Mapping) or item.get("type") not in _CALL_TYPES:
        return None
    call_id = item.get("call_id") or item.get("id")
    if not isinstance(call_id, str) or not call_id.strip():
        return None
    return f"{item['type']}_output", call_id.strip()


def _output_calls(body: Mapping[str, Any]) -> set[_Call]:
    output = body.get("output")
    if not isinstance(output, list):
        return set()
    return {call for item in output if (call := _tool_call(item)) is not None}


def _response_facts(response: RecordedResponse) -> tuple[Mapping[str, Any], set[_Call]]:
    """Collect just the response metadata and tool identities used by the audit."""
    if isinstance(response.body, Mapping):
        return response.body, _output_calls(response.body)
    if response.body is not None or not response.stream_chunks:
        return {}, set()

    metadata: dict[str, Any] = {}
    calls: set[_Call] = set()
    for event, data in parse_sse_events("".join(response.stream_chunks)):
        if not isinstance(data, Mapping):
            continue
        kind = data.get("type") or event
        if not isinstance(kind, str):
            continue
        if kind == "response.output_item.done":
            call = _tool_call(data.get("item"))
            if call is not None:
                calls.add(call)
            continue

        terminal = kind in ("response.completed", "response.incomplete", "response.failed")
        if not terminal and kind not in (
            "response.created",
            "response.in_progress",
            "response.queued",
        ):
            continue
        snapshot = data.get("response", {})
        if not isinstance(snapshot, Mapping):
            continue
        # Sparse terminal snapshots may omit the id from response.created or
        # repeat only some calls already seen in output_item.done events.
        for key in ("id", "status", "incomplete_details", "error"):
            if snapshot.get(key):
                metadata[key] = snapshot[key]
        if terminal:
            metadata["status"] = snapshot.get("status") or kind.removeprefix("response.")
            calls.update(_output_calls(snapshot))
    return metadata, calls


def _inspect_input(
    raw_input: object, emitted: set[_Call], *, allow_external_root: bool
) -> tuple[set[_Call], int, list[str]]:
    """Match outputs against earlier turns and the preceding inline history."""
    inline: set[_Call] = set()
    supplied: set[_Call] = set()
    role_messages = 0
    errors: list[str] = []
    if not isinstance(raw_input, list):
        return supplied, role_messages, errors

    for entry in raw_input:
        if not isinstance(entry, Mapping):
            continue
        kind = entry.get("type")
        call = _tool_call(entry)
        if call is not None:
            inline.add(call)
        elif kind in _OUTPUT_TYPES:
            call_id = entry.get("call_id")
            if not isinstance(call_id, str) or not call_id.strip():
                errors.append(f"{kind} item is missing non-empty call_id.")
                continue
            output = (kind, call_id.strip())
            supplied.add(output)
            if output in inline or output in emitted:
                continue
            if emitted or inline or not allow_external_root:
                errors.append(
                    f"Unmatched {kind} call_id={call_id.strip()!r} has no matching "
                    "call in prior responses or preceding input items."
                )
        elif str(entry.get("role") or "").lower() in _ROLE_NAMES:
            role_messages += 1
    return supplied, role_messages, errors


def audit_responses_chain(
    cassette: Cassette | Path | str,
    *,
    allow_external_root: bool = True,
    max_chained_role_messages: int = 3,
    strict_incomplete: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> ResponsesAuditReport:
    """Audit JSON and streamed /v1/responses chains, tool outputs, and status."""
    if isinstance(max_chained_role_messages, bool) or max_chained_role_messages < 2:
        raise ValueError(
            f"max_chained_role_messages must be >= 2, got {max_chained_role_messages!r}"
        )

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[ResponsesAuditIssue] = []
    turns_checked = 0
    responses_checked = 0
    broken_chains = 0
    unmatched_calls = 0
    redundant_histories = 0
    incomplete_responses = 0

    for item in cassettes:
        seen_response_ids: dict[str, bool] = {}
        calls_by_response: dict[str, set[_Call]] = {}
        all_emitted: set[_Call] = set()

        for inter in item.interactions:
            turn_idx = turns_checked
            turns_checked += 1
            if not _is_responses_interaction(inter):
                continue

            responses_checked += 1
            req_body = inter.request.body if isinstance(inter.request.body, Mapping) else {}
            resp_body, emitted_here = _response_facts(inter.response)

            raw_resp_id = resp_body.get("id")
            resp_id = (
                str(raw_resp_id).strip()
                if isinstance(raw_resp_id, str) and raw_resp_id.strip()
                else None
            )

            raw_store = req_body.get("store", True)
            was_stored = raw_store if isinstance(raw_store, bool) else True

            raw_prev = req_body.get("previous_response_id")
            prev_id = (
                str(raw_prev).strip() if isinstance(raw_prev, str) and raw_prev.strip() else None
            )

            # RSP001: Broken or store=false previous_response_id reference
            if prev_id is not None:
                if prev_id in seen_response_ids:
                    if not seen_response_ids[prev_id]:
                        broken_chains += 1
                        issues.append(
                            ResponsesAuditIssue(
                                turn_index=turn_idx,
                                rule_id="RSP001",
                                severity="error",
                                response_id=resp_id,
                                detail=(
                                    f"Chained previous_response_id={prev_id!r} targets an "
                                    f"unstored (`store=false`) response."
                                ),
                            )
                        )
                elif seen_response_ids or not allow_external_root:
                    broken_chains += 1
                    issues.append(
                        ResponsesAuditIssue(
                            turn_index=turn_idx,
                            rule_id="RSP001",
                            severity="error",
                            response_id=resp_id,
                            detail=(
                                f"Dangling previous_response_id={prev_id!r} not observed in "
                                f"prior cassette responses."
                            ),
                        )
                    )

            # RSP002: An output must match both the tool kind and the call_id.
            supplied, role_msg_count, pairing_errors = _inspect_input(
                req_body.get("input"), all_emitted, allow_external_root=allow_external_root
            )
            if prev_id is not None and prev_id in calls_by_response:
                missing = sorted(calls_by_response[prev_id] - supplied)
                if missing:
                    expected = ", ".join(f"{kind} for call_id={cid!r}" for kind, cid in missing)
                    pairing_errors.append(
                        f"Chained onto previous_response_id={prev_id!r} "
                        f"without returning {expected}."
                    )
            for detail in pairing_errors:
                unmatched_calls += 1
                issues.append(
                    ResponsesAuditIssue(
                        turn_index=turn_idx,
                        rule_id="RSP002",
                        severity="error",
                        response_id=resp_id,
                        detail=detail,
                    )
                )

            # RSP003: Re-transmitting multi-turn history alongside previous_response_id
            if prev_id is not None and role_msg_count >= max_chained_role_messages:
                redundant_histories += 1
                issues.append(
                    ResponsesAuditIssue(
                        turn_index=turn_idx,
                        rule_id="RSP003",
                        severity="error",
                        response_id=resp_id,
                        detail=(
                            f"Redundant history bloat: {role_msg_count} role messages re-sent "
                            f"alongside stateful previous_response_id={prev_id!r}."
                        ),
                    )
                )

            # Each branch referencing the same parent must supply its own outputs.
            all_emitted.update(emitted_here)
            if resp_id is not None:
                seen_response_ids[resp_id] = was_stored
                if emitted_here:
                    calls_by_response[resp_id] = emitted_here

            # RSP004: Incomplete / failed payload behind HTTP 200
            raw_status = str(resp_body.get("status") or "").strip().lower()
            if raw_status == "failed":
                incomplete_responses += 1
                error = resp_body.get("error")
                code = error.get("code") if isinstance(error, Mapping) else None
                suffix = f" ({code})" if isinstance(code, str) and code else ""
                issues.append(
                    ResponsesAuditIssue(
                        turn_index=turn_idx,
                        rule_id="RSP004",
                        severity="error",
                        response_id=resp_id,
                        detail=f"Response body status is `failed`{suffix} despite HTTP response.",
                    )
                )
            elif raw_status == "incomplete":
                incomplete_responses += 1
                details_obj = resp_body.get("incomplete_details")
                reason = (
                    f" ({details_obj.get('reason')})"
                    if isinstance(details_obj, Mapping) and details_obj.get("reason")
                    else ""
                )
                issues.append(
                    ResponsesAuditIssue(
                        turn_index=turn_idx,
                        rule_id="RSP004",
                        severity="error" if strict_incomplete else "warning",
                        response_id=resp_id,
                        detail=f"Response body status is `incomplete`{reason}.",
                    )
                )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return ResponsesAuditReport(
        turns_checked=turns_checked,
        responses_checked=responses_checked,
        broken_chains=broken_chains,
        unmatched_calls=unmatched_calls,
        redundant_histories=redundant_histories,
        incomplete_responses=incomplete_responses,
        issues=issues,
        passed=passed,
    )


def render_responses_text(report: ResponsesAuditReport) -> str:
    """Format ResponsesAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Stateful /v1/responses Chain Audit: {status}",
        f"  Turns Checked        : {report.turns_checked}",
        f"  Responses Checked    : {report.responses_checked}",
        f"  Broken Chains        : {report.broken_chains}",
        f"  Unmatched Tool Calls : {report.unmatched_calls}",
        f"  Redundant Histories  : {report.redundant_histories}",
        f"  Incomplete / Failed  : {report.incomplete_responses}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_responses_markdown(report: ResponsesAuditReport) -> str:
    """Format ResponsesAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Stateful /v1/responses Chain Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Responses Checked**: {report.responses_checked}",
        f"- **Broken Chains (RSP001)**: {report.broken_chains}",
        f"- **Unmatched Tool Calls (RSP002)**: {report.unmatched_calls}",
        f"- **Redundant Histories (RSP003)**: {report.redundant_histories}",
        f"- **Incomplete / Failed Status (RSP004)**: {report.incomplete_responses}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Rule | Turn | Response ID | Severity | Detail |",
                "| --- | ---: | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            rid = f"`{i.response_id}`" if i.response_id else "-"
            lines.append(
                f"| `{i.rule_id}` | {i.turn_index} | {rid} | `{i.severity}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_responses_audit_cli(
    target: Path,
    *,
    allow_external_root: bool = True,
    max_chained_role_messages: int = 3,
    strict_incomplete: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run stateful /v1/responses chain lineage audit via CLI."""
    try:
        report = audit_responses_chain(
            target,
            allow_external_root=allow_external_root,
            max_chained_role_messages=max_chained_role_messages,
            strict_incomplete=strict_incomplete,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_responses_markdown(report)
    else:
        rendered = render_responses_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
