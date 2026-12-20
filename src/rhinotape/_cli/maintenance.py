"""Rhinotape CLI maintenance."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from rhinotape._cli.common import _SAFE_NAME_RE, _cassette_stem, _get_header_ci
from rhinotape.cassette import (
    Cassette,
    _CanonicalJsonMemo,
    iter_cassette_files,
)
from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeError,
)
from rhinotape.parsers import parse_llm_interaction, redact_stream_chunks
from rhinotape.scrubbing import (
    compile_patterns,
    compile_sensitive_headers,
    fingerprint_request,
    redact_body,
    redact_text,
    resolve_pii_patterns,
    scrub_headers,
    scrub_url,
)


def _discover_test_names(tests_dir: Path) -> set[str]:
    """Discover pytest test names and explicit @pytest.mark.tape(name=...) targets via AST."""
    names: set[str] = set()

    def _add(raw: str) -> None:
        names.add(raw)
        sanitized = _SAFE_NAME_RE.sub("_", raw).strip("_")
        if sanitized:
            names.add(sanitized)

    def _extract_marker_names(decorators: list[ast.expr]) -> None:
        for dec in decorators:
            if not isinstance(dec, ast.Call):
                continue
            func = dec.func
            is_tape_marker = (isinstance(func, ast.Attribute) and func.attr == "tape") or (
                isinstance(func, ast.Name) and func.id == "tape"
            )
            if not is_tape_marker:
                continue
            for kw in dec.keywords:
                if (
                    kw.arg == "name"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ):
                    _add(kw.value.value)

    for py_file in sorted(tests_dir.rglob("*.py")):
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("test_"):
                    _add(node.name)
                _extract_marker_names(node.decorator_list)
            elif isinstance(node, ast.ClassDef):
                _extract_marker_names(node.decorator_list)
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if item.name.startswith("test_"):
                            _add(f"{node.name}__{item.name}")
                            _add(item.name)
                        _extract_marker_names(item.decorator_list)
    return names


def _is_cassette_referenced(stem: str, discovered_names: set[str]) -> bool:
    if stem in discovered_names:
        return True
    # The pytest plugin hashes sanitized names, including parameter IDs.
    # A plain suffix may instead be the name of a different, deleted test.
    base, _, digest = stem.rpartition("_")
    if not re.fullmatch(r"[0-9a-f]{8}", digest):
        return False
    return base in discovered_names or any(base.startswith(f"{name}_") for name in discovered_names)


def _cassette_timestamp(path: Path) -> datetime:
    try:
        cassette = Cassette.load(path)
        if cassette.recorded_at:
            raw = cassette.recorded_at
            if raw.endswith("Z"):
                raw = raw[:-1] + "+00:00"
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
    except (TapeError, ValueError):
        pass
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def _cmd_prune(
    directory: Path,
    *,
    tests_dir: Path | None = None,
    older_than_days: float | None = None,
    apply: bool = False,
    as_json: bool = False,
) -> int:
    """Find (and optionally delete with --apply) orphaned or stale cassettes."""
    if not directory.exists() or not directory.is_dir():
        print(f"Error: directory not found: {directory}", file=sys.stderr)
        return 1
    if tests_dir is None and older_than_days is None:
        print(
            "Error: specify at least one filter: --tests-dir and/or --older-than-days.",
            file=sys.stderr,
        )
        return 1
    if tests_dir is not None and (not tests_dir.exists() or not tests_dir.is_dir()):
        print(f"Error: tests directory not found: {tests_dir}", file=sys.stderr)
        return 1
    if older_than_days is not None and (not math.isfinite(older_than_days) or older_than_days < 0):
        print("Error: --older-than-days must be a finite number >= 0.", file=sys.stderr)
        return 1

    discovered = _discover_test_names(tests_dir) if tests_dir is not None else None
    cutoff: datetime | None = None
    if older_than_days is not None:
        try:
            cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        except OverflowError:
            print(
                f"Error: --older-than-days value {older_than_days} is out of range.",
                file=sys.stderr,
            )
            return 1

    resolved_root = directory.resolve()
    files = [
        p
        for p in iter_cassette_files(directory)
        if not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(resolved_root)
    ]
    candidates: list[dict[str, Any]] = []

    for file_path in files:
        reasons: list[str] = []
        if discovered is not None:
            if not _is_cassette_referenced(_cassette_stem(file_path), discovered):
                reasons.append("unreferenced")
            else:
                continue
        if cutoff is not None:
            ts = _cassette_timestamp(file_path)
            if ts < cutoff:
                reasons.append(f"older_than_{older_than_days:g}d")
            else:
                continue
        if reasons:
            candidates.append(
                {
                    "path": str(file_path),
                    "relative_path": str(file_path.relative_to(directory)),
                    "reasons": reasons,
                }
            )

    deleted_count = 0
    if apply:
        for item in candidates:
            target = Path(item["path"])
            target.unlink(missing_ok=True)
            deleted_count += 1
            # Clean up empty parent directories strictly inside `directory`
            parent = target.parent
            while parent != parent.parent:
                parent_resolved = parent.resolve()
                if parent_resolved == resolved_root or not parent_resolved.is_relative_to(
                    resolved_root
                ):
                    break
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent

    if as_json:
        print(
            json.dumps(
                {
                    "directory": str(directory),
                    "dry_run": not apply,
                    "scanned": len(files),
                    "candidates": candidates,
                    "deleted": deleted_count,
                },
                indent=2,
            )
        )
        return 0

    for item in candidates:
        action = "DELETED" if apply else "WOULD DELETE"
        print(f"{action}: {item['relative_path']} ({', '.join(item['reasons'])})")
    suffix = "" if apply else " (dry-run; pass --apply to delete)"
    print(f"Done: {len(candidates)}/{len(files)} cassette(s) matched{suffix}.")
    return 0


def _cmd_redact(
    target: Path,
    *,
    headers: list[str],
    query_params: list[str],
    fields: list[str],
    patterns: list[str],
    url_patterns: list[str] | None = None,
    pii: str | None = None,
    dry_run: bool = False,
) -> int:
    """Re-scrub one .tape.json file or all cassettes under a directory."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1

    try:
        pii_patterns = (
            resolve_pii_patterns([p.strip() for p in pii.split(",") if p.strip()]) if pii else ()
        )
        effective_patterns = (*compile_patterns(patterns), *pii_patterns)
        compiled_url_patterns = compile_patterns(url_patterns or ())
    except (ValueError, re.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    files = [target] if target.is_file() else iter_cassette_files(target)
    if not files:
        print(f"No .tape.json cassettes found in {target}")
        return 0

    compiled_headers = compile_sensitive_headers(headers)
    text_memo: dict[str, str] = {}
    updated = 0
    for file_path in files:
        cassette = Cassette.load(file_path)
        fp_memo = _CanonicalJsonMemo()
        new_interactions: list[Interaction] = []
        changed = False
        new_metadata = (
            redact_body(
                cassette.metadata,
                redact_fields=fields,
                redact_patterns=effective_patterns,
                _memo=text_memo,
            )
            if cassette.metadata
            else cassette.metadata
        )
        if new_metadata != cassette.metadata:
            changed = True
        for inter in cassette.interactions:
            new_url = scrub_url(
                inter.request.url,
                extra_sensitive=query_params,
                redact_url_patterns=compiled_url_patterns,
            )
            new_req_headers = scrub_headers(inter.request.headers, compiled=compiled_headers)
            new_req_body = (
                redact_body(
                    inter.request.body,
                    redact_fields=fields,
                    redact_patterns=effective_patterns,
                    _memo=text_memo,
                )
                if inter.request.body_encoding not in {"base64", "empty"}
                else inter.request.body
            )
            if new_url != inter.request.url or new_req_body != inter.request.body:
                new_fp = fingerprint_request(
                    inter.request.method,
                    new_url,
                    new_req_body,
                    headers=new_req_headers,
                    _body_memo=fp_memo,
                )
            else:
                new_fp = inter.request.fingerprint
            new_req = RecordedRequest(
                method=inter.request.method,
                url=new_url,
                headers=new_req_headers,
                body=new_req_body,
                fingerprint=new_fp,
                body_encoding=inter.request.body_encoding,
            )

            new_resp_headers = scrub_headers(inter.response.headers, compiled=compiled_headers)
            new_resp_body = (
                redact_body(
                    inter.response.body,
                    redact_fields=fields,
                    redact_patterns=effective_patterns,
                    _memo=text_memo,
                )
                if inter.response.body_encoding not in {"base64", "empty"}
                else inter.response.body
            )
            if inter.response.stream_chunks is not None and effective_patterns:
                new_chunks: tuple[str, ...] | None = tuple(
                    redact_stream_chunks(inter.response.stream_chunks, effective_patterns)
                )
            else:
                new_chunks = inter.response.stream_chunks
            new_resp = RecordedResponse(
                status_code=inter.response.status_code,
                headers=new_resp_headers,
                body=new_resp_body,
                body_encoding=inter.response.body_encoding,
                stream_chunks=new_chunks,
                chunk_delays_ms=inter.response.chunk_delays_ms,
            )
            if new_resp != inter.response:
                reparsed = parse_llm_interaction(
                    url=new_req.url,
                    request_body=new_req.body,
                    response_body=new_resp.body,
                    stream_chunks=new_resp.stream_chunks,
                    content_type=_get_header_ci(new_resp.headers, "content-type", ""),
                )
                base_text = reparsed.text if reparsed.provider != "unknown" else inter.llm.text
                base_thinking = (
                    reparsed.thinking if reparsed.provider != "unknown" else inter.llm.thinking
                )
                base_calls = (
                    reparsed.tool_calls if reparsed.provider != "unknown" else inter.llm.tool_calls
                )
            else:
                base_text = inter.llm.text
                base_thinking = inter.llm.thinking
                base_calls = inter.llm.tool_calls

            new_llm_text = (
                redact_text(base_text, effective_patterns, _memo=text_memo)
                if effective_patterns
                else base_text
            )
            new_llm_thinking = (
                redact_text(base_thinking, effective_patterns, _memo=text_memo)
                if effective_patterns
                else base_thinking
            )
            new_tool_calls = tuple(
                replace(
                    tc,
                    arguments=redact_body(
                        tc.arguments,
                        redact_fields=fields,
                        redact_patterns=effective_patterns,
                        _memo=text_memo,
                    ),
                )
                for tc in base_calls
            )
            new_llm = LLMCallSummary(
                provider=inter.llm.provider,
                model=inter.llm.model,
                usage=inter.llm.usage,
                estimated_cost_usd=inter.llm.estimated_cost_usd,
                tool_calls=new_tool_calls,
                text=new_llm_text,
                thinking=new_llm_thinking,
                is_stream=inter.llm.is_stream,
                ttft_ms=inter.llm.ttft_ms,
                tokens_per_second=inter.llm.tokens_per_second,
            )
            new_inter = Interaction(
                request=new_req,
                response=new_resp,
                latency_ms=inter.latency_ms,
                llm=new_llm,
            )
            if new_inter != inter:
                changed = True
            new_interactions.append(new_inter)

        if changed:
            updated += 1
            if not dry_run:
                cassette.interactions = new_interactions
                if isinstance(new_metadata, dict):
                    cassette.metadata = new_metadata
                cassette.save()
            action = "WOULD UPDATE" if dry_run else "REDACTED"
            print(f"{action}: {file_path}")

    suffix = " (dry-run)" if dry_run else ""
    print(f"Done: {updated}/{len(files)} cassette(s) updated{suffix}.")
    return 0


def register(sub: Any) -> None:
    p_prune = sub.add_parser(
        "prune",
        help="Find (or delete with --apply) orphaned or stale .tape.json cassettes.",
    )
    p_prune.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Cassette directory to scan (default: current directory).",
    )
    p_prune.add_argument(
        "--tests-dir",
        type=Path,
        default=None,
        help="Test directory to scan for referenced pytest test names.",
    )
    p_prune.add_argument(
        "--older-than-days",
        type=float,
        default=None,
        help="Match cassettes older than this many days (ANDed with --tests-dir if both given).",
    )
    p_prune.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete matched cassettes (default is dry-run).",
    )
    p_prune.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_redact = sub.add_parser(
        "redact", help="Re-scrub secrets/PII in existing .tape.json cassettes."
    )
    p_redact.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Cassette file or directory to redact (default: current directory).",
    )
    p_redact.add_argument(
        "--header",
        action="append",
        default=[],
        dest="headers",
        help="Extra sensitive header name to redact (repeatable).",
    )
    p_redact.add_argument(
        "--query-param",
        action="append",
        default=[],
        dest="query_params",
        help="Extra sensitive query parameter name to redact (repeatable).",
    )
    p_redact.add_argument(
        "--field",
        action="append",
        default=[],
        dest="fields",
        help="JSON dot-path field to redact in request/response bodies (repeatable).",
    )
    p_redact.add_argument(
        "--pattern",
        action="append",
        default=[],
        dest="patterns",
        help="Regex pattern to redact in bodies and stream chunks (repeatable).",
    )
    p_redact.add_argument(
        "--url-pattern",
        action="append",
        default=[],
        dest="url_patterns",
        help="Regex pattern to redact in request URL paths (repeatable).",
    )
    p_redact.add_argument(
        "--pii",
        nargs="?",
        const="all",
        default=None,
        help=(
            "Redact built-in PII presets (omit value for all, or comma-separated: "
            "email,phone,ssn,credit_card,ipv4,jwt), and/or 'secrets' for the built-in "
            "API key and token patterns (or one of them, e.g. openai_key,github_token)."
        ),
    )
    p_redact.add_argument(
        "--dry-run",
        action="store_true",
        help="Report cassettes that would change without modifying files.",
    )


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "prune":
        return _cmd_prune(
            args.directory,
            tests_dir=args.tests_dir,
            older_than_days=args.older_than_days,
            apply=args.apply,
            as_json=args.as_json,
        )
    if args.command == "redact":
        return _cmd_redact(
            args.target,
            headers=args.headers,
            query_params=args.query_params,
            fields=args.fields,
            patterns=args.patterns,
            url_patterns=args.url_patterns,
            pii=args.pii,
            dry_run=args.dry_run,
        )
    return None
