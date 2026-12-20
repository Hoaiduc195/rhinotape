"""Rhinotape CLI inspection."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from rhinotape._cli.common import _add_cassette_key, _cassette_stats, _validate_non_negative_float
from rhinotape._cli.diff import _cmd_diff
from rhinotape._cli.verification import _cmd_verify
from rhinotape.cassette import (
    Cassette,
    iter_cassette_files,
)
from rhinotape.models import CorruptCassetteError


def _cmd_inspect(
    path: Path,
    *,
    as_json: bool = False,
    show_bodies: bool = False,
    show_thinking: bool = False,
    interaction_index: int | None = None,
    graph: str | None = None,
    encryption_key: str | None = None,
) -> int:
    cassette = Cassette.load(path, encryption_key=encryption_key)
    stats = _cassette_stats(cassette)
    content_hash = cassette.content_hash()

    indexed = list(enumerate(cassette.interactions, start=1))
    if interaction_index is not None:
        if interaction_index < 1 or interaction_index > len(indexed):
            print(
                f"Error: --interaction {interaction_index} out of range "
                f"(cassette has {len(indexed)} interaction(s)).",
                file=sys.stderr,
            )
            return 1
        indexed = [indexed[interaction_index - 1]]

    if graph is not None:
        from rhinotape.graph import render_ascii_graph, render_mermaid_graph

        target_cassette = (
            cassette.slice(interaction_index - 1, interaction_index)
            if interaction_index is not None
            else cassette
        )
        if graph == "mermaid":
            print(render_mermaid_graph(target_cassette))
        else:
            print(render_ascii_graph(target_cassette))
        return 0

    if as_json:
        items: list[dict[str, Any]] = []
        for idx, inter in indexed:
            row: dict[str, Any] = {
                "index": idx,
                "method": inter.request.method,
                "url": inter.request.url,
                "status_code": inter.response.status_code,
                "latency_ms": (
                    round(inter.latency_ms, 2) if math.isfinite(inter.latency_ms) else None
                ),
                "provider": inter.llm.provider,
                "model": inter.llm.model,
                "is_stream": inter.llm.is_stream,
                "tokens": inter.llm.usage.total_tokens,
                "cached_input_tokens": inter.llm.usage.cached_input_tokens,
                "reasoning_tokens": inter.llm.usage.reasoning_tokens,
                "estimated_cost_usd": (
                    round(inter.llm.estimated_cost_usd, 8)
                    if math.isfinite(inter.llm.estimated_cost_usd)
                    else None
                ),
                "tools": [tc.name for tc in inter.llm.tool_calls],
            }
            if inter.llm.ttft_ms is not None and math.isfinite(inter.llm.ttft_ms):
                row["ttft_ms"] = round(inter.llm.ttft_ms, 2)
            if inter.llm.tokens_per_second is not None and math.isfinite(
                inter.llm.tokens_per_second
            ):
                row["tokens_per_second"] = round(inter.llm.tokens_per_second, 2)
            if show_thinking:
                row["text"] = inter.llm.text
                row["thinking"] = inter.llm.thinking
            if show_bodies:
                row["request_body"] = inter.request.body
                row["response_body"] = inter.response.body
                row["tool_calls"] = [tc.to_dict() for tc in inter.llm.tool_calls]
            items.append(row)
        payload = {
            **stats,
            "content_hash": content_hash,
            "interactions": items,
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    print(f"Cassette : {cassette.path}")
    print(f"Recorded : {cassette.recorded_at or 'unknown'}")
    print(f"Hash     : {content_hash[:12]}")
    print(f"Calls    : {stats['calls']}")
    print(f"Tokens   : {stats['total_tokens']}")
    print(f"Est. Cost: ${stats['estimated_cost_usd']:.6f}")
    if stats.get("avg_ttft_ms") is not None:
        print(f"Avg TTFT : {stats['avg_ttft_ms']:.1f}ms")
    if stats.get("avg_tokens_per_second") is not None:
        print(f"Avg Speed: {stats['avg_tokens_per_second']:.1f} tok/s")

    if indexed:
        print("\nInteractions:")
        for idx, inter in indexed:
            tools = ", ".join(tc.name for tc in inter.llm.tool_calls) or "-"
            model = inter.llm.model or "-"
            stream_tag = " [SSE]" if inter.llm.is_stream else ""
            perf_parts: list[str] = []
            if inter.llm.ttft_ms is not None and math.isfinite(inter.llm.ttft_ms):
                perf_parts.append(f"ttft={inter.llm.ttft_ms:.1f}ms")
            if inter.llm.tokens_per_second is not None and math.isfinite(
                inter.llm.tokens_per_second
            ):
                perf_parts.append(f"tps={inter.llm.tokens_per_second:.1f}tok/s")
            perf_suffix = (" " + " ".join(perf_parts)) if perf_parts else ""
            print(
                f"  [{idx}] {inter.request.method} {inter.request.url} -> "
                f"{inter.response.status_code}{stream_tag} ({inter.latency_ms:.1f}ms) | "
                f"provider={inter.llm.provider} model={model} "
                f"tokens={inter.llm.usage.total_tokens}{perf_suffix} "
                f"cost=${inter.llm.estimated_cost_usd:.6f} tools=[{tools}]"
            )
            if show_thinking:
                if inter.llm.thinking:
                    print(f"      thinking: {inter.llm.thinking}")
                if inter.llm.text:
                    print(f"      text    : {inter.llm.text}")
            if show_bodies:
                req_str = (
                    json.dumps(inter.request.body, ensure_ascii=False)
                    if isinstance(inter.request.body, (dict, list))
                    else str(inter.request.body)
                )
                resp_str = (
                    f"<stream: {len(inter.response.stream_chunks)} chunk(s)>"
                    if inter.response.stream_chunks is not None
                    else (
                        json.dumps(inter.response.body, ensure_ascii=False)
                        if isinstance(inter.response.body, (dict, list))
                        else str(inter.response.body)
                    )
                )
                print(f"      request : {req_str}")
                print(f"      response: {resp_str}")
    return 0


def _cmd_summary(
    directory: Path,
    *,
    as_json: bool = False,
    max_cost: float | None = None,
    max_tokens: int | None = None,
    group_by: str = "file",
    encryption_key: str | None = None,
) -> int:
    if err := _validate_non_negative_float("--max-cost", max_cost):
        print(err, file=sys.stderr)
        return 1
    if max_tokens is not None and max_tokens < 0:
        print("Error: --max-tokens must be >= 0.", file=sys.stderr)
        return 1
    if not directory.exists():
        print(f"Error: directory not found: {directory}", file=sys.stderr)
        return 1

    single_file = directory.is_file()
    base_directory = directory.parent if single_file else directory
    files = [directory] if single_file else iter_cassette_files(directory)
    if not files:
        if as_json:
            print(json.dumps({"files": [], "errors": [], "totals": {}}, indent=2))
        else:
            print(f"No .tape.json cassettes found in {directory}")
        return 0

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    grand_calls = 0
    grand_tokens = 0
    grand_cost = 0.0

    for file_path in files:
        rel = str(file_path.relative_to(base_directory))
        try:
            cassette = Cassette.load(file_path, encryption_key=encryption_key)
        except CorruptCassetteError as exc:
            errors.append({"path": rel, "error": str(exc)})
            if not as_json:
                print(f"Warning: skipping corrupt cassette {rel}: {exc}", file=sys.stderr)
            continue
        stats = _cassette_stats(cassette)
        stats["relative_path"] = rel
        rows.append(stats)
        grand_calls += int(stats["calls"])
        grand_tokens += int(stats["total_tokens"])
        grand_cost += float(stats["estimated_cost_usd"])

    budget_exceeded = False
    if max_tokens is not None and grand_tokens > max_tokens:
        budget_exceeded = True
        print(
            f"Budget exceeded: total tokens {grand_tokens} > --max-tokens {max_tokens}",
            file=sys.stderr,
        )
    if max_cost is not None and round(grand_cost, 8) > max_cost:
        budget_exceeded = True
        print(
            f"Budget exceeded: total cost ${grand_cost:.6f} > --max-cost ${max_cost:.6f}",
            file=sys.stderr,
        )

    if group_by == "dir":
        dir_buckets: dict[str, dict[str, Any]] = {}
        for row in rows:
            parent = Path(str(row["relative_path"])).parent.as_posix()
            b = dir_buckets.setdefault(
                parent,
                {
                    "directory": parent,
                    "files": 0,
                    "calls": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            b["files"] += 1
            b["calls"] += int(row["calls"])
            b["total_tokens"] += int(row["total_tokens"])
            b["estimated_cost_usd"] = round(
                float(b["estimated_cost_usd"]) + float(row["estimated_cost_usd"]), 8
            )
        grouped_rows = sorted(
            dir_buckets.values(),
            key=lambda r: (-float(r["estimated_cost_usd"]), str(r["directory"])),
        )
        if as_json:
            print(
                json.dumps(
                    {
                        "groups": grouped_rows,
                        "errors": errors,
                        "totals": {
                            "files": len(rows),
                            "calls": grand_calls,
                            "total_tokens": grand_tokens,
                            "estimated_cost_usd": round(grand_cost, 8),
                        },
                    },
                    indent=2,
                )
            )
            return 1 if (errors or budget_exceeded) else 0
        print(f"{'Directory':<42} {'Files':>5} {'Calls':>6} {'Tokens':>9} {'Est. Cost':>12}")
        print("-" * 79)
        for g in grouped_rows:
            dlabel = str(g["directory"])
            if len(dlabel) > 42:
                dlabel = "..." + dlabel[-39:]
            print(
                f"{dlabel:<42} {g['files']:>5} {g['calls']:>6} {g['total_tokens']:>9} "
                f"${g['estimated_cost_usd']:>11.6f}"
            )
        print("-" * 79)
        print(
            f"{f'TOTAL ({len(grouped_rows)} dirs)':<42} {len(rows):>5} {grand_calls:>6} "
            f"{grand_tokens:>9} ${grand_cost:>11.6f}"
        )
        return 1 if (errors or budget_exceeded) else 0

    if as_json:
        print(
            json.dumps(
                {
                    "files": rows,
                    "errors": errors,
                    "totals": {
                        "files": len(rows),
                        "calls": grand_calls,
                        "total_tokens": grand_tokens,
                        "estimated_cost_usd": round(grand_cost, 8),
                    },
                },
                indent=2,
            )
        )
        return 1 if (errors or budget_exceeded) else 0

    print(f"{'Cassette':<48} {'Calls':>6} {'Tokens':>9} {'Est. Cost':>12}")
    print("-" * 79)
    for row in rows:
        rel = str(row["relative_path"])
        if len(rel) > 48:
            rel = "..." + rel[-45:]
        print(
            f"{rel:<48} {row['calls']:>6} {row['total_tokens']:>9} "
            f"${row['estimated_cost_usd']:>11.6f}"
        )
    print("-" * 79)
    print(
        f"{f'TOTAL ({len(rows)} files)':<48} {grand_calls:>6} "
        f"{grand_tokens:>9} ${grand_cost:>11.6f}"
    )
    return 1 if (errors or budget_exceeded) else 0


def register(sub: Any) -> None:
    p_inspect = sub.add_parser("inspect", help="Inspect a single .tape.json(.gz) cassette.")
    _add_cassette_key(p_inspect)
    p_inspect.add_argument("path", type=Path, help="Path to the cassette file.")
    p_inspect.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_inspect.add_argument(
        "--show-bodies",
        action="store_true",
        help="Include request and response bodies in inspect output.",
    )
    p_inspect.add_argument(
        "--show-thinking",
        action="store_true",
        help="Include parsed LLM thinking and response text in inspect output.",
    )
    p_inspect.add_argument(
        "--interaction",
        type=int,
        default=None,
        dest="interaction_index",
        help="Inspect only the given 1-based interaction index.",
    )
    p_inspect.add_argument(
        "--graph",
        nargs="?",
        const="ascii",
        default=None,
        choices=["ascii", "mermaid"],
        help="Render an ASCII (default) or Mermaid call & tool trajectory graph.",
    )

    p_summary = sub.add_parser(
        "summary", help="Summarize a cassette file or all cassettes under a directory."
    )
    _add_cassette_key(p_summary)
    p_summary.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Cassette file or directory to scan (default: current directory).",
    )
    p_summary.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_summary.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="Fail with exit code 1 if total estimated USD cost exceeds this limit.",
    )
    p_summary.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Fail with exit code 1 if total tokens exceed this limit.",
    )
    p_summary.add_argument(
        "--group-by",
        choices=["file", "dir"],
        default="file",
        help="Group summary rows by file (default) or parent directory.",
    )

    p_verify = sub.add_parser(
        "verify",
        help="Validate .tape.json(.gz) cassette(s) for schema integrity and optional secret leaks.",
    )
    _add_cassette_key(p_verify)
    p_verify.add_argument(
        "targets",
        type=Path,
        nargs="*",
        default=[],
        help="Cassette file(s) or directory(ies) to validate (default: current directory).",
    )
    p_verify.add_argument(
        "--check-secrets",
        action="store_true",
        help="Scan cassettes for common unredacted API keys and bearer tokens.",
    )
    p_verify.add_argument(
        "--check-pii",
        action="store_true",
        help="Scan cassettes for unredacted PII (email, phone, SSN, credit card, IPv4, JWT).",
    )
    p_verify.add_argument(
        "--secret-pattern",
        action="append",
        default=[],
        dest="secret_patterns",
        help="Additional regex pattern to treat as a leaked secret (implies --check-secrets).",
    )
    p_verify.add_argument(
        "--max-age",
        default=None,
        help="Fail verification if cassette age exceeds this duration (e.g. '30d', '12h', '2w').",
    )
    p_verify.add_argument(
        "--warn-deprecated-models",
        action="store_true",
        help="Warn when cassettes reference known deprecated or retired LLM models.",
    )
    p_verify.add_argument(
        "--fail-on-deprecated-models",
        action="store_true",
        help="Fail verification when cassettes reference known deprecated or retired LLM models.",
    )
    p_verify.add_argument(
        "--verify-signatures",
        action="store_true",
        help="Verify HMAC-SHA256 cassette signatures using RHINOTAPE_SIGNING_KEY.",
    )
    p_verify.add_argument(
        "--signing-key",
        default=None,
        help=(
            "HMAC-SHA256 key to verify cassette signatures "
            "(implies --verify-signatures; or use RHINOTAPE_SIGNING_KEY)."
        ),
    )
    p_verify.add_argument(
        "--format",
        choices=["text", "json", "sarif"],
        default="text",
        dest="fmt",
        help="Output format: text (default), json, or sarif (OASIS SARIF v2.1.0).",
    )
    p_verify.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output file path for json/sarif verification report.",
    )
    p_verify.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_diff = sub.add_parser(
        "diff", help="Compare two .tape.json cassettes or two cassette directories."
    )
    _add_cassette_key(p_diff)
    p_diff.add_argument("before", type=Path, help="Baseline .tape.json file or directory.")
    p_diff.add_argument("after", type=Path, help="New .tape.json file or directory.")
    p_diff.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_diff.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Output GitHub-Flavored Markdown report (ideal for PR comments).",
    )
    p_diff.add_argument(
        "--max-cost-increase",
        type=float,
        default=None,
        help="Fail with exit code 1 if cost increases by more than this USD amount.",
    )
    p_diff.add_argument(
        "--max-cost-increase-pct",
        type=float,
        default=None,
        help="Fail with exit code 1 if cost increases by more than this percentage.",
    )
    p_diff.add_argument(
        "--fail-on-tool-change",
        action="store_true",
        help="Fail with exit code 1 if tool call sequences changed.",
    )
    p_diff.add_argument(
        "--show-text-diff",
        action="store_true",
        help="Include unified diff of parsed LLM response text (file vs file).",
    )


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "inspect":
        return _cmd_inspect(
            args.path,
            as_json=args.as_json,
            show_bodies=args.show_bodies,
            show_thinking=args.show_thinking,
            interaction_index=args.interaction_index,
            graph=args.graph,
            encryption_key=args.encryption_key,
        )
    if args.command == "summary":
        return _cmd_summary(
            args.directory,
            as_json=args.as_json,
            max_cost=args.max_cost,
            max_tokens=args.max_tokens,
            group_by=args.group_by,
            encryption_key=args.encryption_key,
        )
    if args.command == "verify":
        return _cmd_verify(
            args.targets,
            check_secrets=args.check_secrets,
            check_pii=args.check_pii,
            secret_patterns=args.secret_patterns,
            max_age=args.max_age,
            warn_deprecated_models=args.warn_deprecated_models,
            fail_on_deprecated_models=args.fail_on_deprecated_models,
            verify_signatures=args.verify_signatures,
            signing_key=args.signing_key,
            as_json=args.as_json,
            fmt=args.fmt,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "diff":
        return _cmd_diff(
            args.before,
            args.after,
            as_json=args.as_json,
            as_markdown=args.as_markdown,
            max_cost_increase=args.max_cost_increase,
            max_cost_increase_pct=args.max_cost_increase_pct,
            fail_on_tool_change=args.fail_on_tool_change,
            show_text_diff=args.show_text_diff,
            encryption_key=args.encryption_key,
        )
    return None
