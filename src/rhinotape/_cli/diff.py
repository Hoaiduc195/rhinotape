"""Rhinotape CLI diff."""

from __future__ import annotations

import difflib
import json
import math
import sys
from pathlib import Path
from typing import Any

from rhinotape._cli.common import _cassette_stats, _validate_non_negative_float
from rhinotape.cassette import (
    Cassette,
    iter_cassette_files,
)


def _check_diff_gates(
    *,
    before_cost: float,
    delta_cost: float,
    tools_changed: bool,
    max_cost_increase: float | None,
    max_cost_increase_pct: float | None,
    fail_on_tool_change: bool,
) -> list[str]:
    violations: list[str] = []
    rounded_before = round(before_cost, 8)
    rounded_delta = round(delta_cost, 8)
    if max_cost_increase is not None and rounded_delta > max_cost_increase:
        violations.append(
            f"Cost increased by ${rounded_delta:+.6f} > "
            f"--max-cost-increase ${max_cost_increase:.6f}"
        )
    if max_cost_increase_pct is not None and rounded_delta > 0:
        if rounded_before <= 0:
            pct_increase = math.inf
            exceeds = True
        else:
            pct_increase = (rounded_delta / rounded_before) * 100.0
            exceeds = round(pct_increase, 8) > max_cost_increase_pct
        if exceeds:
            pct_str = "inf%" if math.isinf(pct_increase) else f"{pct_increase:.2f}%"
            violations.append(
                f"Cost increased by {pct_str} > "
                f"--max-cost-increase-pct {max_cost_increase_pct:.2f}%"
            )
    if fail_on_tool_change and tools_changed:
        violations.append("Tool call sequence changed (--fail-on-tool-change)")
    return violations


def _cmd_diff(
    path_a: Path,
    path_b: Path,
    *,
    as_json: bool = False,
    as_markdown: bool = False,
    max_cost_increase: float | None = None,
    max_cost_increase_pct: float | None = None,
    fail_on_tool_change: bool = False,
    show_text_diff: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Compare calls, tokens, cached tokens, cost, latency, and tools between cassettes or dirs."""
    if err := _validate_non_negative_float("--max-cost-increase", max_cost_increase):
        print(err, file=sys.stderr)
        return 1
    if err := _validate_non_negative_float("--max-cost-increase-pct", max_cost_increase_pct):
        print(err, file=sys.stderr)
        return 1
    if not path_a.exists():
        print(f"Error: path not found: {path_a}", file=sys.stderr)
        return 1
    if not path_b.exists():
        print(f"Error: path not found: {path_b}", file=sys.stderr)
        return 1
    if path_a.is_dir() != path_b.is_dir():
        print(
            "Error: both diff arguments must be files or both must be directories.",
            file=sys.stderr,
        )
        return 1

    if path_a.is_dir() and path_b.is_dir():
        return _cmd_diff_dirs(
            path_a,
            path_b,
            as_json=as_json,
            as_markdown=as_markdown,
            max_cost_increase=max_cost_increase,
            max_cost_increase_pct=max_cost_increase_pct,
            fail_on_tool_change=fail_on_tool_change,
            encryption_key=encryption_key,
        )

    cass_a = Cassette.load(path_a, encryption_key=encryption_key)
    cass_b = Cassette.load(path_b, encryption_key=encryption_key)
    stats_a = _cassette_stats(cass_a)
    stats_b = _cassette_stats(cass_b)
    text_diff_lines: list[str] = []
    if show_text_diff:
        a_lines = [
            line
            for idx, i in enumerate(cass_a.interactions, start=1)
            for line in [f"--- interaction[{idx}] ---", *i.llm.text.splitlines()]
        ]
        b_lines = [
            line
            for idx, i in enumerate(cass_b.interactions, start=1)
            for line in [f"--- interaction[{idx}] ---", *i.llm.text.splitlines()]
        ]
        text_diff_lines = list(
            difflib.unified_diff(
                a_lines,
                b_lines,
                fromfile=str(path_a),
                tofile=str(path_b),
                lineterm="",
            )
        )

    delta_calls = int(stats_b["calls"]) - int(stats_a["calls"])
    delta_tokens = int(stats_b["total_tokens"]) - int(stats_a["total_tokens"])
    delta_cached = int(stats_b["cached_input_tokens"]) - int(stats_a["cached_input_tokens"])
    delta_cost = round(
        float(stats_b["estimated_cost_usd"]) - float(stats_a["estimated_cost_usd"]), 8
    )
    delta_latency = round(float(stats_b["latency_ms"]) - float(stats_a["latency_ms"]), 2)
    tools_changed = stats_a["tools"] != stats_b["tools"]

    violations = _check_diff_gates(
        before_cost=float(stats_a["estimated_cost_usd"]),
        delta_cost=delta_cost,
        tools_changed=tools_changed,
        max_cost_increase=max_cost_increase,
        max_cost_increase_pct=max_cost_increase_pct,
        fail_on_tool_change=fail_on_tool_change,
    )
    for msg in violations:
        print(f"Regression gate failed: {msg}", file=sys.stderr)

    if as_json:
        payload: dict[str, Any] = {
            "before": stats_a,
            "after": stats_b,
            "delta": {
                "calls": delta_calls,
                "total_tokens": delta_tokens,
                "cached_input_tokens": delta_cached,
                "estimated_cost_usd": delta_cost,
                "latency_ms": delta_latency,
                "tools_changed": tools_changed,
            },
            "violations": violations,
        }
        if show_text_diff:
            payload["text_diff"] = text_diff_lines
        print(json.dumps(payload, indent=2))
        return 1 if violations else 0

    if as_markdown:
        status_label = "FAILED" if violations else "PASS"
        lines = [
            f"### rhinotape Diff (`{path_a.name}` -> `{path_b.name}`) — {status_label}",
            "",
            "| Metric | Before | After | Delta |",
            "| :--- | ---: | ---: | ---: |",
            f"| Calls | {stats_a['calls']} | {stats_b['calls']} | {delta_calls:+d} |",
            (
                f"| Total Tokens | {stats_a['total_tokens']} | "
                f"{stats_b['total_tokens']} | {delta_tokens:+d} |"
            ),
            (
                f"| Cached Tokens | {stats_a['cached_input_tokens']} | "
                f"{stats_b['cached_input_tokens']} | {delta_cached:+d} |"
            ),
            (
                f"| Est. Cost (USD) | ${stats_a['estimated_cost_usd']:.6f} | "
                f"${stats_b['estimated_cost_usd']:.6f} | ${delta_cost:+.6f} |"
            ),
            (
                f"| Latency | {stats_a['latency_ms']:.1f}ms | "
                f"{stats_b['latency_ms']:.1f}ms | {delta_latency:+.1f}ms |"
            ),
            (
                f"| Tools | `{stats_a['tools']}` | `{stats_b['tools']}` | "
                f"{'changed' if tools_changed else 'same'} |"
            ),
        ]
        if violations:
            lines.append("")
            lines.append("> **Regression gate failed:**")
            for msg in violations:
                lines.append(f"> - {msg}")
        if show_text_diff:
            lines.append("")
            if text_diff_lines:
                lines.append("<details>")
                lines.append("<summary>Response Text Diff</summary>")
                lines.append("")
                lines.append("```diff")
                lines.extend(text_diff_lines)
                lines.append("```")
                lines.append("</details>")
            else:
                lines.append("_Response Text Diff: identical_")
        print("\n".join(lines))
        return 1 if violations else 0

    print(f"Comparing {path_a} -> {path_b}")
    print(f"  Calls    : {stats_a['calls']} -> {stats_b['calls']} ({delta_calls:+d})")
    print(
        f"  Tokens   : {stats_a['total_tokens']} -> {stats_b['total_tokens']} ({delta_tokens:+d})"
    )
    print(
        f"  Cached   : {stats_a['cached_input_tokens']} -> "
        f"{stats_b['cached_input_tokens']} ({delta_cached:+d})"
    )
    print(
        f"  Est. Cost: ${stats_a['estimated_cost_usd']:.6f} -> "
        f"${stats_b['estimated_cost_usd']:.6f} (${delta_cost:+.6f})"
    )
    print(
        f"  Latency  : {stats_a['latency_ms']:.1f}ms -> "
        f"{stats_b['latency_ms']:.1f}ms ({delta_latency:+.1f}ms)"
    )
    print(f"  Tools    : {stats_a['tools']} -> {stats_b['tools']}")
    if show_text_diff:
        if text_diff_lines:
            print("\nResponse Text Diff:")
            for line in text_diff_lines:
                print(line)
        else:
            print("\nResponse Text Diff: (identical)")
    return 1 if violations else 0


def _cmd_diff_dirs(
    dir_a: Path,
    dir_b: Path,
    *,
    as_json: bool = False,
    as_markdown: bool = False,
    max_cost_increase: float | None = None,
    max_cost_increase_pct: float | None = None,
    fail_on_tool_change: bool = False,
    encryption_key: str | None = None,
) -> int:
    map_a = {str(p.relative_to(dir_a)): p for p in iter_cassette_files(dir_a)}
    map_b = {str(p.relative_to(dir_b)): p for p in iter_cassette_files(dir_b)}
    all_keys = sorted(set(map_a) | set(map_b))

    added: list[str] = []
    removed: list[str] = []
    changed: list[dict[str, Any]] = []
    unchanged = 0

    before_calls = before_tokens = before_cached = 0
    after_calls = after_tokens = after_cached = 0
    before_cost = after_cost = 0.0
    before_latency = after_latency = 0.0
    any_tools_changed = False

    for key in all_keys:
        if key not in map_a:
            added.append(key)
            sb = _cassette_stats(Cassette.load(map_b[key], encryption_key=encryption_key))
            after_calls += int(sb["calls"])
            after_tokens += int(sb["total_tokens"])
            after_cached += int(sb["cached_input_tokens"])
            after_cost += float(sb["estimated_cost_usd"])
            after_latency += float(sb["latency_ms"])
            if sb["tools"]:
                any_tools_changed = True
            continue
        if key not in map_b:
            removed.append(key)
            sa = _cassette_stats(Cassette.load(map_a[key], encryption_key=encryption_key))
            before_calls += int(sa["calls"])
            before_tokens += int(sa["total_tokens"])
            before_cached += int(sa["cached_input_tokens"])
            before_cost += float(sa["estimated_cost_usd"])
            before_latency += float(sa["latency_ms"])
            if sa["tools"]:
                any_tools_changed = True
            continue

        sa = _cassette_stats(Cassette.load(map_a[key], encryption_key=encryption_key))
        sb = _cassette_stats(Cassette.load(map_b[key], encryption_key=encryption_key))
        before_calls += int(sa["calls"])
        before_tokens += int(sa["total_tokens"])
        before_cached += int(sa["cached_input_tokens"])
        before_cost += float(sa["estimated_cost_usd"])
        before_latency += float(sa["latency_ms"])
        after_calls += int(sb["calls"])
        after_tokens += int(sb["total_tokens"])
        after_cached += int(sb["cached_input_tokens"])
        after_cost += float(sb["estimated_cost_usd"])
        after_latency += float(sb["latency_ms"])

        d_calls = int(sb["calls"]) - int(sa["calls"])
        d_tokens = int(sb["total_tokens"]) - int(sa["total_tokens"])
        d_cached = int(sb["cached_input_tokens"]) - int(sa["cached_input_tokens"])
        d_cost = round(float(sb["estimated_cost_usd"]) - float(sa["estimated_cost_usd"]), 8)
        d_latency = round(float(sb["latency_ms"]) - float(sa["latency_ms"]), 2)
        t_changed = sa["tools"] != sb["tools"]
        if t_changed:
            any_tools_changed = True

        if d_calls or d_tokens or d_cached or d_cost or t_changed:
            changed.append(
                {
                    "relative_path": key,
                    "delta": {
                        "calls": d_calls,
                        "total_tokens": d_tokens,
                        "cached_input_tokens": d_cached,
                        "estimated_cost_usd": d_cost,
                        "latency_ms": d_latency,
                        "tools_changed": t_changed,
                    },
                }
            )
        else:
            unchanged += 1

    delta_cost = round(after_cost - before_cost, 8)
    delta_latency = round(after_latency - before_latency, 2)
    violations = _check_diff_gates(
        before_cost=before_cost,
        delta_cost=delta_cost,
        tools_changed=any_tools_changed,
        max_cost_increase=max_cost_increase,
        max_cost_increase_pct=max_cost_increase_pct,
        fail_on_tool_change=fail_on_tool_change,
    )
    for msg in violations:
        print(f"Regression gate failed: {msg}", file=sys.stderr)

    payload = {
        "before_dir": str(dir_a),
        "after_dir": str(dir_b),
        "added": added,
        "removed": removed,
        "changed": changed,
        "unchanged_count": unchanged,
        "delta": {
            "calls": after_calls - before_calls,
            "total_tokens": after_tokens - before_tokens,
            "cached_input_tokens": after_cached - before_cached,
            "estimated_cost_usd": delta_cost,
            "latency_ms": delta_latency,
            "tools_changed": any_tools_changed,
        },
        "violations": violations,
    }
    if as_json:
        print(json.dumps(payload, indent=2))
        return 1 if violations else 0

    if as_markdown:
        status_label = "FAILED" if violations else "PASS"
        lines = [
            f"### rhinotape Directory Diff (`{dir_a}` -> `{dir_b}`) — {status_label}",
            "",
            (
                f"Files: **+{len(added)}** added · **-{len(removed)}** removed · "
                f"**~{len(changed)}** changed · **={unchanged}** unchanged"
            ),
            "",
            "| Metric | Before | After | Delta |",
            "| :--- | ---: | ---: | ---: |",
            f"| Calls | {before_calls} | {after_calls} | {after_calls - before_calls:+d} |",
            (
                f"| Total Tokens | {before_tokens} | {after_tokens} | "
                f"{after_tokens - before_tokens:+d} |"
            ),
            (
                f"| Cached Tokens | {before_cached} | {after_cached} | "
                f"{after_cached - before_cached:+d} |"
            ),
            f"| Est. Cost (USD) | ${before_cost:.6f} | ${after_cost:.6f} | ${delta_cost:+.6f} |",
            (
                f"| Latency | {before_latency:.1f}ms | {after_latency:.1f}ms | "
                f"{delta_latency:+.1f}ms |"
            ),
        ]
        if changed:
            lines.extend(
                [
                    "",
                    "| Changed Cassette | Calls Δ | Tokens Δ | Cost Δ | Tools |",
                    "| :--- | ---: | ---: | ---: | :---: |",
                ]
            )
            for item in changed:
                d = item["delta"]
                lines.append(
                    f"| `{item['relative_path']}` | {d['calls']:+d} | "
                    f"{d['total_tokens']:+d} | ${d['estimated_cost_usd']:+.6f} | "
                    f"{'changed' if d['tools_changed'] else 'same'} |"
                )
        if added:
            lines.append("")
            lines.append("**Added:** " + ", ".join(f"`{p}`" for p in added))
        if removed:
            lines.append("")
            lines.append("**Removed:** " + ", ".join(f"`{p}`" for p in removed))
        if violations:
            lines.append("")
            lines.append("> **Regression gate failed:**")
            for msg in violations:
                lines.append(f"> - {msg}")
        print("\n".join(lines))
        return 1 if violations else 0

    print(f"Comparing directories {dir_a} -> {dir_b}")
    print(
        f"  Files    : +{len(added)} added, -{len(removed)} removed, "
        f"~{len(changed)} changed, ={unchanged} unchanged"
    )
    print(f"  Calls    : {before_calls} -> {after_calls} ({after_calls - before_calls:+d})")
    print(f"  Tokens   : {before_tokens} -> {after_tokens} ({after_tokens - before_tokens:+d})")
    print(f"  Est. Cost: ${before_cost:.6f} -> ${after_cost:.6f} (${delta_cost:+.6f})")
    for item in changed:
        d = item["delta"]
        tool_tag = " [tools changed]" if d["tools_changed"] else ""
        print(
            f"  ~ {item['relative_path']}: calls {d['calls']:+d}, "
            f"tokens {d['total_tokens']:+d}, cost ${d['estimated_cost_usd']:+.6f}{tool_tag}"
        )
    return 1 if violations else 0
