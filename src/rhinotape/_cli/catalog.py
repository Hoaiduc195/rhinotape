"""Rhinotape CLI catalog."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from rhinotape._cli.common import _add_cassette_key, _cassette_stem, _write_text_atomic
from rhinotape.cassette import (
    MERGE_CONFLICT_STRATEGIES,
    MERGE_DUPLICATE_STRATEGIES,
    MERGE_SORT_KEYS,
    Cassette,
    _unsigned_metadata,
    cassette_json_schema,
    iter_cassette_files,
)
from rhinotape.models import CorruptCassetteError
from rhinotape.pricing import estimate_cache_savings_usd


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def _cmd_stats(target: Path, *, as_json: bool = False, encryption_key: str | None = None) -> int:
    """Aggregate LLM usage, cache hit rate, cost, and avg/p95 latency grouped by provider/model."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1

    files = [target] if target.is_file() else iter_cassette_files(target)
    if not files:
        if as_json:
            print(json.dumps({"models": [], "errors": [], "totals": {}}, indent=2))
        else:
            print(f"No .tape.json cassettes found in {target}")
        return 0

    buckets: dict[tuple[str, str], dict[str, Any]] = {}
    errors: list[dict[str, str]] = []
    all_latencies: list[float] = []
    all_ttfts: list[float] = []
    all_tps: list[float] = []

    for file_path in files:
        try:
            cassette = Cassette.load(file_path, encryption_key=encryption_key)
        except CorruptCassetteError as exc:
            errors.append({"path": str(file_path), "error": str(exc)})
            if not as_json:
                print(f"Warning: skipping corrupt cassette {file_path}: {exc}", file=sys.stderr)
            continue
        for inter in cassette.interactions:
            key = (inter.llm.provider, inter.llm.model or "<unknown>")
            b = buckets.setdefault(
                key,
                {
                    "provider": key[0],
                    "model": key[1],
                    "calls": 0,
                    "input_tokens": 0,
                    "cached_input_tokens": 0,
                    "output_tokens": 0,
                    "reasoning_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "cache_savings_usd": 0.0,
                    "latencies": [],
                    "ttfts": [],
                    "tps_vals": [],
                },
            )
            b["calls"] += 1
            b["input_tokens"] += inter.llm.usage.input_tokens
            b["cached_input_tokens"] += inter.llm.usage.cached_input_tokens
            b["output_tokens"] += inter.llm.usage.output_tokens
            b["reasoning_tokens"] += inter.llm.usage.reasoning_tokens
            b["total_tokens"] += inter.llm.usage.total_tokens
            if math.isfinite(inter.llm.estimated_cost_usd):
                b["estimated_cost_usd"] += inter.llm.estimated_cost_usd
            b["cache_savings_usd"] += estimate_cache_savings_usd(
                inter.llm.model,
                inter.llm.usage.input_tokens,
                inter.llm.usage.output_tokens,
                cached_input_tokens=inter.llm.usage.cached_input_tokens,
                cache_creation_tokens=inter.llm.usage.cache_creation_tokens,
            )
            if math.isfinite(inter.latency_ms):
                b["latencies"].append(inter.latency_ms)
                all_latencies.append(inter.latency_ms)
            if inter.llm.ttft_ms is not None and math.isfinite(inter.llm.ttft_ms):
                b["ttfts"].append(inter.llm.ttft_ms)
                all_ttfts.append(inter.llm.ttft_ms)
            if inter.llm.tokens_per_second is not None and math.isfinite(
                inter.llm.tokens_per_second
            ):
                b["tps_vals"].append(inter.llm.tokens_per_second)
                all_tps.append(inter.llm.tokens_per_second)

    rows: list[dict[str, Any]] = []
    for b in buckets.values():
        lats: list[float] = b["latencies"]
        ttfts: list[float] = b["ttfts"]
        tps_vals: list[float] = b["tps_vals"]
        inp = int(b["input_tokens"])
        cached = int(b["cached_input_tokens"])
        cache_pct = round((cached / inp) * 100.0, 1) if inp > 0 else 0.0
        rows.append(
            {
                "provider": b["provider"],
                "model": b["model"],
                "calls": b["calls"],
                "input_tokens": inp,
                "cached_input_tokens": cached,
                "cache_hit_pct": cache_pct,
                "output_tokens": b["output_tokens"],
                "reasoning_tokens": b["reasoning_tokens"],
                "total_tokens": b["total_tokens"],
                "estimated_cost_usd": round(float(b["estimated_cost_usd"]), 8),
                "cache_savings_usd": round(float(b["cache_savings_usd"]), 8),
                "avg_latency_ms": round(sum(lats) / len(lats), 2) if lats else 0.0,
                "p95_latency_ms": round(_percentile(lats, 95.0), 2),
                "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else None,
                "avg_tokens_per_second": (
                    round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else None
                ),
            }
        )
    rows.sort(key=lambda r: (-float(r["estimated_cost_usd"]), -int(r["calls"]), str(r["model"])))

    total_calls = sum(int(r["calls"]) for r in rows)
    total_input = sum(int(r["input_tokens"]) for r in rows)
    total_cached = sum(int(r["cached_input_tokens"]) for r in rows)
    total_tokens = sum(int(r["total_tokens"]) for r in rows)
    total_reasoning = sum(int(r["reasoning_tokens"]) for r in rows)
    total_cost = round(sum(float(r["estimated_cost_usd"]) for r in rows), 8)
    total_cache_savings = round(sum(float(r["cache_savings_usd"]) for r in rows), 8)
    totals = {
        "files": len(files) - len(errors),
        "calls": total_calls,
        "input_tokens": total_input,
        "cached_input_tokens": total_cached,
        "cache_hit_pct": round((total_cached / total_input) * 100.0, 1) if total_input > 0 else 0.0,
        "reasoning_tokens": total_reasoning,
        "total_tokens": total_tokens,
        "estimated_cost_usd": total_cost,
        "cache_savings_usd": total_cache_savings,
        "avg_latency_ms": (
            round(sum(all_latencies) / len(all_latencies), 2) if all_latencies else 0.0
        ),
        "p95_latency_ms": round(_percentile(all_latencies, 95.0), 2),
        "avg_ttft_ms": round(sum(all_ttfts) / len(all_ttfts), 2) if all_ttfts else None,
        "avg_tokens_per_second": round(sum(all_tps) / len(all_tps), 2) if all_tps else None,
    }

    if as_json:
        print(
            json.dumps(
                {"models": rows, "errors": errors, "totals": totals},
                indent=2,
                allow_nan=False,
            )
        )
        return 1 if errors else 0

    show_perf = bool(all_ttfts or all_tps)
    perf_hdr = f" {'TTFT ms':>8} {'Tok/s':>7}" if show_perf else ""
    sep_len = 108 if show_perf else 91
    print(
        f"{'Provider':<11} {'Model':<26} {'Calls':>5} {'Tokens':>9} "
        f"{'Cache%':>6} {'Cost':>11} {'Avg ms':>8} {'p95 ms':>8}{perf_hdr}"
    )
    print("-" * sep_len)
    for r in rows:
        model_label = str(r["model"])
        if len(model_label) > 26:
            model_label = model_label[:23] + "..."
        perf_cols = ""
        if show_perf:
            ttft_s = f"{r['avg_ttft_ms']:>8.1f}" if r["avg_ttft_ms"] is not None else f"{'-':>8}"
            tps_s = (
                f"{r['avg_tokens_per_second']:>7.1f}"
                if r["avg_tokens_per_second"] is not None
                else f"{'-':>7}"
            )
            perf_cols = f" {ttft_s} {tps_s}"
        print(
            f"{r['provider']:<11} {model_label:<26} {r['calls']:>5} {r['total_tokens']:>9} "
            f"{r['cache_hit_pct']:>5.1f}% ${r['estimated_cost_usd']:>10.6f} "
            f"{r['avg_latency_ms']:>8.1f} {r['p95_latency_ms']:>8.1f}{perf_cols}"
        )
    print("-" * sep_len)
    tot_perf_cols = ""
    if show_perf:
        tot_ttft_s = (
            f"{totals['avg_ttft_ms']:>8.1f}" if totals["avg_ttft_ms"] is not None else f"{'-':>8}"
        )
        tot_tps_s = (
            f"{totals['avg_tokens_per_second']:>7.1f}"
            if totals["avg_tokens_per_second"] is not None
            else f"{'-':>7}"
        )
        tot_perf_cols = f" {tot_ttft_s} {tot_tps_s}"
    print(
        f"{'TOTAL':<38} {total_calls:>5} {total_tokens:>9} "
        f"{totals['cache_hit_pct']:>5.1f}% ${total_cost:>10.6f} "
        f"{totals['avg_latency_ms']:>8.1f} {totals['p95_latency_ms']:>8.1f}{tot_perf_cols}"
    )
    if total_cache_savings:
        print(f"Estimated cache savings: ${total_cache_savings:.6f}")
    return 1 if errors else 0


def _cmd_schema(*, output: Path | None = None) -> int:
    """Output the Draft 2020-12 JSON Schema for .tape.json cassettes."""
    rendered = json.dumps(cassette_json_schema(), indent=2, ensure_ascii=False) + "\n"
    if output is not None:
        _write_text_atomic(output, rendered)
        print(f"Wrote JSON Schema to {output}.")
    else:
        sys.stdout.write(rendered)
    return 0


def _is_gzip_file(path: Path) -> bool:
    if path.suffix.lower() == ".gz":
        return True
    try:
        with path.open("rb") as f:
            return f.read(2) == b"\x1f\x8b"
    except OSError:
        return False


def _cmd_merge(
    sources: list[Path],
    *,
    output: Path | None = None,
    deduplicate: bool = False,
    on_duplicate: str | None = None,
    sort_by: str | None = None,
    git_driver: bool = False,
    on_conflict: str | None = None,
) -> int:
    """Merge multiple cassette files or directories, or run 3-way Git merge driver."""
    if git_driver:
        if output is not None:
            print(
                "Error: -o/--output cannot be combined with --git-driver "
                "(writes in-place to <ours>).",
                file=sys.stderr,
            )
            return 1
        if deduplicate or on_duplicate is not None or sort_by is not None:
            print(
                "Error: --deduplicate, --on-duplicate, and --sort-by "
                "cannot be combined with --git-driver.",
                file=sys.stderr,
            )
            return 1
        if len(sources) != 3:
            print(
                "Error: --git-driver requires exactly 3 arguments: <base> <ours> <theirs>.",
                file=sys.stderr,
            )
            return 1
        base_path, ours_path, theirs_path = sources
        for p in (base_path, ours_path, theirs_path):
            if not p.is_file():
                print(f"Error: cassette file not found: {p}", file=sys.stderr)
                return 1
        effective_conflict = "keep-ours" if on_conflict is None else on_conflict
        compress = _is_gzip_file(ours_path)
        if base_path.stat().st_size == 0:
            base_c = Cassette(path=base_path, interactions=[], recorded_at="", metadata={})
        else:
            base_c = Cassette.load(base_path)
        ours_c = Cassette.load(ours_path)
        theirs_c = Cassette.load(theirs_path)
        merged_3w, conflicts = Cassette.merge_three_way(
            base_c,
            ours_c,
            theirs_c,
            output_path=ours_path,
            on_conflict=effective_conflict,
        )
        merged_3w.save(compress=compress)
        if conflicts:
            print(
                f"Merged 3-way into {ours_path} "
                f"({len(conflicts)} conflict(s) resolved via {effective_conflict})."
            )
        else:
            print(
                f"Merged 3-way cleanly into {ours_path} "
                f"({len(merged_3w.interactions)} interaction(s))."
            )
        return 0

    if on_conflict is not None:
        print("Error: --on-conflict is only valid with --git-driver.", file=sys.stderr)
        return 1
    if deduplicate and on_duplicate == "keep-all":
        print(
            "Error: --deduplicate cannot be combined with --on-duplicate keep-all.",
            file=sys.stderr,
        )
        return 1
    if output is None:
        print("Error: -o/--output is required unless --git-driver is set.", file=sys.stderr)
        return 1

    effective_on_duplicate = "keep-all" if on_duplicate is None else on_duplicate
    output_resolved = output.resolve()
    seen_files: set[Path] = set()
    files: list[Path] = []
    for src in sources:
        if not src.exists():
            print(f"Error: path not found: {src}", file=sys.stderr)
            return 1
        candidates = [src] if src.is_file() else iter_cassette_files(src)
        for cand in candidates:
            resolved = cand.resolve()
            if resolved == output_resolved or resolved in seen_files:
                continue
            seen_files.add(resolved)
            files.append(cand)
    if not files:
        print("Error: no cassette files found to merge.", file=sys.stderr)
        return 1
    cassettes = [Cassette.load(p) for p in files]
    merged = Cassette.merge(
        *cassettes,
        output_path=output,
        deduplicate=deduplicate,
        on_duplicate=effective_on_duplicate,
        sort_by=sort_by,
    )
    merged.save()
    print(
        f"Merged {len(files)} cassette(s) ({len(merged.interactions)} interaction(s)) -> {output}."
    )
    return 0


def _cmd_split(
    source: Path,
    *,
    output_dir: Path,
    compress: bool = False,
) -> int:
    """Split a multi-interaction cassette into individual single-interaction cassettes."""
    if not source.exists() or not source.is_file():
        print(f"Error: cassette file not found: {source}", file=sys.stderr)
        return 1
    cassette = Cassette.load(source)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = _cassette_stem(source)
    ext = ".tape.json.gz" if compress else ".tape.json"
    width = max(3, len(str(len(cassette.interactions))))
    for idx, inter in enumerate(cassette.interactions, start=1):
        out_path = output_dir / f"{stem}_{idx:0{width}d}{ext}"
        part = Cassette(
            path=out_path,
            interactions=[inter],
            recorded_at=cassette.recorded_at,
            metadata=_unsigned_metadata(cassette.metadata),
        )
        part.save()
    print(f"Split {source} into {len(cassette.interactions)} cassette(s) under {output_dir}.")
    return 0


def register(sub: Any) -> None:
    p_stats = sub.add_parser(
        "stats",
        help="Show per-provider/model token, cache-hit, cost, and avg/p95 latency breakdown.",
    )
    _add_cassette_key(p_stats)
    p_stats.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Cassette file or directory to analyze (default: current directory).",
    )
    p_stats.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_schema = sub.add_parser(
        "schema",
        help="Output the Draft 2020-12 JSON Schema for .tape.json cassettes.",
    )
    p_schema.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write schema JSON (defaults to stdout).",
    )

    p_merge = sub.add_parser(
        "merge",
        help="Merge multiple cassettes (or run 3-way Git merge driver with --git-driver).",
    )
    p_merge.add_argument(
        "sources",
        type=Path,
        nargs="+",
        help="Source cassette files/directories (or <base> <ours> <theirs> with --git-driver).",
    )
    p_merge.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Destination cassette path (.tape.json(.gz)); required unless --git-driver.",
    )
    p_merge.add_argument(
        "--deduplicate",
        action="store_true",
        help="Drop duplicate interactions sharing the same request fingerprint.",
    )
    p_merge.add_argument(
        "--on-duplicate",
        choices=list(MERGE_DUPLICATE_STRATEGIES),
        default=None,
        help="Duplicate fingerprint strategy (default: keep-all).",
    )
    p_merge.add_argument(
        "--sort-by",
        choices=list(MERGE_SORT_KEYS),
        default=None,
        help="Optional sort order for merged interactions: recorded_at, latency, or cost.",
    )
    p_merge.add_argument(
        "--git-driver",
        action="store_true",
        help="Run 3-way Git merge driver (<base> <ours> <theirs>), writing in-place to <ours>.",
    )
    p_merge.add_argument(
        "--on-conflict",
        choices=list(MERGE_CONFLICT_STRATEGIES),
        default=None,
        help="Conflict resolution strategy for --git-driver (default: keep-ours).",
    )

    p_split = sub.add_parser(
        "split",
        help="Split a multi-interaction cassette into one cassette file per interaction.",
    )
    p_split.add_argument("source", type=Path, help="Source cassette file to split.")
    p_split.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for split cassette files.",
    )
    p_split.add_argument(
        "--gzip",
        action="store_true",
        dest="compress",
        help="Write split cassettes as .tape.json.gz.",
    )


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "stats":
        return _cmd_stats(args.target, as_json=args.as_json, encryption_key=args.encryption_key)
    if args.command == "schema":
        return _cmd_schema(output=args.output)
    if args.command == "merge":
        return _cmd_merge(
            args.sources,
            output=args.output,
            deduplicate=args.deduplicate,
            on_duplicate=args.on_duplicate,
            sort_by=args.sort_by,
            git_driver=args.git_driver,
            on_conflict=args.on_conflict,
        )
    if args.command == "split":
        return _cmd_split(args.source, output_dir=args.output_dir, compress=args.compress)
    return None
