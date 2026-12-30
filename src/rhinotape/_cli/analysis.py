"""Rhinotape CLI analysis."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from rhinotape._cli.common import (
    _add_cassette_key,
    _cassette_stats,
    _parse_csv_flags,
    _rewrite_encryption_key,
    _validate_non_negative_float,
)
from rhinotape.cassette import (
    Cassette,
    _CanonicalJsonMemo,
    iter_cassette_files,
)
from rhinotape.models import (
    CorruptCassetteError,
    Interaction,
)
from rhinotape.parsers import parse_llm_interaction
from rhinotape.pricing import (
    DEFAULT_PRICING,
    PRICING_FILE_ENV,
    ModelPrice,
    get_deprecation_notice,
    load_pricing_file,
    resolve_model_pricing_entry,
)
from rhinotape.scrubbing import (
    DEFAULT_MATCH_ON,
    fingerprint_request,
    validate_match_on,
)


def _cmd_pricing(
    *,
    prefix: str | None = None,
    as_json: bool = False,
    resolve_model: str | None = None,
) -> int:
    """Display effective built-in (+ RHINOTAPE_PRICING_FILE) model pricing table."""
    if resolve_model is not None:
        matched = resolve_model_pricing_entry(resolve_model)
        deprecation = get_deprecation_notice(resolve_model)
        if as_json:
            if matched is None:
                miss_payload: dict[str, Any] = {
                    "model": resolve_model,
                    "matched_key": None,
                    "pricing": None,
                    "deprecation_notice": deprecation,
                }
                print(json.dumps(miss_payload, indent=2))
                return 1
            matched_key, price = matched
            hit_payload: dict[str, Any] = {
                "model": resolve_model,
                "matched_key": matched_key,
                "pricing": {
                    "input_per_million": price.input_per_million,
                    "output_per_million": price.output_per_million,
                    "cached_input_per_million": price.cached_input_per_million,
                    "cache_write_per_million": price.cache_write_per_million,
                },
                "deprecation_notice": deprecation,
            }
            print(json.dumps(hit_payload, indent=2))
            return 0

        if matched is None:
            print(f"No pricing entry found for {resolve_model!r}.")
            if deprecation:
                print(f"Deprecation notice: {deprecation}")
            return 1
        matched_key, price = matched
        print(f"Model:       {resolve_model}")
        print(f"Matched key: {matched_key}")
        print(f"Input / 1M:  ${price.input_per_million:.4f}")
        print(f"Output / 1M: ${price.output_per_million:.4f}")
        if price.cached_input_per_million is not None:
            print(f"Cached / 1M: ${price.cached_input_per_million:.4f}")
        if price.cache_write_per_million is not None:
            print(f"Write / 1M:  ${price.cache_write_per_million:.4f}")
        if deprecation:
            print(f"Deprecation: {deprecation}")
        return 0

    table: dict[str, ModelPrice] = dict(DEFAULT_PRICING)
    env_file = os.environ.get(PRICING_FILE_ENV)
    if env_file and Path(env_file).is_file():
        try:
            table.update(load_pricing_file(env_file))
        except (OSError, ValueError) as exc:
            print(f"Warning: failed to load {PRICING_FILE_ENV}: {exc}", file=sys.stderr)

    needle = prefix.lower().strip() if prefix else ""
    items = [
        (name, price)
        for name, price in sorted(table.items())
        if not needle or needle in name.lower()
    ]
    if as_json:
        payload = {
            name: {
                "input_per_million": price.input_per_million,
                "output_per_million": price.output_per_million,
                "cached_input_per_million": price.cached_input_per_million,
                "cache_write_per_million": price.cache_write_per_million,
            }
            for name, price in items
        }
        print(json.dumps(payload, indent=2))
        return 0

    if not items:
        print(f"No models matching {prefix!r}.")
        return 0

    print(
        f"{'Model':<28} {'Input / 1M':>11} {'Output / 1M':>12} "
        f"{'Cached / 1M':>12} {'Write / 1M':>11}"
    )
    print("-" * 78)
    for name, price in items:
        cached_s = (
            f"${price.cached_input_per_million:>10.4f}"
            if price.cached_input_per_million is not None
            else f"{'-':>11}"
        )
        write_s = (
            f"${price.cache_write_per_million:>9.4f}"
            if price.cache_write_per_million is not None
            else f"{'-':>10}"
        )
        print(
            f"{name:<28} ${price.input_per_million:>10.4f} "
            f"${price.output_per_million:>11.4f} {cached_s:>12} {write_s:>11}"
        )
    return 0


def _cmd_search(
    directory: Path,
    *,
    model: str | None = None,
    provider: str | None = None,
    tool: str | None = None,
    text: str | None = None,
    min_cost: float | None = None,
    max_cost: float | None = None,
    status: int | None = None,
    only_errors: bool = False,
    limit: int | None = None,
    import_dir: Path | None = None,
    encryption_key: str | None = None,
    as_json: bool = False,
) -> int:
    """Search interactions across cassettes or an indexed SQLite cassette store."""
    if err := (
        _validate_non_negative_float("--min-cost", min_cost)
        or _validate_non_negative_float("--max-cost", max_cost)
    ):
        print(err, file=sys.stderr)
        return 1
    if limit is not None and limit < 1:
        print("Error: --limit must be >= 1.", file=sys.stderr)
        return 1
    if import_dir is not None or directory.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        return _cmd_sqlite_search(
            directory,
            text=text,
            provider=provider,
            model=model,
            tool=tool,
            min_cost=min_cost,
            max_cost=max_cost,
            only_errors=only_errors,
            limit=50 if limit is None else limit,
            import_dir=import_dir,
            encryption_key=encryption_key,
            as_json=as_json,
        )
    if not directory.exists():
        print(f"Error: path not found: {directory}", file=sys.stderr)
        return 1
    files = [directory] if directory.is_file() else iter_cassette_files(directory)
    model_q = model.lower() if model else None
    provider_q = provider.lower() if provider else None
    tool_q = tool.lower() if tool else None
    text_q = text.lower() if text else None

    matches: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for file_path in files:
        rel = str(file_path.relative_to(directory)) if directory.is_dir() else file_path.name
        try:
            cassette = Cassette.load(file_path, encryption_key=encryption_key)
        except CorruptCassetteError as exc:
            errors.append({"path": rel, "error": str(exc)})
            if not as_json:
                print(f"Warning: skipping corrupt cassette {rel}: {exc}", file=sys.stderr)
            continue
        for idx, inter in enumerate(cassette.interactions, start=1):
            if model_q and model_q not in (inter.llm.model or "").lower():
                continue
            if provider_q and provider_q != inter.llm.provider.lower():
                continue
            if tool_q and not any(tool_q in tc.name.lower() for tc in inter.llm.tool_calls):
                continue
            if text_q and text_q not in inter.llm.text.lower():
                continue
            if min_cost is not None and inter.llm.estimated_cost_usd < min_cost:
                continue
            if max_cost is not None and inter.llm.estimated_cost_usd > max_cost:
                continue
            if only_errors and inter.response.status_code < 400:
                continue
            if status is not None and inter.response.status_code != status:
                continue
            matches.append(
                {
                    "cassette": rel,
                    "index": idx,
                    "provider": inter.llm.provider,
                    "model": inter.llm.model,
                    "status_code": inter.response.status_code,
                    "tokens": inter.llm.usage.total_tokens,
                    "estimated_cost_usd": inter.llm.estimated_cost_usd,
                    "tools": [tc.name for tc in inter.llm.tool_calls],
                    "text_preview": inter.llm.text[:80],
                }
            )
            if limit is not None and len(matches) >= limit:
                break
        if limit is not None and len(matches) >= limit:
            break

    if as_json:
        print(json.dumps({"matches": matches, "count": len(matches), "errors": errors}, indent=2))
        return 0
    if not matches:
        print("No matching interactions found.")
        return 0
    for m in matches:
        tools_s = ",".join(m["tools"]) or "-"
        print(
            f"{m['cassette']}[{m['index']}] {m['provider']}/{m['model'] or '-'} "
            f"status={m['status_code']} tok={m['tokens']} "
            f"cost=${m['estimated_cost_usd']:.6f} tools=[{tools_s}]"
        )
    print(f"\nFound {len(matches)} matching interaction(s).")
    return 0


def _cmd_replay_check(
    target: Path,
    *,
    ignore_fields: list[str] | None = None,
    ignore_query_params: list[str] | None = None,
    match_on: list[str] | None = None,
    match_headers: list[str] | None = None,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Verify stored request fingerprints match recomputed fingerprints across cassettes."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1
    effective_ignore_fields = _parse_csv_flags(ignore_fields)
    effective_ignore_query_params = _parse_csv_flags(ignore_query_params)
    effective_match_headers = _parse_csv_flags(match_headers)
    if match_on:
        try:
            effective_match_on = validate_match_on(_parse_csv_flags(match_on))
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    else:
        effective_match_on = DEFAULT_MATCH_ON
    files = [target] if target.is_file() else iter_cassette_files(target)
    if not files:
        if as_json:
            print(json.dumps({"checked": 0, "mismatches": [], "errors": []}, indent=2))
        else:
            print(f"No .tape.json cassettes found in {target}")
        return 0

    checked = 0
    mismatches: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for file_path in files:
        rel = str(file_path.relative_to(target)) if target.is_dir() else file_path.name
        try:
            cassette = Cassette.load(file_path, encryption_key=encryption_key)
        except CorruptCassetteError as exc:
            errors.append({"cassette": rel, "error": str(exc)})
            continue
        fp_memo = _CanonicalJsonMemo()
        for idx, inter in enumerate(cassette.interactions, start=1):
            checked += 1
            expected_fp = fingerprint_request(
                inter.request.method,
                inter.request.url,
                inter.request.body,
                headers=inter.request.headers,
                ignore_fields=effective_ignore_fields,
                ignore_query_params=effective_ignore_query_params,
                match_on=effective_match_on,
                match_headers=effective_match_headers,
                _body_memo=fp_memo,
            )
            if inter.request.fingerprint != expected_fp:
                mismatches.append(
                    {
                        "cassette": rel,
                        "index": idx,
                        "stored": inter.request.fingerprint,
                        "expected": expected_fp,
                    }
                )

    if as_json:
        print(
            json.dumps({"checked": checked, "mismatches": mismatches, "errors": errors}, indent=2)
        )
        return 1 if (mismatches or errors) else 0

    for err in errors:
        print(f"ERROR: {err['cassette']}: {err['error']}", file=sys.stderr)
    for m in mismatches:
        print(
            f"MISMATCH: {m['cassette']}[{m['index']}] "
            f"stored={m['stored']} expected={m['expected']}",
            file=sys.stderr,
        )
    if mismatches or errors:
        return 1
    print(f"OK: {checked} interaction(s) across {len(files)} cassette(s) have valid fingerprints.")
    return 0


def _cmd_reparse(target: Path, *, dry_run: bool = False, encryption_key: str | None = None) -> int:
    """Re-run LLM metadata and pricing parsers across cassette(s)."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1
    files = [target] if target.is_file() else iter_cassette_files(target)
    if not files:
        print(f"No .tape.json cassettes found in {target}")
        return 0

    updated = 0
    for file_path in files:
        cassette = Cassette.load(file_path, encryption_key=encryption_key)
        new_interactions: list[Interaction] = []
        changed = False
        for inter in cassette.interactions:
            ct = ""
            for k, v in inter.response.headers.items():
                if k.lower() == "content-type":
                    ct = v
                    break
            reparsed = parse_llm_interaction(
                url=inter.request.url,
                request_body=inter.request.body,
                response_body=inter.response.body,
                stream_chunks=inter.response.stream_chunks,
                content_type=ct,
            )
            from rhinotape.models import compute_ttft_from_chunks
            from rhinotape.session import _with_perf_metrics

            eff_ttft = (
                inter.llm.ttft_ms
                if inter.llm.ttft_ms is not None
                else (
                    compute_ttft_from_chunks(
                        inter.response.stream_chunks, inter.response.chunk_delays_ms
                    )
                    if (
                        inter.response.stream_chunks is not None
                        and inter.response.chunk_delays_ms is not None
                    )
                    else None
                )
            )
            if reparsed.usage != inter.llm.usage or (
                inter.llm.tokens_per_second is None and reparsed.usage.output_tokens > 0
            ):
                reparsed = _with_perf_metrics(
                    reparsed,
                    latency_ms=inter.latency_ms,
                    ttft_ms=eff_ttft,
                    stream_chunks=inter.response.stream_chunks,
                )
            elif eff_ttft is not None or inter.llm.tokens_per_second is not None:
                reparsed = replace(
                    reparsed,
                    ttft_ms=eff_ttft,
                    tokens_per_second=inter.llm.tokens_per_second,
                )
            if reparsed != inter.llm:
                changed = True
                new_interactions.append(
                    Interaction(
                        request=inter.request,
                        response=inter.response,
                        latency_ms=inter.latency_ms,
                        llm=reparsed,
                    )
                )
            else:
                new_interactions.append(inter)
        if changed:
            updated += 1
            if dry_run:
                print(f"WOULD REPARSE: {file_path}")
            else:
                cassette.interactions = new_interactions
                cassette.save(encryption_key=_rewrite_encryption_key(file_path, encryption_key))
                print(f"REPARSED: {file_path}")

    if dry_run:
        print(f"Dry run: {updated} of {len(files)} cassette(s) would be updated.")
    else:
        print(f"Reparsed {updated} of {len(files)} cassette(s).")
    return 0


def _cmd_list(
    directory: Path,
    *,
    sort_by: str = "cost",
    limit: int | None = None,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """List cassettes sorted by cost, tokens, calls, latency, or name."""
    if not directory.exists():
        print(f"Error: path not found: {directory}", file=sys.stderr)
        return 1
    if limit is not None and limit < 0:
        print("Error: --limit must be >= 0.", file=sys.stderr)
        return 1

    files = [directory] if directory.is_file() else iter_cassette_files(directory)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for file_path in files:
        rel = str(file_path.relative_to(directory)) if directory.is_dir() else file_path.name
        try:
            cassette = Cassette.load(file_path, encryption_key=encryption_key)
        except CorruptCassetteError as exc:
            errors.append({"path": rel, "error": str(exc)})
            if not as_json:
                print(f"Warning: skipping corrupt cassette {rel}: {exc}", file=sys.stderr)
            continue
        s = _cassette_stats(cassette)
        s["relative_path"] = rel
        rows.append(s)

    if limit == 0 and rows and not as_json:
        noun = "cassette" if len(rows) == 1 else "cassettes"
        print(f"Showing 0 of {len(rows)} {noun} (--limit 0)")
        return 0

    if sort_by == "name":
        rows.sort(key=lambda r: str(r["relative_path"]))
    elif sort_by == "tokens":
        rows.sort(key=lambda r: (-int(r["total_tokens"]), str(r["relative_path"])))
    elif sort_by == "calls":
        rows.sort(key=lambda r: (-int(r["calls"]), str(r["relative_path"])))
    elif sort_by == "latency":
        rows.sort(key=lambda r: (-float(r["latency_ms"]), str(r["relative_path"])))
    else:
        rows.sort(key=lambda r: (-float(r["estimated_cost_usd"]), str(r["relative_path"])))

    if limit is not None:
        rows = rows[:limit]

    if as_json:
        print(json.dumps({"cassettes": rows, "count": len(rows), "errors": errors}, indent=2))
        return 0
    if not rows:
        print(f"No .tape.json cassettes found in {directory}")
        return 0
    print(f"{'Cassette':<48} {'Calls':>5} {'Tokens':>9} {'Cost':>11} {'Latency':>9}")
    print("-" * 86)
    for r in rows:
        name = str(r["relative_path"])
        if len(name) > 48:
            name = "..." + name[-45:]
        print(
            f"{name:<48} {r['calls']:>5} {r['total_tokens']:>9} "
            f"${r['estimated_cost_usd']:>10.6f} {r['latency_ms']:>7.1f}ms"
        )
    return 0


def _cmd_sqlite_search(
    target: Path,
    *,
    text: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    tool: str | None = None,
    min_cost: float | None = None,
    max_cost: float | None = None,
    only_errors: bool = False,
    limit: int = 50,
    import_dir: Path | None = None,
    encryption_key: str | None = None,
    as_json: bool = False,
) -> int:
    err = _validate_non_negative_float("--min-cost", min_cost) or _validate_non_negative_float(
        "--max-cost", max_cost
    )
    from rhinotape.sqlite_store import SQLiteCassetteStore, search_cassettes

    if err:
        print(err, file=sys.stderr)
        return 1
    if limit < 1:
        print("Error: --limit must be >= 1.", file=sys.stderr)
        return 1

    imported_count: int | None = None
    if import_dir is not None:
        if target.suffix.lower() not in {".db", ".sqlite", ".sqlite3"}:
            print(
                "Error: --import-dir requires a SQLite target (.db/.sqlite/.sqlite3).",
                file=sys.stderr,
            )
            return 1
        with SQLiteCassetteStore(target, encryption_key=encryption_key) as store:
            imported_count = store.import_directory(import_dir, encryption_key=encryption_key)

    hits = search_cassettes(
        target,
        text=text,
        provider=provider,
        model=model,
        tool=tool,
        min_cost_usd=min_cost,
        max_cost_usd=max_cost,
        only_errors=only_errors,
        limit=limit,
        encryption_key=encryption_key,
    )
    if as_json:
        payload: dict[str, Any] = {
            "hits": [h.to_dict() for h in hits],
            "count": len(hits),
        }
        if imported_count is not None:
            payload["imported"] = imported_count
        print(json.dumps(payload, indent=2))
        return 0

    if imported_count is not None:
        print(f"Imported {imported_count} cassette(s) into {target}")
    if not hits:
        print("No matching cassettes found.")
        return 0
    for hit in hits:
        models_str = ",".join(hit.models) or "-"
        tools_str = f" | tools={','.join(hit.tools)}" if hit.tools else ""
        err_tag = " [ERR]" if hit.has_errors else ""
        print(
            f"{hit.key}{err_tag} | calls={hit.calls} | models={models_str}"
            f"{tools_str} | tokens={hit.total_tokens} | cost=${hit.estimated_cost_usd:.6f}"
        )
        if hit.snippet:
            print(f"  {hit.snippet}")
    return 0


def register(sub: Any) -> None:
    p_pricing = sub.add_parser(
        "pricing",
        help="Display built-in (and RHINOTAPE_PRICING_FILE) USD per 1M token pricing table.",
    )
    p_pricing.add_argument(
        "--filter",
        dest="prefix",
        default=None,
        help="Filter models by substring (case-insensitive).",
    )
    p_pricing.add_argument(
        "--resolve",
        dest="resolve_model",
        default=None,
        metavar="MODEL",
        help="Resolve how a model string maps to a pricing key, rates, and deprecation notice.",
    )
    p_pricing.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_search = sub.add_parser(
        "search",
        help="Search recorded interactions, directories, or indexed SQLite cassette stores.",
    )
    p_search.add_argument("directory", type=Path, nargs="?", default=Path("."))
    p_search.add_argument("--model", default=None, help="Filter by model substring.")
    p_search.add_argument("--provider", default=None, help="Filter by provider name.")
    p_search.add_argument("--tool", default=None, help="Filter by tool name substring.")
    p_search.add_argument("--text", default=None, help="Filter by response text substring.")
    p_search.add_argument("--min-cost", type=float, default=None, dest="min_cost")
    p_search.add_argument("--max-cost", type=float, default=None, dest="max_cost")
    p_search.add_argument("--status", type=int, default=None, help="Filter by HTTP status code.")
    p_search.add_argument(
        "--only-errors",
        action="store_true",
        help="Return only error interactions / cassettes (status >= 400).",
    )
    p_search.add_argument("--limit", type=int, default=None, help="Maximum hits to return.")
    p_search.add_argument(
        "--import-dir",
        type=Path,
        default=None,
        help="Import cassettes from directory into the target SQLite DB before searching.",
    )
    p_search.add_argument(
        "--encryption-key",
        default=None,
        help="Passphrase for encrypted cassettes (or use RHINOTAPE_ENCRYPTION_KEY).",
    )
    p_search.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_rcheck = sub.add_parser(
        "replay-check",
        help="Verify stored request fingerprints match recomputed fingerprints.",
    )
    _add_cassette_key(p_rcheck)
    p_rcheck.add_argument("target", type=Path, nargs="?", default=Path("."))
    p_rcheck.add_argument(
        "--ignore-fields",
        action="append",
        default=[],
        dest="ignore_fields",
        help="JSON dot-path field(s) ignored during recording (repeatable or comma-separated).",
    )
    p_rcheck.add_argument(
        "--ignore-query-params",
        action="append",
        default=[],
        dest="ignore_query_params",
        help="Query parameter(s) ignored during recording (repeatable or comma-separated).",
    )
    p_rcheck.add_argument(
        "--match-on",
        action="append",
        default=[],
        dest="match_on",
        help="Request matching keys used during recording (repeatable or comma-separated).",
    )
    p_rcheck.add_argument(
        "--match-headers",
        action="append",
        default=[],
        dest="match_headers",
        help=(
            "Header name(s) included in matching during recording (repeatable or comma-separated)."
        ),
    )
    p_rcheck.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_reparse = sub.add_parser(
        "reparse",
        help="Re-run LLM metadata and cost parsers on existing cassettes.",
    )
    _add_cassette_key(p_reparse)
    p_reparse.add_argument("target", type=Path, nargs="?", default=Path("."))
    p_reparse.add_argument(
        "--dry-run",
        action="store_true",
        help="Report cassettes that would change without saving.",
    )

    p_list = sub.add_parser(
        "list",
        help="List cassettes sorted by cost, tokens, calls, latency, or name.",
    )
    _add_cassette_key(p_list)
    p_list.add_argument("directory", type=Path, nargs="?", default=Path("."))
    p_list.add_argument(
        "--sort",
        dest="sort_by",
        choices=["cost", "tokens", "calls", "latency", "name"],
        default="cost",
        help="Sort order (default: cost descending).",
    )
    p_list.add_argument("--limit", type=int, default=None, help="Maximum number of rows to show.")
    p_list.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "pricing":
        return _cmd_pricing(
            prefix=args.prefix,
            as_json=args.as_json,
            resolve_model=args.resolve_model,
        )
    if args.command == "search":
        return _cmd_search(
            args.directory,
            model=args.model,
            provider=args.provider,
            tool=args.tool,
            text=args.text,
            min_cost=args.min_cost,
            max_cost=args.max_cost,
            status=args.status,
            only_errors=args.only_errors,
            limit=args.limit,
            import_dir=args.import_dir,
            encryption_key=args.encryption_key,
            as_json=args.as_json,
        )
    if args.command == "replay-check":
        return _cmd_replay_check(
            args.target,
            ignore_fields=args.ignore_fields,
            ignore_query_params=args.ignore_query_params,
            match_on=args.match_on,
            match_headers=args.match_headers,
            as_json=args.as_json,
            encryption_key=args.encryption_key,
        )
    if args.command == "reparse":
        return _cmd_reparse(args.target, dry_run=args.dry_run, encryption_key=args.encryption_key)
    if args.command == "list":
        return _cmd_list(
            args.directory,
            sort_by=args.sort_by,
            limit=args.limit,
            as_json=args.as_json,
            encryption_key=args.encryption_key,
        )
    return None
