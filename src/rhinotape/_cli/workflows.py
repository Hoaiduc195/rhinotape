"""Rhinotape CLI workflows."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from rhinotape._cli.common import (
    PSEUDO_SALT_ENV,
    SUPPORTED_DATASET_FORMATS,
    _parse_csv_flags,
    _pii_presets_invalid,
    _write_text_atomic,
)
from rhinotape.cassette import (
    Cassette,
    iter_cassette_files,
)
from rhinotape.pricing import load_pricing_file


def _cmd_import(
    source: Path,
    *,
    output: Path,
    fmt: str = "auto",
    llm_only: bool = False,
    redact_pii: str | None = None,
    gen_test: Path | None = None,
    force: bool = False,
    as_json: bool = False,
) -> int:
    """Import HAR 1.2, OpenTelemetry OTLP JSON, or JSONL traces into a .tape.json cassette."""
    from rhinotape.codegen import generate_pytest_code
    from rhinotape.importers import import_trace

    if not source.exists():
        print(f"Error: source trace file not found: {source}", file=sys.stderr)
        return 1
    if (output.exists() or output.is_symlink()) and not force:
        print(
            f"Error: output cassette already exists: {output} (pass --force to overwrite)",
            file=sys.stderr,
        )
        return 1
    if gen_test is not None and (gen_test.exists() or gen_test.is_symlink()) and not force:
        print(
            f"Error: generated test file already exists: {gen_test} (pass --force to overwrite)",
            file=sys.stderr,
        )
        return 1

    effective_pii: bool | list[str]
    if redact_pii is None:
        effective_pii = False
    else:
        parsed_pii = [p.strip() for p in redact_pii.split(",") if p.strip()]
        effective_pii = parsed_pii if parsed_pii else True
    if _pii_presets_invalid(effective_pii):
        return 1

    cassette = import_trace(
        source,
        fmt=fmt,
        output_path=output,
        filter_llm_only=llm_only,
        redact_pii=effective_pii,
    )
    cassette.save()
    if gen_test is not None:
        code = generate_pytest_code(cassette, cassette_ref=output.as_posix())
        _write_text_atomic(gen_test, code)
    if as_json:
        print(
            json.dumps(
                {
                    "source": str(source),
                    "output": str(output),
                    "interactions": len(cassette.interactions),
                    "codegen": str(gen_test) if gen_test is not None else None,
                },
                indent=2,
            )
        )
    else:
        print(f"Imported {len(cassette.interactions)} interaction(s) -> {output}")
        if gen_test is not None:
            print(f"Generated pytest test -> {gen_test}")
    return 0


def _parse_redact_pii_flag(redact_pii: str | None) -> bool | list[str]:
    if redact_pii is None:
        return False
    parsed = [p.strip() for p in redact_pii.split(",") if p.strip()]
    return parsed if parsed else True


def _cmd_dataset(
    target: Path,
    *,
    fmt: str = "openai",
    rejected: Path | None = None,
    match_by: str = "prompt",
    output: Path | None = None,
    min_output_tokens: int = 0,
    model: str | None = None,
    provider: str | None = None,
    status_only_2xx: bool = True,
    deduplicate: bool = True,
    include_tools: bool = True,
    include_system: bool = True,
    redact_pii: str | None = None,
    stats_json: bool = False,
) -> int:
    """Extract fine-tuning SFT or DPO preference datasets from recorded cassettes."""
    from rhinotape.dataset import export_dataset_jsonl, extract_dpo_pairs, extract_sft_records

    effective_pii = _parse_redact_pii_flag(redact_pii)
    if _pii_presets_invalid(effective_pii):
        return 1
    if fmt == "dpo":
        if rejected is None:
            print("Error: --rejected <path> is required when --format dpo.", file=sys.stderr)
            return 1
        records, stats = extract_dpo_pairs(
            target,
            rejected,
            match_by=match_by,
            deduplicate=deduplicate,
            redact_pii=effective_pii,
        )
    else:
        records, stats = extract_sft_records(
            target,
            fmt=fmt,
            status_only_2xx=status_only_2xx,
            min_output_tokens=min_output_tokens,
            model_filter=model,
            provider_filter=provider,
            deduplicate=deduplicate,
            redact_pii=effective_pii,
            include_tools=include_tools,
            include_system=include_system,
        )
    rendered = export_dataset_jsonl(records, output=output)
    if stats_json:
        print(json.dumps(stats.to_dict(), indent=2))
    elif output is not None:
        print(f"Exported {stats.records_emitted} {fmt} record(s) -> {output}")
    else:
        sys.stdout.write(rendered)
    return 0


def _cmd_policy(
    target: Path,
    *,
    config: Path,
    fmt: str = "text",
    as_json: bool = False,
    output: Path | None = None,
    fail_on_warn: bool = False,
    encryption_key: str | None = None,
    signing_key: str | None = None,
) -> int:
    """Evaluate recorded cassettes against a declarative TOML/JSON governance policy."""
    from rhinotape.policy import (
        evaluate_policy,
        render_policy_markdown,
        render_policy_sarif,
        render_policy_text,
        write_policy_output,
    )

    eff_fmt = "json" if as_json else fmt
    report = evaluate_policy(
        target,
        config,
        encryption_key=encryption_key,
        signing_key=signing_key,
    )
    if eff_fmt == "json":
        rendered = json.dumps(report.to_dict(), indent=2) + "\n"
    elif eff_fmt == "markdown":
        rendered = render_policy_markdown(report)
    elif eff_fmt == "sarif":
        rendered = render_policy_sarif(report)
    else:
        rendered = render_policy_text(report)

    if output is not None:
        write_policy_output(output, rendered)
        print(f"Wrote {eff_fmt} policy report ({report.cassettes_checked} cassette(s)) -> {output}")
    else:
        sys.stdout.write(rendered)

    ok = report.passed and (not fail_on_warn or report.warning_count == 0)
    return 0 if ok else 1


def _cmd_finops(
    target: Path,
    *,
    models: list[str] | None = None,
    min_prefix_tokens: int = 1024,
    pricing_file: Path | None = None,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
) -> int:
    """Analyze prompt-caching opportunities and cross-model FinOps cost projections."""
    from rhinotape.finops import (
        DEFAULT_CANDIDATE_MODELS,
        analyze_finops,
        render_finops_markdown,
        render_finops_text,
        write_finops_output,
    )

    custom_pricing = load_pricing_file(pricing_file) if pricing_file is not None else None
    candidates = tuple(_parse_csv_flags(models)) if models else DEFAULT_CANDIDATE_MODELS
    report = analyze_finops(
        target,
        candidate_models=candidates,
        min_prefix_tokens=min_prefix_tokens,
        custom_pricing=custom_pricing,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2) + "\n"
    elif as_markdown:
        rendered = render_finops_markdown(report)
    else:
        rendered = render_finops_text(report)
    if output is not None:
        write_finops_output(output, rendered)
        print(f"Wrote FinOps report ({report.cassettes_analyzed} cassette(s)) -> {output}")
    else:
        sys.stdout.write(rendered)
    return 0


def _cmd_pseudonymize(
    target: Path,
    *,
    salt_env: str = PSEUDO_SALT_ENV,
    categories: list[str] | None = None,
    rehash: bool = True,
    dry_run: bool = False,
    as_json: bool = False,
) -> int:
    """Deterministically pseudonymize PII across cassette(s) with HMAC-SHA256."""
    from rhinotape.pseudonymize import Pseudonymizer

    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1
    files = [target] if target.is_file() else iter_cassette_files(target)
    cats = (
        tuple(_parse_csv_flags(categories))
        if categories
        else (
            "email",
            "phone",
            "ssn",
            "credit_card",
            "ipv4",
            "ipv6",
            "jwt",
            "uuid",
        )
    )
    pseudo = Pseudonymizer(None, categories=cats, env_var=salt_env)
    file_results: list[dict[str, Any]] = []
    total_repls = 0
    for fpath in files:
        cas = Cassette.load(fpath)
        updated, cnt = pseudo.pseudonymize_cassette(cas, rehash=rehash)
        total_repls += cnt
        if cnt > 0 and not dry_run:
            updated.save()
        file_results.append({"path": str(fpath), "replacements": cnt})

    if as_json:
        print(
            json.dumps(
                {
                    "dry_run": dry_run,
                    "files": file_results,
                    "total_replacements": total_repls,
                },
                indent=2,
            )
        )
    else:
        suffix = " (dry-run)" if dry_run else ""
        print(f"Pseudonymized {total_repls} token(s) across {len(files)} cassette(s){suffix}.")
    return 0


def _cmd_minimize(
    source: Path,
    *,
    output: Path,
    cmd: list[str] | None = None,
    compact_streams: bool = False,
    in_place_candidate: Path | None = None,
    max_steps: int = 200,
    as_json: bool = False,
) -> int:
    """Delta-debug minimize a failing cassette (`-- <cmd...>`) or compact its SSE streams."""
    from rhinotape.minimize import compact_stream_chunks, minimize_cassette

    cassette = Cassette.load(source)
    if not cmd:
        if not compact_streams:
            print(
                "Error: pass `-- <cmd...>` to delta-minimize or `--compact-streams`.",
                file=sys.stderr,
            )
            return 1
        compacted, saved = compact_stream_chunks(cassette)
        compacted.path = output
        compacted.save()
        if as_json:
            print(
                json.dumps(
                    {
                        "path": str(output),
                        "original_interactions": len(cassette.interactions),
                        "minimized_interactions": len(compacted.interactions),
                        "chunks_compacted": saved,
                    },
                    indent=2,
                )
            )
        else:
            print(f"Compacted {saved} stream chunk(s) -> {output}")
        return 0

    cand_path = in_place_candidate or (
        output.parent / f".rhinotape_min_cand_{os.getpid()}.tape.json"
    )
    backup_bytes = cand_path.read_bytes() if (in_place_candidate and cand_path.exists()) else None
    try:

        def _pred(candidate: Cassette) -> bool:
            candidate_copy = Cassette(
                path=cand_path,
                interactions=list(candidate.interactions),
                recorded_at=candidate.recorded_at,
                metadata=dict(candidate.metadata),
            )
            candidate_copy.save()
            eff_cmd = [str(cand_path) if part == "{cassette}" else part for part in cmd]
            env = dict(os.environ)
            env["RHINOTAPE_CANDIDATE_CASSETTE"] = str(cand_path)
            proc = subprocess.run(eff_cmd, env=env, check=False)
            return proc.returncode != 0

        res = minimize_cassette(
            cassette,
            _pred,
            compact_streams=compact_streams,
            max_steps=max_steps,
        )
        res.cassette.path = output
        res.cassette.save()
    finally:
        if in_place_candidate is None:
            if cand_path.exists():
                cand_path.unlink()
        elif backup_bytes is not None:
            cand_path.write_bytes(backup_bytes)

    if as_json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(
            f"Minimized {res.original_interactions} -> {res.minimized_interactions} "
            f"interaction(s) (-{res.reduction_pct:.1f}%, {res.chunks_compacted} chunk(s) "
            f"compacted) -> {output}"
        )
    return 0


def register(sub: Any) -> None:
    p_import = sub.add_parser(
        "import",
        help="Import HAR 1.2, OpenTelemetry OTLP JSON, or JSONL traces into a cassette.",
    )
    p_import.add_argument("source", type=Path, help="Input trace file (.har, .json, .jsonl).")
    p_import.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Destination cassette path (.tape.json or .tape.json.gz).",
    )
    p_import.add_argument(
        "--format",
        choices=["auto", "har", "otel", "otlp", "jsonl"],
        default="auto",
        dest="fmt",
        help="Input trace format (default: auto).",
    )
    p_import.add_argument(
        "--llm-only",
        action="store_true",
        help="HAR only: keep recognized LLM API calls and drop static assets/healthchecks.",
    )
    p_import.add_argument(
        "--redact-pii",
        nargs="?",
        const="all",
        default=None,
        help="Redact built-in PII presets during import.",
    )
    p_import.add_argument(
        "--gen-test",
        type=Path,
        default=None,
        dest="gen_test",
        help="Also generate a ready-to-run pytest regression test file.",
    )
    p_import.add_argument("--force", action="store_true", help="Overwrite existing output files.")

    p_dataset = sub.add_parser(
        "dataset",
        help="Export SFT or DPO fine-tuning JSONL datasets from recorded cassettes.",
    )
    p_dataset.add_argument("target", type=Path, help="Cassette file or directory.")
    p_dataset.add_argument(
        "--format",
        choices=list(SUPPORTED_DATASET_FORMATS),
        default="openai",
        dest="fmt",
        help="Output dataset format (default: openai).",
    )
    p_dataset.add_argument(
        "--rejected",
        type=Path,
        default=None,
        help="Rejected baseline/candidate cassette file or dir (required for --format dpo).",
    )
    p_dataset.add_argument(
        "--match-by",
        choices=["prompt", "stem"],
        default="prompt",
        dest="match_by",
        help="Pairing strategy for DPO datasets (default: prompt).",
    )
    p_dataset.add_argument(
        "-o", "--output", type=Path, default=None, help="Output JSONL file path."
    )
    p_dataset.add_argument("--min-output-tokens", type=int, default=0, help="Min output tokens.")
    p_dataset.add_argument("--model", default=None, help="Glob filter on model name.")
    p_dataset.add_argument("--provider", default=None, help="Filter on provider name.")
    p_dataset.add_argument(
        "--include-errors",
        action="store_true",
        help="Include non-2xx error responses in SFT output.",
    )
    p_dataset.add_argument("--no-dedupe", action="store_true", help="Keep duplicate records.")
    p_dataset.add_argument(
        "--no-tools", action="store_true", help="Exclude tool definitions/calls."
    )
    p_dataset.add_argument("--no-system", action="store_true", help="Exclude system messages.")
    p_dataset.add_argument(
        "--redact-pii",
        nargs="?",
        const="all",
        default=None,
        help="Redact built-in PII presets from exported dataset records.",
    )
    p_dataset.add_argument(
        "--stats-json",
        action="store_true",
        help="Print extraction stats JSON summary to stdout.",
    )

    p_policy = sub.add_parser(
        "policy",
        help="Evaluate cassettes against a declarative TOML/JSON governance & security policy.",
    )
    p_policy.add_argument("target", type=Path, help="Cassette file or directory.")
    p_policy.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to policy .toml or .json configuration file.",
    )
    p_policy.add_argument(
        "--format",
        choices=["text", "json", "markdown", "sarif"],
        default="text",
        dest="fmt",
        help="Report format (default: text).",
    )
    p_policy.add_argument(
        "--json", action="store_true", dest="as_json", help="Alias for --format json."
    )
    p_policy.add_argument(
        "-o", "--output", type=Path, default=None, help="Output report file path."
    )
    p_policy.add_argument(
        "--fail-on-warn",
        action="store_true",
        help="Exit non-zero if any warnings are reported.",
    )
    p_policy.add_argument(
        "--encryption-key",
        default=None,
        help="Decryption passphrase for encrypted cassettes (or use RHINOTAPE_ENCRYPTION_KEY).",
    )
    p_policy.add_argument(
        "--signing-key",
        default=None,
        help="HMAC key to verify signed cassettes (or use RHINOTAPE_SIGNING_KEY).",
    )

    p_finops = sub.add_parser(
        "finops",
        help="Analyze prompt prefix-cache opportunities and model migration costs.",
    )
    p_finops.add_argument("target", type=Path, help="Cassette file or directory.")
    p_finops.add_argument(
        "--models",
        action="append",
        default=None,
        help="Candidate model(s) for cost simulation (repeatable or comma-separated).",
    )
    p_finops.add_argument(
        "--min-prefix-tokens",
        type=int,
        default=1024,
        help="Minimum shared static prefix tokens to flag as a cache opportunity (default: 1024).",
    )
    p_finops.add_argument(
        "--pricing-file",
        type=Path,
        default=None,
        help="Optional custom model pricing JSON file.",
    )
    p_finops.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown table."
    )
    p_finops.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_finops.add_argument(
        "-o", "--output", type=Path, default=None, help="Output report file path."
    )

    p_pseudo = sub.add_parser(
        "pseudonymize",
        help="Deterministically replace PII/UUIDs with syntax-preserving HMAC pseudonyms.",
    )
    p_pseudo.add_argument("target", type=Path, help="Cassette file or directory.")
    p_pseudo.add_argument(
        "--salt-env",
        default=PSEUDO_SALT_ENV,
        help=f"Env var holding HMAC pseudonymization salt (default: {PSEUDO_SALT_ENV}).",
    )
    p_pseudo.add_argument(
        "--categories",
        action="append",
        default=None,
        help=(
            "PII categories (repeatable or comma-separated: "
            "email,phone,ssn,credit_card,ipv4,ipv6,jwt,uuid)."
        ),
    )
    p_pseudo.add_argument(
        "--no-rehash",
        action="store_true",
        help="Do not recompute request fingerprints after rewriting bodies.",
    )
    p_pseudo.add_argument(
        "--dry-run", action="store_true", help="Report replacement counts without saving."
    )
    p_pseudo.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_minimize = sub.add_parser(
        "minimize",
        help="Delta-debug a failing cassette to its minimal reproducing interaction subset.",
    )
    p_minimize.add_argument("source", type=Path, help="Input cassette file.")
    p_minimize.add_argument(
        "-o", "--output", type=Path, required=True, help="Output minimized cassette path."
    )
    p_minimize.add_argument(
        "--compact-streams",
        action="store_true",
        help="Coalesce SSE/WebSocket streaming chunks in retained interactions.",
    )
    p_minimize.add_argument(
        "--in-place-candidate",
        type=Path,
        help="Optional candidate path overwritten during delta debugging before each test run.",
    )
    p_minimize.add_argument(
        "--max-steps",
        type=int,
        default=200,
        help="Maximum predicate evaluations (default: 200).",
    )
    p_minimize.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "import":
        return _cmd_import(
            args.source,
            output=args.output,
            fmt=args.fmt,
            llm_only=args.llm_only,
            redact_pii=args.redact_pii,
            gen_test=args.gen_test,
            force=args.force,
        )
    if args.command == "dataset":
        return _cmd_dataset(
            args.target,
            fmt=args.fmt,
            rejected=args.rejected,
            match_by=args.match_by,
            output=args.output,
            min_output_tokens=args.min_output_tokens,
            model=args.model,
            provider=args.provider,
            status_only_2xx=not args.include_errors,
            deduplicate=not args.no_dedupe,
            include_tools=not args.no_tools,
            include_system=not args.no_system,
            redact_pii=args.redact_pii,
            stats_json=args.stats_json,
        )
    if args.command == "policy":
        return _cmd_policy(
            args.target,
            config=args.config,
            fmt=args.fmt,
            as_json=args.as_json,
            output=args.output,
            fail_on_warn=args.fail_on_warn,
            encryption_key=args.encryption_key,
            signing_key=args.signing_key,
        )
    if args.command == "finops":
        return _cmd_finops(
            args.target,
            models=args.models,
            min_prefix_tokens=args.min_prefix_tokens,
            pricing_file=args.pricing_file,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
        )
    if args.command == "pseudonymize":
        return _cmd_pseudonymize(
            args.target,
            salt_env=args.salt_env,
            categories=args.categories,
            rehash=not args.no_rehash,
            dry_run=args.dry_run,
            as_json=args.as_json,
        )
    if args.command == "minimize":
        return _cmd_minimize(
            args.source,
            output=args.output,
            cmd=run_passthrough,
            compact_streams=args.compact_streams,
            in_place_candidate=args.in_place_candidate,
            max_steps=args.max_steps,
            as_json=args.as_json,
        )
    return None
