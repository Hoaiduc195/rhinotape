"""Rhinotape CLI evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p_traj = sub.add_parser(
        "trajectory",
        help="Analyze an agentic cassette trajectory for tool loops, drift, and context bloat.",
    )
    p_traj.add_argument("target", type=Path, help="Input cassette file.")
    p_traj.add_argument(
        "--max-repeat-streak",
        type=int,
        default=3,
        help="Consecutive identical tool call streak that fails (default: 3).",
    )
    p_traj.add_argument(
        "--bloat-ratio",
        type=float,
        default=5.0,
        help="Input-token growth ratio across >=3 turns to flag as context bloat (default: 5.0).",
    )
    p_traj.add_argument("--fail-on-warn", action="store_true", help="Exit 1 on warnings too.")
    p_traj.add_argument("--markdown", action="store_true", dest="as_markdown", help="Markdown.")
    p_traj.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_traj.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_traj.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_ground = sub.add_parser(
        "grounding",
        help="Verify RAG citations, URLs, and numeric/lexical fidelity against prompt context.",
    )
    p_ground.add_argument("target", type=Path, help="Input cassette file.")
    p_ground.add_argument(
        "--context-file",
        action="append",
        type=Path,
        default=[],
        dest="context_files",
        help="Optional extra grounding context text file (repeatable).",
    )
    p_ground.add_argument(
        "--min-lexical-score",
        type=float,
        default=0.0,
        help="Minimum content-word lexical overlap ratio in [0.0, 1.0] (default: 0.0).",
    )
    p_ground.add_argument(
        "--strict-numbers",
        action="store_true",
        help="Fail if decimals or >=3-digit numbers lack context support.",
    )
    p_ground.add_argument(
        "--no-check-urls",
        action="store_true",
        help="Disable URL provenance check against context.",
    )
    p_ground.add_argument(
        "--require-fact",
        action="append",
        default=[],
        dest="required_facts",
        help="Required substring fact expected in assistant responses (repeatable).",
    )
    p_ground.add_argument("--markdown", action="store_true", dest="as_markdown", help="Markdown.")
    p_ground.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_ground.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ground.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_quota = sub.add_parser(
        "quota",
        help="Simulate provider RPM/TPM quotas over recorded cassette traffic.",
    )
    p_quota.add_argument("target", type=Path, help="Input cassette file or directory.")
    p_quota.add_argument(
        "--tier",
        default="openai-tier1",
        help="Quota tier preset name (e.g. openai-tier1, anthropic-tier1, gemini-free).",
    )
    p_quota.add_argument(
        "--burst-interval-ms",
        type=float,
        default=None,
        help="Fixed inter-arrival interval in ms instead of recorded latencies.",
    )
    p_quota.add_argument(
        "--fail-on-throttle",
        action="store_true",
        help="Exit 1 if any simulated calls exceed quota.",
    )
    p_quota.add_argument("--markdown", action="store_true", dest="as_markdown", help="Markdown.")
    p_quota.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_quota.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_quota.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_bundle = sub.add_parser(
        "bundle",
        help="Create, verify, or extract portable scrubbed repro bundles (.tar.gz).",
    )
    bundle_sub = p_bundle.add_subparsers(dest="bundle_action", required=True)

    pb_create = bundle_sub.add_parser("create", help="Build a scrubbed .tar.gz repro bundle.")
    pb_create.add_argument("sources", nargs="+", type=Path, help="Cassette files or directories.")
    pb_create.add_argument("-o", "--output", type=Path, required=True, help="Output .tar.gz path.")
    pb_create.add_argument(
        "--no-redact-pii", action="store_true", help="Skip PII/secret redaction."
    )
    pb_create.add_argument("--no-html", action="store_true", help="Omit HTML trace report.")
    pb_create.add_argument("--no-pytest", action="store_true", help="Omit pytest repro script.")
    pb_create.add_argument("--signing-key", default=None, help="Optional HMAC signing key.")
    pb_create.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")
    pb_create.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    pb_verify = bundle_sub.add_parser("verify", help="Verify repro bundle integrity & signature.")
    pb_verify.add_argument("bundle", type=Path, help="Input .tar.gz bundle.")
    pb_verify.add_argument("--signing-key", default=None, help="Optional HMAC signing key.")
    pb_verify.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    pb_extract = bundle_sub.add_parser("extract", help="Verify and safely extract repro bundle.")
    pb_extract.add_argument("bundle", type=Path, help="Input .tar.gz bundle.")
    pb_extract.add_argument("-o", "--output-dir", type=Path, required=True, dest="output")
    pb_extract.add_argument("--signing-key", default=None, help="Optional HMAC signing key.")
    pb_extract.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_sdiff = sub.add_parser(
        "semantic-diff",
        help="Structural turn-by-turn semantic diff of prompts, responses, and tools.",
    )
    p_sdiff.add_argument("left", type=Path, help="Baseline cassette file.")
    p_sdiff.add_argument("right", type=Path, help="Candidate cassette file.")
    p_sdiff.add_argument("--context", type=int, default=3, help="Unified diff context lines.")
    p_sdiff.add_argument("--markdown", action="store_true", dest="as_markdown", help="Markdown.")
    p_sdiff.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_sdiff.add_argument(
        "--exit-code",
        action="store_true",
        help="Exit 1 when semantic differences are present.",
    )
    p_sdiff.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_textconv = sub.add_parser(
        "textconv",
        help="Render deterministic transcript for Git diff textconv drivers.",
    )
    p_textconv.add_argument("cassette", type=Path, help="Input cassette file.")
    p_textconv.add_argument(
        "--include-timestamps",
        action="store_true",
        help="Include recorded_at timestamp in textconv header.",
    )
    p_textconv.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_shadow = sub.add_parser(
        "shadow",
        help="Replay recorded cassette traffic against a shadow/canary endpoint.",
    )
    p_shadow.add_argument("cassette", type=Path, help="Baseline cassette file.")
    p_shadow.add_argument("--target-url", required=True, help="Target canary base URL.")
    p_shadow.add_argument(
        "--header",
        action="append",
        default=[],
        dest="headers",
        help="Extra HTTP header 'Key: Value' or 'Key=Value' (repeatable).",
    )
    p_shadow.add_argument("--auth-env", default=None, help="Env var holding Bearer token.")
    p_shadow.add_argument("--model-override", default=None, help="Override request JSON model.")
    p_shadow.add_argument(
        "--min-similarity",
        type=float,
        default=0.0,
        help="Minimum normalized response similarity ratio in [0.0, 1.0].",
    )
    p_shadow.add_argument(
        "--require-tool-parity",
        action="store_true",
        help="Fail if shadow tool calls differ from baseline.",
    )
    p_shadow.add_argument(
        "--no-validate-schema",
        action="store_true",
        help="Skip validating shadow output against request-declared JSON schema.",
    )
    p_shadow.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds.")
    p_shadow.add_argument(
        "--save-candidate",
        type=Path,
        default=None,
        help="Save recorded shadow responses to a candidate cassette file.",
    )
    p_shadow.add_argument("--markdown", action="store_true", dest="as_markdown", help="Markdown.")
    p_shadow.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_shadow.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_contracts = sub.add_parser(
        "contracts",
        help="Validate declared tool schemas, arguments, and optional OpenAPI 3.x contracts.",
    )
    p_contracts.add_argument("target", type=Path, help="Input cassette file.")
    p_contracts.add_argument(
        "--openapi",
        type=Path,
        default=None,
        dest="openapi_spec",
        help="Optional OpenAPI 3.x JSON spec path to check parameter drift.",
    )
    p_contracts.add_argument(
        "--require-descriptions",
        action="store_true",
        help="Flag tools missing non-empty descriptions.",
    )
    p_contracts.add_argument(
        "--strict-schema",
        action="store_true",
        help="Enforce additionalProperties=false on declared tool object schemas.",
    )
    p_contracts.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Markdown report.",
    )
    p_contracts.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_contracts.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_contracts.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_guard = sub.add_parser(
        "guardrails",
        help="Scan cassette outputs and tool arguments for SSRF, CMDi, XSS, exfil, and leaks.",
    )
    p_guard.add_argument("target", type=Path, help="Input cassette file.")
    p_guard.add_argument(
        "--canary",
        action="append",
        default=[],
        dest="canary_tokens",
        help="Secret canary token to scan for leakage (repeatable).",
    )
    p_guard.add_argument(
        "--allowed-domain",
        action="append",
        default=[],
        dest="allowed_domains",
        help="Domain allowlisted for markdown image URLs (repeatable).",
    )
    p_guard.add_argument(
        "--no-system-leak-check",
        action="store_true",
        help="Skip verbatim system prompt leak detection.",
    )
    p_guard.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Markdown report.",
    )
    p_guard.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_guard.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_guard.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_metrics = sub.add_parser(
        "metrics",
        help="Export Prometheus / OpenMetrics text exposition from cassettes or SQLite store.",
    )
    p_metrics.add_argument(
        "target",
        type=Path,
        help="Cassette file, directory, or SQLite database (.db/.sqlite/.sqlite3).",
    )
    p_metrics.add_argument("-o", "--output", type=Path, default=None, help="Output .prom path.")
    p_metrics.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_media = sub.add_parser(
        "media",
        help="Inspect inline media or compact only inline images inside a cassette.",
    )
    p_media.add_argument("target", type=Path, help="Input cassette file.")
    p_media.add_argument(
        "--compact",
        action="store_true",
        help="Replace large inline image payloads with 1x1 PNG stubs; preserve non-image media.",
    )
    p_media.add_argument(
        "-o", "--output", type=Path, default=None, help="Output path when --compact is set."
    )
    p_media.add_argument(
        "--min-bytes",
        type=int,
        default=1024,
        help="Minimum decoded image size in bytes to compact (default: 1024).",
    )
    p_media.add_argument(
        "--no-rehash",
        action="store_true",
        help="Keep original request fingerprints after compaction.",
    )
    p_media.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_media.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_snap = sub.add_parser(
        "snapshot",
        help="Update or check golden human-readable Markdown snapshots of cassettes.",
    )
    snap_sub = p_snap.add_subparsers(dest="snapshot_action", required=True)
    for act in ("update", "check"):
        ps = snap_sub.add_parser(act, help=f"{act.capitalize()} golden snapshot from cassette.")
        ps.add_argument("cassette", type=Path, help="Input cassette file.")
        ps.add_argument("-s", "--snapshot", type=Path, required=True, help="Snapshot file path.")
        ps.add_argument("--include-usage", action="store_true", help="Include token/cost footer.")
        ps.add_argument("--no-thinking", action="store_true", help="Omit thinking section.")
        ps.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_slo = sub.add_parser(
        "slo",
        help="Evaluate tail latency (P50/P95/P99), TTFT/TPS, cost, and error-budget SLOs.",
    )
    p_slo.add_argument("target", type=Path, help="Cassette file, directory, or SQLite DB.")
    p_slo.add_argument("--max-p50-ms", type=float, default=None, help="Max P50 latency ms.")
    p_slo.add_argument("--max-p95-ms", type=float, default=None, help="Max P95 latency ms.")
    p_slo.add_argument("--max-p99-ms", type=float, default=None, help="Max P99 latency ms.")
    p_slo.add_argument("--max-p95-ttft-ms", type=float, default=None, help="Max P95 TTFT ms.")
    p_slo.add_argument("--min-p10-tps", type=float, default=None, help="Min P10 tokens/sec.")
    p_slo.add_argument("--max-error-rate", type=float, default=None, help="Max error rate 0..1.")
    p_slo.add_argument("--max-p95-cost", type=float, default=None, help="Max P95 call cost USD.")
    p_slo.add_argument("--markdown", action="store_true", dest="as_markdown", help="Markdown.")
    p_slo.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_slo.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_slo.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_prompts = sub.add_parser(
        "prompts",
        help="Inventory and deduplicate system/developer prompts across a cassette corpus.",
    )
    p_prompts.add_argument("target", type=Path, help="Cassette file, directory, or SQLite DB.")
    p_prompts.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Markdown report.",
    )
    p_prompts.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_prompts.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_prompts.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_batch = sub.add_parser(
        "batch",
        help="Export Batch API JSONL (OpenAI/Anthropic) or import Batch results to cassettes.",
    )
    batch_sub = p_batch.add_subparsers(dest="batch_action", required=True)
    pb_exp = batch_sub.add_parser("export", help="Export cassette(s) to Batch JSONL.")
    pb_exp.add_argument("target", type=Path, help="Cassette file, directory, or SQLite DB.")
    pb_exp.add_argument("-o", "--output", type=Path, required=True, help="Output .jsonl path.")
    pb_exp.add_argument("--format", choices=["openai", "anthropic"], default="openai", dest="fmt")
    pb_exp.add_argument("--prefix", default="req", help="Custom ID prefix (default: req).")
    pb_exp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    pb_exp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    pb_imp = batch_sub.add_parser("import", help="Import OpenAI Batch input+results JSONL.")
    pb_imp.add_argument("requests_jsonl", type=Path, help="Batch requests JSONL.")
    pb_imp.add_argument("results_jsonl", type=Path, help="Batch results JSONL.")
    pb_imp.add_argument("-o", "--output", type=Path, required=True, help="Output cassette path.")
    pb_imp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_failover = sub.add_parser(
        "failover",
        help="Analyze multi-provider failover recovery resilience across cassette error turns.",
    )
    p_failover.add_argument("target", type=Path, help="Input cassette file.")
    p_failover.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Markdown report.",
    )
    p_failover.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_failover.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_failover.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_rubric = sub.add_parser(
        "rubric",
        help="Score a cassette deterministically against quality rubric checks.",
    )
    p_rubric.add_argument("target", type=Path, help="Input cassette file.")
    p_rubric.add_argument("--min-score", type=float, default=0.8, help="Min score in [0..1].")
    p_rubric.add_argument("--min-words", type=int, default=None, help="Minimum word count.")
    p_rubric.add_argument("--max-words", type=int, default=None, help="Maximum word count.")
    p_rubric.add_argument(
        "--require",
        action="append",
        default=[],
        dest="required_patterns",
        help="Required regex pattern in response text (repeatable).",
    )
    p_rubric.add_argument(
        "--forbid",
        action="append",
        default=[],
        dest="forbidden_patterns",
        help="Forbidden regex pattern in response text (repeatable).",
    )
    p_rubric.add_argument("--no-hedging", action="store_true", help="Penalize AI hedging phrases.")
    p_rubric.add_argument(
        "--balanced-fences",
        action="store_true",
        help="Require balanced ``` markdown code fences.",
    )
    p_rubric.add_argument(
        "--must-be-json",
        action="store_true",
        help="Require final assistant text to parse as valid JSON.",
    )
    p_rubric.add_argument("--max-latency-ms", type=float, default=None, help="Max total latency.")
    p_rubric.add_argument("--max-cost-usd", type=float, default=None, help="Max total USD cost.")
    p_rubric.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Markdown report.",
    )
    p_rubric.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_rubric.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_rubric.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_synth = sub.add_parser(
        "synth",
        help="Synthesize a deterministic valid cassette from a JSON Schema file.",
    )
    p_synth.add_argument("schema", type=Path, help="Input JSON Schema .json file.")
    p_synth.add_argument("-o", "--output", type=Path, required=True, help="Output cassette path.")
    p_synth.add_argument(
        "--provider",
        choices=["openai", "anthropic", "gemini"],
        default="openai",
        help="Target LLM format (default: openai).",
    )
    p_synth.add_argument("--model", default=None, help="Optional model name override.")
    p_synth.add_argument(
        "--mode",
        choices=["response", "tools"],
        default="response",
        help="Synthesize structured JSON output or tool-call sequence (default: response).",
    )
    p_synth.add_argument(
        "--prompt",
        default="Generate structured output",
        help="Synthetic user prompt text.",
    )
    p_synth.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default: 0).")
    p_synth.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_context = sub.add_parser(
        "context",
        help="Inspect context-window utilization, prompt composition, growth, and truncation.",
    )
    p_context.add_argument("target", type=Path, help="Cassette file or directory.")
    p_context.add_argument(
        "--warn-utilization",
        type=float,
        default=0.85,
        help="Warning threshold ratio in (0, 1] (default: 0.85).",
    )
    p_context.add_argument(
        "--max-utilization",
        type=float,
        default=None,
        help="Fail with exit 1 if peak context utilization exceeds this ratio.",
    )
    p_context.add_argument(
        "--fail-on-truncated",
        action="store_true",
        help="Fail with exit 1 if any turn output was truncated due to token limits.",
    )
    p_context.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_context.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_context.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_context.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_ci = sub.add_parser(
        "ci-report",
        help="Emit native GitHub Actions, GitLab CodeQuality, or JUnit XML CI reports.",
    )
    p_ci.add_argument("target", type=Path, help="Cassette file or directory.")
    p_ci.add_argument(
        "--format",
        dest="output_format",
        choices=["github", "step-summary", "gitlab", "junit", "json"],
        default="github",
        help="Output CI report format (default: github).",
    )
    p_ci.add_argument(
        "--step-summary-file",
        type=Path,
        default=None,
        help="Optional Markdown file path (e.g. GITHUB_STEP_SUMMARY) to also write.",
    )
    p_ci.add_argument("--max-cost-usd", type=float, default=None, help="Max total suite USD cost.")
    p_ci.add_argument(
        "--max-latency-ms",
        type=float,
        default=None,
        help="Max per-call latency in milliseconds.",
    )
    p_ci.add_argument(
        "--no-guardrails", action="store_true", help="Skip security guardrail checks."
    )
    p_ci.add_argument("--no-truncation", action="store_true", help="Skip output truncation checks.")
    p_ci.add_argument(
        "--warn-only", action="store_true", help="Always exit 0 even when error annotations exist."
    )
    p_ci.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ci.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_lineage = sub.add_parser(
        "lineage",
        help="Stamp and verify cryptographic hash-chained cassette provenance.",
    )
    lineage_sub = p_lineage.add_subparsers(dest="lineage_command", required=True)

    p_lin_stamp = lineage_sub.add_parser("stamp", help="Append a provenance hop to cassette.")
    p_lin_stamp.add_argument("target", type=Path, help="Input cassette file.")
    p_lin_stamp.add_argument("--action", default="record", help="Lifecycle action name.")
    p_lin_stamp.add_argument("--actor", default="rhinotape", help="Actor or workflow identifier.")
    p_lin_stamp.add_argument("--parent", type=Path, default=None, help="Optional parent cassette.")
    p_lin_stamp.add_argument("--git-sha", default=None, help="Optional git commit SHA.")
    p_lin_stamp.add_argument("--note", default="", help="Optional provenance note.")
    p_lin_stamp.add_argument("-o", "--output", type=Path, default=None, help="Output path.")
    p_lin_stamp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_lin_stamp.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette encryption/decryption passphrase.",
    )

    p_lin_verify = lineage_sub.add_parser("verify", help="Verify cassette lineage hash chain.")
    p_lin_verify.add_argument("target", type=Path, help="Cassette file or directory.")
    p_lin_verify.add_argument(
        "--require-lineage",
        action="store_true",
        help="Fail with exit 1 if cassette lacks lineage metadata.",
    )
    p_lin_verify.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_lin_verify.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_lin_verify.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "lineage":
        from rhinotape.lineage import run_lineage_cli

        return run_lineage_cli(
            args.lineage_command,
            args.target,
            action=getattr(args, "action", "record"),
            actor=getattr(args, "actor", "rhinotape"),
            parent=getattr(args, "parent", None),
            git_sha=getattr(args, "git_sha", None),
            note=getattr(args, "note", ""),
            output=getattr(args, "output", None),
            require_lineage=getattr(args, "require_lineage", False),
            as_markdown=getattr(args, "as_markdown", False),
            as_json=getattr(args, "as_json", False),
            encryption_key=getattr(args, "encryption_key", None),
        )
    if args.command == "ci-report":
        from rhinotape.ci_reporters import run_ci_report_cli

        return run_ci_report_cli(
            args.target,
            output_format=args.output_format,
            max_cost_usd=args.max_cost_usd,
            max_latency_ms=args.max_latency_ms,
            check_guardrails=not args.no_guardrails,
            check_truncation=not args.no_truncation,
            step_summary_file=args.step_summary_file,
            warn_only=args.warn_only,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "context":
        from rhinotape.context_window import run_context_cli

        return run_context_cli(
            args.target,
            warn_utilization=args.warn_utilization,
            max_utilization=args.max_utilization,
            fail_on_truncated=args.fail_on_truncated,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "synth":
        from rhinotape.synth import run_synth_cli

        return run_synth_cli(
            args.schema,
            output=args.output,
            prompt=args.prompt,
            provider=args.provider,
            model=args.model,
            mode=args.mode,
            seed=args.seed,
            as_json=args.as_json,
        )
    if args.command == "rubric":
        from rhinotape.rubric import run_rubric_cli

        return run_rubric_cli(
            args.target,
            min_score=args.min_score,
            min_words=args.min_words,
            max_words=args.max_words,
            required_patterns=args.required_patterns,
            forbidden_patterns=args.forbidden_patterns,
            no_hedging=args.no_hedging,
            balanced_fences=args.balanced_fences,
            must_be_json=args.must_be_json,
            max_latency_ms=args.max_latency_ms,
            max_cost_usd=args.max_cost_usd,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "failover":
        from rhinotape.router_sim import run_failover_cli

        return run_failover_cli(
            args.target,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "batch":
        from rhinotape.batch_api import run_batch_cli

        return run_batch_cli(
            args.batch_action,
            target=getattr(args, "target", None),
            output=getattr(args, "output", None),
            fmt=getattr(args, "fmt", "openai"),
            prefix=getattr(args, "prefix", "req"),
            requests_jsonl=getattr(args, "requests_jsonl", None),
            results_jsonl=getattr(args, "results_jsonl", None),
            as_json=getattr(args, "as_json", False),
            encryption_key=getattr(args, "encryption_key", None),
        )
    if args.command == "prompts":
        from rhinotape.prompts import run_prompts_cli

        return run_prompts_cli(
            args.target,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "slo":
        from rhinotape.slo import run_slo_cli

        return run_slo_cli(
            args.target,
            max_p50_ms=args.max_p50_ms,
            max_p95_ms=args.max_p95_ms,
            max_p99_ms=args.max_p99_ms,
            max_p95_ttft_ms=args.max_p95_ttft_ms,
            min_p10_tps=args.min_p10_tps,
            max_error_rate=args.max_error_rate,
            max_p95_cost=args.max_p95_cost,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "snapshot":
        from rhinotape.snapshot import run_snapshot_cli

        return run_snapshot_cli(
            args.snapshot_action,
            args.cassette,
            snapshot_path=args.snapshot,
            include_usage=args.include_usage,
            no_thinking=args.no_thinking,
            encryption_key=args.encryption_key,
        )
    if args.command == "media":
        from rhinotape.multimodal import run_media_cli

        return run_media_cli(
            args.target,
            compact=args.compact,
            output=args.output,
            min_bytes=args.min_bytes,
            no_rehash=args.no_rehash,
            as_json=args.as_json,
            encryption_key=args.encryption_key,
        )
    if args.command == "metrics":
        from rhinotape.metrics import run_metrics_cli

        return run_metrics_cli(
            args.target,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "guardrails":
        from rhinotape.guardrails import run_guardrails_cli

        return run_guardrails_cli(
            args.target,
            canary_tokens=args.canary_tokens,
            allowed_domains=args.allowed_domains,
            no_system_leak_check=args.no_system_leak_check,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "contracts":
        from rhinotape.tool_contracts import run_contracts_cli

        return run_contracts_cli(
            args.target,
            openapi_spec=args.openapi_spec,
            require_descriptions=args.require_descriptions,
            strict_schema=args.strict_schema,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "shadow":
        from rhinotape.shadow import run_shadow_cli

        return run_shadow_cli(
            args.cassette,
            target_url=args.target_url,
            raw_headers=args.headers,
            auth_env=args.auth_env,
            model_override=args.model_override,
            min_similarity=args.min_similarity,
            require_tool_parity=args.require_tool_parity,
            no_validate_schema=args.no_validate_schema,
            timeout_s=args.timeout,
            save_candidate=args.save_candidate,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            encryption_key=args.encryption_key,
        )
    if args.command == "semantic-diff":
        from rhinotape.semantic_diff import run_semantic_diff_cli

        return run_semantic_diff_cli(
            args.left,
            args.right,
            context_lines=args.context,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            exit_code=args.exit_code,
            encryption_key=args.encryption_key,
        )
    if args.command == "textconv":
        from rhinotape.semantic_diff import run_textconv_cli

        return run_textconv_cli(
            args.cassette,
            include_timestamps=args.include_timestamps,
            encryption_key=args.encryption_key,
        )
    if args.command == "bundle":
        from rhinotape.bundle import run_bundle_cli

        return run_bundle_cli(
            args.bundle_action,
            sources=getattr(args, "sources", ()),
            bundle_path=getattr(args, "bundle", None),
            output=getattr(args, "output", None),
            no_redact_pii=getattr(args, "no_redact_pii", False),
            no_html=getattr(args, "no_html", False),
            no_pytest=getattr(args, "no_pytest", False),
            signing_key=getattr(args, "signing_key", None),
            encryption_key=getattr(args, "encryption_key", None),
            as_json=getattr(args, "as_json", False),
        )
    if args.command == "quota":
        from rhinotape.ratelimit import run_quota_cli

        return run_quota_cli(
            args.target,
            tier=args.tier,
            burst_interval_ms=args.burst_interval_ms,
            fail_on_throttle=args.fail_on_throttle,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "grounding":
        from rhinotape.grounding import run_grounding_cli

        return run_grounding_cli(
            args.target,
            context_files=args.context_files,
            min_lexical_score=args.min_lexical_score,
            strict_numbers=args.strict_numbers,
            no_check_urls=args.no_check_urls,
            required_facts=args.required_facts,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "trajectory":
        from rhinotape.trajectory import run_trajectory_cli

        return run_trajectory_cli(
            args.target,
            max_repeat_streak=args.max_repeat_streak,
            bloat_ratio=args.bloat_ratio,
            fail_on_warn=args.fail_on_warn,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    return None
