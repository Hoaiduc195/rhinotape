"""Rhinotape CLI agent tools."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p_tprof = sub.add_parser(
        "tool-profile",
        help="Profile per-tool call frequency, duplicate args, error rate, and payload sizes.",
    )
    p_tprof.add_argument("target", type=Path, help="Cassette file or directory.")
    p_tprof.add_argument(
        "--max-duplicates",
        type=int,
        default=0,
        help="Maximum allowed identical duplicate tool calls (default: 0).",
    )
    p_tprof.add_argument(
        "--max-error-rate",
        type=float,
        default=0.10,
        help="Maximum allowed per-tool error rate in [0, 1] (default: 0.10).",
    )
    p_tprof.add_argument(
        "--strict", action="store_true", help="Exit 1 if duplicate or error-rate thresholds fail."
    )
    p_tprof.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_tprof.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_tprof.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_tprof.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_canary = sub.add_parser(
        "canary-gate",
        help="Evaluate baseline vs canary cassettes and return PROMOTE, HOLD, or ROLLBACK.",
    )
    p_canary.add_argument("baseline", type=Path, help="Baseline cassette file or directory.")
    p_canary.add_argument("canary", type=Path, help="Canary cassette file or directory.")
    p_canary.add_argument(
        "--min-calls",
        type=int,
        default=10,
        help="Minimum canary calls required to promote (default: 10).",
    )
    p_canary.add_argument(
        "--max-error-delta",
        type=float,
        default=0.02,
        help="Max tolerated error-rate increase over baseline (default: 0.02).",
    )
    p_canary.add_argument(
        "--max-latency-increase-pct",
        type=float,
        default=25.0,
        help="Max p95 latency increase percentage over baseline (default: 25.0).",
    )
    p_canary.add_argument(
        "--max-cost-increase-pct",
        type=float,
        default=20.0,
        help="Max average per-call cost increase percentage over baseline (default: 20.0).",
    )
    p_canary.add_argument(
        "--max-js-divergence",
        type=float,
        default=0.35,
        help="Max output Jensen-Shannon divergence (default: 0.35).",
    )
    p_canary.add_argument(
        "--warn-only", action="store_true", help="Always exit 0 regardless of gate outcome."
    )
    p_canary.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_canary.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_canary.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_canary.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_tax = sub.add_parser(
        "taxonomy",
        help="Classify turns by workload intent and estimate light-tier model rightsizing savings.",
    )
    p_tax.add_argument("target", type=Path, help="Cassette file or directory.")
    p_tax.add_argument(
        "--light-model",
        default=None,
        help="Override target light model for rightsizing recommendations.",
    )
    p_tax.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_tax.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_tax.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_tax.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_env = sub.add_parser(
        "env-template",
        help="Inspect fixtures for required keys/secrets and render .env or GitHub workflow.",
    )
    p_env.add_argument("target", type=Path, help="Cassette file or directory.")
    p_env.add_argument(
        "--format",
        choices=["dotenv", "github-workflow", "json"],
        default="dotenv",
        help="Output manifest format (default: dotenv).",
    )
    p_env.add_argument(
        "--mode",
        choices=["all", "replay", "record"],
        default="all",
        help="Filter .env template entries for all, replay, or record (default: all).",
    )
    p_env.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_env.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_mem = sub.add_parser(
        "memory-check",
        help="Verify multi-turn assistant outputs honor user and system constraints.",
    )
    p_mem.add_argument("target", type=Path, help="Cassette file or directory.")
    p_mem.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when violations are detected."
    )
    p_mem.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mem.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_mem.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mem.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_dash = sub.add_parser(
        "dashboard",
        help="Generate an offline HTML5 + SVG executive operations dashboard for a cassette suite.",
    )
    p_dash.add_argument("target", type=Path, help="Cassette file or directory.")
    p_dash.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_dash.add_argument(
        "--title",
        default="rhinotape Suite Operations Dashboard",
        help="Dashboard HTML title.",
    )
    p_dash.add_argument("--json", action="store_true", dest="as_json", help="Output summary JSON.")
    p_dash.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_samp = sub.add_parser(
        "sampling",
        help="Audit temperature/top_p hygiene, token bounds, and determinism seeds.",
    )
    p_samp.add_argument("target", type=Path, help="Cassette file or directory.")
    p_samp.add_argument(
        "--require-seed",
        action="store_true",
        help="Require temperature=0 or an explicit integer seed.",
    )
    p_samp.add_argument(
        "--max-structured-temp",
        type=float,
        default=0.2,
        help="Max allowed temperature for tool/JSON schema turns (default: 0.2).",
    )
    p_samp.add_argument(
        "--strict", action="store_true", help="Exit 1 on warnings as well as errors."
    )
    p_samp.add_argument("--warn-only", action="store_true", help="Exit 0 even when checks fail.")
    p_samp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_samp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_samp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_samp.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_cite = sub.add_parser(
        "citations",
        help="Verify inline source citation bounds, presence, and verbatim quote grounding.",
    )
    p_cite.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cite.add_argument(
        "--require-citations",
        action="store_true",
        help="Require inline citations whenever sources are present.",
    )
    p_cite.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when citation issues fail."
    )
    p_cite.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cite.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cite.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cite.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_rty = sub.add_parser(
        "retry-audit",
        help="Audit client retry storms, non-retryable 4xx retries, and Idempotency-Key headers.",
    )
    p_rty.add_argument("target", type=Path, help="Cassette file or directory.")
    p_rty.add_argument(
        "--max-amplification",
        type=float,
        default=1.5,
        help="Max allowed total/logical request amplification factor (default: 1.5).",
    )
    p_rty.add_argument(
        "--require-idempotency-key",
        action="store_true",
        help="Require Idempotency-Key on all POST requests.",
    )
    p_rty.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when retry anomalies fail."
    )
    p_rty.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_rty.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_rty.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_rty.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_taint = sub.add_parser(
        "taint",
        help="Track cross-turn sensitive fields across tool calls, URLs, and assistant outputs.",
    )
    p_taint.add_argument("target", type=Path, help="Cassette file or directory.")
    p_taint.add_argument(
        "--sensitive-key",
        action="append",
        default=[],
        dest="sensitive_keys",
        help="Additional sensitive field name pattern to taint (repeatable).",
    )
    p_taint.add_argument(
        "--trusted-tool",
        action="append",
        default=[],
        dest="trusted_tools",
        help="Tool name permitted to receive tainted values (repeatable).",
    )
    p_taint.add_argument(
        "--allow-assistant-echo",
        action="store_true",
        help="Allow assistant prose to echo tainted values.",
    )
    p_taint.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when taint egress fails."
    )
    p_taint.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_taint.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_taint.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_taint.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_mine = sub.add_parser(
        "mine-invariants",
        help="Mine empirical suite invariants into policy configs or pytest assertions.",
    )
    p_mine.add_argument("target", type=Path, help="Cassette file or directory.")
    p_mine.add_argument(
        "--headroom-pct",
        type=float,
        default=20.0,
        help="Headroom percentage above observed maxima (default: 20.0).",
    )
    p_mine.add_argument(
        "--format",
        choices=["text", "markdown", "policy-json", "pytest", "json"],
        default="text",
        help="Output format (default: text).",
    )
    p_mine.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mine.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_exp = sub.add_parser(
        "experiment",
        help="Compare control vs treatment cohorts with Welch t-tests and 95%% bootstrap CIs.",
    )
    p_exp.add_argument("control", type=Path, help="Control baseline cassette file or directory.")
    p_exp.add_argument(
        "treatment", type=Path, help="Treatment candidate cassette file or directory."
    )
    p_exp.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level alpha in (0, 1) (default: 0.05).",
    )
    p_exp.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic bootstrap RNG seed (default: 42).",
    )
    p_exp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_exp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_exp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_exp.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_dag = sub.add_parser(
        "tool-dag",
        help="Infer inter-turn tool data dependencies and parallelization latency savings.",
    )
    p_dag.add_argument("target", type=Path, help="Cassette file or directory.")
    p_dag.add_argument(
        "--format",
        choices=["text", "markdown", "mermaid", "json"],
        default="text",
        help="Output format (default: text).",
    )
    p_dag.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_dag.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_ref = sub.add_parser(
        "refusal",
        help="Analyze safety refusals, dual-use over-refusals, missed refusals, and preachy tone.",
    )
    p_ref.add_argument("target", type=Path, help="Cassette file or directory.")
    p_ref.add_argument(
        "--max-over-refusals",
        type=int,
        default=0,
        help="Maximum tolerated dual-use over-refusals (default: 0).",
    )
    p_ref.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when calibration fails."
    )
    p_ref.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_ref.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_ref.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ref.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_emb = sub.add_parser(
        "embeddings",
        help="Audit embedding vector dimensions/norms/collapse and compact float arrays.",
    )
    p_emb.add_argument("target", type=Path, help="Cassette file or directory.")
    p_emb.add_argument(
        "--check-unit-norm",
        action="store_true",
        help="Require embedding vectors to have L2 norm near 1.0.",
    )
    p_emb.add_argument(
        "--compact-output",
        type=Path,
        default=None,
        help="Write a compacted cassette copy to this path.",
    )
    p_emb.add_argument(
        "--decimals",
        type=int,
        default=5,
        help="Decimal places when compacting float vectors (default: 5).",
    )
    p_emb.add_argument(
        "--base64-f32",
        action="store_true",
        help="Compact embedding vectors into IEEE-754 float32 base64 strings.",
    )
    p_emb.add_argument("--warn-only", action="store_true", help="Exit 0 even when checks fail.")
    p_emb.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_emb.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_emb.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_emb.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_lp = sub.add_parser(
        "logprobs",
        help="Analyze token logprob perplexity, entropy, and hallucination confidence spikes.",
    )
    p_lp.add_argument("target", type=Path, help="Cassette file or directory.")
    p_lp.add_argument(
        "--min-mean-prob",
        type=float,
        default=0.50,
        help="Minimum geometric mean token probability per turn (default: 0.50).",
    )
    p_lp.add_argument(
        "--min-token-prob",
        type=float,
        default=0.10,
        help="Minimum non-whitespace token probability threshold (default: 0.10).",
    )
    p_lp.add_argument("--warn-only", action="store_true", help="Exit 0 even when checks fail.")
    p_lp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_lp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_lp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_lp.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_rrk = sub.add_parser(
        "rerank-audit",
        help="Audit cross-encoder reranker top-1 relevance, margin, top_n, and rank shifts.",
    )
    p_rrk.add_argument("target", type=Path, help="Cassette file or directory.")
    p_rrk.add_argument(
        "--min-top-score",
        type=float,
        default=0.25,
        help="Minimum allowed top-1 relevance score (default: 0.25).",
    )
    p_rrk.add_argument(
        "--min-margin",
        type=float,
        default=0.03,
        help="Minimum top-1 minus median relevance score margin (default: 0.03).",
    )
    p_rrk.add_argument("--warn-only", action="store_true", help="Exit 0 even when checks fail.")
    p_rrk.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_rrk.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_rrk.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_rrk.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_pre = sub.add_parser(
        "pre-commit",
        help="Validate staged cassettes for size/schema/secrets/PII or install git hooks.",
    )
    p_pre.add_argument("files", nargs="*", type=Path, help="Staged cassette file paths.")
    p_pre.add_argument(
        "--max-bytes",
        type=int,
        default=5_000_000,
        help="Max allowed staged file byte size (default: 5000000).",
    )
    p_pre.add_argument(
        "--allow-pii",
        action="store_true",
        help="Do not fail staged cassettes on PII pattern hits.",
    )
    p_pre.add_argument(
        "--install-hook",
        type=Path,
        default=None,
        help="Repository root where .git/hooks/pre-commit should be installed.",
    )
    p_pre.add_argument(
        "--force", action="store_true", help="Overwrite an existing unmanaged pre-commit hook."
    )
    p_pre.add_argument(
        "--print-pre-commit-yaml",
        action="store_true",
        help="Print .pre-commit-config.yaml snippet.",
    )
    p_pre.add_argument(
        "--print-gitattributes",
        action="store_true",
        help="Print .gitattributes diff=rhinotape snippet.",
    )
    p_pre.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_pre.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_chg = sub.add_parser(
        "chargeback",
        help="Attribute LLM spend and cache savings per tenant with budget checks and CSV export.",
    )
    p_chg.add_argument("target", type=Path, help="Cassette file or directory.")
    p_chg.add_argument(
        "--budget",
        action="append",
        default=[],
        dest="budgets",
        help="Per-tenant USD budget limit formatted TENANT=USD (repeatable).",
    )
    p_chg.add_argument(
        "--forbid-unattributed",
        action="store_true",
        help="Fail when any call cannot be attributed to a tenant.",
    )
    p_chg.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when budgets or attribution fail."
    )
    p_chg.add_argument(
        "--format",
        choices=["text", "markdown", "csv", "json"],
        default="text",
        help="Output format (default: text).",
    )
    p_chg.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_chg.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "chargeback":
        from rhinotape.chargeback import run_chargeback_cli

        return run_chargeback_cli(
            args.target,
            budget_specs=args.budgets,
            forbid_unattributed=args.forbid_unattributed,
            warn_only=args.warn_only,
            output_format=args.format,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "pre-commit":
        from rhinotape.git_hooks import run_pre_commit_cli

        return run_pre_commit_cli(
            args.files,
            max_bytes=args.max_bytes,
            forbid_pii=not args.allow_pii,
            install_hook=args.install_hook,
            force=args.force,
            print_pre_commit_yaml=args.print_pre_commit_yaml,
            print_gitattributes=args.print_gitattributes,
            as_json=args.as_json,
            encryption_key=args.encryption_key,
        )
    if args.command == "rerank-audit":
        from rhinotape.rerank_audit import run_rerank_audit_cli

        return run_rerank_audit_cli(
            args.target,
            min_top_score=args.min_top_score,
            min_margin=args.min_margin,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "logprobs":
        from rhinotape.logprobs import run_logprobs_cli

        return run_logprobs_cli(
            args.target,
            min_mean_prob=args.min_mean_prob,
            min_token_prob=args.min_token_prob,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "embeddings":
        from rhinotape.embeddings import run_embeddings_cli

        return run_embeddings_cli(
            args.target,
            check_unit_norm=args.check_unit_norm,
            compact_output=args.compact_output,
            decimals=args.decimals,
            to_base64_f32=args.base64_f32,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "refusal":
        from rhinotape.refusal import run_refusal_cli

        return run_refusal_cli(
            args.target,
            max_over_refusals=args.max_over_refusals,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "tool-dag":
        from rhinotape.tool_dag import run_tool_dag_cli

        return run_tool_dag_cli(
            args.target,
            output_format=args.format,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "experiment":
        from rhinotape.experiment import run_experiment_cli

        return run_experiment_cli(
            args.control,
            args.treatment,
            alpha=args.alpha,
            seed=args.seed,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "mine-invariants":
        from rhinotape.invariant_miner import run_mine_invariants_cli

        return run_mine_invariants_cli(
            args.target,
            headroom_pct=args.headroom_pct,
            output_format=args.format,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "taint":
        from rhinotape.taint import run_taint_cli

        return run_taint_cli(
            args.target,
            extra_sensitive_keys=args.sensitive_keys,
            trusted_sink_tools=args.trusted_tools,
            allow_assistant_echo=args.allow_assistant_echo,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "retry-audit":
        from rhinotape.retry_audit import run_retry_audit_cli

        return run_retry_audit_cli(
            args.target,
            max_amplification=args.max_amplification,
            require_idempotency_key=args.require_idempotency_key,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "citations":
        from rhinotape.citations import run_citations_cli

        return run_citations_cli(
            args.target,
            require_citations=args.require_citations,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "sampling":
        from rhinotape.sampling import run_sampling_cli

        return run_sampling_cli(
            args.target,
            require_seed=args.require_seed,
            max_structured_temperature=args.max_structured_temp,
            strict=args.strict,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "dashboard":
        from rhinotape.dashboard import run_dashboard_cli

        return run_dashboard_cli(
            args.target,
            output=args.output,
            title=args.title,
            as_json=args.as_json,
            encryption_key=args.encryption_key,
        )
    if args.command == "memory-check":
        from rhinotape.memory_check import run_memory_check_cli

        return run_memory_check_cli(
            args.target,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "env-template":
        from rhinotape.env_manifest import run_env_template_cli

        return run_env_template_cli(
            args.target,
            output_format=args.format,
            mode=args.mode,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "taxonomy":
        from rhinotape.taxonomy import run_taxonomy_cli

        return run_taxonomy_cli(
            args.target,
            light_model=args.light_model,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "canary-gate":
        from rhinotape.canary import run_canary_gate_cli

        return run_canary_gate_cli(
            args.baseline,
            args.canary,
            min_calls=args.min_calls,
            max_error_delta=args.max_error_delta,
            max_latency_increase_pct=args.max_latency_increase_pct,
            max_cost_increase_pct=args.max_cost_increase_pct,
            max_js_divergence=args.max_js_divergence,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "tool-profile":
        from rhinotape.tool_profiler import run_tool_profile_cli

        return run_tool_profile_cli(
            args.target,
            max_duplicate_calls=args.max_duplicates,
            max_tool_error_rate=args.max_error_rate,
            strict=args.strict,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    return None
