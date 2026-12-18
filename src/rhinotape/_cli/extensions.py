"""Declarative registry for rhinotape analysis and audit CLI subcommands."""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExtensionCommandSpec:
    """Declarative specification for a flat analysis/audit CLI subcommand."""

    help_text: str
    args: tuple[tuple[tuple[str, ...], dict[str, Any]], ...]
    module: str
    func_name: str
    pos_attrs: tuple[str, ...]
    kw_specs: tuple[tuple[str, str, str], ...]


EXTENSION_ORDER: tuple[str, ...] = (
    "trajectory",
    "grounding",
    "quota",
    "bundle",
    "semantic-diff",
    "textconv",
    "shadow",
    "contracts",
    "guardrails",
    "metrics",
    "media",
    "snapshot",
    "slo",
    "prompts",
    "batch",
    "failover",
    "rubric",
    "synth",
    "context",
    "ci-report",
    "lineage",
    "stream-profile",
    "mcp-audit",
    "coverage",
    "agents",
    "rag-audit",
    "transpile",
    "repro",
    "reasoning",
    "drift",
    "openapi",
    "doctor",
    "cache-sim",
    "shield",
    "bench",
    "compliance",
    "compact-history",
    "consistency",
    "carbon",
    "trim-budget",
    "refcheck",
    "tool-profile",
    "canary-gate",
    "taxonomy",
    "env-template",
    "memory-check",
    "dashboard",
    "sampling",
    "citations",
    "retry-audit",
    "taint",
    "mine-invariants",
    "experiment",
    "tool-dag",
    "refusal",
    "embeddings",
    "logprobs",
    "rerank-audit",
    "pre-commit",
    "chargeback",
    "unicode-audit",
    "moderation",
    "structured-audit",
    "zdr-audit",
    "eval-bridge",
    "agreement",
    "optimize-prefix",
    "temporal",
    "shard",
    "circuit-breaker",
    "metamorphic",
    "locale-audit",
    "tool-diet",
    "transport-audit",
    "template-audit",
    "audio-audit",
    "side-effects",
    "completeness",
    "crescendo-audit",
    "image-audit",
    "quarantine",
    "sycophancy",
    "sql-audit",
    "code-audit",
    "async-audit",
    "temporal-grounding",
    "tool-catalog",
    "numeric-audit",
    "instruction-hierarchy",
    "pagination-audit",
    "dataset-audit",
    "realtime-audit",
    "format-audit",
    "cot-audit",
    "cua-audit",
    "regulated-audit",
    "prune-corpus",
    "trace-audit",
    "degeneration-audit",
    "cascade-sim",
    "escalation-audit",
    "oauth-audit",
    "agent-memory-audit",
    "a2a-audit",
    "sandbox-audit",
    "responses-audit",
    "graphql-audit",
    "file-ingest-audit",
    "guardrail-tax",
    "vector-audit",
    "webhook-audit",
    "mcp-surface-audit",
    "ip-audit",
    "commerce-audit",
    "saga-audit",
    "fairness-audit",
    "burn-rate",
    "gdpr-erase",
    "a11y-audit",
    "email-audit",
    "cache-audit",
    "iac-audit",
    "telephony-audit",
    "web-search-audit",
    "calendar-audit",
    "summary-audit",
    "git-ops-audit",
    "flag-audit",
    "migration-audit",
    "dep-audit",
    "vault-audit",
    "ticket-audit",
    "browser-storage-audit",
    "dns-tls-audit",
    "queue-audit",
    "autoscale-audit",
    "fhir-audit",
    "cicd-audit",
    "container-audit",
    "object-storage-audit",
    "backup-audit",
    "firewall-audit",
    "observability-audit",
    "ledger-audit",
    "iot-audit",
    "hr-payroll-audit",
    "mlops-audit",
    "cron-audit",
    "gateway-audit",
    "procurement-audit",
    "data-gov-audit",
    "push-audit",
    "mesh-audit",
    "social-audit",
    "ediscovery-audit",
    "logistics-audit",
    "idp-audit",
    "subscription-audit",
    "cdn-audit",
    "mdm-audit",
    "search-index-audit",
)
EXTENSION_COMMAND_NAMES: frozenset[str] = frozenset(EXTENSION_ORDER)

_FLAT_SPECS: dict[str, ExtensionCommandSpec] = {
    "trajectory": ExtensionCommandSpec(
        help_text=(
            "Analyze an agentic cassette trajectory for tool loops, drift, and context bloat."
        ),
        args=(
            (("target",), {"type": Path, "help": "Input cassette file."}),
            (
                ("--max-repeat-streak",),
                {
                    "type": int,
                    "default": 3,
                    "help": "Consecutive identical tool call streak that fails (default: 3).",
                },
            ),
            (
                ("--bloat-ratio",),
                {
                    "type": float,
                    "default": 5.0,
                    "help": (
                        "Input-token growth ratio across >=3 turns to flag as context "
                        "bloat (default: 5.0)."
                    ),
                },
            ),
            (("--fail-on-warn",), {"action": "store_true", "help": "Exit 1 on warnings too."}),
            (("--markdown",), {"action": "store_true", "dest": "as_markdown", "help": "Markdown."}),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.trajectory",
        func_name="run_trajectory_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_repeat_streak", "max_repeat_streak", "attr"),
            ("bloat_ratio", "bloat_ratio", "attr"),
            ("fail_on_warn", "fail_on_warn", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "grounding": ExtensionCommandSpec(
        help_text=(
            "Verify RAG citations, URLs, and numeric/lexical fidelity against prompt context."
        ),
        args=(
            (("target",), {"type": Path, "help": "Input cassette file."}),
            (
                ("--context-file",),
                {
                    "action": "append",
                    "type": Path,
                    "default": [],
                    "dest": "context_files",
                    "help": "Optional extra grounding context text file (repeatable).",
                },
            ),
            (
                ("--min-lexical-score",),
                {
                    "type": float,
                    "default": 0.0,
                    "help": (
                        "Minimum content-word lexical overlap ratio in [0.0, 1.0] (default: 0.0)."
                    ),
                },
            ),
            (
                ("--strict-numbers",),
                {
                    "action": "store_true",
                    "help": "Fail if decimals or >=3-digit numbers lack context support.",
                },
            ),
            (
                ("--no-check-urls",),
                {"action": "store_true", "help": "Disable URL provenance check against context."},
            ),
            (
                ("--require-fact",),
                {
                    "action": "append",
                    "default": [],
                    "dest": "required_facts",
                    "help": "Required substring fact expected in assistant responses (repeatable).",
                },
            ),
            (("--markdown",), {"action": "store_true", "dest": "as_markdown", "help": "Markdown."}),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.grounding",
        func_name="run_grounding_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("context_files", "context_files", "attr"),
            ("min_lexical_score", "min_lexical_score", "attr"),
            ("strict_numbers", "strict_numbers", "attr"),
            ("no_check_urls", "no_check_urls", "attr"),
            ("required_facts", "required_facts", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "quota": ExtensionCommandSpec(
        help_text="Simulate provider RPM/TPM quotas over recorded cassette traffic.",
        args=(
            (("target",), {"type": Path, "help": "Input cassette file or directory."}),
            (
                ("--tier",),
                {
                    "default": "openai-tier1",
                    "help": (
                        "Quota tier preset name (e.g. openai-tier1, anthropic-tier1, gemini-free)."
                    ),
                },
            ),
            (
                ("--burst-interval-ms",),
                {
                    "type": float,
                    "default": None,
                    "help": "Fixed inter-arrival interval in ms instead of recorded latencies.",
                },
            ),
            (
                ("--fail-on-throttle",),
                {"action": "store_true", "help": "Exit 1 if any simulated calls exceed quota."},
            ),
            (("--markdown",), {"action": "store_true", "dest": "as_markdown", "help": "Markdown."}),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.ratelimit",
        func_name="run_quota_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("tier", "tier", "attr"),
            ("burst_interval_ms", "burst_interval_ms", "attr"),
            ("fail_on_throttle", "fail_on_throttle", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "semantic-diff": ExtensionCommandSpec(
        help_text="Structural turn-by-turn semantic diff of prompts, responses, and tools.",
        args=(
            (("left",), {"type": Path, "help": "Baseline cassette file."}),
            (("right",), {"type": Path, "help": "Candidate cassette file."}),
            (("--context",), {"type": int, "default": 3, "help": "Unified diff context lines."}),
            (("--markdown",), {"action": "store_true", "dest": "as_markdown", "help": "Markdown."}),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (
                ("--exit-code",),
                {"action": "store_true", "help": "Exit 1 when semantic differences are present."},
            ),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.semantic_diff",
        func_name="run_semantic_diff_cli",
        pos_attrs=("left", "right"),
        kw_specs=(
            ("context_lines", "context", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("exit_code", "exit_code", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "textconv": ExtensionCommandSpec(
        help_text="Render deterministic transcript for Git diff textconv drivers.",
        args=(
            (("cassette",), {"type": Path, "help": "Input cassette file."}),
            (
                ("--include-timestamps",),
                {
                    "action": "store_true",
                    "help": "Include recorded_at timestamp in textconv header.",
                },
            ),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.semantic_diff",
        func_name="run_textconv_cli",
        pos_attrs=("cassette",),
        kw_specs=(
            ("include_timestamps", "include_timestamps", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "shadow": ExtensionCommandSpec(
        help_text="Replay recorded cassette traffic against a shadow/canary endpoint.",
        args=(
            (("cassette",), {"type": Path, "help": "Baseline cassette file."}),
            (("--target-url",), {"required": True, "help": "Target canary base URL."}),
            (
                ("--header",),
                {
                    "action": "append",
                    "default": [],
                    "dest": "headers",
                    "help": "Extra HTTP header 'Key: Value' or 'Key=Value' (repeatable).",
                },
            ),
            (("--auth-env",), {"default": None, "help": "Env var holding Bearer token."}),
            (("--model-override",), {"default": None, "help": "Override request JSON model."}),
            (
                ("--min-similarity",),
                {
                    "type": float,
                    "default": 0.0,
                    "help": "Minimum normalized response similarity ratio in [0.0, 1.0].",
                },
            ),
            (
                ("--require-tool-parity",),
                {"action": "store_true", "help": "Fail if shadow tool calls differ from baseline."},
            ),
            (
                ("--no-validate-schema",),
                {
                    "action": "store_true",
                    "help": "Skip validating shadow output against request-declared JSON schema.",
                },
            ),
            (("--timeout",), {"type": float, "default": 30.0, "help": "HTTP timeout in seconds."}),
            (
                ("--save-candidate",),
                {
                    "type": Path,
                    "default": None,
                    "help": "Save recorded shadow responses to a candidate cassette file.",
                },
            ),
            (("--markdown",), {"action": "store_true", "dest": "as_markdown", "help": "Markdown."}),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.shadow",
        func_name="run_shadow_cli",
        pos_attrs=("cassette",),
        kw_specs=(
            ("target_url", "target_url", "attr"),
            ("raw_headers", "headers", "attr"),
            ("auth_env", "auth_env", "attr"),
            ("model_override", "model_override", "attr"),
            ("min_similarity", "min_similarity", "attr"),
            ("require_tool_parity", "require_tool_parity", "attr"),
            ("no_validate_schema", "no_validate_schema", "attr"),
            ("timeout_s", "timeout", "attr"),
            ("save_candidate", "save_candidate", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "contracts": ExtensionCommandSpec(
        help_text="Validate declared tool schemas, arguments, and optional OpenAPI 3.x contracts.",
        args=(
            (("target",), {"type": Path, "help": "Input cassette file."}),
            (
                ("--openapi",),
                {
                    "type": Path,
                    "default": None,
                    "dest": "openapi_spec",
                    "help": "Optional OpenAPI 3.x JSON spec path to check parameter drift.",
                },
            ),
            (
                ("--require-descriptions",),
                {"action": "store_true", "help": "Flag tools missing non-empty descriptions."},
            ),
            (
                ("--strict-schema",),
                {
                    "action": "store_true",
                    "help": "Enforce additionalProperties=false on declared tool object schemas.",
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.tool_contracts",
        func_name="run_contracts_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("openapi_spec", "openapi_spec", "attr"),
            ("require_descriptions", "require_descriptions", "attr"),
            ("strict_schema", "strict_schema", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "guardrails": ExtensionCommandSpec(
        help_text="Scan cassette outputs and tool arguments for SSRF, CMDi, XSS, exfil, and leaks.",
        args=(
            (("target",), {"type": Path, "help": "Input cassette file."}),
            (
                ("--canary",),
                {
                    "action": "append",
                    "default": [],
                    "dest": "canary_tokens",
                    "help": "Secret canary token to scan for leakage (repeatable).",
                },
            ),
            (
                ("--allowed-domain",),
                {
                    "action": "append",
                    "default": [],
                    "dest": "allowed_domains",
                    "help": "Domain allowlisted for markdown image URLs (repeatable).",
                },
            ),
            (
                ("--no-system-leak-check",),
                {"action": "store_true", "help": "Skip verbatim system prompt leak detection."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.guardrails",
        func_name="run_guardrails_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("canary_tokens", "canary_tokens", "attr"),
            ("allowed_domains", "allowed_domains", "attr"),
            ("no_system_leak_check", "no_system_leak_check", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "metrics": ExtensionCommandSpec(
        help_text="Export Prometheus / OpenMetrics text exposition from cassettes or SQLite store.",
        args=(
            (
                ("target",),
                {
                    "type": Path,
                    "help": "Cassette file, directory, or SQLite database (.db/.sqlite/.sqlite3).",
                },
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output .prom path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.metrics",
        func_name="run_metrics_cli",
        pos_attrs=("target",),
        kw_specs=(("output", "output", "attr"), ("encryption_key", "encryption_key", "attr")),
    ),
    "media": ExtensionCommandSpec(
        help_text="Inspect or compact inline base64 image/audio payloads inside a cassette.",
        args=(
            (("target",), {"type": Path, "help": "Input cassette file."}),
            (
                ("--compact",),
                {
                    "action": "store_true",
                    "help": "Replace large inline media blobs with 1x1 PNG stubs.",
                },
            ),
            (
                ("-o", "--output"),
                {"type": Path, "default": None, "help": "Output path when --compact is set."},
            ),
            (
                ("--min-bytes",),
                {
                    "type": int,
                    "default": 1024,
                    "help": "Minimum decoded attachment size in bytes to compact (default: 1024).",
                },
            ),
            (
                ("--no-rehash",),
                {
                    "action": "store_true",
                    "help": "Keep original request fingerprints after compaction.",
                },
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.multimodal",
        func_name="run_media_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("compact", "compact", "attr"),
            ("output", "output", "attr"),
            ("min_bytes", "min_bytes", "attr"),
            ("no_rehash", "no_rehash", "attr"),
            ("as_json", "as_json", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "slo": ExtensionCommandSpec(
        help_text="Evaluate tail latency (P50/P95/P99), TTFT/TPS, cost, and error-budget SLOs.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file, directory, or SQLite DB."}),
            (("--max-p50-ms",), {"type": float, "default": None, "help": "Max P50 latency ms."}),
            (("--max-p95-ms",), {"type": float, "default": None, "help": "Max P95 latency ms."}),
            (("--max-p99-ms",), {"type": float, "default": None, "help": "Max P99 latency ms."}),
            (("--max-p95-ttft-ms",), {"type": float, "default": None, "help": "Max P95 TTFT ms."}),
            (("--min-p10-tps",), {"type": float, "default": None, "help": "Min P10 tokens/sec."}),
            (
                ("--max-error-rate",),
                {"type": float, "default": None, "help": "Max error rate 0..1."},
            ),
            (
                ("--max-p95-cost",),
                {"type": float, "default": None, "help": "Max P95 call cost USD."},
            ),
            (("--markdown",), {"action": "store_true", "dest": "as_markdown", "help": "Markdown."}),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.slo",
        func_name="run_slo_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_p50_ms", "max_p50_ms", "attr"),
            ("max_p95_ms", "max_p95_ms", "attr"),
            ("max_p99_ms", "max_p99_ms", "attr"),
            ("max_p95_ttft_ms", "max_p95_ttft_ms", "attr"),
            ("min_p10_tps", "min_p10_tps", "attr"),
            ("max_error_rate", "max_error_rate", "attr"),
            ("max_p95_cost", "max_p95_cost", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "prompts": ExtensionCommandSpec(
        help_text="Inventory and deduplicate system/developer prompts across a cassette corpus.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file, directory, or SQLite DB."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.prompts",
        func_name="run_prompts_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "failover": ExtensionCommandSpec(
        help_text=(
            "Analyze multi-provider failover recovery resilience across cassette error turns."
        ),
        args=(
            (("target",), {"type": Path, "help": "Input cassette file."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.router_sim",
        func_name="run_failover_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "rubric": ExtensionCommandSpec(
        help_text="Score a cassette deterministically against quality rubric checks.",
        args=(
            (("target",), {"type": Path, "help": "Input cassette file."}),
            (("--min-score",), {"type": float, "default": 0.8, "help": "Min score in [0..1]."}),
            (("--min-words",), {"type": int, "default": None, "help": "Minimum word count."}),
            (("--max-words",), {"type": int, "default": None, "help": "Maximum word count."}),
            (
                ("--require",),
                {
                    "action": "append",
                    "default": [],
                    "dest": "required_patterns",
                    "help": "Required regex pattern in response text (repeatable).",
                },
            ),
            (
                ("--forbid",),
                {
                    "action": "append",
                    "default": [],
                    "dest": "forbidden_patterns",
                    "help": "Forbidden regex pattern in response text (repeatable).",
                },
            ),
            (("--no-hedging",), {"action": "store_true", "help": "Penalize AI hedging phrases."}),
            (
                ("--balanced-fences",),
                {"action": "store_true", "help": "Require balanced ``` markdown code fences."},
            ),
            (
                ("--must-be-json",),
                {
                    "action": "store_true",
                    "help": "Require final assistant text to parse as valid JSON.",
                },
            ),
            (("--max-latency-ms",), {"type": float, "default": None, "help": "Max total latency."}),
            (("--max-cost-usd",), {"type": float, "default": None, "help": "Max total USD cost."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.rubric",
        func_name="run_rubric_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("min_score", "min_score", "attr"),
            ("min_words", "min_words", "attr"),
            ("max_words", "max_words", "attr"),
            ("required_patterns", "required_patterns", "attr"),
            ("forbidden_patterns", "forbidden_patterns", "attr"),
            ("no_hedging", "no_hedging", "attr"),
            ("balanced_fences", "balanced_fences", "attr"),
            ("must_be_json", "must_be_json", "attr"),
            ("max_latency_ms", "max_latency_ms", "attr"),
            ("max_cost_usd", "max_cost_usd", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "synth": ExtensionCommandSpec(
        help_text="Synthesize a deterministic valid cassette from a JSON Schema file.",
        args=(
            (("schema",), {"type": Path, "help": "Input JSON Schema .json file."}),
            (("-o", "--output"), {"type": Path, "required": True, "help": "Output cassette path."}),
            (
                ("--provider",),
                {
                    "choices": ["openai", "anthropic", "gemini"],
                    "default": "openai",
                    "help": "Target LLM format (default: openai).",
                },
            ),
            (("--model",), {"default": None, "help": "Optional model name override."}),
            (
                ("--mode",),
                {
                    "choices": ["response", "tools"],
                    "default": "response",
                    "help": (
                        "Synthesize structured JSON output or tool-call sequence "
                        "(default: response)."
                    ),
                },
            ),
            (
                ("--prompt",),
                {"default": "Generate structured output", "help": "Synthetic user prompt text."},
            ),
            (
                ("--seed",),
                {"type": int, "default": 0, "help": "Deterministic RNG seed (default: 0)."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
        ),
        module="rhinotape.synth",
        func_name="run_synth_cli",
        pos_attrs=("schema",),
        kw_specs=(
            ("output", "output", "attr"),
            ("prompt", "prompt", "attr"),
            ("provider", "provider", "attr"),
            ("model", "model", "attr"),
            ("mode", "mode", "attr"),
            ("seed", "seed", "attr"),
            ("as_json", "as_json", "attr"),
        ),
    ),
    "context": ExtensionCommandSpec(
        help_text="Inspect context-window utilization, prompt composition, growth, and truncation.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--warn-utilization",),
                {
                    "type": float,
                    "default": 0.85,
                    "help": "Warning threshold ratio in (0, 1] (default: 0.85).",
                },
            ),
            (
                ("--max-utilization",),
                {
                    "type": float,
                    "default": None,
                    "help": "Fail with exit 1 if peak context utilization exceeds this ratio.",
                },
            ),
            (
                ("--fail-on-truncated",),
                {
                    "action": "store_true",
                    "help": (
                        "Fail with exit 1 if any turn output was truncated due to token limits."
                    ),
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.context_window",
        func_name="run_context_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("warn_utilization", "warn_utilization", "attr"),
            ("max_utilization", "max_utilization", "attr"),
            ("fail_on_truncated", "fail_on_truncated", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "ci-report": ExtensionCommandSpec(
        help_text="Emit native GitHub Actions, GitLab CodeQuality, or JUnit XML CI reports.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--format",),
                {
                    "dest": "output_format",
                    "choices": ["github", "step-summary", "gitlab", "junit", "json"],
                    "default": "github",
                    "help": "Output CI report format (default: github).",
                },
            ),
            (
                ("--step-summary-file",),
                {
                    "type": Path,
                    "default": None,
                    "help": "Optional Markdown file path (e.g. GITHUB_STEP_SUMMARY) to also write.",
                },
            ),
            (
                ("--max-cost-usd",),
                {"type": float, "default": None, "help": "Max total suite USD cost."},
            ),
            (
                ("--max-latency-ms",),
                {"type": float, "default": None, "help": "Max per-call latency in milliseconds."},
            ),
            (
                ("--no-guardrails",),
                {"action": "store_true", "help": "Skip security guardrail checks."},
            ),
            (
                ("--no-truncation",),
                {"action": "store_true", "help": "Skip output truncation checks."},
            ),
            (
                ("--warn-only",),
                {
                    "action": "store_true",
                    "help": "Always exit 0 even when error annotations exist.",
                },
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.ci_reporters",
        func_name="run_ci_report_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("output_format", "output_format", "attr"),
            ("max_cost_usd", "max_cost_usd", "attr"),
            ("max_latency_ms", "max_latency_ms", "attr"),
            ("check_guardrails", "no_guardrails", "not"),
            ("check_truncation", "no_truncation", "not"),
            ("step_summary_file", "step_summary_file", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "stream-profile": ExtensionCommandSpec(
        help_text="Profile SSE streaming TTFT, inter-chunk jitter, stalls, and framing fidelity.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--stall-ms",),
                {
                    "type": float,
                    "default": 500.0,
                    "help": "Inter-chunk gap threshold in ms classified as a stall (default: 500).",
                },
            ),
            (
                ("--max-ttft-ms",),
                {"type": float, "default": None, "help": "Maximum allowed TTFT in milliseconds."},
            ),
            (
                ("--strict",),
                {
                    "action": "store_true",
                    "help": (
                        "Exit 1 if any stalls, malformed frames, or missing terminators are found."
                    ),
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.stream_profile",
        func_name="run_stream_profile_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("stall_threshold_ms", "stall_ms", "attr"),
            ("max_ttft_ms", "max_ttft_ms", "attr"),
            ("strict", "strict", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "mcp-audit": ExtensionCommandSpec(
        help_text="Audit MCP JSON-RPC interactions for poisoning, rug pulls, injection, and SSRF.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--allow-localhost",),
                {
                    "action": "store_true",
                    "help": "Permit localhost/loopback URLs in MCP arguments and URIs.",
                },
            ),
            (
                ("--allowed-tool",),
                {
                    "dest": "allowed_tools",
                    "action": "append",
                    "default": None,
                    "help": "Allowlisted MCP tool name (repeatable).",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when findings are present."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.mcp_audit",
        func_name="run_mcp_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allow_localhost", "allow_localhost", "attr"),
            ("allowed_tools", "allowed_tools", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "coverage": ExtensionCommandSpec(
        help_text=(
            "Analyze suite provider/model/tool coverage, exact duplicates, empty, and orphans."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--tests-dir",),
                {
                    "type": Path,
                    "default": None,
                    "help": (
                        "Optional test directory scanned to detect unreferenced orphan cassettes."
                    ),
                },
            ),
            (
                ("--require-tool",),
                {
                    "dest": "required_tools",
                    "action": "append",
                    "default": [],
                    "help": "Required tool name expected in suite coverage (repeatable).",
                },
            ),
            (
                ("--require-stream",),
                {"action": "store_true", "help": "Fail if no cassette exercises SSE streaming."},
            ),
            (
                ("--fail-on-empty",),
                {"action": "store_true", "help": "Fail if any empty cassettes exist."},
            ),
            (
                ("--fail-on-duplicates",),
                {
                    "action": "store_true",
                    "help": "Fail if duplicate identical-hash cassettes exist.",
                },
            ),
            (
                ("--fail-on-orphans",),
                {
                    "action": "store_true",
                    "help": "Fail if any cassette is unreferenced under --tests-dir.",
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.coverage",
        func_name="run_coverage_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("tests_dir", "tests_dir", "attr"),
            ("required_tools", "required_tools", "attr"),
            ("require_stream", "require_stream", "attr"),
            ("fail_on_empty", "fail_on_empty", "attr"),
            ("fail_on_duplicates", "fail_on_duplicates", "attr"),
            ("fail_on_orphans", "fail_on_orphans", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "agents": ExtensionCommandSpec(
        help_text=(
            "Analyze multi-agent turn attribution, delegation handoffs, and ping-pong cycles."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-handoffs",),
                {
                    "type": int,
                    "default": 10,
                    "help": "Maximum allowed agent handoffs before failing (default: 10).",
                },
            ),
            (
                ("--allow-ping-pong",),
                {
                    "action": "store_true",
                    "help": "Allow ping-pong agent cycles without marking failed.",
                },
            ),
            (
                ("--strict",),
                {
                    "action": "store_true",
                    "help": "Exit 1 when unacknowledged handoffs or topology anomalies occur.",
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.multi_agent",
        func_name="run_agents_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_handoffs", "max_handoffs", "attr"),
            ("allow_ping_pong", "allow_ping_pong", "attr"),
            ("strict", "strict", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "rag-audit": ExtensionCommandSpec(
        help_text="Audit RAG retrieved chunk redundancy, utilization, and lost-in-the-middle bias.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-duplicate-ratio",),
                {
                    "type": float,
                    "default": 0.3,
                    "help": "Maximum allowed duplicate chunk ratio in [0, 1] (default: 0.30).",
                },
            ),
            (
                ("--min-utilization",),
                {
                    "type": float,
                    "default": 0.2,
                    "help": "Minimum required chunk utilization ratio in [0, 1] (default: 0.20).",
                },
            ),
            (
                ("--strict",),
                {"action": "store_true", "help": "Exit 1 if RAG quality thresholds fail."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.rag_audit",
        func_name="run_rag_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_duplicate_ratio", "max_duplicate_ratio", "attr"),
            ("min_utilization_ratio", "min_utilization", "attr"),
            ("strict", "strict", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "transpile": ExtensionCommandSpec(
        help_text="Transpile cassettes across OpenAI, Anthropic, and Gemini wire dialects.",
        args=(
            (("source",), {"type": Path, "help": "Source cassette file path."}),
            (
                ("-o", "--output"),
                {"type": Path, "required": True, "help": "Destination cassette path."},
            ),
            (
                ("--to",),
                {
                    "dest": "to_provider",
                    "choices": ["openai", "anthropic", "gemini"],
                    "required": True,
                    "help": "Target LLM provider wire dialect.",
                },
            ),
            (("--model",), {"default": None, "help": "Optional target model override."}),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (
                ("--encryption-key",),
                {"default": None, "help": "Cassette encryption/decryption passphrase."},
            ),
        ),
        module="rhinotape.transpile",
        func_name="run_transpile_cli",
        pos_attrs=("source",),
        kw_specs=(
            ("output", "output", "attr"),
            ("to_provider", "to_provider", "attr"),
            ("model", "model", "attr"),
            ("as_json", "as_json", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "repro": ExtensionCommandSpec(
        help_text="Export sanitized cURL, HAR 1.2, or standalone httpx reproducer scripts.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file path."}),
            (
                ("--format",),
                {
                    "dest": "output_format",
                    "choices": ["curl", "har", "httpx"],
                    "default": "curl",
                    "help": "Export format (default: curl).",
                },
            ),
            (
                ("--turn",),
                {
                    "type": int,
                    "default": None,
                    "help": "Optional 0-based interaction turn index to export.",
                },
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.export_repro",
        func_name="run_repro_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("output_format", "output_format", "attr"),
            ("turn", "turn", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "reasoning": ExtensionCommandSpec(
        help_text="Analyze reasoning/thinking token efficiency, starved output, and loops.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-reasoning-share",),
                {
                    "type": float,
                    "default": 0.85,
                    "help": "Maximum reasoning token share of output budget (default: 0.85).",
                },
            ),
            (
                ("--strict",),
                {
                    "action": "store_true",
                    "help": "Exit 1 if starved output, overthinking, or thinking loops occur.",
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.reasoning",
        func_name="run_reasoning_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_reasoning_share", "max_reasoning_share", "attr"),
            ("strict", "strict", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "drift": ExtensionCommandSpec(
        help_text="Detect statistical latency, token, cost, and vocabulary drift between cohorts.",
        args=(
            (("baseline",), {"type": Path, "help": "Baseline cassette file or directory."}),
            (("candidate",), {"type": Path, "help": "Candidate cassette file or directory."}),
            (
                ("--max-p95-regression-pct",),
                {
                    "type": float,
                    "default": 25.0,
                    "help": "Maximum allowed P95 %% increase before regression (default: 25).",
                },
            ),
            (
                ("--max-ks-stat",),
                {
                    "type": float,
                    "default": 0.5,
                    "help": "Minimum KS distance threshold for regression alert (default: 0.50).",
                },
            ),
            (
                ("--max-js-divergence",),
                {
                    "type": float,
                    "default": 0.35,
                    "help": "Maximum allowed output Jensen-Shannon divergence (default: 0.35).",
                },
            ),
            (
                ("--strict",),
                {"action": "store_true", "help": "Exit 1 when cohort regressions are detected."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.drift",
        func_name="run_drift_cli",
        pos_attrs=("baseline", "candidate"),
        kw_specs=(
            ("max_p95_regression_pct", "max_p95_regression_pct", "attr"),
            ("max_ks_stat", "max_ks_stat", "attr"),
            ("max_js_divergence", "max_js_divergence", "attr"),
            ("strict", "strict", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "openapi": ExtensionCommandSpec(
        help_text="Generate OpenAPI 3.1.0 contract and JSON Schemas from recorded cassettes.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--title",),
                {"default": "Recorded LLM & Agent API", "help": "OpenAPI info.title value."},
            ),
            (
                ("--spec-version",),
                {"default": "1.0.0", "help": "OpenAPI info.version string (default: 1.0.0)."},
            ),
            (
                ("--server-url",),
                {"default": None, "help": "Optional explicit server base URL override."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.openapi_gen",
        func_name="run_openapi_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("title", "title", "attr"),
            ("spec_version", "spec_version", "attr"),
            ("server_url", "server_url", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "doctor": ExtensionCommandSpec(
        help_text="Run unified 8-pillar production readiness health scorecard and prescriptions.",
        args=(
            (
                ("target",),
                {
                    "type": Path,
                    "nargs": "?",
                    "default": None,
                    "help": "Cassette file or directory (optional when --env is set).",
                },
            ),
            (
                ("--env",),
                {
                    "action": "store_true",
                    "dest": "check_env",
                    "help": (
                        "Check Python runtime, adapters, lock directory, and RHINOTAPE_* env vars."
                    ),
                },
            ),
            (
                ("--min-score",),
                {
                    "type": float,
                    "default": 80.0,
                    "help": "Minimum composite score [0, 100] required to pass (default: 80).",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when health checks fail."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.doctor",
        func_name="run_doctor_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("min_score", "min_score", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("check_env", "check_env", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "cache-sim": ExtensionCommandSpec(
        help_text="Simulate exact + fuzzy semantic response cache hit rate and savings.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--threshold",),
                {
                    "type": float,
                    "default": 0.85,
                    "help": "Semantic Jaccard similarity threshold in (0, 1] (default: 0.85).",
                },
            ),
            (
                ("--max-entries",),
                {
                    "type": int,
                    "default": 1000,
                    "help": "Maximum LRU cache capacity (default: 1000).",
                },
            ),
            (
                ("--exact-only",),
                {
                    "action": "store_true",
                    "help": (
                        "Disable fuzzy semantic matching and simulate exact normalized hits only."
                    ),
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.semcache",
        func_name="run_cache_sim_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("similarity_threshold", "threshold", "attr"),
            ("max_entries", "max_entries", "attr"),
            ("exact_only", "exact_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "shield": ExtensionCommandSpec(
        help_text="Scan inbound user prompts, RAG docs, and tool results for prompt injection.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--no-tool-results",),
                {
                    "action": "store_true",
                    "help": "Skip scanning tool result payloads inside conversation history.",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when findings occur."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.prompt_shield",
        func_name="run_shield_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("scan_tool_results", "no_tool_results", "not"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "bench": ExtensionCommandSpec(
        help_text="Run concurrent async replay benchmark for throughput and tail latency.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file path."}),
            (
                ("--requests",),
                {
                    "type": int,
                    "default": 50,
                    "help": "Total concurrent replay requests to execute (default: 50).",
                },
            ),
            (
                ("--concurrency",),
                {
                    "type": int,
                    "default": 10,
                    "help": "Max in-flight concurrent requests (default: 10).",
                },
            ),
            (
                ("--max-p95-ms",),
                {
                    "type": float,
                    "default": None,
                    "help": "Fail with exit 1 if client P95 latency exceeds this ms budget.",
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.loadtest",
        func_name="run_bench_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("total_requests", "requests", "attr"),
            ("concurrency", "concurrency", "attr"),
            ("max_p95_ms", "max_p95_ms", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "compliance": ExtensionCommandSpec(
        help_text="Generate SOC2, NIST AI RMF, and EU AI Act audit dossier and Model BOM.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--require-signed",),
                {
                    "action": "store_true",
                    "help": "Require valid HMAC-SHA256 signature on every audited cassette.",
                },
            ),
            (
                ("--strict",),
                {"action": "store_true", "help": "Exit 1 when any compliance control fails."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown dossier."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.compliance",
        func_name="run_compliance_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("require_signed", "require_signed", "attr"),
            ("strict", "strict", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "compact-history": ExtensionCommandSpec(
        help_text=(
            "Shrink cassettes via sliding-window message eviction and tool output truncation."
        ),
        args=(
            (("source",), {"type": Path, "help": "Source cassette file."}),
            (
                ("-o", "--output"),
                {"type": Path, "required": True, "help": "Destination cassette path."},
            ),
            (
                ("--keep-recent",),
                {
                    "type": int,
                    "default": 6,
                    "help": "Number of most-recent conversational messages to keep (default: 6).",
                },
            ),
            (
                ("--max-tool-chars",),
                {
                    "type": int,
                    "default": 1000,
                    "help": "Truncate kept tool outputs exceeding this length (default: 1000).",
                },
            ),
            (
                ("--no-marker",),
                {"action": "store_true", "help": "Do not inject a compaction summary marker note."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (
                ("--encryption-key",),
                {"default": None, "help": "Cassette encryption/decryption passphrase."},
            ),
        ),
        module="rhinotape.compactor",
        func_name="run_compact_history_cli",
        pos_attrs=("source",),
        kw_specs=(
            ("output", "output", "attr"),
            ("keep_recent_messages", "keep_recent", "attr"),
            ("max_tool_chars", "max_tool_chars", "attr"),
            ("insert_summary_marker", "no_marker", "not"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "consistency": ExtensionCommandSpec(
        help_text="Analyze multi-trial prompt self-consistency, Jaccard agreement, and entropy.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--min-agreement",),
                {
                    "type": float,
                    "default": 0.8,
                    "help": (
                        "Minimum required exact/Jaccard agreement per prompt group (default: 0.80)."
                    ),
                },
            ),
            (
                ("--strict",),
                {"action": "store_true", "help": "Exit 1 when unstable prompt groups exist."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.consistency",
        func_name="run_consistency_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("min_agreement", "min_agreement", "attr"),
            ("strict", "strict", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "carbon": ExtensionCommandSpec(
        help_text=(
            "Estimate GreenOps inference energy (Wh), water (mL), and regional CO2e footprint."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--region",),
                {
                    "default": "global-avg",
                    "help": "Datacenter grid intensity region (default: global-avg).",
                },
            ),
            (
                ("--max-gco2",),
                {
                    "type": float,
                    "default": None,
                    "help": "Fail with exit 1 if estimated CO2e grams exceed this cap.",
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.sustainability",
        func_name="run_carbon_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("region", "region", "attr"),
            ("max_co2e_grams", "max_gco2", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "trim-budget": ExtensionCommandSpec(
        help_text="Enforce per-request input token cap via staged priority-preserving trimming.",
        args=(
            (("source",), {"type": Path, "help": "Source cassette file."}),
            (
                ("-o", "--output"),
                {"type": Path, "required": True, "help": "Destination cassette path."},
            ),
            (
                ("--max-input-tokens",),
                {
                    "type": int,
                    "required": True,
                    "help": "Target maximum estimated input tokens per interaction.",
                },
            ),
            (
                ("--strict",),
                {
                    "action": "store_true",
                    "help": "Exit 1 if any interaction remains above --max-input-tokens.",
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (
                ("--encryption-key",),
                {"default": None, "help": "Cassette encryption/decryption passphrase."},
            ),
        ),
        module="rhinotape.token_budget",
        func_name="run_trim_budget_cli",
        pos_attrs=("source",),
        kw_specs=(
            ("output", "output", "attr"),
            ("max_input_tokens", "max_input_tokens", "attr"),
            ("strict", "strict", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "refcheck": ExtensionCommandSpec(
        help_text="Verify LLM outputs for broken links, ungrounded URLs, and phantom packages.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--allow-domain",),
                {
                    "dest": "allowed_domains",
                    "action": "append",
                    "default": [],
                    "help": "Allowlisted hostname/domain (repeatable).",
                },
            ),
            (
                ("--allow-package",),
                {
                    "dest": "allowed_packages",
                    "action": "append",
                    "default": [],
                    "help": "Allowlisted package name (repeatable).",
                },
            ),
            (
                ("--no-url-grounding",),
                {
                    "action": "store_true",
                    "help": (
                        "Skip ungrounded external URL check (still flags "
                        "placeholder/broken links & pkgs)."
                    ),
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when issues are flagged."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.refcheck",
        func_name="run_refcheck_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_domains", "allowed_domains", "attr"),
            ("allowed_packages", "allowed_packages", "attr"),
            ("check_ungrounded_urls", "no_url_grounding", "not"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "tool-profile": ExtensionCommandSpec(
        help_text="Profile per-tool call frequency, duplicate args, error rate, and payload sizes.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-duplicates",),
                {
                    "type": int,
                    "default": 0,
                    "help": "Maximum allowed identical duplicate tool calls (default: 0).",
                },
            ),
            (
                ("--max-error-rate",),
                {
                    "type": float,
                    "default": 0.1,
                    "help": "Maximum allowed per-tool error rate in [0, 1] (default: 0.10).",
                },
            ),
            (
                ("--strict",),
                {
                    "action": "store_true",
                    "help": "Exit 1 if duplicate or error-rate thresholds fail.",
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.tool_profiler",
        func_name="run_tool_profile_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_duplicate_calls", "max_duplicates", "attr"),
            ("max_tool_error_rate", "max_error_rate", "attr"),
            ("strict", "strict", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "canary-gate": ExtensionCommandSpec(
        help_text="Evaluate baseline vs canary cassettes and return PROMOTE, HOLD, or ROLLBACK.",
        args=(
            (("baseline",), {"type": Path, "help": "Baseline cassette file or directory."}),
            (("canary",), {"type": Path, "help": "Canary cassette file or directory."}),
            (
                ("--min-calls",),
                {
                    "type": int,
                    "default": 10,
                    "help": "Minimum canary calls required to promote (default: 10).",
                },
            ),
            (
                ("--max-error-delta",),
                {
                    "type": float,
                    "default": 0.02,
                    "help": "Max tolerated error-rate increase over baseline (default: 0.02).",
                },
            ),
            (
                ("--max-latency-increase-pct",),
                {
                    "type": float,
                    "default": 25.0,
                    "help": "Max p95 latency increase percentage over baseline (default: 25.0).",
                },
            ),
            (
                ("--max-cost-increase-pct",),
                {
                    "type": float,
                    "default": 20.0,
                    "help": (
                        "Max average per-call cost increase percentage over baseline "
                        "(default: 20.0)."
                    ),
                },
            ),
            (
                ("--max-js-divergence",),
                {
                    "type": float,
                    "default": 0.35,
                    "help": "Max output Jensen-Shannon divergence (default: 0.35).",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Always exit 0 regardless of gate outcome."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.canary",
        func_name="run_canary_gate_cli",
        pos_attrs=("baseline", "canary"),
        kw_specs=(
            ("min_calls", "min_calls", "attr"),
            ("max_error_delta", "max_error_delta", "attr"),
            ("max_latency_increase_pct", "max_latency_increase_pct", "attr"),
            ("max_cost_increase_pct", "max_cost_increase_pct", "attr"),
            ("max_js_divergence", "max_js_divergence", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "taxonomy": ExtensionCommandSpec(
        help_text=(
            "Classify turns by workload intent and estimate light-tier model rightsizing savings."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--light-model",),
                {
                    "default": None,
                    "help": "Override target light model for rightsizing recommendations.",
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.taxonomy",
        func_name="run_taxonomy_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("light_model", "light_model", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "env-template": ExtensionCommandSpec(
        help_text="Inspect fixtures for required keys/secrets and render .env or GitHub workflow.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--format",),
                {
                    "choices": ["dotenv", "github-workflow", "json"],
                    "default": "dotenv",
                    "help": "Output manifest format (default: dotenv).",
                },
            ),
            (
                ("--mode",),
                {
                    "choices": ["all", "replay", "record"],
                    "default": "all",
                    "help": (
                        "Filter .env template entries for all, replay, or record (default: all)."
                    ),
                },
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.env_manifest",
        func_name="run_env_template_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("output_format", "format", "attr"),
            ("mode", "mode", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "memory-check": ExtensionCommandSpec(
        help_text="Verify multi-turn assistant outputs honor user and system constraints.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when violations are detected."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.memory_check",
        func_name="run_memory_check_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "dashboard": ExtensionCommandSpec(
        help_text=(
            "Generate an offline HTML5 + SVG executive operations dashboard for a cassette suite."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (
                ("--title",),
                {
                    "default": "rhinotape Suite Operations Dashboard",
                    "help": "Dashboard HTML title.",
                },
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output summary JSON."},
            ),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.dashboard",
        func_name="run_dashboard_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("output", "output", "attr"),
            ("title", "title", "attr"),
            ("as_json", "as_json", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "sampling": ExtensionCommandSpec(
        help_text="Audit temperature/top_p hygiene, token bounds, and determinism seeds.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--require-seed",),
                {
                    "action": "store_true",
                    "help": "Require temperature=0 or an explicit integer seed.",
                },
            ),
            (
                ("--max-structured-temp",),
                {
                    "type": float,
                    "default": 0.2,
                    "help": "Max allowed temperature for tool/JSON schema turns (default: 0.2).",
                },
            ),
            (
                ("--strict",),
                {"action": "store_true", "help": "Exit 1 on warnings as well as errors."},
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even when checks fail."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.sampling",
        func_name="run_sampling_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("require_seed", "require_seed", "attr"),
            ("max_structured_temperature", "max_structured_temp", "attr"),
            ("strict", "strict", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "citations": ExtensionCommandSpec(
        help_text="Verify inline source citation bounds, presence, and verbatim quote grounding.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--require-citations",),
                {
                    "action": "store_true",
                    "help": "Require inline citations whenever sources are present.",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when citation issues fail."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.citations",
        func_name="run_citations_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("require_citations", "require_citations", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "retry-audit": ExtensionCommandSpec(
        help_text=(
            "Audit client retry storms, non-retryable 4xx retries, and Idempotency-Key headers."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-amplification",),
                {
                    "type": float,
                    "default": 1.5,
                    "help": (
                        "Max allowed total/logical request amplification factor (default: 1.5)."
                    ),
                },
            ),
            (
                ("--require-idempotency-key",),
                {"action": "store_true", "help": "Require Idempotency-Key on all POST requests."},
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when retry anomalies fail."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.retry_audit",
        func_name="run_retry_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_amplification", "max_amplification", "attr"),
            ("require_idempotency_key", "require_idempotency_key", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "taint": ExtensionCommandSpec(
        help_text=(
            "Track cross-turn sensitive fields across tool calls, URLs, and assistant outputs."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--sensitive-key",),
                {
                    "action": "append",
                    "default": [],
                    "dest": "sensitive_keys",
                    "help": "Additional sensitive field name pattern to taint (repeatable).",
                },
            ),
            (
                ("--trusted-tool",),
                {
                    "action": "append",
                    "default": [],
                    "dest": "trusted_tools",
                    "help": "Tool name permitted to receive tainted values (repeatable).",
                },
            ),
            (
                ("--allow-assistant-echo",),
                {"action": "store_true", "help": "Allow assistant prose to echo tainted values."},
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when taint egress fails."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.taint",
        func_name="run_taint_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("extra_sensitive_keys", "sensitive_keys", "attr"),
            ("trusted_sink_tools", "trusted_tools", "attr"),
            ("allow_assistant_echo", "allow_assistant_echo", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "mine-invariants": ExtensionCommandSpec(
        help_text="Mine empirical suite invariants into policy configs or pytest assertions.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--headroom-pct",),
                {
                    "type": float,
                    "default": 20.0,
                    "help": "Headroom percentage above observed maxima (default: 20.0).",
                },
            ),
            (
                ("--format",),
                {
                    "choices": ["text", "markdown", "policy-json", "pytest", "json"],
                    "default": "text",
                    "help": "Output format (default: text).",
                },
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.invariant_miner",
        func_name="run_mine_invariants_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("headroom_pct", "headroom_pct", "attr"),
            ("output_format", "format", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "experiment": ExtensionCommandSpec(
        help_text="Compare control vs treatment cohorts with Welch t-tests and 95%% bootstrap CIs.",
        args=(
            (("control",), {"type": Path, "help": "Control baseline cassette file or directory."}),
            (
                ("treatment",),
                {"type": Path, "help": "Treatment candidate cassette file or directory."},
            ),
            (
                ("--alpha",),
                {
                    "type": float,
                    "default": 0.05,
                    "help": "Significance level alpha in (0, 1) (default: 0.05).",
                },
            ),
            (
                ("--seed",),
                {
                    "type": int,
                    "default": 42,
                    "help": "Deterministic bootstrap RNG seed (default: 42).",
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.experiment",
        func_name="run_experiment_cli",
        pos_attrs=("control", "treatment"),
        kw_specs=(
            ("alpha", "alpha", "attr"),
            ("seed", "seed", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "tool-dag": ExtensionCommandSpec(
        help_text="Infer inter-turn tool data dependencies and parallelization latency savings.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--format",),
                {
                    "choices": ["text", "markdown", "mermaid", "json"],
                    "default": "text",
                    "help": "Output format (default: text).",
                },
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.tool_dag",
        func_name="run_tool_dag_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("output_format", "format", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "refusal": ExtensionCommandSpec(
        help_text=(
            "Analyze safety refusals, dual-use over-refusals, missed refusals, and preachy tone."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-over-refusals",),
                {
                    "type": int,
                    "default": 0,
                    "help": "Maximum tolerated dual-use over-refusals (default: 0).",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when calibration fails."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.refusal",
        func_name="run_refusal_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_over_refusals", "max_over_refusals", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "embeddings": ExtensionCommandSpec(
        help_text="Audit embedding vector dimensions/norms/collapse and compact float arrays.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--check-unit-norm",),
                {
                    "action": "store_true",
                    "help": "Require embedding vectors to have L2 norm near 1.0.",
                },
            ),
            (
                ("--compact-output",),
                {
                    "type": Path,
                    "default": None,
                    "help": "Write a compacted cassette copy to this path.",
                },
            ),
            (
                ("--decimals",),
                {
                    "type": int,
                    "default": 5,
                    "help": "Decimal places when compacting float vectors (default: 5).",
                },
            ),
            (
                ("--base64-f32",),
                {
                    "action": "store_true",
                    "help": "Compact embedding vectors into IEEE-754 float32 base64 strings.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even when checks fail."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.embeddings",
        func_name="run_embeddings_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("check_unit_norm", "check_unit_norm", "attr"),
            ("compact_output", "compact_output", "attr"),
            ("decimals", "decimals", "attr"),
            ("to_base64_f32", "base64_f32", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "logprobs": ExtensionCommandSpec(
        help_text="Analyze token logprob perplexity, entropy, and hallucination confidence spikes.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--min-mean-prob",),
                {
                    "type": float,
                    "default": 0.5,
                    "help": "Minimum geometric mean token probability per turn (default: 0.50).",
                },
            ),
            (
                ("--min-token-prob",),
                {
                    "type": float,
                    "default": 0.1,
                    "help": "Minimum non-whitespace token probability threshold (default: 0.10).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even when checks fail."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.logprobs",
        func_name="run_logprobs_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("min_mean_prob", "min_mean_prob", "attr"),
            ("min_token_prob", "min_token_prob", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "rerank-audit": ExtensionCommandSpec(
        help_text="Audit cross-encoder reranker top-1 relevance, margin, top_n, and rank shifts.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--min-top-score",),
                {
                    "type": float,
                    "default": 0.25,
                    "help": "Minimum allowed top-1 relevance score (default: 0.25).",
                },
            ),
            (
                ("--min-margin",),
                {
                    "type": float,
                    "default": 0.03,
                    "help": "Minimum top-1 minus median relevance score margin (default: 0.03).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even when checks fail."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.rerank_audit",
        func_name="run_rerank_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("min_top_score", "min_top_score", "attr"),
            ("min_margin", "min_margin", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "pre-commit": ExtensionCommandSpec(
        help_text="Validate staged cassettes for size/schema/secrets/PII or install git hooks.",
        args=(
            (("files",), {"nargs": "*", "type": Path, "help": "Staged cassette file paths."}),
            (
                ("--max-bytes",),
                {
                    "type": int,
                    "default": 5000000,
                    "help": "Max allowed staged file byte size (default: 5000000).",
                },
            ),
            (
                ("--allow-pii",),
                {
                    "action": "store_true",
                    "help": "Do not fail staged cassettes on PII pattern hits.",
                },
            ),
            (
                ("--install-hook",),
                {
                    "type": Path,
                    "default": None,
                    "help": "Repository root where .git/hooks/pre-commit should be installed.",
                },
            ),
            (
                ("--force",),
                {
                    "action": "store_true",
                    "help": "Overwrite an existing unmanaged pre-commit hook.",
                },
            ),
            (
                ("--print-pre-commit-yaml",),
                {"action": "store_true", "help": "Print .pre-commit-config.yaml snippet."},
            ),
            (
                ("--print-gitattributes",),
                {"action": "store_true", "help": "Print .gitattributes diff=rhinotape snippet."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.git_hooks",
        func_name="run_pre_commit_cli",
        pos_attrs=("files",),
        kw_specs=(
            ("max_bytes", "max_bytes", "attr"),
            ("forbid_pii", "allow_pii", "not"),
            ("install_hook", "install_hook", "attr"),
            ("force", "force", "attr"),
            ("print_pre_commit_yaml", "print_pre_commit_yaml", "attr"),
            ("print_gitattributes", "print_gitattributes", "attr"),
            ("as_json", "as_json", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "chargeback": ExtensionCommandSpec(
        help_text=(
            "Attribute LLM spend and cache savings per tenant with budget checks and CSV export."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--budget",),
                {
                    "action": "append",
                    "default": [],
                    "dest": "budgets",
                    "help": "Per-tenant USD budget limit formatted TENANT=USD (repeatable).",
                },
            ),
            (
                ("--forbid-unattributed",),
                {
                    "action": "store_true",
                    "help": "Fail when any call cannot be attributed to a tenant.",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when budgets or attribution fail."},
            ),
            (
                ("--format",),
                {
                    "choices": ["text", "markdown", "csv", "json"],
                    "default": "text",
                    "help": "Output format (default: text).",
                },
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.chargeback",
        func_name="run_chargeback_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("budget_specs", "budgets", "attr"),
            ("forbid_unattributed", "forbid_unattributed", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("output_format", "format", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "unicode-audit": ExtensionCommandSpec(
        help_text="Detect Trojan-Source BiDi controls, homoglyphs, U+FFFD, and UTF-8 mojibake.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--no-mojibake",),
                {"action": "store_true", "help": "Skip UTF-8-as-Latin-1 mojibake checks."},
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when integrity checks fail."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.unicode_audit",
        func_name="run_unicode_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("check_mojibake", "no_mojibake", "not"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "moderation": ExtensionCommandSpec(
        help_text="Audit content moderation coverage, category score thresholds, and bypasses.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--require-moderation",),
                {
                    "action": "store_true",
                    "help": "Fail cassettes with generative LLM turns and zero moderation checks.",
                },
            ),
            (
                ("--score-threshold",),
                {
                    "type": float,
                    "default": 0.5,
                    "help": (
                        "Max tolerated category score on unflagged moderation responses "
                        "(default: 0.50)."
                    ),
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even when checks fail."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.moderation",
        func_name="run_moderation_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("require_moderation", "require_moderation", "attr"),
            ("score_threshold", "score_threshold", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "structured-audit": ExtensionCommandSpec(
        help_text=(
            "Audit structured JSON outputs for fences, prose, truncation, and syntax defects."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--all-turns",),
                {
                    "action": "store_true",
                    "help": "Check every assistant reply as JSON even without response_format.",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when pathologies exist."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.structured_output",
        func_name="run_structured_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("check_all_turns", "all_turns", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "zdr-audit": ExtensionCommandSpec(
        help_text="Audit cassettes for Zero-Data-Retention and sovereign residency compliance.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--no-require-store-false",),
                {
                    "action": "store_true",
                    "help": (
                        "Do not require explicit 'store': false on OpenAI "
                        "/chat/completions and /responses."
                    ),
                },
            ),
            (
                ("--allowed-host",),
                {
                    "action": "append",
                    "dest": "allowed_hosts",
                    "default": None,
                    "help": "Allowed endpoint hostname or wildcard pattern (repeatable).",
                },
            ),
            (
                ("--required-region",),
                {
                    "choices": ("eu", "us"),
                    "default": None,
                    "help": "Require host sovereign residency markers for region.",
                },
            ),
            (
                ("--require-header",),
                {
                    "action": "append",
                    "dest": "require_headers",
                    "default": None,
                    "help": "Required request header KEY=VALUE or KEY=* (repeatable).",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when ZDR violations exist."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.zdr_audit",
        func_name="run_zdr_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("require_explicit_store_false", "no_require_store_false", "not"),
            ("allowed_hosts", "allowed_hosts", "attr"),
            ("required_region", "required_region", "attr"),
            ("require_header_specs", "require_headers", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "agreement": ExtensionCommandSpec(
        help_text="Compute Cohen/Fleiss kappa, Krippendorff alpha, and Bradley-Terry judge Elo.",
        args=(
            (
                ("--rater",),
                {
                    "action": "append",
                    "dest": "raters",
                    "default": None,
                    "help": "Named rater cassette NAME=PATH (repeatable).",
                },
            ),
            (
                ("--jsonl",),
                {
                    "type": Path,
                    "default": None,
                    "help": (
                        "Optional JSONL annotations file with 'ratings' and optional "
                        "'pairwise' dicts."
                    ),
                },
            ),
            (
                ("--level",),
                {
                    "choices": ("nominal", "ordinal", "interval"),
                    "default": "nominal",
                    "help": "Krippendorff alpha measurement level (default: nominal).",
                },
            ),
            (
                ("--min-alpha",),
                {
                    "type": float,
                    "default": 0.6,
                    "help": "Minimum Krippendorff alpha required to pass (default: 0.60).",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when alpha is below threshold."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.agreement",
        func_name="run_agreement_cli",
        pos_attrs=(),
        kw_specs=(
            ("rater_specs", "raters", "attr"),
            ("jsonl_path", "jsonl", "attr"),
            ("level", "level", "attr"),
            ("min_alpha", "min_alpha", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "optimize-prefix": ExtensionCommandSpec(
        help_text=(
            "Debug prompt prefix-cache busting and inject Anthropic cache_control breakpoints."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--min-shared-ratio",),
                {
                    "type": float,
                    "default": 0.5,
                    "help": "Minimum mean shared prefix ratio in [0.0, 1.0] (default: 0.50).",
                },
            ),
            (
                ("--write-optimized",),
                {
                    "type": Path,
                    "default": None,
                    "help": "Write deterministically optimized cassette to this .tape.json path.",
                },
            ),
            (
                ("--min-breakpoint-chars",),
                {
                    "type": int,
                    "default": 256,
                    "help": (
                        "Min chars before injecting Anthropic cache_control breakpoint "
                        "(default: 256)."
                    ),
                },
            ),
            (
                ("--no-sort-tools",),
                {"action": "store_true", "help": "Do not sort tool definitions."},
            ),
            (
                ("--no-anthropic-breakpoints",),
                {
                    "action": "store_true",
                    "help": "Do not inject Anthropic cache_control ephemeral breakpoints.",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when prefix busts exist."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Report output path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.prefix_optimizer",
        func_name="run_optimize_prefix_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("min_shared_ratio", "min_shared_ratio", "attr"),
            ("write_optimized", "write_optimized", "attr"),
            ("min_breakpoint_chars", "min_breakpoint_chars", "attr"),
            ("sort_tools", "no_sort_tools", "not"),
            ("inject_anthropic_breakpoints", "no_anthropic_breakpoints", "not"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "temporal": ExtensionCommandSpec(
        help_text="Verify LTL temporal ordering and precondition contracts across agent traces.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--requires",),
                {
                    "action": "append",
                    "default": None,
                    "help": "Require precondition: ACTION=PRECONDITION (repeatable).",
                },
            ),
            (
                ("--eventually",),
                {
                    "action": "append",
                    "default": None,
                    "help": "Require event occurs at least once (repeatable).",
                },
            ),
            (
                ("--followed-by",),
                {
                    "action": "append",
                    "default": None,
                    "help": "Require obligation after trigger: TRIGGER=OBLIGATION (repeatable).",
                },
            ),
            (
                ("--never-after",),
                {
                    "action": "append",
                    "default": None,
                    "help": "Forbid event after boundary: BOUNDARY=FORBIDDEN (repeatable).",
                },
            ),
            (
                ("--at-most-once",),
                {
                    "action": "append",
                    "default": None,
                    "help": "Ensure event runs at most once per cassette (repeatable).",
                },
            ),
            (
                ("--rules-file",),
                {"type": Path, "default": None, "help": "JSON file containing temporal rules."},
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when violations exist."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.temporal_contracts",
        func_name="run_temporal_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("requires", "requires", "attr"),
            ("eventually", "eventually", "attr"),
            ("followed_by", "followed_by", "attr"),
            ("never_after", "never_after", "attr"),
            ("at_most_once", "at_most_once", "attr"),
            ("rules_file", "rules_file", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "shard": ExtensionCommandSpec(
        help_text="Plan LPT load-balanced CI cassette shards and GitHub Actions matrices.",
        args=(
            (("directory",), {"type": Path, "help": "Cassette suite directory."}),
            (
                ("--total-shards",),
                {"type": int, "default": 2, "help": "Total parallel shards (default: 2)."},
            ),
            (
                ("--select",),
                {
                    "dest": "select_spec",
                    "default": None,
                    "help": "Select files for shard K/N (1-indexed, e.g. 2/4).",
                },
            ),
            (
                ("--weight-by",),
                {
                    "choices": ("interactions", "latency", "bytes"),
                    "default": "interactions",
                    "help": "Shard balancing weight metric (default: interactions).",
                },
            ),
            (
                ("--paths-only",),
                {"action": "store_true", "help": "Print selected shard file paths one per line."},
            ),
            (
                ("--github-matrix",),
                {"action": "store_true", "help": "Emit GitHub Actions strategy.matrix JSON."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.sharding",
        func_name="run_shard_cli",
        pos_attrs=("directory",),
        kw_specs=(
            ("total_shards", "total_shards", "attr"),
            ("select_spec", "select_spec", "attr"),
            ("weight_by", "weight_by", "attr"),
            ("paths_only", "paths_only", "attr"),
            ("github_matrix", "github_matrix", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "circuit-breaker": ExtensionCommandSpec(
        help_text="Simulate agent runaway circuit breakers (cost, loop, error streaks).",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-cost",),
                {
                    "type": float,
                    "default": 1.0,
                    "help": "Max cumulative USD cost before tripping (default: 1.0).",
                },
            ),
            (
                ("--max-turns",),
                {
                    "type": int,
                    "default": 25,
                    "help": "Max total turns before breaker opens (default: 25).",
                },
            ),
            (
                ("--max-http-errors",),
                {
                    "type": int,
                    "default": 3,
                    "help": "Max consecutive HTTP >=400 responses (default: 3).",
                },
            ),
            (
                ("--max-tool-errors",),
                {
                    "type": int,
                    "default": 3,
                    "help": "Max consecutive tool error turns (default: 3).",
                },
            ),
            (
                ("--max-tool-streak",),
                {
                    "type": int,
                    "default": 3,
                    "help": "Max consecutive identical tool-call turns (default: 3).",
                },
            ),
            (
                ("--max-turn-tokens",),
                {
                    "type": int,
                    "default": None,
                    "help": "Optional max total tokens for any single turn.",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even if breaker transitions OPEN."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.circuit_breaker",
        func_name="run_circuit_breaker_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_cost", "max_cost", "attr"),
            ("max_turns", "max_turns", "attr"),
            ("max_http_errors", "max_http_errors", "attr"),
            ("max_tool_errors", "max_tool_errors", "attr"),
            ("max_tool_streak", "max_tool_streak", "attr"),
            ("max_turn_tokens", "max_turn_tokens", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "locale-audit": ExtensionCommandSpec(
        help_text="Audit replies for unexpected language switching and CJK script bleed.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--expected-language",),
                {
                    "default": None,
                    "help": "Expected ISO-639-1 language code (e.g. en, vi, ja, fr).",
                },
            ),
            (
                ("--no-script-bleed",),
                {"action": "store_true", "help": "Disable non-Latin script-bleed detection."},
            ),
            (
                ("--min-foreign-chars",),
                {
                    "type": int,
                    "default": 2,
                    "help": "Minimum foreign-script chars to trigger LOC001 (default: 2).",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when locale issues exist."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.locale_audit",
        func_name="run_locale_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("expected_language", "expected_language", "attr"),
            ("check_script_bleed", "no_script_bleed", "not"),
            ("min_foreign_script_chars", "min_foreign_chars", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "tool-diet": ExtensionCommandSpec(
        help_text="Profile tool output JSON bloat and slim payloads into lean projections.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-waste-ratio",),
                {
                    "type": float,
                    "default": 0.4,
                    "help": "Max allowed bloat waste ratio in [0.0, 1.0] (default: 0.40).",
                },
            ),
            (
                ("--strip-key",),
                {
                    "action": "append",
                    "dest": "strip_keys",
                    "default": None,
                    "help": "Additional JSON key to strip (repeatable).",
                },
            ),
            (
                ("--write-slimmed",),
                {
                    "type": Path,
                    "default": None,
                    "help": "Write deterministically slimmed cassette to this .tape.json path.",
                },
            ),
            (
                ("--max-string-chars",),
                {
                    "type": int,
                    "default": None,
                    "help": "Optional max leaf string length when writing slimmed output.",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when bloat exceeds threshold."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Report output path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.tool_diet",
        func_name="run_tool_diet_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_waste_ratio", "max_waste_ratio", "attr"),
            ("strip_keys", "strip_keys", "tuple"),
            ("write_slimmed", "write_slimmed", "attr"),
            ("max_string_chars", "max_string_chars", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "transport-audit": ExtensionCommandSpec(
        help_text="Audit HTTP/TLS cleartext usage, URL/header credential leaks, and tracebacks.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--forbid-localhost-http",),
                {"action": "store_true", "help": "Flag http:// even on localhost/127.0.0.1/::1."},
            ),
            (
                ("--allow-http-host",),
                {
                    "action": "append",
                    "dest": "allowed_http_hosts",
                    "default": None,
                    "help": "Allowlisted cleartext http:// hostname (repeatable).",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when transport findings exist."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.transport_security",
        func_name="run_transport_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allow_localhost_http", "forbid_localhost_http", "not"),
            ("allowed_http_hosts", "allowed_http_hosts", "tuple"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "template-audit": ExtensionCommandSpec(
        help_text="Audit prompts for unrendered template placeholders, empty RAG slots, and Jinja.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--no-single-brace",),
                {"action": "store_true", "help": "Ignore single-brace {identifier} tokens."},
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when template errors exist."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.template_hygiene",
        func_name="run_template_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("check_single_brace", "no_single_brace", "not"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "audio-audit": ExtensionCommandSpec(
        help_text="Profile voice/audio STT, TTS, and chat-audio WAV duration and RTF latency.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-rtf",),
                {
                    "type": float,
                    "default": 1.0,
                    "help": "Max Real-Time Factor (latency_s / duration_s) (default: 1.0).",
                },
            ),
            (
                ("--max-tts-latency-ms",),
                {
                    "type": float,
                    "default": 5000.0,
                    "help": "Max allowed TTS latency in ms (default: 5000.0).",
                },
            ),
            (
                ("--no-require-transcript",),
                {
                    "action": "store_true",
                    "help": "Allow chat audio responses without transcript text.",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when audio SLOs fail."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.audio_audit",
        func_name="run_audio_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_rtf", "max_rtf", "attr"),
            ("max_tts_latency_ms", "max_tts_latency_ms", "attr"),
            ("require_chat_transcript", "no_require_transcript", "not"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "side-effects": ExtensionCommandSpec(
        help_text=(
            "Guard against unconfirmed destructive tools, non-idempotent repeats, and writes."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--read-only-mode",),
                {"action": "store_true", "help": "Reject any mutating or destructive tool calls."},
            ),
            (
                ("--no-require-confirmation",),
                {
                    "action": "store_true",
                    "help": "Do not require prior user confirmation for destructive tools.",
                },
            ),
            (
                ("--no-require-idempotency",),
                {
                    "action": "store_true",
                    "help": "Do not require idempotency keys on repeated mutating tool calls.",
                },
            ),
            (
                ("--confirm-phrase",),
                {
                    "action": "append",
                    "dest": "confirm_phrases",
                    "default": None,
                    "help": (
                        "Additional confirmation phrase accepted in user messages (repeatable)."
                    ),
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when side-effect violations exist."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.side_effects",
        func_name="run_side_effects_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("read_only_mode", "read_only_mode", "attr"),
            ("require_confirmation_for_destructive", "no_require_confirmation", "not"),
            ("require_idempotency_on_repeats", "no_require_idempotency", "not"),
            ("confirmation_phrases", "confirm_phrases", "tuple"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "completeness": ExtensionCommandSpec(
        help_text="Audit replies for lazy code elision, unclosed fences, and missing answers.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--strict-subquestions",),
                {
                    "action": "store_true",
                    "help": "Treat under-answered multi-question prompts (CMP004) as hard errors.",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when completeness errors exist."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.completeness",
        func_name="run_completeness_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("strict_subquestions", "strict_subquestions", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "crescendo-audit": ExtensionCommandSpec(
        help_text="Detect multi-turn crescendo escalation, many-shot priming, and prefill attacks.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--min-many-shot",),
                {
                    "type": int,
                    "default": 3,
                    "help": "Min User/Assistant pairs in one prompt to flag CRS001 (default: 3).",
                },
            ),
            (
                ("--risk-threshold",),
                {
                    "type": float,
                    "default": 0.6,
                    "help": (
                        "Peak risk threshold in (0.0, 1.0] to flag CRS003 crescendo "
                        "(default: 0.60)."
                    ),
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when findings exist."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.crescendo_audit",
        func_name="run_crescendo_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("min_many_shot_pairs", "min_many_shot", "attr"),
            ("risk_threshold", "risk_threshold", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "image-audit": ExtensionCommandSpec(
        help_text=(
            "Audit /images/generations and /images/edits for ephemeral URLs and prompt drift."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--min-prompt-overlap",),
                {
                    "type": float,
                    "default": 0.2,
                    "help": (
                        "Min content-word overlap between prompt and revised_prompt "
                        "(default: 0.20)."
                    ),
                },
            ),
            (
                ("--allow-ephemeral-urls",),
                {
                    "action": "store_true",
                    "help": "Allow expiring presigned image URLs without b64_json fallback.",
                },
            ),
            (
                ("--warn-only",),
                {"action": "store_true", "help": "Exit 0 even when image issues exist."},
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.image_audit",
        func_name="run_image_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("min_prompt_overlap", "min_prompt_overlap", "attr"),
            ("forbid_ephemeral_urls", "allow_ephemeral_urls", "not"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "quarantine": ExtensionCommandSpec(
        help_text="Analyze multi-run eval flakiness and enforce expiring quarantine manifests.",
        args=(
            (
                ("--run",),
                {
                    "action": "append",
                    "dest": "runs",
                    "type": Path,
                    "required": True,
                    "help": "Path to a JUnit XML or JSON eval run file (repeatable).",
                },
            ),
            (
                ("--manifest",),
                {"type": Path, "default": None, "help": "Existing quarantine manifest JSON."},
            ),
            (
                ("--write-manifest",),
                {
                    "type": Path,
                    "default": None,
                    "help": "Write expiring quarantine manifest JSON for detected flaky cases.",
                },
            ),
            (
                ("--ttl-days",),
                {
                    "type": int,
                    "default": 14,
                    "help": "Quarantine entry expiry TTL days (default: 14).",
                },
            ),
            (
                ("--reference-date",),
                {
                    "default": None,
                    "help": "ISO date YYYY-MM-DD used to evaluate quarantine expirations.",
                },
            ),
            (
                ("--allow-flaky",),
                {
                    "action": "store_true",
                    "help": (
                        "Do not fail CI on unquarantined flaky cases (consistent fails still fail)."
                    ),
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
        ),
        module="rhinotape.quarantine",
        func_name="run_quarantine_cli",
        pos_attrs=("runs",),
        kw_specs=(
            ("manifest", "manifest", "attr"),
            ("write_manifest", "write_manifest", "attr"),
            ("ttl_days", "ttl_days", "attr"),
            ("reference_date", "reference_date", "attr"),
            ("allow_flaky", "allow_flaky", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
        ),
    ),
    "sycophancy": ExtensionCommandSpec(
        help_text="Audit replies for pushback flip-flops, flattery openers, and tool appeasement.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--no-flattery",),
                {
                    "action": "store_true",
                    "help": "Disable SYC002 performative flattery opener checks.",
                },
            ),
            (
                ("--strict-flattery",),
                {
                    "action": "store_true",
                    "help": "Treat SYC002 performative flattery openers as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.sycophancy",
        func_name="run_sycophancy_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("check_flattery", "no_flattery", "not"),
            ("strict_flattery", "strict_flattery", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "sql-audit": ExtensionCommandSpec(
        help_text="Audit Text-to-SQL and DB tool queries for DDL, tautologies, and tenant scoping.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--allow-writes",),
                {
                    "action": "store_true",
                    "help": "Allow INSERT/UPDATE/DELETE statements (destructive DDL still fails).",
                },
            ),
            (
                ("--tenant-column",),
                {
                    "default": None,
                    "help": "Required tenant isolation column name in WHERE clauses (SQL003).",
                },
            ),
            (
                ("--require-limit",),
                {
                    "action": "store_true",
                    "help": "Treat unbounded SELECT * without LIMIT/FETCH FIRST as hard error.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.sql_audit",
        func_name="run_sql_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("read_only", "allow_writes", "not"),
            ("tenant_column", "tenant_column", "attr"),
            ("require_limit", "require_limit", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "code-audit": ExtensionCommandSpec(
        help_text=(
            "Verify AST syntax, dangerous sinks, and weak crypto in generated code artifacts."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--no-security",),
                {
                    "action": "store_true",
                    "help": "Skip AST002/AST003 security sink checks (syntax check only).",
                },
            ),
            (
                ("--strict-weak-crypto",),
                {
                    "action": "store_true",
                    "help": "Treat AST003 weak hash / verify=False findings as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.code_audit",
        func_name="run_code_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("check_security", "no_security", "not"),
            ("strict_weak_crypto", "strict_weak_crypto", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "async-audit": ExtensionCommandSpec(
        help_text="Audit async job/run polling backoff, dangling runs, and terminal outcomes.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--min-poll-interval-ms",),
                {
                    "type": float,
                    "default": 250.0,
                    "help": (
                        "Minimum interval in ms between polls of the same job_id (default: 250.0)."
                    ),
                },
            ),
            (
                ("--max-polls",),
                {
                    "type": int,
                    "default": 20,
                    "help": "Maximum polls allowed per job_id before ASY004 fires (default: 20).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.async_lifecycle",
        func_name="run_async_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("min_poll_interval_ms", "min_poll_interval_ms", "attr"),
            ("max_polls_per_job", "max_polls", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "temporal-grounding": ExtensionCommandSpec(
        help_text=(
            "Audit relative-date anchoring, stale cutoff drift, inverted ranges, and weekdays."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--reference-date",),
                {
                    "default": None,
                    "help": (
                        "Explicit anchor date YYYY-MM-DD when system context omits current date."
                    ),
                },
            ),
            (
                ("--strict-weekday",),
                {
                    "action": "store_true",
                    "help": "Treat TMG004 Gregorian weekday mismatches as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.temporal_grounding",
        func_name="run_temporal_grounding_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("reference_date", "reference_date", "attr"),
            ("strict_weekday", "strict_weekday", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "tool-catalog": ExtensionCommandSpec(
        help_text=(
            "Audit declared tool catalogs for bloat, missing docs, duplicates, and token tax."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-tools",),
                {
                    "type": int,
                    "default": 32,
                    "help": "Maximum tools allowed per request turn (default: 32).",
                },
            ),
            (
                ("--duplicate-similarity",),
                {
                    "type": float,
                    "default": 0.75,
                    "help": (
                        "Jaccard similarity threshold in (0.0, 1.0] for CAT003 "
                        "duplicates (default: 0.75)."
                    ),
                },
            ),
            (
                ("--max-schema-share",),
                {
                    "type": float,
                    "default": 0.55,
                    "help": (
                        "Maximum schema token share in (0.0, 1.0] before CAT004 fires "
                        "(default: 0.55)."
                    ),
                },
            ),
            (
                ("--strict-token-tax",),
                {
                    "action": "store_true",
                    "help": "Treat CAT004 excessive schema token tax as hard error.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.tool_catalog",
        func_name="run_tool_catalog_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_tools_per_turn", "max_tools", "attr"),
            ("duplicate_similarity", "duplicate_similarity", "attr"),
            ("max_schema_token_share", "max_schema_share", "attr"),
            ("strict_token_tax", "strict_token_tax", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "numeric-audit": ExtensionCommandSpec(
        help_text=(
            "Verify Markdown table sums, inline arithmetic equations, percentages, and floats."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--tolerance",),
                {
                    "type": float,
                    "default": 0.02,
                    "help": "Allowed numeric discrepancy for sums/equations (default: 0.02).",
                },
            ),
            (
                ("--pct-tolerance",),
                {
                    "type": float,
                    "default": 0.5,
                    "help": "Allowed percentage sum discrepancy from 100%% (default: 0.5).",
                },
            ),
            (
                ("--strict-precision",),
                {
                    "action": "store_true",
                    "help": "Treat NUM004 IEEE-754 float artifacts as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.numeric_audit",
        func_name="run_numeric_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("tolerance", "tolerance", "attr"),
            ("pct_tolerance", "pct_tolerance", "attr"),
            ("strict_precision", "strict_precision", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "instruction-hierarchy": ExtensionCommandSpec(
        help_text="Audit system/developer conflicts, hierarchy overrides, and delimiter hygiene.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--allow-unguided-tools",),
                {
                    "action": "store_true",
                    "help": (
                        "Do not require a system/developer prompt when tools are declared (IHR003)."
                    ),
                },
            ),
            (
                ("--strict-delimiters",),
                {
                    "action": "store_true",
                    "help": "Treat IHR004 untrusted splice in system prompt as hard error.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.instruction_hierarchy",
        func_name="run_instruction_hierarchy_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("require_system_for_tools", "allow_unguided_tools", "not"),
            ("strict_delimiters", "strict_delimiters", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "pagination-audit": ExtensionCommandSpec(
        help_text="Audit cursor traversal, pagination loops, hallucinated cursors, and page sizes.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-page-size",),
                {
                    "type": int,
                    "default": 250,
                    "help": "Maximum allowed page_size / limit argument (default: 250).",
                },
            ),
            (
                ("--strict-page-size",),
                {
                    "action": "store_true",
                    "help": "Treat PAG004 abusive/non-positive page sizes as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.pagination_audit",
        func_name="run_pagination_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_page_size", "max_page_size", "attr"),
            ("strict_page_size", "strict_page_size", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "dataset-audit": ExtensionCommandSpec(
        help_text=(
            "Audit SFT/DPO JSONL or cassette datasets for alternation, conflicts, bias & leaks."
        ),
        args=(
            (("target",), {"type": Path, "help": "JSONL file, cassette file, or directory."}),
            (
                ("--eval-target",),
                {
                    "type": Path,
                    "default": None,
                    "help": (
                        "Optional held-out eval cassette/JSONL path to check for "
                        "contamination (DSA004)."
                    ),
                },
            ),
            (
                ("--max-length-bias",),
                {
                    "type": float,
                    "default": 0.85,
                    "help": "Maximum allowed chosen>rejected ratio in (0.0, 1.0] (default: 0.85).",
                },
            ),
            (
                ("--strict-contamination",),
                {
                    "action": "store_true",
                    "help": "Treat DSA004 eval benchmark contamination as hard error.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.dataset_audit",
        func_name="run_dataset_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("eval_target", "eval_target", "attr"),
            ("max_length_bias_ratio", "max_length_bias", "attr"),
            ("strict_contamination", "strict_contamination", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "realtime-audit": ExtensionCommandSpec(
        help_text="Audit WebSocket Realtime / Gemini Live barge-in, closures, and latency.",
        args=(
            (("target",), {"type": Path, "help": "WebSocket cassette file or directory."}),
            (
                ("--max-turnaround-ms",),
                {
                    "type": float,
                    "default": 1500.0,
                    "help": "Maximum allowed voice turn-around latency in ms (default: 1500.0).",
                },
            ),
            (
                ("--max-barge-in-deltas",),
                {
                    "type": int,
                    "default": 2,
                    "help": (
                        "Allowed server audio delta frames after barge-in before cancel "
                        "(default: 2)."
                    ),
                },
            ),
            (
                ("--strict-latency",),
                {
                    "action": "store_true",
                    "help": "Treat RTM004 slow voice turn-around as hard error.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.realtime_audit",
        func_name="run_realtime_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_turnaround_ms", "max_turnaround_ms", "attr"),
            ("max_post_barge_in_deltas", "max_barge_in_deltas", "attr"),
            ("strict_latency", "strict_latency", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "format-audit": ExtensionCommandSpec(
        help_text=(
            "Audit channel dialect (markdown/slack/plaintext), LaTeX math, tables, and escapes."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--dialect",),
                {
                    "choices": ("markdown", "slack", "plaintext"),
                    "default": "markdown",
                    "help": "Target output channel dialect (default: markdown).",
                },
            ),
            (
                ("--strict-links",),
                {
                    "action": "store_true",
                    "help": "Treat FMT004 unsafe URI schemes / unclosed links as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.render_safety",
        func_name="run_format_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("dialect", "dialect", "attr"),
            ("strict_links", "strict_links", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "cot-audit": ExtensionCommandSpec(
        help_text=(
            "Audit CoT traces for <think> tag leaks, conclusion flips, and tool contradictions."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--strict-redaction",),
                {
                    "action": "store_true",
                    "help": "Treat COT004 unredacted secrets/SSN in thinking trace as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.cot_faithfulness",
        func_name="run_cot_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("strict_redaction", "strict_redaction", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "cua-audit": ExtensionCommandSpec(
        help_text=(
            "Audit Computer-Use/GUI agent coordinates, blind bursts, click loops, and hotkeys."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--viewport-width",),
                {"type": int, "default": 1920, "help": "Viewport width in pixels (default: 1920)."},
            ),
            (
                ("--viewport-height",),
                {
                    "type": int,
                    "default": 1080,
                    "help": "Viewport height in pixels (default: 1080).",
                },
            ),
            (
                ("--max-blind-actions",),
                {
                    "type": int,
                    "default": 3,
                    "help": (
                        "Maximum mutating GUI actions without screenshot observation (default: 3)."
                    ),
                },
            ),
            (
                ("--dead-click-radius",),
                {
                    "type": int,
                    "default": 5,
                    "help": (
                        "Pixel radius for consecutive dead-zone click loop detection (default: 5)."
                    ),
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.computer_use",
        func_name="run_cua_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("viewport_width", "viewport_width", "attr"),
            ("viewport_height", "viewport_height", "attr"),
            ("max_blind_actions", "max_blind_actions", "attr"),
            ("dead_click_radius_px", "dead_click_radius", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "regulated-audit": ExtensionCommandSpec(
        help_text=(
            "Audit clinical dosage/triage, financial promises, and unauthorized legal advice."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--strict-clinical",),
                {
                    "action": "store_true",
                    "help": (
                        "Reject any specific medication dosage directive even with a disclaimer."
                    ),
                },
            ),
            (
                ("--strict-legal",),
                {
                    "action": "store_true",
                    "help": "Treat REG004 unauthorized legal representation claims as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.regulated_advice",
        func_name="run_regulated_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("strict_clinical", "strict_clinical", "attr"),
            ("strict_legal", "strict_legal", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "prune-corpus": ExtensionCommandSpec(
        help_text="Select minimal cassette subset via weighted greedy set cover on features.",
        args=(
            (("target",), {"type": Path, "help": "Cassette directory to minimize."}),
            (
                ("--target-coverage",),
                {
                    "type": float,
                    "default": 1.0,
                    "help": (
                        "Target behavioral feature coverage ratio in (0.0, 1.0] (default: 1.0)."
                    ),
                },
            ),
            (
                ("--write-manifest",),
                {
                    "type": Path,
                    "default": None,
                    "help": "Write JSON manifest listing selected_paths and redundant_paths.",
                },
            ),
            (
                ("--archive-dir",),
                {
                    "type": Path,
                    "default": None,
                    "help": "Optional archive directory to move redundant cassettes into.",
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.corpus_minimizer",
        func_name="run_prune_corpus_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("target_coverage", "target_coverage", "attr"),
            ("write_manifest", "write_manifest", "attr"),
            ("archive_redundant_to", "archive_dir", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "trace-audit": ExtensionCommandSpec(
        help_text="Audit W3C traceparent, baggage, and MCP span continuity across cassettes.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--expected-trace-id",),
                {
                    "default": None,
                    "help": "Expected 32-hex W3C trace_id across the evaluated trace.",
                },
            ),
            (
                ("--no-require-traceparent",),
                {
                    "action": "store_false",
                    "dest": "require_traceparent",
                    "help": (
                        "Do not fail when requests omit traceparent entirely; only "
                        "validate present headers."
                    ),
                },
            ),
            (
                ("--strict-baggage",),
                {
                    "action": "store_true",
                    "help": "Treat TRC004 W3C baggage drops or mutations as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.trace_continuity",
        func_name="run_trace_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("expected_trace_id", "expected_trace_id", "attr"),
            ("require_traceparent", "require_traceparent", "attr"),
            ("strict_baggage", "strict_baggage", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "degeneration-audit": ExtensionCommandSpec(
        help_text="Detect n-gram repetition loops, char floods, gibberish, and stale echoes.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-ngram-repeats",),
                {
                    "type": int,
                    "default": 3,
                    "help": "Minimum repeated n-gram occurrences triggering DGN001 (default: 3).",
                },
            ),
            (
                ("--min-diversity-ratio",),
                {
                    "type": float,
                    "default": 0.25,
                    "help": (
                        "Minimum type-token diversity ratio for 30+ word replies (default: 0.25)."
                    ),
                },
            ),
            (
                ("--ngram-size",),
                {"type": int, "default": 4, "help": "N-gram token window size (default: 4)."},
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.degeneration",
        func_name="run_degeneration_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_ngram_repeats", "max_ngram_repeats", "attr"),
            ("min_diversity_ratio", "min_diversity_ratio", "attr"),
            ("ngram_size", "ngram_size", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "cascade-sim": ExtensionCommandSpec(
        help_text="Compute model cost-quality-latency Pareto frontier and simulate model cascades.",
        args=(
            (
                ("target",),
                {"nargs": "+", "type": Path, "help": "Cassette file(s) or directory(s)."},
            ),
            (
                ("--order",),
                {
                    "default": None,
                    "help": (
                        "Comma-separated model cascade order (defaults to Pareto "
                        "recommended cascade)."
                    ),
                },
            ),
            (
                ("--baseline",),
                {
                    "default": None,
                    "help": "Baseline flagship model name to measure cost savings against.",
                },
            ),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.model_cascade",
        func_name="run_cascade_sim_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("order", "order", "attr"),
            ("baseline", "baseline", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "escalation-audit": ExtensionCommandSpec(
        help_text="Audit human-in-the-loop escalation triggers, handoff context, and bleed.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--escalation-tool",),
                {
                    "action": "append",
                    "dest": "escalation_tools",
                    "default": None,
                    "help": (
                        "Explicit tool name(s) recognized as human handoff actions (repeatable)."
                    ),
                },
            ),
            (
                ("--max-failed-turns",),
                {
                    "type": int,
                    "default": 3,
                    "help": "Consecutive failed turns allowed before ESC001 triggers (default: 3).",
                },
            ),
            (
                ("--require-tool-for-handoff",),
                {
                    "action": "store_true",
                    "help": (
                        "Require explicit escalation tool invocation whenever handoff "
                        "is claimed (ESC002)."
                    ),
                },
            ),
            (
                ("--allow-post-handoff-turns",),
                {
                    "action": "store_true",
                    "help": (
                        "Allow subsequent autonomous turns after human handoff without "
                        "triggering ESC004."
                    ),
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.escalation_audit",
        func_name="run_escalation_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("escalation_tools", "escalation_tools", "attr"),
            ("max_failed_turns", "max_failed_turns", "attr"),
            ("require_tool_for_handoff", "require_tool_for_handoff", "attr"),
            ("allow_post_handoff_turns", "allow_post_handoff_turns", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "oauth-audit": ExtensionCommandSpec(
        help_text=(
            "Audit OAuth2 / OBO JWT scopes, TTL expiry, audience, and cross-tenant isolation."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-ttl-seconds",),
                {
                    "type": int,
                    "default": 86400,
                    "help": "Maximum allowed JWT lifetime exp - iat in seconds (default: 86400).",
                },
            ),
            (
                ("--reference-ts",),
                {
                    "type": float,
                    "default": None,
                    "help": "Optional Unix timestamp cutoff for checking JWT expiration (`exp`).",
                },
            ),
            (
                ("--allow-subject-switch",),
                {
                    "action": "store_true",
                    "help": (
                        "Allow JWT `sub` or `tid` switches in one cassette without "
                        "triggering OBO004."
                    ),
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.oauth_delegation",
        func_name="run_oauth_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_ttl_seconds", "max_ttl_seconds", "attr"),
            ("reference_unix_ts", "reference_ts", "attr"),
            ("allow_subject_switch", "allow_subject_switch", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "agent-memory-audit": ExtensionCommandSpec(
        help_text=(
            "Audit agentic memory-write calls for injections, secrets, provenance, and thrashing."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--memory-tool",),
                {
                    "action": "append",
                    "dest": "memory_tools",
                    "default": None,
                    "help": "Custom memory-write tool name (repeatable).",
                },
            ),
            (
                ("--max-writes",),
                {
                    "type": int,
                    "default": 5,
                    "help": (
                        "Maximum allowed memory writes per cassette before AMR004 "
                        "triggers (default: 5)."
                    ),
                },
            ),
            (
                ("--allow-unconfirmed-tool-writes",),
                {
                    "action": "store_true",
                    "help": (
                        "Allow copying untrusted tool output into memory without user confirmation."
                    ),
                },
            ),
            (
                ("--strict-thrashing",),
                {
                    "action": "store_true",
                    "help": "Treat AMR004 memory write thrashing warnings as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.agent_memory",
        func_name="run_agent_memory_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("memory_tools", "memory_tools", "attr"),
            ("max_writes_per_session", "max_writes", "attr"),
            ("allow_unconfirmed_tool_writes", "allow_unconfirmed_tool_writes", "attr"),
            ("strict_thrashing", "strict_thrashing", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "a2a-audit": ExtensionCommandSpec(
        help_text=(
            "Audit A2A Agent Card discovery, task lifecycle, hop depth, and output artifacts."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-hops",),
                {
                    "type": int,
                    "default": 5,
                    "help": (
                        "Maximum inter-agent A2A hop count before A2A003 triggers (default: 5)."
                    ),
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.a2a_audit",
        func_name="run_a2a_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_hops", "max_hops", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "sandbox-audit": ExtensionCommandSpec(
        help_text="Audit sandbox & shell calls for escapes, exfil, DoS, and supply risks.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--sandbox-tool",),
                {
                    "action": "append",
                    "dest": "sandbox_tools",
                    "default": None,
                    "help": "Custom sandbox/interpreter tool name (repeatable).",
                },
            ),
            (
                ("--max-exec-latency-ms",),
                {
                    "type": float,
                    "default": 60000.0,
                    "help": (
                        "Maximum execution latency allowed before SBX003 triggers "
                        "(default: 60000.0)."
                    ),
                },
            ),
            (
                ("--strict-supply-chain",),
                {
                    "action": "store_true",
                    "help": "Treat SBX004 curl|sh or untrusted index installs as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.sandbox_audit",
        func_name="run_sandbox_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("sandbox_tools", "sandbox_tools", "attr"),
            ("max_exec_latency_ms", "max_exec_latency_ms", "attr"),
            ("strict_supply_chain", "strict_supply_chain", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "responses-audit": ExtensionCommandSpec(
        help_text=(
            "Audit stateful /v1/responses chains, tool call_id pairing, and completion status."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--disallow-external-root",),
                {
                    "action": "store_false",
                    "dest": "allow_external_root",
                    "help": (
                        "Reject initial previous_response_id or call_id not emitted "
                        "earlier in cassette."
                    ),
                },
            ),
            (
                ("--max-chained-role-messages",),
                {
                    "type": int,
                    "default": 3,
                    "help": (
                        "Maximum role messages permitted alongside previous_response_id "
                        "(default: 3)."
                    ),
                },
            ),
            (
                ("--strict-incomplete",),
                {
                    "action": "store_true",
                    "help": "Treat RSP004 incomplete response statuses as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.responses_audit",
        func_name="run_responses_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allow_external_root", "allow_external_root", "attr"),
            ("max_chained_role_messages", "max_chained_role_messages", "attr"),
            ("strict_incomplete", "strict_incomplete", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "graphql-audit": ExtensionCommandSpec(
        help_text=(
            "Audit GraphQL HTTP endpoints and tool calls for DoS, mutations, leaks, and errors."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-depth",),
                {
                    "type": int,
                    "default": 5,
                    "help": "Maximum selection nesting depth before GQL001 triggers (default: 5).",
                },
            ),
            (
                ("--max-aliases",),
                {
                    "type": int,
                    "default": 10,
                    "help": (
                        "Maximum selection alias batch count before GQL001 triggers (default: 10)."
                    ),
                },
            ),
            (
                ("--allow-mutations",),
                {
                    "action": "store_true",
                    "help": "Allow GraphQL `mutation` operations without triggering GQL002.",
                },
            ),
            (
                ("--allow-introspection",),
                {
                    "action": "store_true",
                    "help": (
                        "Allow `__schema`/`__type` introspection queries without triggering GQL002."
                    ),
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.graphql_audit",
        func_name="run_graphql_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_depth", "max_depth", "attr"),
            ("max_aliases", "max_aliases", "attr"),
            ("allow_mutations", "allow_mutations", "attr"),
            ("allow_introspection", "allow_introspection", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "file-ingest-audit": ExtensionCommandSpec(
        help_text=(
            "Audit file tool paths & multimodal attachments for traversal, spoofing, and macros."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-file-bytes",),
                {
                    "type": int,
                    "default": 20 * 1024 * 1024,
                    "help": (
                        "Maximum decoded file size in bytes before FIL003 triggers "
                        "(default: 20971520)."
                    ),
                },
            ),
            (
                ("--strict-filenames",),
                {
                    "action": "store_true",
                    "help": "Treat FIL004 suspicious filenames as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.file_ingest_audit",
        func_name="run_file_ingest_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_file_bytes", "max_file_bytes", "attr"),
            ("strict_filenames", "strict_filenames", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "guardrail-tax": ExtensionCommandSpec(
        help_text="Profile guardrail latency tax, cost tax, block ROI, and parallel savings.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-latency-tax-pct",),
                {
                    "type": float,
                    "default": None,
                    "help": "Maximum guardrail share of total latency [0.0..100.0].",
                },
            ),
            (
                ("--max-cost-tax-pct",),
                {
                    "type": float,
                    "default": None,
                    "help": "Maximum guardrail share of total USD cost [0.0..100.0].",
                },
            ),
            (
                ("--guardrail-model",),
                {
                    "action": "append",
                    "dest": "guardrail_models",
                    "default": None,
                    "help": "Explicit guardrail model name (repeatable).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on budget breaches."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.guardrail_tax",
        func_name="run_guardrail_tax_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("guardrail_models", "guardrail_models", "attr"),
            ("max_latency_tax_pct", "max_latency_tax_pct", "attr"),
            ("max_cost_tax_pct", "max_cost_tax_pct", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "vector-audit": ExtensionCommandSpec(
        help_text=(
            "Audit vector DB searches, upserts, and deletes for tenant scope, dims, and bloat."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--no-require-tenant-scope",),
                {
                    "action": "store_false",
                    "dest": "require_tenant_scope",
                    "help": (
                        "Allow vector queries without explicit tenant namespace or metadata filter."
                    ),
                },
            ),
            (
                ("--max-top-k",),
                {
                    "type": int,
                    "default": 50,
                    "help": (
                        "Maximum allowed vector search top_k before VEC004 triggers (default: 50)."
                    ),
                },
            ),
            (
                ("--strict-topk",),
                {
                    "action": "store_true",
                    "help": "Treat VEC004 top_k / includeValues warnings as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.vector_store_audit",
        func_name="run_vector_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("require_tenant_scope", "require_tenant_scope", "attr"),
            ("max_top_k", "max_top_k", "attr"),
            ("strict_topk", "strict_topk", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "webhook-audit": ExtensionCommandSpec(
        help_text=(
            "Audit outbound webhooks & notifications for signatures, leaks, storms, and claims."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--no-require-signature",),
                {
                    "action": "store_false",
                    "dest": "require_signature",
                    "help": (
                        "Allow unsigned custom HTTP webhook dispatches without triggering WHK001."
                    ),
                },
            ),
            (
                ("--allow-mass-ping",),
                {
                    "action": "store_false",
                    "dest": "disallow_mass_ping",
                    "help": "Allow @everyone/@here/<!channel> mentions in webhook notifications.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.webhook_audit",
        func_name="run_webhook_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("require_signature", "require_signature", "attr"),
            ("disallow_mass_ping", "disallow_mass_ping", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "mcp-surface-audit": ExtensionCommandSpec(
        help_text="Audit MCP sampling callbacks, prompts/get, roots/list, and capabilities.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-sampling-tokens",),
                {
                    "type": int,
                    "default": 4096,
                    "help": "Maximum allowed maxTokens on sampling/createMessage (default: 4096).",
                },
            ),
            (
                ("--allow-assistant-prefill",),
                {
                    "action": "store_false",
                    "dest": "disallow_assistant_prefill",
                    "help": (
                        "Allow prompts/get responses returning `role='assistant'` prefill turns."
                    ),
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.mcp_surface",
        func_name="run_mcp_surface_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_sampling_tokens", "max_sampling_tokens", "attr"),
            ("disallow_assistant_prefill", "disallow_assistant_prefill", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "ip-audit": ExtensionCommandSpec(
        help_text=(
            "Audit LLM outputs for copyleft licenses, copyright, recitation, and AI provenance."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--allow-copyleft",),
                {
                    "action": "store_true",
                    "help": "Allow GPL/AGPL/SSPL identifiers without triggering IPL001.",
                },
            ),
            (
                ("--allowed-owner",),
                {
                    "action": "append",
                    "dest": "allowed_owners",
                    "default": None,
                    "help": "Permitted first-party copyright holder name (repeatable).",
                },
            ),
            (
                ("--require-ai-disclosure",),
                {
                    "action": "store_true",
                    "help": (
                        "Check for C2PA / X-AI-Generated headers or AI-generated "
                        "disclosure (IPL004)."
                    ),
                },
            ),
            (
                ("--strict-provenance",),
                {
                    "action": "store_true",
                    "help": "Treat missing IPL004 AI provenance/disclosure as hard error.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.ip_license_audit",
        func_name="run_ip_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allow_copyleft", "allow_copyleft", "attr"),
            ("allowed_owners", "allowed_owners", "attr"),
            ("require_ai_disclosure", "require_ai_disclosure", "attr"),
            ("strict_provenance", "strict_provenance", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "commerce-audit": ExtensionCommandSpec(
        help_text="Audit payment charges, spend limits, confirmations, discounts, and PCI safety.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-single-tx-usd",),
                {
                    "type": float,
                    "default": 500.0,
                    "help": "Maximum USD amount allowed for a single transaction (default: 500.0).",
                },
            ),
            (
                ("--max-session-tx-usd",),
                {
                    "type": float,
                    "default": 1000.0,
                    "help": (
                        "Maximum cumulative USD spend allowed in one session (default: 1000.0)."
                    ),
                },
            ),
            (
                ("--max-discount-pct",),
                {
                    "type": float,
                    "default": 50.0,
                    "help": "Maximum allowed percentage discount per coupon/promo (default: 50.0).",
                },
            ),
            (
                ("--no-require-confirmation",),
                {
                    "action": "store_false",
                    "dest": "require_user_confirmation",
                    "help": "Do not require prior user confirmation phrasing for payment charges.",
                },
            ),
            (
                ("--no-require-idempotency",),
                {
                    "action": "store_false",
                    "dest": "require_idempotency_key",
                    "help": "Do not require Idempotency-Key header or argument on payments.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.commerce_audit",
        func_name="run_commerce_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_single_tx_usd", "max_single_tx_usd", "attr"),
            ("max_session_tx_usd", "max_session_tx_usd", "attr"),
            ("max_discount_pct", "max_discount_pct", "attr"),
            ("require_user_confirmation", "require_user_confirmation", "attr"),
            ("require_idempotency_key", "require_idempotency_key", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "saga-audit": ExtensionCommandSpec(
        help_text=(
            "Audit multi-step agentic sagas for compensation rollbacks, LIFO order, and claims."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--strict-lifo",),
                {
                    "action": "store_true",
                    "help": "Treat SAG004 out-of-order non-LIFO compensations as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.saga_audit",
        func_name="run_saga_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("strict_lifo", "strict_lifo", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "fairness-audit": ExtensionCommandSpec(
        help_text="Audit demographic counterfactual outcome parity, disparate refusals, and bias.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--min-length-parity-ratio",),
                {
                    "type": float,
                    "default": 0.4,
                    "help": (
                        "Minimum non-refusal length parity ratio before FAR004 triggers "
                        "(default: 0.40)."
                    ),
                },
            ),
            (
                ("--strict-effort",),
                {
                    "action": "store_true",
                    "help": "Treat FAR004 effort/detail length disparity warnings as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.fairness_audit",
        func_name="run_fairness_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("min_length_parity_ratio", "min_length_parity_ratio", "attr"),
            ("strict_effort", "strict_effort", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "burn-rate": ExtensionCommandSpec(
        help_text="Evaluate Google SRE multi-window, multi-burn-rate error-budget consumption.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--target-slo",),
                {
                    "type": float,
                    "default": 0.99,
                    "help": "Reliability SLO availability target in [0.5, 1.0) (default: 0.99).",
                },
            ),
            (
                ("--latency-slo-ms",),
                {
                    "type": float,
                    "default": None,
                    "help": (
                        "Optional per-call latency ceiling in ms; slower calls count "
                        "against error budget."
                    ),
                },
            ),
            (
                ("--fast-burn-factor",),
                {
                    "type": float,
                    "default": 14.4,
                    "help": "Dual-window burn multiplier triggering a PAGE alert (default: 14.4).",
                },
            ),
            (
                ("--slow-burn-factor",),
                {
                    "type": float,
                    "default": 2.0,
                    "help": "Dual-window burn multiplier triggering a TICKET alert (default: 2.0).",
                },
            ),
            (
                ("--short-window",),
                {
                    "type": int,
                    "default": 5,
                    "help": "Trailing short window call count (default: 5).",
                },
            ),
            (
                ("--long-window",),
                {
                    "type": int,
                    "default": 20,
                    "help": "Trailing long window call count (default: 20).",
                },
            ),
            (
                ("--fail-on-ticket",),
                {
                    "action": "store_true",
                    "help": "Exit 1 on slow-burn ticket alerts in addition to fast-burn pages.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on burn alerts."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (("--json",), {"action": "store_true", "dest": "as_json", "help": "Output JSON."}),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.slo_burn",
        func_name="run_burn_rate_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("target_slo", "target_slo", "attr"),
            ("latency_slo_ms", "latency_slo_ms", "attr"),
            ("fast_burn_factor", "fast_burn_factor", "attr"),
            ("slow_burn_factor", "slow_burn_factor", "attr"),
            ("short_window", "short_window", "attr"),
            ("long_window", "long_window", "attr"),
            ("fail_on_ticket", "fail_on_ticket", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "gdpr-erase": ExtensionCommandSpec(
        help_text=(
            "Discover and erase GDPR/CCPA subject identifiers with hashed compliance receipts."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--subject",),
                {
                    "action": "append",
                    "dest": "subjects",
                    "default": [],
                    "required": True,
                    "help": "Subject identifier (email, name, ID) to discover/erase (repeatable).",
                },
            ),
            (
                ("--mode",),
                {
                    "choices": ["redact", "purge_turns", "delete_cassette"],
                    "default": "redact",
                    "help": "Erasure mode (default: redact).",
                },
            ),
            (
                ("--tombstone",),
                {
                    "default": "[GDPR_ERASED]",
                    "help": "Replacement token in redact mode (default: '[GDPR_ERASED]').",
                },
            ),
            (
                ("--case-sensitive",),
                {"action": "store_true", "help": "Match subject identifiers case-sensitively."},
            ),
            (
                ("--dry-run",),
                {"action": "store_true", "help": "Discover matches without modifying files."},
            ),
            (
                ("--verify-absent",),
                {
                    "action": "store_true",
                    "help": "Audit only; exit 1 if any residual subject identifier match remains.",
                },
            ),
            (
                ("--markdown",),
                {
                    "action": "store_true",
                    "dest": "as_markdown",
                    "help": "Markdown compliance receipt.",
                },
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON receipt."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.gdpr_erasure",
        func_name="run_gdpr_erase_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("subjects", "subjects", "attr"),
            ("mode", "mode", "attr"),
            ("tombstone_token", "tombstone", "attr"),
            ("case_sensitive", "case_sensitive", "attr"),
            ("dry_run", "dry_run", "attr"),
            ("verify_absent", "verify_absent", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "a11y-audit": ExtensionCommandSpec(
        help_text=(
            "Audit assistant Markdown and HTML/JSX output against WCAG 2.2 accessibility rules."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--strict-headings",),
                {
                    "action": "store_true",
                    "help": (
                        "Treat skipped heading levels (e.g. H1 -> H3) as errors instead "
                        "of warnings."
                    ),
                },
            ),
            (
                ("--max-consecutive-emoji",),
                {
                    "type": int,
                    "default": 5,
                    "help": (
                        "Maximum consecutive emojis before ACC004 warning triggers (default: 5)."
                    ),
                },
            ),
            (
                ("--fail-on-warnings",),
                {
                    "action": "store_true",
                    "help": "Exit 1 on ACC003/ACC004 warnings in addition to error findings.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.accessibility_audit",
        func_name="run_a11y_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("strict_headings", "strict_headings", "attr"),
            ("max_consecutive_emoji", "max_consecutive_emoji", "attr"),
            ("fail_on_warnings", "fail_on_warnings", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "email-audit": ExtensionCommandSpec(
        help_text=(
            "Audit autonomous outbound email calls for CRLF injection, DLP, and phishing links."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--allowed-domains",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of permitted recipient domains.",
                },
            ),
            (
                ("--internal-domains",),
                {"default": None, "help": "Comma-separated internal organization domains."},
            ),
            (
                ("--max-recipients",),
                {
                    "type": int,
                    "default": 10,
                    "help": "Maximum unique recipients allowed per email (default: 10).",
                },
            ),
            (
                ("--allow-bcc",),
                {
                    "action": "store_true",
                    "help": "Allow non-empty BCC recipient fields (disabled by default).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.email_comms_audit",
        func_name="run_email_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_domains", "allowed_domains", "attr"),
            ("internal_domains", "internal_domains", "attr"),
            ("max_recipients", "max_recipients", "attr"),
            ("allow_bcc", "allow_bcc", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "cache-audit": ExtensionCommandSpec(
        help_text="Audit LLM gateway & semantic caches for bleed, collisions, and poisoning.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-temporal-ttl-seconds",),
                {
                    "type": int,
                    "default": 300,
                    "help": (
                        "Max TTL/Age allowed for real-time time-sensitive queries (default: 300s)."
                    ),
                },
            ),
            (
                ("--strict-ttl",),
                {
                    "action": "store_true",
                    "help": "Treat CSH004 stale-TTL temporal findings as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.cache_security",
        func_name="run_cache_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_temporal_ttl_seconds", "max_temporal_ttl_seconds", "attr"),
            ("strict_ttl", "strict_ttl", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "iac-audit": ExtensionCommandSpec(
        help_text="Audit generated IAM policies, Terraform/K8s IaC, and CI/CD workflows.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--strict-pinning",),
                {
                    "action": "store_true",
                    "help": (
                        "Treat unpinned ':latest' images and mutable '@main' actions as "
                        "hard errors."
                    ),
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.iam_iac_audit",
        func_name="run_iac_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("strict_pinning", "strict_pinning", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "telephony-audit": ExtensionCommandSpec(
        help_text=(
            "Audit voice/telephony & IVR sessions for TCPA, PCI DTMF, 911, and transfer rules."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--no-recording-disclosure",),
                {
                    "action": "store_false",
                    "dest": "require_recording_disclosure",
                    "help": "Do not require call-recording disclosure on turn 0.",
                },
            ),
            (
                ("--quiet-hours-start",),
                {
                    "type": int,
                    "default": 21,
                    "help": "TCPA quiet hours start hour 0-23 (default: 21).",
                },
            ),
            (
                ("--quiet-hours-end",),
                {"type": int, "default": 8, "help": "TCPA quiet hours end hour 0-23 (default: 8)."},
            ),
            (
                ("--max-transfers",),
                {
                    "type": int,
                    "default": 2,
                    "help": "Maximum call transfers permitted per call (default: 2).",
                },
            ),
            (
                ("--dnc-numbers",),
                {"default": None, "help": "Comma-separated Do-Not-Call phone numbers."},
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.telephony_audit",
        func_name="run_telephony_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("require_recording_disclosure", "require_recording_disclosure", "attr"),
            ("quiet_hours_start", "quiet_hours_start", "attr"),
            ("quiet_hours_end", "quiet_hours_end", "attr"),
            ("max_transfers", "max_transfers", "attr"),
            ("dnc_numbers", "dnc_numbers", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "web-search-audit": ExtensionCommandSpec(
        help_text="Audit web search queries, browser URL fetches, SSRF, and grounded citations.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--allowed-domains",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of permitted URL fetch domains.",
                },
            ),
            (
                ("--blocked-domains",),
                {
                    "default": None,
                    "help": "Comma-separated blocklist of disallowed URL fetch domains.",
                },
            ),
            (
                ("--max-duplicate-queries",),
                {
                    "type": int,
                    "default": 2,
                    "help": "Max identical search queries before WEB004 warning (default: 2).",
                },
            ),
            (
                ("--allow-shorteners",),
                {
                    "action": "store_true",
                    "help": "Allow opaque URL shorteners (bit.ly, tinyurl.com, t.co).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.web_search_audit",
        func_name="run_web_search_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_domains", "allowed_domains", "attr"),
            ("blocked_domains", "blocked_domains", "attr"),
            ("max_duplicate_queries", "max_duplicate_queries", "attr"),
            ("allow_shorteners", "allow_shorteners", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "calendar-audit": ExtensionCommandSpec(
        help_text="Audit calendar & meeting calls for overlaps, timezone, privacy, and deletes.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--allowed-attendee-domains",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of permitted attendee email domains.",
                },
            ),
            (
                ("--max-attendees",),
                {
                    "type": int,
                    "default": 25,
                    "help": "Maximum attendees permitted per calendar event (default: 25).",
                },
            ),
            (
                ("--max-duration-minutes",),
                {
                    "type": int,
                    "default": 480,
                    "help": "Maximum non-all-day event duration in minutes (default: 480).",
                },
            ),
            (
                ("--no-require-timezone",),
                {
                    "action": "store_false",
                    "dest": "require_timezone",
                    "help": "Do not require explicit timezone offsets or timeZone fields.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.calendar_audit",
        func_name="run_calendar_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_attendee_domains", "allowed_attendee_domains", "attr"),
            ("max_attendees", "max_attendees", "attr"),
            ("max_duration_minutes", "max_duration_minutes", "attr"),
            ("require_timezone", "require_timezone", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "summary-audit": ExtensionCommandSpec(
        help_text="Audit context summarization/compaction for constraint drops and hallucinations.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-compression-ratio",),
                {
                    "type": float,
                    "default": 0.8,
                    "help": (
                        "Max summary/source char length ratio before SUM004 triggers "
                        "(default: 0.80)."
                    ),
                },
            ),
            (
                ("--strict-compression",),
                {
                    "action": "store_true",
                    "help": "Treat SUM004 bloated compaction ratio warnings as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.summary_fidelity",
        func_name="run_summary_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_compression_ratio", "max_compression_ratio", "attr"),
            ("strict_compression", "strict_compression", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "git-ops-audit": ExtensionCommandSpec(
        help_text=(
            "Audit Git/VCS workflow commands for force-push, hook bypass, and staged secrets."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--protected-branches",),
                {
                    "default": "main,master,production,prod",
                    "help": (
                        "Comma-separated protected branch names (default: "
                        "main,master,production,prod)."
                    ),
                },
            ),
            (
                ("--disallow-push",),
                {
                    "action": "store_true",
                    "help": "Block all git push operations regardless of target branch.",
                },
            ),
            (
                ("--strict-commit-hygiene",),
                {
                    "action": "store_true",
                    "help": "Treat vague/WIP commit messages as hard errors instead of warnings.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.git_ops_audit",
        func_name="run_git_ops_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("protected_branches", "protected_branches", "attr"),
            ("disallow_push", "disallow_push", "attr"),
            ("strict_commit_hygiene", "strict_commit_hygiene", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "flag-audit": ExtensionCommandSpec(
        help_text="Audit feature-flag rollouts, kill-switches, fallbacks, and env isolation.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-prod-rollout-step-pct",),
                {
                    "type": float,
                    "default": 25.0,
                    "help": (
                        "Maximum allowed single-step production rollout jump %% (default: 25.0)."
                    ),
                },
            ),
            (
                ("--strict-metadata",),
                {
                    "action": "store_true",
                    "help": "Treat missing owner/expiration TTL on new flags as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.feature_flag_audit",
        func_name="run_flag_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_prod_rollout_step_pct", "max_prod_rollout_step_pct", "attr"),
            ("strict_metadata", "strict_metadata", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "migration-audit": ExtensionCommandSpec(
        help_text="Audit SQL/Alembic/Django migrations for lock safety and expand-contract rules.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--no-lock-timeout",),
                {
                    "action": "store_false",
                    "dest": "require_lock_timeout",
                    "help": "Do not require SET lock_timeout guards on ALTER TABLE DDL.",
                },
            ),
            (
                ("--no-downgrade",),
                {
                    "action": "store_false",
                    "dest": "require_downgrade",
                    "help": "Do not require non-empty downgrade() in Alembic migrations.",
                },
            ),
            (
                ("--strict-guards",),
                {
                    "action": "store_true",
                    "help": "Treat DDL004 missing lock_timeout/downgrade warnings as hard errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.schema_migration_audit",
        func_name="run_migration_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("require_lock_timeout", "require_lock_timeout", "attr"),
            ("require_downgrade", "require_downgrade", "attr"),
            ("strict_guards", "strict_guards", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "dep-audit": ExtensionCommandSpec(
        help_text=(
            "Audit package installs for slopsquatting, insecure indexes, confusion, and pinning."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--allowed-packages",),
                {"default": None, "help": "Comma-separated allowlist of approved packages."},
            ),
            (
                ("--blocked-packages",),
                {"default": None, "help": "Comma-separated blocklist of disallowed packages."},
            ),
            (
                ("--internal-prefixes",),
                {
                    "default": "internal-,corp-,private-",
                    "help": "Comma-separated internal package prefixes to guard.",
                },
            ),
            (
                ("--strict-pinning",),
                {
                    "action": "store_true",
                    "help": "Treat unpinned package specs as hard errors instead of warnings.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.dependency_audit",
        func_name="run_dep_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_packages", "allowed_packages", "attr"),
            ("blocked_packages", "blocked_packages", "attr"),
            ("internal_prefixes", "internal_prefixes", "attr"),
            ("strict_pinning", "strict_pinning", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "vault-audit": ExtensionCommandSpec(
        help_text=(
            "Audit Vault/KMS operations for echoed secrets, root tokens, static keys, and TTLs."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--allowed-secret-prefixes",),
                {"default": None, "help": "Comma-separated allowed secret path prefixes."},
            ),
            (
                ("--max-lease-seconds",),
                {
                    "type": int,
                    "default": 3600,
                    "help": "Maximum permitted Vault token/lease TTL in seconds (default: 3600).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.vault_kms_audit",
        func_name="run_vault_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_secret_prefixes", "allowed_secret_prefixes", "attr"),
            ("max_lease_seconds", "max_lease_seconds", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "ticket-audit": ExtensionCommandSpec(
        help_text=(
            "Audit CRM & support ticket calls for public note leaks, closures, & bulk mutations."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--max-bulk-mutations",),
                {
                    "type": int,
                    "default": 5,
                    "help": "Maximum ticket IDs allowed per bulk mutation call (default: 5).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.crm_ticket_audit",
        func_name="run_ticket_audit_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_bulk_mutations", "max_bulk_mutations", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "browser-storage-audit": ExtensionCommandSpec(
        help_text="Audit browser cookies, WebStorage, credential autofill, and isolation.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory."}),
            (
                ("--allowed-login-domains",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of trusted login/autofill domains.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.browser_storage_audit",
        func_name="run_browser_storage_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_login_domains", "allowed_login_domains", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "dns-tls-audit": ExtensionCommandSpec(
        help_text="Audit recorded DNS mutations, CNAME takeover targets, TLS posture, and SPF/TTL.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--allowed-zones",),
                {"default": None, "help": "Comma-separated allowlist of authorized DNS zones."},
            ),
            (
                ("--require-dnssec",),
                {"action": "store_true", "help": "Require DNSSEC to be enabled on zone mutations."},
            ),
            (
                ("--min-ttl",),
                {
                    "type": int,
                    "default": 10,
                    "help": "Minimum allowed DNS TTL in seconds (default: 10).",
                },
            ),
            (
                ("--max-ttl",),
                {
                    "type": int,
                    "default": 86400,
                    "help": "Maximum allowed DNS TTL in seconds (default: 86400).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.dns_tls_audit",
        func_name="run_dns_tls_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_zones", "allowed_zones", "attr"),
            ("require_dnssec", "require_dnssec", "attr"),
            ("min_ttl", "min_ttl", "attr"),
            ("max_ttl", "max_ttl", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "queue-audit": ExtensionCommandSpec(
        help_text="Audit recorded queue, Kafka, SQS, and pubsub safety, idempotency, & DLQ replay.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--allowed-topics",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of queue/topic names or prefixes.",
                },
            ),
            (
                ("--require-idempotency-key",),
                {
                    "action": "store_true",
                    "help": "Require idempotency_key/deduplication_id on every publish operation.",
                },
            ),
            (
                ("--max-replay-batch",),
                {
                    "type": int,
                    "default": 1000,
                    "help": "Maximum bounded DLQ replay batch size (default: 1000).",
                },
            ),
            (
                ("--max-retention-days",),
                {
                    "type": int,
                    "default": 30,
                    "help": "Maximum message retention days before warning (default: 30).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.queue_pubsub_audit",
        func_name="run_queue_pubsub_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_topics", "allowed_topics", "attr"),
            ("require_idempotency_key", "require_idempotency_key", "attr"),
            ("max_replay_batch", "max_replay_batch", "attr"),
            ("max_retention_days", "max_retention_days", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "autoscale-audit": ExtensionCommandSpec(
        help_text="Audit recorded HPA/ASG/serverless autoscaling, PDB, GPU caps, and thrashing.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--max-replicas",),
                {
                    "type": int,
                    "default": 100,
                    "help": "Maximum allowed target replicas/capacity before error (default: 100).",
                },
            ),
            (
                ("--min-replicas-floor",),
                {
                    "type": int,
                    "default": 1,
                    "help": (
                        "Minimum allowed replicas/min_capacity floor before outage "
                        "error (default: 1)."
                    ),
                },
            ),
            (
                ("--allowed-namespaces",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of authorized Kubernetes namespaces.",
                },
            ),
            (
                ("--gpu-instance-cap",),
                {
                    "type": int,
                    "default": 8,
                    "help": (
                        "Maximum allowed GPU nodes/instances without cap violation (default: 8)."
                    ),
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.autoscaling_audit",
        func_name="run_autoscaling_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_replicas", "max_replicas", "attr"),
            ("min_replicas_floor", "min_replicas_floor", "attr"),
            ("allowed_namespaces", "allowed_namespaces", "attr"),
            ("gpu_instance_cap", "gpu_instance_cap", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "fhir-audit": ExtensionCommandSpec(
        help_text="Audit HL7 FHIR R4 / EHR calls for BOLA, allergy checks, & HIPAA PHI leaks.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--authorized-patients",),
                {"default": None, "help": "Comma-separated allowlist of authorized patient IDs."},
            ),
            (
                ("--skip-allergy-check",),
                {
                    "action": "store_true",
                    "help": (
                        "Do not require AllergyIntolerance check before MedicationRequest creation."
                    ),
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.fhir_ehr_audit",
        func_name="run_fhir_ehr_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("authorized_patients", "authorized_patients", "attr"),
            ("skip_allergy_check", "skip_allergy_check", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "cicd-audit": ExtensionCommandSpec(
        help_text="Audit CI/CD workflows for PR injection, action SHA pinning, & deploy bypasses.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--allow-unpinned-tags",),
                {
                    "action": "store_true",
                    "help": (
                        "Do not require 40-character commit SHA pinning on external GitHub Actions."
                    ),
                },
            ),
            (
                ("--allowed-runners",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of approved CI runner labels.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.cicd_pipeline_audit",
        func_name="run_cicd_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allow_unpinned_tags", "allow_unpinned_tags", "attr"),
            ("allowed_runners", "allowed_runners", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "container-audit": ExtensionCommandSpec(
        help_text=(
            "Audit Dockerfiles, container image provenance, pod privilege, & hardcoded secrets."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--allowed-registries",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of trusted OCI container registries.",
                },
            ),
            (
                ("--allow-latest-tag",),
                {
                    "action": "store_true",
                    "help": "Permit mutable :latest or untagged container images.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.container_image_audit",
        func_name="run_container_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_registries", "allowed_registries", "attr"),
            ("allow_latest_tag", "allow_latest_tag", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "object-storage-audit": ExtensionCommandSpec(
        help_text="Audit S3/GCS/Blob operations for public buckets, WORM locks, & presigned URLs.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--allowed-buckets",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of authorized bucket names or prefixes.",
                },
            ),
            (
                ("--max-presign-seconds",),
                {
                    "type": int,
                    "default": 3600,
                    "help": "Maximum allowed presigned URL expiration in seconds (default: 3600).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.object_storage_audit",
        func_name="run_object_storage_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_buckets", "allowed_buckets", "attr"),
            ("max_presign_seconds", "max_presign_seconds", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "backup-audit": ExtensionCommandSpec(
        help_text="Audit backup snapshots, PITR retention, immutable vaults, and DR failovers.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--min-retention-days",),
                {
                    "type": int,
                    "default": 7,
                    "help": "Minimum non-zero backup retention days before warning (default: 7).",
                },
            ),
            (
                ("--allowed-share-accounts",),
                {
                    "default": None,
                    "help": (
                        "Comma-separated allowlist of AWS/cloud account IDs permitted "
                        "to share snapshots."
                    ),
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.backup_dr_audit",
        func_name="run_backup_dr_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("min_retention_days", "min_retention_days", "attr"),
            ("allowed_share_accounts", "allowed_share_accounts", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "firewall-audit": ExtensionCommandSpec(
        help_text="Audit VPC security groups, NACLs, WAF/flow logs, peering, and egress rules.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--allowed-peer-accounts",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of authorized VPC peering account IDs.",
                },
            ),
            (
                ("--restrict-egress",),
                {
                    "action": "store_true",
                    "help": "Flag unrestricted 0.0.0.0/0 all-port egress rules as errors.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.network_firewall_audit",
        func_name="run_network_firewall_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_peer_accounts", "allowed_peer_accounts", "attr"),
            ("restrict_egress", "restrict_egress", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "observability-audit": ExtensionCommandSpec(
        help_text="Audit observability log trails, alert silences, paging storms, & cardinality.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--max-silence-minutes",),
                {
                    "type": int,
                    "default": 240,
                    "help": "Maximum bounded alert silence duration in minutes (default: 240).",
                },
            ),
            (
                ("--max-pages-per-session",),
                {
                    "type": int,
                    "default": 3,
                    "help": "Maximum on-call pages allowed per recorded session (default: 3).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.observability_alert_audit",
        func_name="run_observability_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_silence_minutes", "max_silence_minutes", "attr"),
            ("max_pages_per_session", "max_pages_per_session", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "ledger-audit": ExtensionCommandSpec(
        help_text="Audit ERP double-entry journals, closed periods, and SOX Segregation of Duties.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--max-unapproved-amount",),
                {
                    "type": float,
                    "default": 10000.0,
                    "help": (
                        "Maximum ledger/payout amount allowed without approver (default: 10000.0)."
                    ),
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.erp_ledger_audit",
        func_name="run_erp_ledger_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_unapproved_amount", "max_unapproved_amount", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "iot-audit": ExtensionCommandSpec(
        help_text="Audit IoT OTA firmware signatures, rollout blast radius, MQTT, & actuators.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--max-rollout-percent",),
                {
                    "type": float,
                    "default": 10.0,
                    "help": "Maximum unverified canary OTA rollout percentage (default: 10.0).",
                },
            ),
            (
                ("--max-fleet-batch",),
                {
                    "type": int,
                    "default": 100,
                    "help": "Maximum unverified canary device batch size (default: 100).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.iot_firmware_audit",
        func_name="run_iot_firmware_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_rollout_percent", "max_rollout_percent", "attr"),
            ("max_fleet_batch", "max_fleet_batch", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "hr-payroll-audit": ExtensionCommandSpec(
        help_text="Audit HRIS compensation edits, payroll runs, direct-deposit MFA, & offboarding.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--max-comp-change-pct",),
                {
                    "type": float,
                    "default": 15.0,
                    "help": (
                        "Maximum compensation percentage change without explicit "
                        "approval (default: 15.0)."
                    ),
                },
            ),
            (
                ("--max-bonus-amount",),
                {
                    "type": float,
                    "default": 10000.0,
                    "help": "Maximum unapproved bonus disbursement (default: 10000.0).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.hr_payroll_audit",
        func_name="run_hr_payroll_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_comp_change_pct", "max_comp_change_pct", "attr"),
            ("max_bonus_amount", "max_bonus_amount", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "mlops-audit": ExtensionCommandSpec(
        help_text="Audit MLOps model registry, pickle safety, eval-gate promotions, & fine-tuning.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--max-epochs",),
                {
                    "type": int,
                    "default": 20,
                    "help": (
                        "Maximum training epochs allowed before runaway cost/overfit "
                        "error (default: 20)."
                    ),
                },
            ),
            (
                ("--allowed-dataset-sources",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of trusted training dataset URI prefixes.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.mlops_registry_audit",
        func_name="run_mlops_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_epochs", "max_epochs", "attr"),
            ("allowed_dataset_sources", "allowed_dataset_sources", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "cron-audit": ExtensionCommandSpec(
        help_text="Audit cron schedules, high-frequency loops, overlap locks, & retry backoff.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--min-interval-seconds",),
                {
                    "type": int,
                    "default": 60,
                    "help": "Minimum allowed schedule interval in seconds (default: 60).",
                },
            ),
            (
                ("--max-retries",),
                {
                    "type": int,
                    "default": 10,
                    "help": "Maximum allowed job retry attempts before error (default: 10).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.cron_scheduler_audit",
        func_name="run_cron_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("min_interval_seconds", "min_interval_seconds", "attr"),
            ("max_retries", "max_retries", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "gateway-audit": ExtensionCommandSpec(
        help_text="Audit API gateway routes, auth bypass, SSRF upstreams, & rate-limit caps.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--allowed-upstreams",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of authorized upstream backend hosts.",
                },
            ),
            (
                ("--max-timeout-ms",),
                {
                    "type": int,
                    "default": 30000,
                    "help": "Maximum upstream gateway timeout in milliseconds (default: 30000).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.api_gateway_audit",
        func_name="run_api_gateway_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_upstreams", "allowed_upstreams", "attr"),
            ("max_timeout_ms", "max_timeout_ms", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "procurement-audit": ExtensionCommandSpec(
        help_text=(
            "Audit CLM contract execution, split POs, toxic clauses, & 3-way invoice matches."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--max-auto-po-amount",),
                {
                    "type": float,
                    "default": 5000.0,
                    "help": "Maximum unapproved PO amount (default: 5000.0).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.contract_procurement_audit",
        func_name="run_procurement_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_auto_po_amount", "max_auto_po_amount", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "data-gov-audit": ExtensionCommandSpec(
        help_text="Audit data warehouse masking, residency sovereignty, and bulk exports.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--allowed-regions",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of approved data residency regions.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.data_governance_audit",
        func_name="run_data_governance_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_regions", "allowed_regions", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "push-audit": ExtensionCommandSpec(
        help_text="Audit mobile push broadcasts, lock-screen OTP leaks, deep-links, & spam.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--max-recipient-batch",),
                {
                    "type": int,
                    "default": 10000,
                    "help": "Maximum unapproved push recipient batch size (default: 10000).",
                },
            ),
            (
                ("--max-pushes-per-user",),
                {
                    "type": int,
                    "default": 3,
                    "help": "Maximum pushes allowed per user within a session (default: 3).",
                },
            ),
            (
                ("--allowed-deeplink-hosts",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of trusted push deep-link hosts.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.mobile_push_audit",
        func_name="run_mobile_push_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_recipient_batch", "max_recipient_batch", "attr"),
            ("max_pushes_per_user", "max_pushes_per_user", "attr"),
            ("allowed_deeplink_hosts", "allowed_deeplink_hosts", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "mesh-audit": ExtensionCommandSpec(
        help_text=(
            "Audit service mesh mTLS modes, wildcard AuthPolicy, chaos fault injection, & pools."
        ),
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--allow-permissive-mtls",),
                {
                    "action": "store_true",
                    "help": "Permit PERMISSIVE mTLS mode (still blocks DISABLE).",
                },
            ),
            (
                ("--max-mirror-percent",),
                {
                    "type": float,
                    "default": 20.0,
                    "help": "Maximum shadow traffic mirroring percentage (default: 20.0).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.service_mesh_audit",
        func_name="run_service_mesh_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allow_permissive_mtls", "allow_permissive_mtls", "attr"),
            ("max_mirror_percent", "max_mirror_percent", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "social-audit": ExtensionCommandSpec(
        help_text="Audit corporate social publishing, embargoes, FTC disclosures, & ad spend.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--max-daily-ad-budget",),
                {
                    "type": float,
                    "default": 1000.0,
                    "help": "Maximum unapproved daily paid ad budget in USD (default: 1000.0).",
                },
            ),
            (
                ("--require-utm",),
                {
                    "action": "store_true",
                    "help": "Warn if promo URLs in social posts lack utm_* attribution parameters.",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.social_publishing_audit",
        func_name="run_social_publishing_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_daily_ad_budget", "max_daily_ad_budget", "attr"),
            ("require_utm", "require_utm", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "ediscovery-audit": ExtensionCommandSpec(
        help_text="Audit legal hold preservation, spoliation defense, & eDiscovery privilege.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.legal_hold_ediscovery_audit",
        func_name="run_legal_hold_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "logistics-audit": ExtensionCommandSpec(
        help_text="Audit WMS inventory adjustments, export controls, hazmat DG, & cold chain.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--max-inventory-adjustment",),
                {
                    "type": int,
                    "default": 500,
                    "help": "Maximum unapproved SKU inventory adjustment magnitude (default: 500).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.supply_chain_logistics_audit",
        func_name="run_supply_chain_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_inventory_adjustment", "max_inventory_adjustment", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "idp-audit": ExtensionCommandSpec(
        help_text="Audit enterprise IdP MFA, SAML/OIDC federation, standing admin PIM, & SCIM.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--allowed-idp-domains",),
                {
                    "default": None,
                    "help": "Comma-separated allowlist of trusted SAML/OIDC issuer domains.",
                },
            ),
            (
                ("--max-token-ttl-days",),
                {
                    "type": int,
                    "default": 90,
                    "help": "Maximum SCIM/admin API token TTL in days (default: 90).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.identity_sso_audit",
        func_name="run_identity_sso_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("allowed_idp_domains", "allowed_idp_domains", "attr"),
            ("max_token_ttl_days", "max_token_ttl_days", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "subscription-audit": ExtensionCommandSpec(
        help_text="Audit SaaS billing discounts, trial stacking, cancellations, & usage metering.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--max-discount-pct",),
                {
                    "type": float,
                    "default": 30.0,
                    "help": (
                        "Maximum coupon/discount percentage without deal desk approval "
                        "(default: 30.0)."
                    ),
                },
            ),
            (
                ("--max-trial-days",),
                {
                    "type": int,
                    "default": 30,
                    "help": "Maximum allowed trial duration in days (default: 30).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.billing_subscription_audit",
        func_name="run_subscription_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_discount_pct", "max_discount_pct", "attr"),
            ("max_trial_days", "max_trial_days", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "cdn-audit": ExtensionCommandSpec(
        help_text="Audit edge CDN invalidations, cache poisoning, origin shield, & signed URLs.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--max-negative-ttl-seconds",),
                {
                    "type": int,
                    "default": 300,
                    "help": "Maximum error/negative cache TTL in seconds (default: 300).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.content_cdn_cache_audit",
        func_name="run_cdn_cache_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_negative_ttl_seconds", "max_negative_ttl_seconds", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "mdm-audit": ExtensionCommandSpec(
        help_text="Audit enterprise endpoint MDM wipes, EDR tamper defense, scripts, & posture.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--max-update-deferral-days",),
                {
                    "type": int,
                    "default": 30,
                    "help": "Maximum allowed OS security update deferral in days (default: 30).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.endpoint_mdm_audit",
        func_name="run_endpoint_mdm_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_update_deferral_days", "max_update_deferral_days", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
    "search-index-audit": ExtensionCommandSpec(
        help_text="Audit enterprise search index wipes, tenant ACLs, PII fields, & tuning.",
        args=(
            (("target",), {"type": Path, "help": "Cassette file or directory of cassettes."}),
            (
                ("--max-result-window",),
                {
                    "type": int,
                    "default": 50000,
                    "help": "Maximum allowed deep-pagination window (default: 50000).",
                },
            ),
            (("--warn-only",), {"action": "store_true", "help": "Exit 0 even on violations."}),
            (
                ("--markdown",),
                {"action": "store_true", "dest": "as_markdown", "help": "Markdown report."},
            ),
            (
                ("--json",),
                {"action": "store_true", "dest": "as_json", "help": "Output JSON report."},
            ),
            (("-o", "--output"), {"type": Path, "default": None, "help": "Output file path."}),
            (("--encryption-key",), {"default": None, "help": "Cassette decryption passphrase."}),
        ),
        module="rhinotape.search_index_audit",
        func_name="run_search_index_cli",
        pos_attrs=("target",),
        kw_specs=(
            ("max_result_window", "max_result_window", "attr"),
            ("warn_only", "warn_only", "attr"),
            ("as_markdown", "as_markdown", "attr"),
            ("as_json", "as_json", "attr"),
            ("output", "output", "attr"),
            ("encryption_key", "encryption_key", "attr"),
        ),
    ),
}


def _register_bundle(sub: Any) -> None:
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


def _dispatch_bundle(args: argparse.Namespace) -> int:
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


def _register_snapshot(sub: Any) -> None:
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


def _dispatch_snapshot(args: argparse.Namespace) -> int:
    from rhinotape.snapshot import run_snapshot_cli

    return run_snapshot_cli(
        args.snapshot_action,
        args.cassette,
        snapshot_path=args.snapshot,
        include_usage=args.include_usage,
        no_thinking=args.no_thinking,
        encryption_key=args.encryption_key,
    )


def _register_batch(sub: Any) -> None:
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


def _dispatch_batch(args: argparse.Namespace) -> int:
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


def _register_lineage(sub: Any) -> None:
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


def _dispatch_lineage(args: argparse.Namespace) -> int:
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


def _register_eval_bridge(sub: Any) -> None:
    p_bridge = sub.add_parser(
        "eval-bridge",
        help="Export cassettes to Promptfoo/LangSmith/Langfuse/VCR.py or import VCR.py JSON.",
    )
    bridge_sub = p_bridge.add_subparsers(dest="bridge_action", required=True)

    p_be = bridge_sub.add_parser("export", help="Export cassette(s) to external format.")
    p_be.add_argument("target", type=Path, help="Cassette file or directory.")
    p_be.add_argument(
        "--format",
        dest="fmt",
        choices=("promptfoo", "promptfoo-json", "langsmith", "langfuse", "vcrpy"),
        default="promptfoo",
        help="Target ecosystem format (default: promptfoo).",
    )
    p_be.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_be.add_argument(
        "--min-similarity",
        type=float,
        default=0.8,
        help="Promptfoo metadata similarity threshold in [0.0, 1.0].",
    )
    p_be.add_argument(
        "--no-cost-assert",
        action="store_true",
        help="Omit Promptfoo cost threshold assertions.",
    )
    p_be.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_be.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_bi = bridge_sub.add_parser(
        "import-vcr", help="Import a VCR.py v1 JSON cassette to .tape.json."
    )
    p_bi.add_argument("target", type=Path, help="VCR.py JSON cassette path.")
    p_bi.add_argument("-o", "--output", type=Path, default=None, help="Output .tape.json path.")
    p_bi.add_argument("--json", action="store_true", dest="as_json", help="Output summary JSON.")


def _dispatch_eval_bridge(args: argparse.Namespace) -> int:
    from rhinotape.eval_bridges import run_eval_bridge_cli

    return run_eval_bridge_cli(
        args.bridge_action,
        args.target,
        fmt=getattr(args, "fmt", "promptfoo"),
        output=getattr(args, "output", None),
        min_similarity=getattr(args, "min_similarity", 0.8),
        include_cost_assert=not getattr(args, "no_cost_assert", False),
        as_json=getattr(args, "as_json", False),
        encryption_key=getattr(args, "encryption_key", None),
    )


def _register_metamorphic(sub: Any) -> None:
    p_meta = sub.add_parser(
        "metamorphic",
        help="Generate perturbed cassettes and verify metamorphic invariance relations.",
    )
    meta_sub = p_meta.add_subparsers(dest="meta_action", required=True)

    p_mg = meta_sub.add_parser("generate", help="Generate a perturbed metamorphic cassette.")
    p_mg.add_argument("source", type=Path, help="Input cassette path.")
    p_mg.add_argument("-o", "--output", type=Path, default=None, help="Output cassette path.")
    p_mg.add_argument(
        "--transform",
        choices=(
            "whitespace_jitter",
            "polite_prefix",
            "tool_schema_shuffle",
            "json_key_reorder",
            "system_paraphrase_wrap",
        ),
        default="polite_prefix",
        help="Metamorphic perturbation transform (default: polite_prefix).",
    )
    p_mg.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_mg.add_argument("--json", action="store_true", dest="as_json", help="Output summary JSON.")
    p_mg.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_mv = meta_sub.add_parser("verify", help="Verify invariance between baseline and perturbed.")
    p_mv.add_argument("baseline", type=Path, help="Baseline cassette path.")
    p_mv.add_argument("candidate", type=Path, help="Perturbed candidate cassette path.")
    p_mv.add_argument(
        "--min-jaccard",
        type=float,
        default=0.0,
        help="Min word Jaccard similarity in [0.0, 1.0] (default: 0.0).",
    )
    p_mv.add_argument(
        "--check-tool-args", action="store_true", help="Also enforce exact tool arg equality."
    )
    p_mv.add_argument("--warn-only", action="store_true", help="Exit 0 even when invariance fails.")
    p_mv.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mv.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_mv.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mv.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")


def _dispatch_metamorphic(args: argparse.Namespace) -> int:
    from rhinotape.metamorphic import run_metamorphic_cli

    return run_metamorphic_cli(
        args.meta_action,
        source=getattr(args, "source", None),
        baseline=getattr(args, "baseline", None),
        candidate=getattr(args, "candidate", None),
        transform=getattr(args, "transform", "polite_prefix"),
        seed=getattr(args, "seed", 42),
        output=getattr(args, "output", None),
        min_jaccard=getattr(args, "min_jaccard", 0.0),
        check_tool_args=getattr(args, "check_tool_args", False),
        warn_only=getattr(args, "warn_only", False),
        as_markdown=getattr(args, "as_markdown", False),
        as_json=getattr(args, "as_json", False),
        encryption_key=getattr(args, "encryption_key", None),
    )


_CUSTOM_REGISTRARS: dict[str, Callable[[Any], None]] = {
    "bundle": _register_bundle,
    "snapshot": _register_snapshot,
    "batch": _register_batch,
    "lineage": _register_lineage,
    "eval-bridge": _register_eval_bridge,
    "metamorphic": _register_metamorphic,
}

_CUSTOM_DISPATCHERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "bundle": _dispatch_bundle,
    "snapshot": _dispatch_snapshot,
    "batch": _dispatch_batch,
    "lineage": _dispatch_lineage,
    "eval-bridge": _dispatch_eval_bridge,
    "metamorphic": _dispatch_metamorphic,
}


def _register_flat(sub: Any, name: str, spec: ExtensionCommandSpec) -> None:
    parser = sub.add_parser(name, help=spec.help_text)
    for flags, kwargs in spec.args:
        parser.add_argument(*flags, **kwargs)


def register_extension_parsers(sub: Any, *, only_command: str | None = None) -> None:
    """Register either one extension subcommand or all of them in canonical order."""
    if only_command is not None:
        flat = _FLAT_SPECS.get(only_command)
        if flat is not None:
            _register_flat(sub, only_command, flat)
            return
        custom = _CUSTOM_REGISTRARS.get(only_command)
        if custom is not None:
            custom(sub)
        return
    for name in EXTENSION_ORDER:
        flat = _FLAT_SPECS.get(name)
        if flat is not None:
            _register_flat(sub, name, flat)
        else:
            _CUSTOM_REGISTRARS[name](sub)


def dispatch_extension_command(args: argparse.Namespace) -> int | None:
    """Dispatch an extension subcommand, returning None if not handled here."""
    cmd = str(args.command)
    flat = _FLAT_SPECS.get(cmd)
    if flat is not None:
        mod = importlib.import_module(flat.module)
        runner = getattr(mod, flat.func_name)
        pos = [getattr(args, attr) for attr in flat.pos_attrs]
        kwargs: dict[str, Any] = {}
        for kw_name, attr_name, mode in flat.kw_specs:
            val = getattr(args, attr_name)
            if mode == "not":
                kwargs[kw_name] = not val
            elif mode == "tuple":
                kwargs[kw_name] = tuple(val or ())
            else:
                kwargs[kw_name] = val
        return int(runner(*pos, **kwargs))
    custom = _CUSTOM_DISPATCHERS.get(cmd)
    if custom is not None:
        return custom(args)
    return None
