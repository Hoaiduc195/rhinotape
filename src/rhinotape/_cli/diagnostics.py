"""Rhinotape CLI diagnostics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p_sprof = sub.add_parser(
        "stream-profile",
        help="Profile SSE streaming TTFT, inter-chunk jitter, stalls, and framing fidelity.",
    )
    p_sprof.add_argument("target", type=Path, help="Cassette file or directory.")
    p_sprof.add_argument(
        "--stall-ms",
        type=float,
        default=500.0,
        help="Inter-chunk gap threshold in ms classified as a stall (default: 500).",
    )
    p_sprof.add_argument(
        "--max-ttft-ms",
        type=float,
        default=None,
        help="Maximum allowed TTFT in milliseconds.",
    )
    p_sprof.add_argument(
        "--max-p95-gap-ms",
        type=float,
        help="Maximum p95 inter-chunk gap in milliseconds across all measured gaps.",
    )
    p_sprof.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 on stalls, timing budget violations, or framing issues.",
    )
    p_sprof.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_sprof.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_sprof.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_sprof.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_mcpaudit = sub.add_parser(
        "mcp-audit",
        help="Audit MCP JSON-RPC interactions for poisoning, rug pulls, injection, and SSRF.",
    )
    p_mcpaudit.add_argument("target", type=Path, help="Cassette file or directory.")
    p_mcpaudit.add_argument(
        "--allow-localhost",
        action="store_true",
        help="Permit localhost/loopback URLs in MCP arguments and URIs.",
    )
    p_mcpaudit.add_argument(
        "--allowed-tool",
        dest="allowed_tools",
        action="append",
        default=None,
        help="Allowlisted MCP tool name (repeatable).",
    )
    p_mcpaudit.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when findings are present."
    )
    p_mcpaudit.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mcpaudit.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_mcpaudit.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mcpaudit.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_cov = sub.add_parser(
        "coverage",
        help="Analyze suite provider/model/tool coverage, exact duplicates, empty, and orphans.",
    )
    p_cov.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cov.add_argument(
        "--tests-dir",
        type=Path,
        default=None,
        help="Optional test directory scanned to detect unreferenced orphan cassettes.",
    )
    p_cov.add_argument(
        "--require-tool",
        dest="required_tools",
        action="append",
        default=[],
        help="Required tool name expected in suite coverage (repeatable).",
    )
    p_cov.add_argument(
        "--require-stream", action="store_true", help="Fail if no cassette exercises SSE streaming."
    )
    p_cov.add_argument(
        "--fail-on-empty", action="store_true", help="Fail if any empty cassettes exist."
    )
    p_cov.add_argument(
        "--fail-on-duplicates",
        action="store_true",
        help="Fail if duplicate identical-hash cassettes exist.",
    )
    p_cov.add_argument(
        "--fail-on-orphans",
        action="store_true",
        help="Fail if any cassette is unreferenced under --tests-dir.",
    )
    p_cov.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cov.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cov.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cov.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_agents = sub.add_parser(
        "agents",
        help="Analyze multi-agent turn attribution, delegation handoffs, and ping-pong cycles.",
    )
    p_agents.add_argument("target", type=Path, help="Cassette file or directory.")
    p_agents.add_argument(
        "--max-handoffs",
        type=int,
        default=10,
        help="Maximum allowed agent handoffs before failing (default: 10).",
    )
    p_agents.add_argument(
        "--allow-ping-pong",
        action="store_true",
        help="Allow ping-pong agent cycles without marking failed.",
    )
    p_agents.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 when unacknowledged handoffs or topology anomalies occur.",
    )
    p_agents.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_agents.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_agents.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_agents.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_rag = sub.add_parser(
        "rag-audit",
        help="Audit RAG retrieved chunk redundancy, utilization, and lost-in-the-middle bias.",
    )
    p_rag.add_argument("target", type=Path, help="Cassette file or directory.")
    p_rag.add_argument(
        "--max-duplicate-ratio",
        type=float,
        default=0.30,
        help="Maximum allowed duplicate chunk ratio in [0, 1] (default: 0.30).",
    )
    p_rag.add_argument(
        "--min-utilization",
        type=float,
        default=0.20,
        help="Minimum required chunk utilization ratio in [0, 1] (default: 0.20).",
    )
    p_rag.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if RAG quality thresholds fail.",
    )
    p_rag.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_rag.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_rag.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_rag.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_transpile = sub.add_parser(
        "transpile",
        help="Transpile cassettes across OpenAI, Anthropic, Gemini, and Bedrock Converse.",
    )
    p_transpile.add_argument("source", type=Path, help="Source cassette file path.")
    p_transpile.add_argument(
        "-o", "--output", type=Path, required=True, help="Destination cassette path."
    )
    p_transpile.add_argument(
        "--to",
        dest="to_provider",
        choices=["openai", "anthropic", "gemini", "bedrock"],
        required=True,
        help="Target LLM provider wire dialect.",
    )
    p_transpile.add_argument("--model", default=None, help="Optional target model override.")
    p_transpile.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_transpile.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette encryption/decryption passphrase.",
    )

    p_repro = sub.add_parser(
        "repro",
        help="Export sanitized cURL, HAR 1.2, or standalone httpx reproducer scripts.",
    )
    p_repro.add_argument("target", type=Path, help="Cassette file path.")
    p_repro.add_argument(
        "--format",
        dest="output_format",
        choices=["curl", "har", "httpx"],
        default="curl",
        help="Export format (default: curl).",
    )
    p_repro.add_argument(
        "--turn",
        type=int,
        default=None,
        help="Optional 0-based interaction turn index to export.",
    )
    p_repro.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_repro.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_reason = sub.add_parser(
        "reasoning",
        help="Analyze reasoning/thinking token efficiency, starved output, and loops.",
    )
    p_reason.add_argument("target", type=Path, help="Cassette file or directory.")
    p_reason.add_argument(
        "--max-reasoning-share",
        type=float,
        default=0.85,
        help="Maximum reasoning token share of output budget (default: 0.85).",
    )
    p_reason.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if starved output, overthinking, or thinking loops occur.",
    )
    p_reason.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_reason.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_reason.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_reason.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_drift = sub.add_parser(
        "drift",
        help="Detect statistical latency, token, cost, and vocabulary drift between cohorts.",
    )
    p_drift.add_argument("baseline", type=Path, help="Baseline cassette file or directory.")
    p_drift.add_argument("candidate", type=Path, help="Candidate cassette file or directory.")
    p_drift.add_argument(
        "--max-p95-regression-pct",
        type=float,
        default=25.0,
        help="Maximum allowed P95 %% increase before regression (default: 25).",
    )
    p_drift.add_argument(
        "--max-ks-stat",
        type=float,
        default=0.50,
        help="Minimum KS distance threshold for regression alert (default: 0.50).",
    )
    p_drift.add_argument(
        "--max-js-divergence",
        type=float,
        default=0.35,
        help="Maximum allowed output Jensen-Shannon divergence (default: 0.35).",
    )
    p_drift.add_argument(
        "--strict", action="store_true", help="Exit 1 when cohort regressions are detected."
    )
    p_drift.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_drift.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_drift.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_drift.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_openapi = sub.add_parser(
        "openapi",
        help="Generate OpenAPI 3.1.0 contract and JSON Schemas from recorded cassettes.",
    )
    p_openapi.add_argument("target", type=Path, help="Cassette file or directory.")
    p_openapi.add_argument(
        "--parameterize-paths",
        action="store_true",
        help="Group integer, UUID, and provider-prefixed path IDs into OpenAPI templates.",
    )
    p_openapi.add_argument(
        "--title",
        default="Recorded LLM & Agent API",
        help="OpenAPI info.title value.",
    )
    p_openapi.add_argument(
        "--spec-version",
        default="1.0.0",
        help="OpenAPI info.version string (default: 1.0.0).",
    )
    p_openapi.add_argument(
        "--server-url",
        default=None,
        help="Optional explicit server base URL override.",
    )
    p_openapi.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_openapi.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_doctor = sub.add_parser(
        "doctor",
        help="Run unified 8-pillar production readiness health scorecard and prescriptions.",
    )
    p_doctor.add_argument("target", type=Path, help="Cassette file or directory.")
    p_doctor.add_argument(
        "--min-score",
        type=float,
        default=80.0,
        help="Minimum composite score [0, 100] required to pass (default: 80).",
    )
    p_doctor.add_argument(
        "--skip-pillar",
        action="append",
        dest="skip_pillars",
        default=[],
        metavar="NAME",
        help="Exclude a pillar from checks and scoring (repeatable, e.g. upstream_reliability).",
    )
    p_doctor.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when health checks fail."
    )
    p_doctor.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_doctor.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_doctor.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_doctor.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_cache = sub.add_parser(
        "cache-sim",
        help="Simulate exact + fuzzy semantic response cache hit rate and savings.",
    )
    p_cache.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cache.add_argument(
        "--threshold",
        type=float,
        default=0.85,
        help="Semantic Jaccard similarity threshold in (0, 1] (default: 0.85).",
    )
    p_cache.add_argument(
        "--max-entries",
        type=int,
        default=1000,
        help="Maximum LRU cache capacity (default: 1000).",
    )
    p_cache.add_argument(
        "--exact-only",
        action="store_true",
        help="Disable fuzzy semantic matching and simulate exact normalized hits only.",
    )
    p_cache.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cache.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cache.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cache.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_shield = sub.add_parser(
        "shield",
        help="Scan inbound user prompts, RAG docs, and tool results for prompt injection.",
    )
    p_shield.add_argument("target", type=Path, help="Cassette file or directory.")
    p_shield.add_argument(
        "--no-tool-results",
        action="store_true",
        help="Skip scanning tool result payloads inside conversation history.",
    )
    p_shield.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when findings occur."
    )
    p_shield.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_shield.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_shield.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_shield.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_bench = sub.add_parser(
        "bench",
        help="Run concurrent async replay benchmark for throughput and tail latency.",
    )
    p_bench.add_argument("target", type=Path, help="Cassette file path.")
    p_bench.add_argument(
        "--requests",
        type=int,
        default=50,
        help="Total concurrent replay requests to execute (default: 50).",
    )
    p_bench.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="Max in-flight concurrent requests (default: 10).",
    )
    p_bench.add_argument(
        "--max-p95-ms",
        type=float,
        default=None,
        help="Fail with exit 1 if client P95 latency exceeds this ms budget.",
    )
    p_bench.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_bench.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_bench.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_bench.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_comp = sub.add_parser(
        "compliance",
        help="Generate SOC2, NIST AI RMF, and EU AI Act audit dossier and Model BOM.",
    )
    p_comp.add_argument("target", type=Path, help="Cassette file or directory.")
    p_comp.add_argument(
        "--require-signed",
        action="store_true",
        help="Require valid HMAC-SHA256 signature on every audited cassette.",
    )
    p_comp.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 when any compliance control fails.",
    )
    p_comp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown dossier."
    )
    p_comp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_comp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_comp.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_compact_hist = sub.add_parser(
        "compact-history",
        help="Shrink cassettes via sliding-window message eviction and tool output truncation.",
    )
    p_compact_hist.add_argument("source", type=Path, help="Source cassette file.")
    p_compact_hist.add_argument(
        "-o", "--output", type=Path, required=True, help="Destination cassette path."
    )
    p_compact_hist.add_argument(
        "--keep-recent",
        type=int,
        default=6,
        help="Number of most-recent conversational messages to keep (default: 6).",
    )
    p_compact_hist.add_argument(
        "--max-tool-chars",
        type=int,
        default=1000,
        help="Truncate kept tool outputs exceeding this length (default: 1000).",
    )
    p_compact_hist.add_argument(
        "--no-marker",
        action="store_true",
        help="Do not inject a compaction summary marker note.",
    )
    p_compact_hist.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_compact_hist.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_compact_hist.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette encryption/decryption passphrase.",
    )

    p_cons = sub.add_parser(
        "consistency",
        help="Analyze multi-trial prompt self-consistency, Jaccard agreement, and entropy.",
    )
    p_cons.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cons.add_argument(
        "--min-agreement",
        type=float,
        default=0.80,
        help="Minimum required exact/Jaccard agreement per prompt group (default: 0.80).",
    )
    p_cons.add_argument(
        "--strict", action="store_true", help="Exit 1 when unstable prompt groups exist."
    )
    p_cons.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cons.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cons.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cons.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_carbon = sub.add_parser(
        "carbon",
        help="Estimate GreenOps inference energy (Wh), water (mL), and regional CO2e footprint.",
    )
    p_carbon.add_argument("target", type=Path, help="Cassette file or directory.")
    p_carbon.add_argument(
        "--region",
        default="global-avg",
        help="Datacenter grid intensity region (default: global-avg).",
    )
    p_carbon.add_argument(
        "--max-gco2",
        type=float,
        default=None,
        help="Fail with exit 1 if estimated CO2e grams exceed this cap.",
    )
    p_carbon.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_carbon.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_carbon.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_carbon.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_trim_b = sub.add_parser(
        "trim-budget",
        help="Enforce per-request input token cap via staged priority-preserving trimming.",
    )
    p_trim_b.add_argument("source", type=Path, help="Source cassette file.")
    p_trim_b.add_argument(
        "-o", "--output", type=Path, required=True, help="Destination cassette path."
    )
    p_trim_b.add_argument(
        "--max-input-tokens",
        type=int,
        required=True,
        help="Target maximum estimated input tokens per interaction.",
    )
    p_trim_b.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if any interaction remains above --max-input-tokens.",
    )
    p_trim_b.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_trim_b.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_trim_b.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette encryption/decryption passphrase.",
    )

    p_ref = sub.add_parser(
        "refcheck",
        help="Verify LLM outputs for broken links, ungrounded URLs, and phantom packages.",
    )
    p_ref.add_argument("target", type=Path, help="Cassette file or directory.")
    p_ref.add_argument(
        "--allow-domain",
        dest="allowed_domains",
        action="append",
        default=[],
        help="Allowlisted hostname/domain (repeatable).",
    )
    p_ref.add_argument(
        "--allow-package",
        dest="allowed_packages",
        action="append",
        default=[],
        help="Allowlisted package name (repeatable).",
    )
    p_ref.add_argument(
        "--no-url-grounding",
        action="store_true",
        help="Skip ungrounded external URL check (still flags placeholder/broken links & pkgs).",
    )
    p_ref.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when issues are flagged."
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


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "refcheck":
        from rhinotape.refcheck import run_refcheck_cli

        return run_refcheck_cli(
            args.target,
            allowed_domains=args.allowed_domains,
            allowed_packages=args.allowed_packages,
            check_ungrounded_urls=not args.no_url_grounding,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "trim-budget":
        from rhinotape.token_budget import run_trim_budget_cli

        return run_trim_budget_cli(
            args.source,
            output=args.output,
            max_input_tokens=args.max_input_tokens,
            strict=args.strict,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            encryption_key=args.encryption_key,
        )
    if args.command == "carbon":
        from rhinotape.sustainability import run_carbon_cli

        return run_carbon_cli(
            args.target,
            region=args.region,
            max_co2e_grams=args.max_gco2,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "consistency":
        from rhinotape.consistency import run_consistency_cli

        return run_consistency_cli(
            args.target,
            min_agreement=args.min_agreement,
            strict=args.strict,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "compact-history":
        from rhinotape.compactor import run_compact_history_cli

        return run_compact_history_cli(
            args.source,
            output=args.output,
            keep_recent_messages=args.keep_recent,
            max_tool_chars=args.max_tool_chars,
            insert_summary_marker=not args.no_marker,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            encryption_key=args.encryption_key,
        )
    if args.command == "compliance":
        from rhinotape.compliance import run_compliance_cli

        return run_compliance_cli(
            args.target,
            require_signed=args.require_signed,
            strict=args.strict,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "bench":
        from rhinotape.loadtest import run_bench_cli

        return run_bench_cli(
            args.target,
            total_requests=args.requests,
            concurrency=args.concurrency,
            max_p95_ms=args.max_p95_ms,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "shield":
        from rhinotape.prompt_shield import run_shield_cli

        return run_shield_cli(
            args.target,
            scan_tool_results=not args.no_tool_results,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "cache-sim":
        from rhinotape.semcache import run_cache_sim_cli

        return run_cache_sim_cli(
            args.target,
            similarity_threshold=args.threshold,
            max_entries=args.max_entries,
            exact_only=args.exact_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "doctor":
        from rhinotape.doctor import run_doctor_cli

        return run_doctor_cli(
            args.target,
            skip_pillars=args.skip_pillars,
            min_score=args.min_score,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "openapi":
        from rhinotape.openapi_gen import run_openapi_cli

        return run_openapi_cli(
            args.target,
            title=args.title,
            spec_version=args.spec_version,
            parameterize_paths=args.parameterize_paths,
            server_url=args.server_url,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "drift":
        from rhinotape.drift import run_drift_cli

        return run_drift_cli(
            args.baseline,
            args.candidate,
            max_p95_regression_pct=args.max_p95_regression_pct,
            max_ks_stat=args.max_ks_stat,
            max_js_divergence=args.max_js_divergence,
            strict=args.strict,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "reasoning":
        from rhinotape.reasoning import run_reasoning_cli

        return run_reasoning_cli(
            args.target,
            max_reasoning_share=args.max_reasoning_share,
            strict=args.strict,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "repro":
        from rhinotape.export_repro import run_repro_cli

        return run_repro_cli(
            args.target,
            output_format=args.output_format,
            turn=args.turn,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "transpile":
        from rhinotape.transpile import run_transpile_cli

        return run_transpile_cli(
            args.source,
            output=args.output,
            to_provider=args.to_provider,
            model=args.model,
            as_json=args.as_json,
            encryption_key=args.encryption_key,
        )
    if args.command == "rag-audit":
        from rhinotape.rag_audit import run_rag_audit_cli

        return run_rag_audit_cli(
            args.target,
            max_duplicate_ratio=args.max_duplicate_ratio,
            min_utilization_ratio=args.min_utilization,
            strict=args.strict,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "agents":
        from rhinotape.multi_agent import run_agents_cli

        return run_agents_cli(
            args.target,
            max_handoffs=args.max_handoffs,
            allow_ping_pong=args.allow_ping_pong,
            strict=args.strict,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "coverage":
        from rhinotape.coverage import run_coverage_cli

        return run_coverage_cli(
            args.target,
            tests_dir=args.tests_dir,
            required_tools=args.required_tools,
            require_stream=args.require_stream,
            fail_on_empty=args.fail_on_empty,
            fail_on_duplicates=args.fail_on_duplicates,
            fail_on_orphans=args.fail_on_orphans,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "mcp-audit":
        from rhinotape.mcp_audit import run_mcp_audit_cli

        return run_mcp_audit_cli(
            args.target,
            allow_localhost=args.allow_localhost,
            allowed_tools=args.allowed_tools,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "stream-profile":
        from rhinotape._cli.common import _validate_non_negative_float
        from rhinotape.stream_profile import run_stream_profile_cli

        if err := _validate_non_negative_float("--max-p95-gap-ms", args.max_p95_gap_ms):
            print(err, file=sys.stderr)
            return 1

        return run_stream_profile_cli(
            args.target,
            stall_threshold_ms=args.stall_ms,
            max_ttft_ms=args.max_ttft_ms,
            max_p95_gap_ms=args.max_p95_gap_ms,
            strict=args.strict,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    return None
