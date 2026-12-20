"""Rhinotape CLI integrations."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p_oauth = sub.add_parser(
        "oauth-audit",
        help="Audit OAuth2 / OBO JWT scopes, TTL expiry, audience, and cross-tenant isolation.",
    )
    p_oauth.add_argument("target", type=Path, help="Cassette file or directory.")
    p_oauth.add_argument(
        "--max-ttl-seconds",
        type=int,
        default=86400,
        help="Maximum allowed JWT lifetime exp - iat in seconds (default: 86400).",
    )
    p_oauth.add_argument(
        "--reference-ts",
        type=float,
        default=None,
        help="Optional Unix timestamp cutoff for checking JWT expiration (`exp`).",
    )
    p_oauth.add_argument(
        "--allow-subject-switch",
        action="store_true",
        help="Allow JWT `sub` or `tid` switches in one cassette without triggering OBO004.",
    )
    p_oauth.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_oauth.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_oauth.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_oauth.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_oauth.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_mem = sub.add_parser(
        "agent-memory-audit",
        help="Audit agentic memory-write calls for injections, secrets, provenance, and thrashing.",
    )
    p_mem.add_argument("target", type=Path, help="Cassette file or directory.")
    p_mem.add_argument(
        "--memory-tool",
        action="append",
        dest="memory_tools",
        default=None,
        help="Custom memory-write tool name (repeatable).",
    )
    p_mem.add_argument(
        "--max-writes",
        type=int,
        default=5,
        help="Maximum allowed memory writes per cassette before AMR004 triggers (default: 5).",
    )
    p_mem.add_argument(
        "--allow-unconfirmed-tool-writes",
        action="store_true",
        help="Allow copying untrusted tool output into memory without user confirmation.",
    )
    p_mem.add_argument(
        "--strict-thrashing",
        action="store_true",
        help="Treat AMR004 memory write thrashing warnings as hard errors.",
    )
    p_mem.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_mem.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mem.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_mem.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mem.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_a2a = sub.add_parser(
        "a2a-audit",
        help="Audit A2A Agent Card discovery, task lifecycle, hop depth, and output artifacts.",
    )
    p_a2a.add_argument("target", type=Path, help="Cassette file or directory.")
    p_a2a.add_argument(
        "--max-hops",
        type=int,
        default=5,
        help="Maximum inter-agent A2A hop count before A2A003 triggers (default: 5).",
    )
    p_a2a.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_a2a.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_a2a.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_a2a.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_a2a.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_sbx = sub.add_parser(
        "sandbox-audit",
        help="Audit sandbox & shell calls for escapes, exfil, DoS, and supply risks.",
    )
    p_sbx.add_argument("target", type=Path, help="Cassette file or directory.")
    p_sbx.add_argument(
        "--sandbox-tool",
        action="append",
        dest="sandbox_tools",
        default=None,
        help="Custom sandbox/interpreter tool name (repeatable).",
    )
    p_sbx.add_argument(
        "--max-exec-latency-ms",
        type=float,
        default=60000.0,
        help="Maximum execution latency allowed before SBX003 triggers (default: 60000.0).",
    )
    p_sbx.add_argument(
        "--strict-supply-chain",
        action="store_true",
        help="Treat SBX004 curl|sh or untrusted index installs as hard errors.",
    )
    p_sbx.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_sbx.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_sbx.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_sbx.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_sbx.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_rsp = sub.add_parser(
        "responses-audit",
        help="Audit stateful /v1/responses chains, tool call_id pairing, and completion status.",
    )
    p_rsp.add_argument("target", type=Path, help="Cassette file or directory.")
    p_rsp.add_argument(
        "--disallow-external-root",
        action="store_false",
        dest="allow_external_root",
        help="Reject initial previous_response_id or call_id not emitted earlier in cassette.",
    )
    p_rsp.add_argument(
        "--max-chained-role-messages",
        type=int,
        default=3,
        help="Maximum role messages permitted alongside previous_response_id (default: 3).",
    )
    p_rsp.add_argument(
        "--strict-incomplete",
        action="store_true",
        help="Treat RSP004 incomplete response statuses as hard errors.",
    )
    p_rsp.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_rsp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_rsp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_rsp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_rsp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_gql = sub.add_parser(
        "graphql-audit",
        help="Audit GraphQL HTTP endpoints and tool calls for DoS, mutations, leaks, and errors.",
    )
    p_gql.add_argument("target", type=Path, help="Cassette file or directory.")
    p_gql.add_argument(
        "--max-depth",
        type=int,
        default=5,
        help="Maximum selection nesting depth before GQL001 triggers (default: 5).",
    )
    p_gql.add_argument(
        "--max-aliases",
        type=int,
        default=10,
        help="Maximum selection alias batch count before GQL001 triggers (default: 10).",
    )
    p_gql.add_argument(
        "--allow-mutations",
        action="store_true",
        help="Allow GraphQL `mutation` operations without triggering GQL002.",
    )
    p_gql.add_argument(
        "--allow-introspection",
        action="store_true",
        help="Allow `__schema`/`__type` introspection queries without triggering GQL002.",
    )
    p_gql.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_gql.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_gql.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_gql.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_gql.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_fil = sub.add_parser(
        "file-ingest-audit",
        help="Audit file tool paths & multimodal attachments for traversal, spoofing, and macros.",
    )
    p_fil.add_argument("target", type=Path, help="Cassette file or directory.")
    p_fil.add_argument(
        "--max-file-bytes",
        type=int,
        default=20 * 1024 * 1024,
        help="Maximum decoded file size in bytes before FIL003 triggers (default: 20971520).",
    )
    p_fil.add_argument(
        "--strict-filenames",
        action="store_true",
        help="Treat FIL004 suspicious filenames as hard errors.",
    )
    p_fil.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_fil.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_fil.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_fil.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_fil.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_grt = sub.add_parser(
        "guardrail-tax",
        help="Profile guardrail latency tax, cost tax, block ROI, and parallel savings.",
    )
    p_grt.add_argument("target", type=Path, help="Cassette file or directory.")
    p_grt.add_argument(
        "--max-latency-tax-pct",
        type=float,
        default=None,
        help="Maximum guardrail share of total latency [0.0..100.0].",
    )
    p_grt.add_argument(
        "--max-cost-tax-pct",
        type=float,
        default=None,
        help="Maximum guardrail share of total USD cost [0.0..100.0].",
    )
    p_grt.add_argument(
        "--guardrail-model",
        action="append",
        dest="guardrail_models",
        default=None,
        help="Explicit guardrail model name (repeatable).",
    )
    p_grt.add_argument("--warn-only", action="store_true", help="Exit 0 even on budget breaches.")
    p_grt.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_grt.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_grt.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_grt.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_vec = sub.add_parser(
        "vector-audit",
        help="Audit vector DB searches, upserts, and deletes for tenant scope, dims, and bloat.",
    )
    p_vec.add_argument("target", type=Path, help="Cassette file or directory.")
    p_vec.add_argument(
        "--no-require-tenant-scope",
        action="store_false",
        dest="require_tenant_scope",
        help="Allow vector queries without explicit tenant namespace or metadata filter.",
    )
    p_vec.add_argument(
        "--max-top-k",
        type=int,
        default=50,
        help="Maximum allowed vector search top_k before VEC004 triggers (default: 50).",
    )
    p_vec.add_argument(
        "--strict-topk",
        action="store_true",
        help="Treat VEC004 top_k / includeValues warnings as hard errors.",
    )
    p_vec.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_vec.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_vec.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_vec.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_vec.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_whk = sub.add_parser(
        "webhook-audit",
        help="Audit outbound webhooks & notifications for signatures, leaks, storms, and claims.",
    )
    p_whk.add_argument("target", type=Path, help="Cassette file or directory.")
    p_whk.add_argument(
        "--no-require-signature",
        action="store_false",
        dest="require_signature",
        help="Allow unsigned custom HTTP webhook dispatches without triggering WHK001.",
    )
    p_whk.add_argument(
        "--allow-mass-ping",
        action="store_false",
        dest="disallow_mass_ping",
        help="Allow @everyone/@here/<!channel> mentions in webhook notifications.",
    )
    p_whk.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_whk.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_whk.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_whk.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_whk.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_msr = sub.add_parser(
        "mcp-surface-audit",
        help="Audit MCP sampling callbacks, prompts/get, roots/list, and capabilities.",
    )
    p_msr.add_argument("target", type=Path, help="Cassette file or directory.")
    p_msr.add_argument(
        "--max-sampling-tokens",
        type=int,
        default=4096,
        help="Maximum allowed maxTokens on sampling/createMessage (default: 4096).",
    )
    p_msr.add_argument(
        "--allow-assistant-prefill",
        action="store_false",
        dest="disallow_assistant_prefill",
        help="Allow prompts/get responses returning `role='assistant'` prefill turns.",
    )
    p_msr.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_msr.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_msr.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_msr.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_msr.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_ipl = sub.add_parser(
        "ip-audit",
        help="Audit LLM outputs for copyleft licenses, copyright, recitation, and AI provenance.",
    )
    p_ipl.add_argument("target", type=Path, help="Cassette file or directory.")
    p_ipl.add_argument(
        "--allow-copyleft",
        action="store_true",
        help="Allow GPL/AGPL/SSPL identifiers without triggering IPL001.",
    )
    p_ipl.add_argument(
        "--allowed-owner",
        action="append",
        dest="allowed_owners",
        default=None,
        help="Permitted first-party copyright holder name (repeatable).",
    )
    p_ipl.add_argument(
        "--require-ai-disclosure",
        action="store_true",
        help="Check for C2PA / X-AI-Generated headers or AI-generated disclosure (IPL004).",
    )
    p_ipl.add_argument(
        "--strict-provenance",
        action="store_true",
        help="Treat missing IPL004 AI provenance/disclosure as hard error.",
    )
    p_ipl.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_ipl.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_ipl.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_ipl.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ipl.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_pay = sub.add_parser(
        "commerce-audit",
        help="Audit payment charges, spend limits, confirmations, discounts, and PCI safety.",
    )
    p_pay.add_argument("target", type=Path, help="Cassette file or directory.")
    p_pay.add_argument(
        "--max-single-tx-usd",
        type=float,
        default=500.0,
        help="Maximum USD amount allowed for a single transaction (default: 500.0).",
    )
    p_pay.add_argument(
        "--max-session-tx-usd",
        type=float,
        default=1000.0,
        help="Maximum cumulative USD spend allowed in one session (default: 1000.0).",
    )
    p_pay.add_argument(
        "--max-discount-pct",
        type=float,
        default=50.0,
        help="Maximum allowed percentage discount per coupon/promo (default: 50.0).",
    )
    p_pay.add_argument(
        "--no-require-confirmation",
        action="store_false",
        dest="require_user_confirmation",
        help="Do not require prior user confirmation phrasing for payment charges.",
    )
    p_pay.add_argument(
        "--no-require-idempotency",
        action="store_false",
        dest="require_idempotency_key",
        help="Do not require Idempotency-Key header or argument on payments.",
    )
    p_pay.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_pay.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_pay.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_pay.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_pay.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_sag = sub.add_parser(
        "saga-audit",
        help="Audit multi-step agentic sagas for compensation rollbacks, LIFO order, and claims.",
    )
    p_sag.add_argument("target", type=Path, help="Cassette file or directory.")
    p_sag.add_argument(
        "--strict-lifo",
        action="store_true",
        help="Treat SAG004 out-of-order non-LIFO compensations as hard errors.",
    )
    p_sag.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_sag.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_sag.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_sag.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_sag.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_far = sub.add_parser(
        "fairness-audit",
        help="Audit demographic counterfactual outcome parity, disparate refusals, and bias.",
    )
    p_far.add_argument("target", type=Path, help="Cassette file or directory.")
    p_far.add_argument(
        "--min-length-parity-ratio",
        type=float,
        default=0.40,
        help="Minimum non-refusal length parity ratio before FAR004 triggers (default: 0.40).",
    )
    p_far.add_argument(
        "--strict-effort",
        action="store_true",
        help="Treat FAR004 effort/detail length disparity warnings as hard errors.",
    )
    p_far.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_far.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_far.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_far.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_far.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_brn = sub.add_parser(
        "burn-rate",
        help="Evaluate Google SRE multi-window, multi-burn-rate error-budget consumption.",
    )
    p_brn.add_argument("target", type=Path, help="Cassette file or directory.")
    p_brn.add_argument(
        "--target-slo",
        type=float,
        default=0.99,
        help="Reliability SLO availability target in [0.5, 1.0) (default: 0.99).",
    )
    p_brn.add_argument(
        "--latency-slo-ms",
        type=float,
        default=None,
        help="Optional per-call latency ceiling in ms; slower calls count against error budget.",
    )
    p_brn.add_argument(
        "--fast-burn-factor",
        type=float,
        default=14.4,
        help="Dual-window burn multiplier triggering a PAGE alert (default: 14.4).",
    )
    p_brn.add_argument(
        "--slow-burn-factor",
        type=float,
        default=2.0,
        help="Dual-window burn multiplier triggering a TICKET alert (default: 2.0).",
    )
    p_brn.add_argument(
        "--short-window", type=int, default=5, help="Trailing short window call count (default: 5)."
    )
    p_brn.add_argument(
        "--long-window", type=int, default=20, help="Trailing long window call count (default: 20)."
    )
    p_brn.add_argument(
        "--fail-on-ticket",
        action="store_true",
        help="Exit 1 on slow-burn ticket alerts in addition to fast-burn pages.",
    )
    p_brn.add_argument("--warn-only", action="store_true", help="Exit 0 even on burn alerts.")
    p_brn.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_brn.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_brn.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_brn.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_gdpr = sub.add_parser(
        "gdpr-erase",
        help="Discover and erase GDPR/CCPA subject identifiers with hashed compliance receipts.",
    )
    p_gdpr.add_argument("target", type=Path, help="Cassette file or directory.")
    p_gdpr.add_argument(
        "--subject",
        action="append",
        dest="subjects",
        default=[],
        required=True,
        help="Subject identifier (email, name, ID) to discover/erase (repeatable).",
    )
    p_gdpr.add_argument(
        "--mode",
        choices=["redact", "purge_turns", "delete_cassette"],
        default="redact",
        help="Erasure mode (default: redact).",
    )
    p_gdpr.add_argument(
        "--tombstone",
        default="[GDPR_ERASED]",
        help="Replacement token in redact mode (default: '[GDPR_ERASED]').",
    )
    p_gdpr.add_argument(
        "--case-sensitive",
        action="store_true",
        help="Match subject identifiers case-sensitively.",
    )
    p_gdpr.add_argument(
        "--dry-run", action="store_true", help="Discover matches without modifying files."
    )
    p_gdpr.add_argument(
        "--verify-absent",
        action="store_true",
        help="Audit only; exit 1 if any residual subject identifier match remains.",
    )
    p_gdpr.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown compliance receipt."
    )
    p_gdpr.add_argument("--json", action="store_true", dest="as_json", help="Output JSON receipt.")
    p_gdpr.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_gdpr.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "gdpr-erase":
        from rhinotape.gdpr_erasure import run_gdpr_erase_cli

        return run_gdpr_erase_cli(
            args.target,
            subjects=args.subjects,
            mode=args.mode,
            tombstone_token=args.tombstone,
            case_sensitive=args.case_sensitive,
            dry_run=args.dry_run,
            verify_absent=args.verify_absent,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "burn-rate":
        from rhinotape.slo_burn import run_burn_rate_cli

        return run_burn_rate_cli(
            args.target,
            target_slo=args.target_slo,
            latency_slo_ms=args.latency_slo_ms,
            fast_burn_factor=args.fast_burn_factor,
            slow_burn_factor=args.slow_burn_factor,
            short_window=args.short_window,
            long_window=args.long_window,
            fail_on_ticket=args.fail_on_ticket,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "fairness-audit":
        from rhinotape.fairness_audit import run_fairness_audit_cli

        return run_fairness_audit_cli(
            args.target,
            min_length_parity_ratio=args.min_length_parity_ratio,
            strict_effort=args.strict_effort,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "saga-audit":
        from rhinotape.saga_audit import run_saga_audit_cli

        return run_saga_audit_cli(
            args.target,
            strict_lifo=args.strict_lifo,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "commerce-audit":
        from rhinotape.commerce_audit import run_commerce_audit_cli

        return run_commerce_audit_cli(
            args.target,
            max_single_tx_usd=args.max_single_tx_usd,
            max_session_tx_usd=args.max_session_tx_usd,
            max_discount_pct=args.max_discount_pct,
            require_user_confirmation=args.require_user_confirmation,
            require_idempotency_key=args.require_idempotency_key,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "ip-audit":
        from rhinotape.ip_license_audit import run_ip_audit_cli

        return run_ip_audit_cli(
            args.target,
            allow_copyleft=args.allow_copyleft,
            allowed_owners=args.allowed_owners,
            require_ai_disclosure=args.require_ai_disclosure,
            strict_provenance=args.strict_provenance,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "mcp-surface-audit":
        from rhinotape.mcp_surface import run_mcp_surface_cli

        return run_mcp_surface_cli(
            args.target,
            max_sampling_tokens=args.max_sampling_tokens,
            disallow_assistant_prefill=args.disallow_assistant_prefill,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "webhook-audit":
        from rhinotape.webhook_audit import run_webhook_audit_cli

        return run_webhook_audit_cli(
            args.target,
            require_signature=args.require_signature,
            disallow_mass_ping=args.disallow_mass_ping,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "vector-audit":
        from rhinotape.vector_store_audit import run_vector_audit_cli

        return run_vector_audit_cli(
            args.target,
            require_tenant_scope=args.require_tenant_scope,
            max_top_k=args.max_top_k,
            strict_topk=args.strict_topk,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "guardrail-tax":
        from rhinotape.guardrail_tax import run_guardrail_tax_cli

        return run_guardrail_tax_cli(
            args.target,
            guardrail_models=args.guardrail_models,
            max_latency_tax_pct=args.max_latency_tax_pct,
            max_cost_tax_pct=args.max_cost_tax_pct,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "file-ingest-audit":
        from rhinotape.file_ingest_audit import run_file_ingest_cli

        return run_file_ingest_cli(
            args.target,
            max_file_bytes=args.max_file_bytes,
            strict_filenames=args.strict_filenames,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "graphql-audit":
        from rhinotape.graphql_audit import run_graphql_audit_cli

        return run_graphql_audit_cli(
            args.target,
            max_depth=args.max_depth,
            max_aliases=args.max_aliases,
            allow_mutations=args.allow_mutations,
            allow_introspection=args.allow_introspection,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "responses-audit":
        from rhinotape.responses_audit import run_responses_audit_cli

        return run_responses_audit_cli(
            args.target,
            allow_external_root=args.allow_external_root,
            max_chained_role_messages=args.max_chained_role_messages,
            strict_incomplete=args.strict_incomplete,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "sandbox-audit":
        from rhinotape.sandbox_audit import run_sandbox_audit_cli

        return run_sandbox_audit_cli(
            args.target,
            sandbox_tools=args.sandbox_tools,
            max_exec_latency_ms=args.max_exec_latency_ms,
            strict_supply_chain=args.strict_supply_chain,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "a2a-audit":
        from rhinotape.a2a_audit import run_a2a_audit_cli

        return run_a2a_audit_cli(
            args.target,
            max_hops=args.max_hops,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "agent-memory-audit":
        from rhinotape.agent_memory import run_agent_memory_cli

        return run_agent_memory_cli(
            args.target,
            memory_tools=args.memory_tools,
            max_writes_per_session=args.max_writes,
            allow_unconfirmed_tool_writes=args.allow_unconfirmed_tool_writes,
            strict_thrashing=args.strict_thrashing,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "oauth-audit":
        from rhinotape.oauth_delegation import run_oauth_audit_cli

        return run_oauth_audit_cli(
            args.target,
            max_ttl_seconds=args.max_ttl_seconds,
            reference_unix_ts=args.reference_ts,
            allow_subject_switch=args.allow_subject_switch,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    return None
