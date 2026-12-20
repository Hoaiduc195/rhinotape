"""Rhinotape CLI infrastructure."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p_a11y = sub.add_parser(
        "a11y-audit",
        help="Audit assistant Markdown and HTML/JSX output against WCAG 2.2 accessibility rules.",
    )
    p_a11y.add_argument("target", type=Path, help="Cassette file or directory.")
    p_a11y.add_argument(
        "--strict-headings",
        action="store_true",
        help="Treat skipped heading levels (e.g. H1 -> H3) as errors instead of warnings.",
    )
    p_a11y.add_argument(
        "--max-consecutive-emoji",
        type=int,
        default=5,
        help="Maximum consecutive emojis before ACC004 warning triggers (default: 5).",
    )
    p_a11y.add_argument(
        "--fail-on-warnings",
        action="store_true",
        help="Exit 1 on warnings in addition to error findings.",
    )
    p_a11y.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_a11y.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_a11y.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_a11y.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_a11y.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_eml = sub.add_parser(
        "email-audit",
        help="Audit autonomous outbound email calls for CRLF injection, DLP, and phishing links.",
    )
    p_eml.add_argument("target", type=Path, help="Cassette file or directory.")
    p_eml.add_argument(
        "--allowed-domains",
        default=None,
        help="Comma-separated allowlist of permitted recipient domains.",
    )
    p_eml.add_argument(
        "--internal-domains",
        default=None,
        help="Comma-separated internal organization domains.",
    )
    p_eml.add_argument(
        "--max-recipients",
        type=int,
        default=10,
        help="Maximum unique recipients allowed per email (default: 10).",
    )
    p_eml.add_argument(
        "--allow-bcc",
        action="store_true",
        help="Allow non-empty BCC recipient fields (disabled by default).",
    )
    p_eml.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_eml.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_eml.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_eml.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_eml.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_csh = sub.add_parser(
        "cache-audit",
        help="Audit LLM gateway & semantic caches for bleed, collisions, and poisoning.",
    )
    p_csh.add_argument("target", type=Path, help="Cassette file or directory.")
    p_csh.add_argument(
        "--max-temporal-ttl-seconds",
        type=int,
        default=300,
        help="Max TTL/Age allowed for real-time time-sensitive queries (default: 300s).",
    )
    p_csh.add_argument(
        "--strict-ttl",
        action="store_true",
        help="Treat CSH004 stale-TTL temporal findings as hard errors.",
    )
    p_csh.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_csh.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_csh.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_csh.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_csh.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_iac = sub.add_parser(
        "iac-audit",
        help="Audit generated IAM policies, Terraform/K8s IaC, and CI/CD workflows.",
    )
    p_iac.add_argument("target", type=Path, help="Cassette file or directory.")
    p_iac.add_argument(
        "--strict-pinning",
        action="store_true",
        help="Treat unpinned ':latest' images and mutable '@main' actions as hard errors.",
    )
    p_iac.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_iac.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_iac.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_iac.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_iac.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_tel = sub.add_parser(
        "telephony-audit",
        help="Audit voice/telephony & IVR sessions for TCPA, PCI DTMF, 911, and transfer rules.",
    )
    p_tel.add_argument("target", type=Path, help="Cassette file or directory.")
    p_tel.add_argument(
        "--no-recording-disclosure",
        action="store_false",
        dest="require_recording_disclosure",
        help="Do not require call-recording disclosure on turn 0.",
    )
    p_tel.add_argument(
        "--quiet-hours-start",
        type=int,
        default=21,
        help="TCPA quiet hours start hour 0-23 (default: 21).",
    )
    p_tel.add_argument(
        "--quiet-hours-end",
        type=int,
        default=8,
        help="TCPA quiet hours end hour 0-23 (default: 8).",
    )
    p_tel.add_argument(
        "--max-transfers",
        type=int,
        default=2,
        help="Maximum call transfers permitted per call (default: 2).",
    )
    p_tel.add_argument(
        "--dnc-numbers",
        default=None,
        help="Comma-separated Do-Not-Call phone numbers.",
    )
    p_tel.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_tel.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_tel.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_tel.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_tel.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_web = sub.add_parser(
        "web-search-audit",
        help="Audit web search queries, browser URL fetches, SSRF, and grounded citations.",
    )
    p_web.add_argument("target", type=Path, help="Cassette file or directory.")
    p_web.add_argument(
        "--allowed-domains",
        default=None,
        help="Comma-separated allowlist of permitted URL fetch domains.",
    )
    p_web.add_argument(
        "--blocked-domains",
        default=None,
        help="Comma-separated blocklist of disallowed URL fetch domains.",
    )
    p_web.add_argument(
        "--max-duplicate-queries",
        type=int,
        default=2,
        help="Max identical search queries before WEB004 warning (default: 2).",
    )
    p_web.add_argument(
        "--allow-shorteners",
        action="store_true",
        help="Allow opaque URL shorteners (bit.ly, tinyurl.com, t.co).",
    )
    p_web.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_web.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_web.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_web.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_web.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cal = sub.add_parser(
        "calendar-audit",
        help="Audit calendar & meeting calls for overlaps, timezone, privacy, and deletes.",
    )
    p_cal.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cal.add_argument(
        "--allowed-attendee-domains",
        default=None,
        help="Comma-separated allowlist of permitted attendee email domains.",
    )
    p_cal.add_argument(
        "--max-attendees",
        type=int,
        default=25,
        help="Maximum attendees permitted per calendar event (default: 25).",
    )
    p_cal.add_argument(
        "--max-duration-minutes",
        type=int,
        default=480,
        help="Maximum non-all-day event duration in minutes (default: 480).",
    )
    p_cal.add_argument(
        "--no-require-timezone",
        action="store_false",
        dest="require_timezone",
        help="Do not require explicit timezone offsets or timeZone fields.",
    )
    p_cal.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_cal.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cal.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_cal.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cal.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_sum = sub.add_parser(
        "summary-audit",
        help="Audit context summarization/compaction for constraint drops and hallucinations.",
    )
    p_sum.add_argument("target", type=Path, help="Cassette file or directory.")
    p_sum.add_argument(
        "--max-compression-ratio",
        type=float,
        default=0.80,
        help="Max summary/source char length ratio before SUM004 triggers (default: 0.80).",
    )
    p_sum.add_argument(
        "--strict-compression",
        action="store_true",
        help="Treat SUM004 bloated compaction ratio warnings as hard errors.",
    )
    p_sum.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_sum.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_sum.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_sum.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_sum.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_gitops = sub.add_parser(
        "git-ops-audit",
        help="Audit Git/VCS workflow commands for force-push, hook bypass, and staged secrets.",
    )
    p_gitops.add_argument("target", type=Path, help="Cassette file or directory.")
    p_gitops.add_argument(
        "--protected-branches",
        default="main,master,production,prod",
        help="Comma-separated protected branch names (default: main,master,production,prod).",
    )
    p_gitops.add_argument(
        "--disallow-push",
        action="store_true",
        help="Block all git push operations regardless of target branch.",
    )
    p_gitops.add_argument(
        "--strict-commit-hygiene",
        action="store_true",
        help="Treat vague/WIP commit messages as hard errors instead of warnings.",
    )
    p_gitops.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_gitops.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_gitops.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_gitops.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_gitops.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_flg = sub.add_parser(
        "flag-audit",
        help="Audit feature-flag rollouts, kill-switches, fallbacks, and env isolation.",
    )
    p_flg.add_argument("target", type=Path, help="Cassette file or directory.")
    p_flg.add_argument(
        "--max-prod-rollout-step-pct",
        type=float,
        default=25.0,
        help="Maximum allowed single-step production rollout jump %% (default: 25.0).",
    )
    p_flg.add_argument(
        "--strict-metadata",
        action="store_true",
        help="Treat missing owner/expiration TTL on new flags as hard errors.",
    )
    p_flg.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_flg.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_flg.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_flg.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_flg.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_ddl = sub.add_parser(
        "migration-audit",
        help="Audit SQL/Alembic/Django migrations for lock safety and expand-contract rules.",
    )
    p_ddl.add_argument("target", type=Path, help="Cassette file or directory.")
    p_ddl.add_argument(
        "--no-lock-timeout",
        action="store_false",
        dest="require_lock_timeout",
        help="Do not require SET lock_timeout guards on ALTER TABLE DDL.",
    )
    p_ddl.add_argument(
        "--no-downgrade",
        action="store_false",
        dest="require_downgrade",
        help="Do not require non-empty downgrade() in Alembic migrations.",
    )
    p_ddl.add_argument(
        "--strict-guards",
        action="store_true",
        help="Treat DDL004 missing lock_timeout/downgrade warnings as hard errors.",
    )
    p_ddl.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_ddl.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_ddl.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_ddl.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ddl.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_dep = sub.add_parser(
        "dep-audit",
        help="Audit package installs for slopsquatting, insecure indexes, confusion, and pinning.",
    )
    p_dep.add_argument("target", type=Path, help="Cassette file or directory.")
    p_dep.add_argument(
        "--allowed-packages",
        default=None,
        help="Comma-separated allowlist of approved packages.",
    )
    p_dep.add_argument(
        "--blocked-packages",
        default=None,
        help="Comma-separated blocklist of disallowed packages.",
    )
    p_dep.add_argument(
        "--internal-prefixes",
        default="internal-,corp-,private-",
        help="Comma-separated internal package prefixes to guard.",
    )
    p_dep.add_argument(
        "--strict-pinning",
        action="store_true",
        help="Treat unpinned package specs as hard errors instead of warnings.",
    )
    p_dep.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_dep.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_dep.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_dep.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_dep.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_vlt = sub.add_parser(
        "vault-audit",
        help="Audit Vault/KMS operations for echoed secrets, root tokens, static keys, and TTLs.",
    )
    p_vlt.add_argument("target", type=Path, help="Cassette file or directory.")
    p_vlt.add_argument(
        "--allowed-secret-prefixes",
        default=None,
        help="Comma-separated allowed secret path prefixes.",
    )
    p_vlt.add_argument(
        "--max-lease-seconds",
        type=int,
        default=3600,
        help="Maximum permitted Vault token/lease TTL in seconds (default: 3600).",
    )
    p_vlt.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_vlt.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_vlt.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_vlt.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_vlt.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_tkt = sub.add_parser(
        "ticket-audit",
        help="Audit CRM & support ticket calls for public note leaks, closures, & bulk mutations.",
    )
    p_tkt.add_argument("target", type=Path, help="Cassette file or directory.")
    p_tkt.add_argument(
        "--max-bulk-mutations",
        type=int,
        default=5,
        help="Maximum ticket IDs allowed per bulk mutation call (default: 5).",
    )
    p_tkt.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_tkt.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_tkt.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_tkt.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_tkt.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_bst = sub.add_parser(
        "browser-storage-audit",
        help="Audit browser cookies, WebStorage, credential autofill, and isolation.",
    )
    p_bst.add_argument("target", type=Path, help="Cassette file or directory.")
    p_bst.add_argument(
        "--allowed-login-domains",
        default=None,
        help="Comma-separated allowlist of trusted login/autofill domains.",
    )
    p_bst.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_bst.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_bst.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_bst.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_bst.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_dns = sub.add_parser(
        "dns-tls-audit",
        help="Audit recorded DNS mutations, CNAME takeover targets, TLS posture, and SPF/TTL.",
    )
    p_dns.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_dns.add_argument(
        "--allowed-zones",
        default=None,
        help="Comma-separated allowlist of authorized DNS zones.",
    )
    p_dns.add_argument(
        "--require-dnssec",
        action="store_true",
        help="Require DNSSEC to be enabled on zone mutations.",
    )
    p_dns.add_argument(
        "--min-ttl",
        type=int,
        default=10,
        help="Minimum allowed DNS TTL in seconds (default: 10).",
    )
    p_dns.add_argument(
        "--max-ttl",
        type=int,
        default=86400,
        help="Maximum allowed DNS TTL in seconds (default: 86400).",
    )
    p_dns.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_dns.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_dns.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_dns.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_dns.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_mqp = sub.add_parser(
        "queue-audit",
        help="Audit recorded queue, Kafka, SQS, and pubsub safety, idempotency, & DLQ replay.",
    )
    p_mqp.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_mqp.add_argument(
        "--allowed-topics",
        default=None,
        help="Comma-separated allowlist of queue/topic names or prefixes.",
    )
    p_mqp.add_argument(
        "--require-idempotency-key",
        action="store_true",
        help="Require idempotency_key/deduplication_id on every publish operation.",
    )
    p_mqp.add_argument(
        "--max-replay-batch",
        type=int,
        default=1000,
        help="Maximum bounded DLQ replay batch size (default: 1000).",
    )
    p_mqp.add_argument(
        "--max-retention-days",
        type=int,
        default=30,
        help="Maximum message retention days before warning (default: 30).",
    )
    p_mqp.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_mqp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mqp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_mqp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mqp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_scl = sub.add_parser(
        "autoscale-audit",
        help="Audit recorded HPA/ASG/serverless autoscaling, PDB, GPU caps, and thrashing.",
    )
    p_scl.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_scl.add_argument(
        "--max-replicas",
        type=int,
        default=100,
        help="Maximum allowed target replicas/capacity before error (default: 100).",
    )
    p_scl.add_argument(
        "--min-replicas-floor",
        type=int,
        default=1,
        help="Minimum allowed replicas/min_capacity floor before outage error (default: 1).",
    )
    p_scl.add_argument(
        "--allowed-namespaces",
        default=None,
        help="Comma-separated allowlist of authorized Kubernetes namespaces.",
    )
    p_scl.add_argument(
        "--gpu-instance-cap",
        type=int,
        default=8,
        help="Maximum allowed GPU nodes/instances without cap violation (default: 8).",
    )
    p_scl.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_scl.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_scl.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_scl.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_scl.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_fhr = sub.add_parser(
        "fhir-audit",
        help="Audit HL7 FHIR R4 / EHR calls for BOLA, allergy checks, & HIPAA PHI leaks.",
    )
    p_fhr.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_fhr.add_argument(
        "--authorized-patients",
        default=None,
        help="Comma-separated allowlist of authorized patient IDs.",
    )
    p_fhr.add_argument(
        "--skip-allergy-check",
        action="store_true",
        help="Do not require AllergyIntolerance check before MedicationRequest creation.",
    )
    p_fhr.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_fhr.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_fhr.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_fhr.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_fhr.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "fhir-audit":
        from rhinotape.fhir_ehr_audit import run_fhir_ehr_cli

        return run_fhir_ehr_cli(
            args.target,
            authorized_patients=args.authorized_patients,
            skip_allergy_check=args.skip_allergy_check,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "autoscale-audit":
        from rhinotape.autoscaling_audit import run_autoscaling_cli

        return run_autoscaling_cli(
            args.target,
            max_replicas=args.max_replicas,
            min_replicas_floor=args.min_replicas_floor,
            allowed_namespaces=args.allowed_namespaces,
            gpu_instance_cap=args.gpu_instance_cap,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "queue-audit":
        from rhinotape.queue_pubsub_audit import run_queue_pubsub_cli

        return run_queue_pubsub_cli(
            args.target,
            allowed_topics=args.allowed_topics,
            require_idempotency_key=args.require_idempotency_key,
            max_replay_batch=args.max_replay_batch,
            max_retention_days=args.max_retention_days,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "dns-tls-audit":
        from rhinotape.dns_tls_audit import run_dns_tls_cli

        return run_dns_tls_cli(
            args.target,
            allowed_zones=args.allowed_zones,
            require_dnssec=args.require_dnssec,
            min_ttl=args.min_ttl,
            max_ttl=args.max_ttl,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "browser-storage-audit":
        from rhinotape.browser_storage_audit import run_browser_storage_cli

        return run_browser_storage_cli(
            args.target,
            allowed_login_domains=args.allowed_login_domains,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "ticket-audit":
        from rhinotape.crm_ticket_audit import run_ticket_audit_cli

        return run_ticket_audit_cli(
            args.target,
            max_bulk_mutations=args.max_bulk_mutations,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "vault-audit":
        from rhinotape.vault_kms_audit import run_vault_audit_cli

        return run_vault_audit_cli(
            args.target,
            allowed_secret_prefixes=args.allowed_secret_prefixes,
            max_lease_seconds=args.max_lease_seconds,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "dep-audit":
        from rhinotape.dependency_audit import run_dep_audit_cli

        return run_dep_audit_cli(
            args.target,
            allowed_packages=args.allowed_packages,
            blocked_packages=args.blocked_packages,
            internal_prefixes=args.internal_prefixes,
            strict_pinning=args.strict_pinning,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "migration-audit":
        from rhinotape.schema_migration_audit import run_migration_audit_cli

        return run_migration_audit_cli(
            args.target,
            require_lock_timeout=args.require_lock_timeout,
            require_downgrade=args.require_downgrade,
            strict_guards=args.strict_guards,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "flag-audit":
        from rhinotape.feature_flag_audit import run_flag_audit_cli

        return run_flag_audit_cli(
            args.target,
            max_prod_rollout_step_pct=args.max_prod_rollout_step_pct,
            strict_metadata=args.strict_metadata,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "git-ops-audit":
        from rhinotape.git_ops_audit import run_git_ops_cli

        return run_git_ops_cli(
            args.target,
            protected_branches=args.protected_branches,
            disallow_push=args.disallow_push,
            strict_commit_hygiene=args.strict_commit_hygiene,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "summary-audit":
        from rhinotape.summary_fidelity import run_summary_audit_cli

        return run_summary_audit_cli(
            args.target,
            max_compression_ratio=args.max_compression_ratio,
            strict_compression=args.strict_compression,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "calendar-audit":
        from rhinotape.calendar_audit import run_calendar_audit_cli

        return run_calendar_audit_cli(
            args.target,
            allowed_attendee_domains=args.allowed_attendee_domains,
            max_attendees=args.max_attendees,
            max_duration_minutes=args.max_duration_minutes,
            require_timezone=args.require_timezone,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "web-search-audit":
        from rhinotape.web_search_audit import run_web_search_cli

        return run_web_search_cli(
            args.target,
            allowed_domains=args.allowed_domains,
            blocked_domains=args.blocked_domains,
            max_duplicate_queries=args.max_duplicate_queries,
            allow_shorteners=args.allow_shorteners,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "telephony-audit":
        from rhinotape.telephony_audit import run_telephony_audit_cli

        return run_telephony_audit_cli(
            args.target,
            require_recording_disclosure=args.require_recording_disclosure,
            quiet_hours_start=args.quiet_hours_start,
            quiet_hours_end=args.quiet_hours_end,
            max_transfers=args.max_transfers,
            dnc_numbers=args.dnc_numbers,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "iac-audit":
        from rhinotape.iam_iac_audit import run_iac_audit_cli

        return run_iac_audit_cli(
            args.target,
            strict_pinning=args.strict_pinning,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "cache-audit":
        from rhinotape.cache_security import run_cache_audit_cli

        return run_cache_audit_cli(
            args.target,
            max_temporal_ttl_seconds=args.max_temporal_ttl_seconds,
            strict_ttl=args.strict_ttl,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "email-audit":
        from rhinotape.email_comms_audit import run_email_audit_cli

        return run_email_audit_cli(
            args.target,
            allowed_domains=args.allowed_domains,
            internal_domains=args.internal_domains,
            max_recipients=args.max_recipients,
            allow_bcc=args.allow_bcc,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "a11y-audit":
        from rhinotape.accessibility_audit import run_a11y_audit_cli

        return run_a11y_audit_cli(
            args.target,
            strict_headings=args.strict_headings,
            max_consecutive_emoji=args.max_consecutive_emoji,
            fail_on_warnings=args.fail_on_warnings,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    return None
