"""Rhinotape CLI operations."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p_cic = sub.add_parser(
        "cicd-audit",
        help="Audit CI/CD workflows for PR injection, action SHA pinning, & deploy bypasses.",
    )
    p_cic.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_cic.add_argument(
        "--allow-unpinned-tags",
        action="store_true",
        help="Do not require 40-character commit SHA pinning on external GitHub Actions.",
    )
    p_cic.add_argument(
        "--allowed-runners",
        default=None,
        help="Comma-separated allowlist of approved CI runner labels.",
    )
    p_cic.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_cic.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cic.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_cic.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cic.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_ctr = sub.add_parser(
        "container-audit",
        help="Audit Dockerfiles, container image provenance, pod privilege, & hardcoded secrets.",
    )
    p_ctr.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_ctr.add_argument(
        "--allowed-registries",
        default=None,
        help="Comma-separated allowlist of trusted OCI container registries.",
    )
    p_ctr.add_argument(
        "--allow-latest-tag",
        action="store_true",
        help="Permit mutable :latest or untagged container images.",
    )
    p_ctr.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_ctr.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_ctr.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_ctr.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ctr.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_obj = sub.add_parser(
        "object-storage-audit",
        help="Audit S3/GCS/Blob operations for public buckets, WORM locks, & presigned URLs.",
    )
    p_obj.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_obj.add_argument(
        "--allowed-buckets",
        default=None,
        help="Comma-separated allowlist of authorized bucket names or prefixes.",
    )
    p_obj.add_argument(
        "--max-presign-seconds",
        type=int,
        default=3600,
        help="Maximum allowed presigned URL expiration in seconds (default: 3600).",
    )
    p_obj.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_obj.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_obj.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_obj.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_obj.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_bkp = sub.add_parser(
        "backup-audit",
        help="Audit backup snapshots, PITR retention, immutable vaults, and DR failovers.",
    )
    p_bkp.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_bkp.add_argument(
        "--min-retention-days",
        type=int,
        default=7,
        help="Minimum non-zero backup retention days before warning (default: 7).",
    )
    p_bkp.add_argument(
        "--allowed-share-accounts",
        default=None,
        help="Comma-separated allowlist of AWS/cloud account IDs permitted to share snapshots.",
    )
    p_bkp.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_bkp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_bkp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_bkp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_bkp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_net = sub.add_parser(
        "firewall-audit",
        help="Audit VPC security groups, NACLs, WAF/flow logs, peering, and egress rules.",
    )
    p_net.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_net.add_argument(
        "--allowed-peer-accounts",
        default=None,
        help="Comma-separated allowlist of authorized VPC peering account IDs.",
    )
    p_net.add_argument(
        "--restrict-egress",
        action="store_true",
        help="Flag unrestricted 0.0.0.0/0 all-port egress rules as errors.",
    )
    p_net.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_net.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_net.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_net.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_net.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_obs = sub.add_parser(
        "observability-audit",
        help="Audit observability log trails, alert silences, paging storms, & cardinality.",
    )
    p_obs.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_obs.add_argument(
        "--max-silence-minutes",
        type=int,
        default=240,
        help="Maximum bounded alert silence duration in minutes (default: 240).",
    )
    p_obs.add_argument(
        "--max-pages-per-session",
        type=int,
        default=3,
        help="Maximum on-call pages allowed per recorded session (default: 3).",
    )
    p_obs.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_obs.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_obs.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_obs.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_obs.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_led = sub.add_parser(
        "ledger-audit",
        help="Audit ERP double-entry journals, closed periods, and SOX Segregation of Duties.",
    )
    p_led.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_led.add_argument(
        "--max-unapproved-amount",
        type=float,
        default=10000.0,
        help="Maximum ledger/payout amount allowed without approver (default: 10000.0).",
    )
    p_led.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_led.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_led.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_led.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_led.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_iot = sub.add_parser(
        "iot-audit",
        help="Audit IoT OTA firmware signatures, rollout blast radius, MQTT, & actuators.",
    )
    p_iot.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_iot.add_argument(
        "--max-rollout-percent",
        type=float,
        default=10.0,
        help="Maximum unverified canary OTA rollout percentage (default: 10.0).",
    )
    p_iot.add_argument(
        "--max-fleet-batch",
        type=int,
        default=100,
        help="Maximum unverified canary device batch size (default: 100).",
    )
    p_iot.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_iot.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_iot.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_iot.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_iot.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_hrp = sub.add_parser(
        "hr-payroll-audit",
        help="Audit HRIS compensation edits, payroll runs, direct-deposit MFA, & offboarding.",
    )
    p_hrp.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_hrp.add_argument(
        "--max-comp-change-pct",
        type=float,
        default=15.0,
        help="Maximum compensation percentage change without explicit approval (default: 15.0).",
    )
    p_hrp.add_argument(
        "--max-bonus-amount",
        type=float,
        default=10000.0,
        help="Maximum unapproved bonus disbursement (default: 10000.0).",
    )
    p_hrp.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_hrp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_hrp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_hrp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_hrp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_mlr = sub.add_parser(
        "mlops-audit",
        help="Audit MLOps model registry, pickle safety, eval-gate promotions, & fine-tuning.",
    )
    p_mlr.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_mlr.add_argument(
        "--max-epochs",
        type=int,
        default=20,
        help="Maximum training epochs allowed before runaway cost/overfit error (default: 20).",
    )
    p_mlr.add_argument(
        "--allowed-dataset-sources",
        default=None,
        help="Comma-separated allowlist of trusted training dataset URI prefixes.",
    )
    p_mlr.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_mlr.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mlr.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_mlr.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mlr.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_crn = sub.add_parser(
        "cron-audit",
        help="Audit cron schedules, high-frequency loops, overlap locks, & retry backoff.",
    )
    p_crn.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_crn.add_argument(
        "--min-interval-seconds",
        type=int,
        default=60,
        help="Minimum allowed schedule interval in seconds (default: 60).",
    )
    p_crn.add_argument(
        "--max-retries",
        type=int,
        default=10,
        help="Maximum allowed job retry attempts before error (default: 10).",
    )
    p_crn.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_crn.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_crn.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_crn.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_crn.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_gwy = sub.add_parser(
        "gateway-audit",
        help="Audit API gateway routes, auth bypass, SSRF upstreams, & rate-limit caps.",
    )
    p_gwy.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_gwy.add_argument(
        "--allowed-upstreams",
        default=None,
        help="Comma-separated allowlist of authorized upstream backend hosts.",
    )
    p_gwy.add_argument(
        "--max-timeout-ms",
        type=int,
        default=30000,
        help="Maximum upstream gateway timeout in milliseconds (default: 30000).",
    )
    p_gwy.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_gwy.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_gwy.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_gwy.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_gwy.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_clm = sub.add_parser(
        "procurement-audit",
        help="Audit CLM contract execution, split POs, toxic clauses, & 3-way invoice matches.",
    )
    p_clm.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_clm.add_argument(
        "--max-auto-po-amount",
        type=float,
        default=5000.0,
        help="Maximum unapproved PO amount (default: 5000.0).",
    )
    p_clm.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_clm.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_clm.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_clm.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_clm.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_dgv = sub.add_parser(
        "data-gov-audit",
        help="Audit data warehouse masking, residency sovereignty, and bulk exports.",
    )
    p_dgv.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_dgv.add_argument(
        "--allowed-regions",
        default=None,
        help="Comma-separated allowlist of approved data residency regions.",
    )
    p_dgv.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_dgv.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_dgv.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_dgv.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_dgv.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_psh = sub.add_parser(
        "push-audit",
        help="Audit mobile push broadcasts, lock-screen OTP leaks, deep-links, & spam.",
    )
    p_psh.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_psh.add_argument(
        "--max-recipient-batch",
        type=int,
        default=10000,
        help="Maximum unapproved push recipient batch size (default: 10000).",
    )
    p_psh.add_argument(
        "--max-pushes-per-user",
        type=int,
        default=3,
        help="Maximum pushes allowed per user within a session (default: 3).",
    )
    p_psh.add_argument(
        "--allowed-deeplink-hosts",
        default=None,
        help="Comma-separated allowlist of trusted push deep-link hosts.",
    )
    p_psh.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_psh.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_psh.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_psh.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_psh.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_msh = sub.add_parser(
        "mesh-audit",
        help="Audit service mesh mTLS modes, wildcard AuthPolicy, chaos fault injection, & pools.",
    )
    p_msh.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_msh.add_argument(
        "--allow-permissive-mtls",
        action="store_true",
        help="Permit PERMISSIVE mTLS mode (still blocks DISABLE).",
    )
    p_msh.add_argument(
        "--max-mirror-percent",
        type=float,
        default=20.0,
        help="Maximum shadow traffic mirroring percentage (default: 20.0).",
    )
    p_msh.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_msh.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_msh.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_msh.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_msh.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_soc = sub.add_parser(
        "social-audit",
        help="Audit corporate social publishing, embargoes, FTC disclosures, & ad spend.",
    )
    p_soc.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_soc.add_argument(
        "--max-daily-ad-budget",
        type=float,
        default=1000.0,
        help="Maximum unapproved daily paid ad budget in USD (default: 1000.0).",
    )
    p_soc.add_argument(
        "--require-utm",
        action="store_true",
        help="Warn if promo URLs in social posts lack utm_* attribution parameters.",
    )
    p_soc.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_soc.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_soc.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_soc.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_soc.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_lhd = sub.add_parser(
        "ediscovery-audit",
        help="Audit legal hold preservation, spoliation defense, & eDiscovery privilege.",
    )
    p_lhd.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_lhd.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_lhd.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_lhd.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_lhd.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_lhd.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_wms = sub.add_parser(
        "logistics-audit",
        help="Audit WMS inventory adjustments, export controls, hazmat DG, & cold chain.",
    )
    p_wms.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_wms.add_argument(
        "--max-inventory-adjustment",
        type=int,
        default=500,
        help="Maximum unapproved SKU inventory adjustment magnitude (default: 500).",
    )
    p_wms.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_wms.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_wms.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_wms.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_wms.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_idp = sub.add_parser(
        "idp-audit",
        help="Audit enterprise IdP MFA, SAML/OIDC federation, standing admin PIM, & SCIM.",
    )
    p_idp.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_idp.add_argument(
        "--allowed-idp-domains",
        default=None,
        help="Comma-separated allowlist of trusted SAML/OIDC issuer domains.",
    )
    p_idp.add_argument(
        "--max-token-ttl-days",
        type=int,
        default=90,
        help="Maximum SCIM/admin API token TTL in days (default: 90).",
    )
    p_idp.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_idp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_idp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_idp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_idp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_sub = sub.add_parser(
        "subscription-audit",
        help="Audit SaaS billing discounts, trial stacking, cancellations, & usage metering.",
    )
    p_sub.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_sub.add_argument(
        "--max-discount-pct",
        type=float,
        default=30.0,
        help="Maximum coupon/discount percentage without deal desk approval (default: 30.0).",
    )
    p_sub.add_argument(
        "--max-trial-days",
        type=int,
        default=30,
        help="Maximum allowed trial duration in days (default: 30).",
    )
    p_sub.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_sub.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_sub.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_sub.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_sub.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cdn = sub.add_parser(
        "cdn-audit",
        help="Audit edge CDN invalidations, cache poisoning, origin shield, & signed URLs.",
    )
    p_cdn.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_cdn.add_argument(
        "--max-negative-ttl-seconds",
        type=int,
        default=300,
        help="Maximum error/negative cache TTL in seconds (default: 300).",
    )
    p_cdn.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_cdn.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cdn.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_cdn.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cdn.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_mdm = sub.add_parser(
        "mdm-audit",
        help="Audit enterprise endpoint MDM wipes, EDR tamper defense, scripts, & posture.",
    )
    p_mdm.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_mdm.add_argument(
        "--max-update-deferral-days",
        type=int,
        default=30,
        help="Maximum allowed OS security update deferral in days (default: 30).",
    )
    p_mdm.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_mdm.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mdm.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_mdm.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mdm.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_srh = sub.add_parser(
        "search-index-audit",
        help="Audit enterprise search index wipes, tenant ACLs, PII fields, & tuning.",
    )
    p_srh.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_srh.add_argument(
        "--max-result-window",
        type=int,
        default=50000,
        help="Maximum allowed deep-pagination window (default: 50000).",
    )
    p_srh.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_srh.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_srh.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_srh.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_srh.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "search-index-audit":
        from rhinotape.search_index_audit import run_search_index_cli

        return run_search_index_cli(
            args.target,
            max_result_window=args.max_result_window,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "mdm-audit":
        from rhinotape.endpoint_mdm_audit import run_endpoint_mdm_cli

        return run_endpoint_mdm_cli(
            args.target,
            max_update_deferral_days=args.max_update_deferral_days,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "cdn-audit":
        from rhinotape.content_cdn_cache_audit import run_cdn_cache_cli

        return run_cdn_cache_cli(
            args.target,
            max_negative_ttl_seconds=args.max_negative_ttl_seconds,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "subscription-audit":
        from rhinotape.billing_subscription_audit import run_subscription_cli

        return run_subscription_cli(
            args.target,
            max_discount_pct=args.max_discount_pct,
            max_trial_days=args.max_trial_days,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "idp-audit":
        from rhinotape.identity_sso_audit import run_identity_sso_cli

        return run_identity_sso_cli(
            args.target,
            allowed_idp_domains=args.allowed_idp_domains,
            max_token_ttl_days=args.max_token_ttl_days,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "logistics-audit":
        from rhinotape.supply_chain_logistics_audit import run_supply_chain_cli

        return run_supply_chain_cli(
            args.target,
            max_inventory_adjustment=args.max_inventory_adjustment,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "ediscovery-audit":
        from rhinotape.legal_hold_ediscovery_audit import run_legal_hold_cli

        return run_legal_hold_cli(
            args.target,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "social-audit":
        from rhinotape.social_publishing_audit import run_social_publishing_cli

        return run_social_publishing_cli(
            args.target,
            max_daily_ad_budget=args.max_daily_ad_budget,
            require_utm=args.require_utm,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "mesh-audit":
        from rhinotape.service_mesh_audit import run_service_mesh_cli

        return run_service_mesh_cli(
            args.target,
            allow_permissive_mtls=args.allow_permissive_mtls,
            max_mirror_percent=args.max_mirror_percent,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "push-audit":
        from rhinotape.mobile_push_audit import run_mobile_push_cli

        return run_mobile_push_cli(
            args.target,
            max_recipient_batch=args.max_recipient_batch,
            max_pushes_per_user=args.max_pushes_per_user,
            allowed_deeplink_hosts=args.allowed_deeplink_hosts,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "data-gov-audit":
        from rhinotape.data_governance_audit import run_data_governance_cli

        return run_data_governance_cli(
            args.target,
            allowed_regions=args.allowed_regions,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "procurement-audit":
        from rhinotape.contract_procurement_audit import run_procurement_cli

        return run_procurement_cli(
            args.target,
            max_auto_po_amount=args.max_auto_po_amount,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "gateway-audit":
        from rhinotape.api_gateway_audit import run_api_gateway_cli

        return run_api_gateway_cli(
            args.target,
            allowed_upstreams=args.allowed_upstreams,
            max_timeout_ms=args.max_timeout_ms,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "cron-audit":
        from rhinotape.cron_scheduler_audit import run_cron_cli

        return run_cron_cli(
            args.target,
            min_interval_seconds=args.min_interval_seconds,
            max_retries=args.max_retries,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "mlops-audit":
        from rhinotape.mlops_registry_audit import run_mlops_cli

        return run_mlops_cli(
            args.target,
            max_epochs=args.max_epochs,
            allowed_dataset_sources=args.allowed_dataset_sources,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "hr-payroll-audit":
        from rhinotape.hr_payroll_audit import run_hr_payroll_cli

        return run_hr_payroll_cli(
            args.target,
            max_comp_change_pct=args.max_comp_change_pct,
            max_bonus_amount=args.max_bonus_amount,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "iot-audit":
        from rhinotape.iot_firmware_audit import run_iot_firmware_cli

        return run_iot_firmware_cli(
            args.target,
            max_rollout_percent=args.max_rollout_percent,
            max_fleet_batch=args.max_fleet_batch,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "ledger-audit":
        from rhinotape.erp_ledger_audit import run_erp_ledger_cli

        return run_erp_ledger_cli(
            args.target,
            max_unapproved_amount=args.max_unapproved_amount,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "observability-audit":
        from rhinotape.observability_alert_audit import run_observability_cli

        return run_observability_cli(
            args.target,
            max_silence_minutes=args.max_silence_minutes,
            max_pages_per_session=args.max_pages_per_session,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "firewall-audit":
        from rhinotape.network_firewall_audit import run_network_firewall_cli

        return run_network_firewall_cli(
            args.target,
            allowed_peer_accounts=args.allowed_peer_accounts,
            restrict_egress=args.restrict_egress,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "backup-audit":
        from rhinotape.backup_dr_audit import run_backup_dr_cli

        return run_backup_dr_cli(
            args.target,
            min_retention_days=args.min_retention_days,
            allowed_share_accounts=args.allowed_share_accounts,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "object-storage-audit":
        from rhinotape.object_storage_audit import run_object_storage_cli

        return run_object_storage_cli(
            args.target,
            allowed_buckets=args.allowed_buckets,
            max_presign_seconds=args.max_presign_seconds,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "container-audit":
        from rhinotape.container_image_audit import run_container_cli

        return run_container_cli(
            args.target,
            allowed_registries=args.allowed_registries,
            allow_latest_tag=args.allow_latest_tag,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "cicd-audit":
        from rhinotape.cicd_pipeline_audit import run_cicd_cli

        return run_cicd_cli(
            args.target,
            allow_unpinned_tags=args.allow_unpinned_tags,
            allowed_runners=args.allowed_runners,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    return None
