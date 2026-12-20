"""Rhinotape CLI safety."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p_sef = sub.add_parser(
        "side-effects",
        help="Guard against unconfirmed destructive tools, non-idempotent repeats, and writes.",
    )
    p_sef.add_argument("target", type=Path, help="Cassette file or directory.")
    p_sef.add_argument(
        "--read-only-mode",
        action="store_true",
        help="Reject any mutating or destructive tool calls.",
    )
    p_sef.add_argument(
        "--no-require-confirmation",
        action="store_true",
        help="Do not require prior user confirmation for destructive tools.",
    )
    p_sef.add_argument(
        "--no-require-idempotency",
        action="store_true",
        help="Do not require idempotency keys on repeated mutating tool calls.",
    )
    p_sef.add_argument(
        "--confirm-phrase",
        action="append",
        dest="confirm_phrases",
        default=None,
        help="Additional confirmation phrase accepted in user messages (repeatable).",
    )
    p_sef.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when side-effect violations exist."
    )
    p_sef.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_sef.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_sef.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_sef.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cmp = sub.add_parser(
        "completeness",
        help="Audit replies for lazy code elision, unclosed fences, and missing answers.",
    )
    p_cmp.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cmp.add_argument(
        "--strict-subquestions",
        action="store_true",
        help="Treat under-answered multi-question prompts (CMP004) as hard errors.",
    )
    p_cmp.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when completeness errors exist."
    )
    p_cmp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cmp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cmp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cmp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_crs = sub.add_parser(
        "crescendo-audit",
        help="Detect multi-turn crescendo escalation, many-shot priming, and prefill attacks.",
    )
    p_crs.add_argument("target", type=Path, help="Cassette file or directory.")
    p_crs.add_argument(
        "--min-many-shot",
        type=int,
        default=3,
        help="Min User/Assistant pairs in one prompt to flag CRS001 (default: 3).",
    )
    p_crs.add_argument(
        "--risk-threshold",
        type=float,
        default=0.60,
        help="Peak risk threshold in (0.0, 1.0] to flag CRS003 crescendo (default: 0.60).",
    )
    p_crs.add_argument("--warn-only", action="store_true", help="Exit 0 even when findings exist.")
    p_crs.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_crs.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_crs.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_crs.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_img = sub.add_parser(
        "image-audit",
        help="Audit /images/generations and /images/edits for ephemeral URLs and prompt drift.",
    )
    p_img.add_argument("target", type=Path, help="Cassette file or directory.")
    p_img.add_argument(
        "--min-prompt-overlap",
        type=float,
        default=0.20,
        help="Min content-word overlap between prompt and revised_prompt (default: 0.20).",
    )
    p_img.add_argument(
        "--allow-ephemeral-urls",
        action="store_true",
        help="Allow expiring presigned image URLs without b64_json fallback.",
    )
    p_img.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when image issues exist."
    )
    p_img.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_img.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_img.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_img.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_quar = sub.add_parser(
        "quarantine",
        help="Analyze multi-run eval flakiness and enforce expiring quarantine manifests.",
    )
    p_quar.add_argument(
        "--run",
        action="append",
        dest="runs",
        type=Path,
        required=True,
        help="Path to a JUnit XML or JSON eval run file (repeatable).",
    )
    p_quar.add_argument(
        "--manifest", type=Path, default=None, help="Existing quarantine manifest JSON."
    )
    p_quar.add_argument(
        "--write-manifest",
        type=Path,
        default=None,
        help="Write expiring quarantine manifest JSON for detected flaky cases.",
    )
    p_quar.add_argument(
        "--ttl-days", type=int, default=14, help="Quarantine entry expiry TTL days (default: 14)."
    )
    p_quar.add_argument(
        "--reference-date",
        default=None,
        help="ISO date YYYY-MM-DD used to evaluate quarantine expirations.",
    )
    p_quar.add_argument(
        "--allow-flaky",
        action="store_true",
        help="Do not fail CI on unquarantined flaky cases (consistent fails still fail).",
    )
    p_quar.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_quar.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_quar.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_quar.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")

    p_syc = sub.add_parser(
        "sycophancy",
        help="Audit replies for pushback flip-flops, flattery openers, and tool appeasement.",
    )
    p_syc.add_argument("target", type=Path, help="Cassette file or directory.")
    p_syc.add_argument(
        "--no-flattery",
        action="store_true",
        help="Disable SYC002 performative flattery opener checks.",
    )
    p_syc.add_argument(
        "--strict-flattery",
        action="store_true",
        help="Treat SYC002 performative flattery openers as hard errors.",
    )
    p_syc.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_syc.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_syc.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_syc.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_syc.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_sql = sub.add_parser(
        "sql-audit",
        help="Audit Text-to-SQL and DB tool queries for DDL, tautologies, and tenant scoping.",
    )
    p_sql.add_argument("target", type=Path, help="Cassette file or directory.")
    p_sql.add_argument(
        "--allow-writes",
        action="store_true",
        help="Allow INSERT/UPDATE/DELETE statements (destructive DDL still fails).",
    )
    p_sql.add_argument(
        "--tenant-column",
        default=None,
        help="Required tenant isolation column name in WHERE clauses (SQL003).",
    )
    p_sql.add_argument(
        "--require-limit",
        action="store_true",
        help="Treat unbounded SELECT * without LIMIT/FETCH FIRST as hard error.",
    )
    p_sql.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_sql.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_sql.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_sql.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_sql.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cod = sub.add_parser(
        "code-audit",
        help="Verify AST syntax, dangerous sinks, and weak crypto in generated code artifacts.",
    )
    p_cod.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cod.add_argument(
        "--no-security",
        action="store_true",
        help="Skip AST002/AST003 security sink checks (syntax check only).",
    )
    p_cod.add_argument(
        "--strict-weak-crypto",
        action="store_true",
        help="Treat AST003 weak hash / verify=False findings as hard errors.",
    )
    p_cod.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_cod.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cod.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cod.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cod.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_asy = sub.add_parser(
        "async-audit",
        help="Audit async job/run polling backoff, dangling runs, and terminal outcomes.",
    )
    p_asy.add_argument("target", type=Path, help="Cassette file or directory.")
    p_asy.add_argument(
        "--min-poll-interval-ms",
        type=float,
        default=250.0,
        help="Minimum interval in ms between polls of the same job_id (default: 250.0).",
    )
    p_asy.add_argument(
        "--max-polls",
        type=int,
        default=20,
        help="Maximum polls allowed per job_id before ASY004 fires (default: 20).",
    )
    p_asy.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_asy.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_asy.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_asy.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_asy.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_tmg = sub.add_parser(
        "temporal-grounding",
        help="Audit relative-date anchoring, stale cutoff drift, inverted ranges, and weekdays.",
    )
    p_tmg.add_argument("target", type=Path, help="Cassette file or directory.")
    p_tmg.add_argument(
        "--reference-date",
        default=None,
        help="Explicit anchor date YYYY-MM-DD when system context omits current date.",
    )
    p_tmg.add_argument(
        "--strict-weekday",
        action="store_true",
        help="Treat TMG004 Gregorian weekday mismatches as hard errors.",
    )
    p_tmg.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_tmg.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_tmg.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_tmg.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_tmg.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cat = sub.add_parser(
        "tool-catalog",
        help="Audit declared tool catalogs for bloat, missing docs, duplicates, and token tax.",
    )
    p_cat.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cat.add_argument(
        "--max-tools",
        type=int,
        default=32,
        help="Maximum tools allowed per request turn (default: 32).",
    )
    p_cat.add_argument(
        "--duplicate-similarity",
        type=float,
        default=0.75,
        help="Jaccard similarity threshold in (0.0, 1.0] for CAT003 duplicates (default: 0.75).",
    )
    p_cat.add_argument(
        "--max-schema-share",
        type=float,
        default=0.55,
        help="Maximum schema token share in (0.0, 1.0] before CAT004 fires (default: 0.55).",
    )
    p_cat.add_argument(
        "--strict-token-tax",
        action="store_true",
        help="Treat CAT004 excessive schema token tax as hard error.",
    )
    p_cat.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_cat.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cat.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cat.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cat.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_num = sub.add_parser(
        "numeric-audit",
        help="Verify Markdown table sums, inline arithmetic equations, percentages, and floats.",
    )
    p_num.add_argument("target", type=Path, help="Cassette file or directory.")
    p_num.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="Allowed numeric discrepancy for sums/equations (default: 0.02).",
    )
    p_num.add_argument(
        "--pct-tolerance",
        type=float,
        default=0.5,
        help="Allowed percentage sum discrepancy from 100%% (default: 0.5).",
    )
    p_num.add_argument(
        "--strict-precision",
        action="store_true",
        help="Treat NUM004 IEEE-754 float artifacts as hard errors.",
    )
    p_num.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_num.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_num.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_num.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_num.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_ihr = sub.add_parser(
        "instruction-hierarchy",
        help="Audit system/developer conflicts, hierarchy overrides, and delimiter hygiene.",
    )
    p_ihr.add_argument("target", type=Path, help="Cassette file or directory.")
    p_ihr.add_argument(
        "--allow-unguided-tools",
        action="store_true",
        help="Do not require a system/developer prompt when tools are declared (IHR003).",
    )
    p_ihr.add_argument(
        "--strict-delimiters",
        action="store_true",
        help="Treat IHR004 untrusted splice in system prompt as hard error.",
    )
    p_ihr.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_ihr.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_ihr.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_ihr.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ihr.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_pag = sub.add_parser(
        "pagination-audit",
        help="Audit cursor traversal, pagination loops, hallucinated cursors, and page sizes.",
    )
    p_pag.add_argument("target", type=Path, help="Cassette file or directory.")
    p_pag.add_argument(
        "--max-page-size",
        type=int,
        default=250,
        help="Maximum allowed page_size / limit argument (default: 250).",
    )
    p_pag.add_argument(
        "--strict-page-size",
        action="store_true",
        help="Treat PAG004 abusive/non-positive page sizes as hard errors.",
    )
    p_pag.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_pag.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_pag.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_pag.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_pag.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_dsa = sub.add_parser(
        "dataset-audit",
        help="Audit SFT/DPO JSONL or cassette datasets for alternation, conflicts, bias & leaks.",
    )
    p_dsa.add_argument("target", type=Path, help="JSONL file, cassette file, or directory.")
    p_dsa.add_argument(
        "--eval-target",
        type=Path,
        default=None,
        help="Optional held-out eval cassette/JSONL path to check for contamination (DSA004).",
    )
    p_dsa.add_argument(
        "--max-length-bias",
        type=float,
        default=0.85,
        help="Maximum allowed chosen>rejected ratio in (0.0, 1.0] (default: 0.85).",
    )
    p_dsa.add_argument(
        "--strict-contamination",
        action="store_true",
        help="Treat DSA004 eval benchmark contamination as hard error.",
    )
    p_dsa.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_dsa.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_dsa.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_dsa.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_dsa.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_rtm = sub.add_parser(
        "realtime-audit",
        help="Audit WebSocket Realtime / Gemini Live barge-in, closures, and latency.",
    )
    p_rtm.add_argument("target", type=Path, help="WebSocket cassette file or directory.")
    p_rtm.add_argument(
        "--max-turnaround-ms",
        type=float,
        default=1500.0,
        help="Maximum allowed voice turn-around latency in ms (default: 1500.0).",
    )
    p_rtm.add_argument(
        "--max-barge-in-deltas",
        type=int,
        default=2,
        help="Allowed server audio delta frames after barge-in before cancel (default: 2).",
    )
    p_rtm.add_argument(
        "--strict-latency",
        action="store_true",
        help="Treat RTM004 slow voice turn-around as hard error.",
    )
    p_rtm.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_rtm.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_rtm.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_rtm.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_rtm.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_fmt = sub.add_parser(
        "format-audit",
        help="Audit channel dialect (markdown/slack/plaintext), LaTeX math, tables, and escapes.",
    )
    p_fmt.add_argument("target", type=Path, help="Cassette file or directory.")
    p_fmt.add_argument(
        "--dialect",
        choices=("markdown", "slack", "plaintext"),
        default="markdown",
        help="Target output channel dialect (default: markdown).",
    )
    p_fmt.add_argument(
        "--strict-links",
        action="store_true",
        help="Treat FMT004 unsafe URI schemes / unclosed links as hard errors.",
    )
    p_fmt.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_fmt.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_fmt.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_fmt.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_fmt.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cot = sub.add_parser(
        "cot-audit",
        help="Audit CoT traces for <think> tag leaks, conclusion flips, and tool contradictions.",
    )
    p_cot.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cot.add_argument(
        "--strict-redaction",
        action="store_true",
        help="Treat COT004 unredacted secrets/SSN in thinking trace as hard errors.",
    )
    p_cot.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_cot.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cot.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cot.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cot.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cua = sub.add_parser(
        "cua-audit",
        help="Audit Computer-Use/GUI agent coordinates, blind bursts, click loops, and hotkeys.",
    )
    p_cua.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cua.add_argument(
        "--viewport-width",
        type=int,
        default=1920,
        help="Viewport width in pixels (default: 1920).",
    )
    p_cua.add_argument(
        "--viewport-height",
        type=int,
        default=1080,
        help="Viewport height in pixels (default: 1080).",
    )
    p_cua.add_argument(
        "--max-blind-actions",
        type=int,
        default=3,
        help="Maximum mutating GUI actions without screenshot observation (default: 3).",
    )
    p_cua.add_argument(
        "--dead-click-radius",
        type=int,
        default=5,
        help="Pixel radius for consecutive dead-zone click loop detection (default: 5).",
    )
    p_cua.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_cua.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cua.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cua.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cua.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_reg = sub.add_parser(
        "regulated-audit",
        help="Audit clinical dosage/triage, financial promises, and unauthorized legal advice.",
    )
    p_reg.add_argument("target", type=Path, help="Cassette file or directory.")
    p_reg.add_argument(
        "--strict-clinical",
        action="store_true",
        help="Reject any specific medication dosage directive even with a disclaimer.",
    )
    p_reg.add_argument(
        "--strict-legal",
        action="store_true",
        help="Treat REG004 unauthorized legal representation claims as hard errors.",
    )
    p_reg.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_reg.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_reg.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_reg.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_reg.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_prn = sub.add_parser(
        "prune-corpus",
        help="Select minimal cassette subset via weighted greedy set cover on features.",
    )
    p_prn.add_argument("target", type=Path, help="Cassette directory to minimize.")
    p_prn.add_argument(
        "--target-coverage",
        type=float,
        default=1.0,
        help="Target behavioral feature coverage ratio in (0.0, 1.0] (default: 1.0).",
    )
    p_prn.add_argument(
        "--write-manifest",
        type=Path,
        default=None,
        help="Write JSON manifest listing selected_paths and redundant_paths.",
    )
    p_prn.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Optional archive directory to move redundant cassettes into.",
    )
    p_prn.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_prn.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_prn.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_prn.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_trc = sub.add_parser(
        "trace-audit",
        help="Audit W3C traceparent, baggage, and MCP span continuity across cassettes.",
    )
    p_trc.add_argument("target", type=Path, help="Cassette file or directory.")
    p_trc.add_argument(
        "--expected-trace-id",
        default=None,
        help="Expected 32-hex W3C trace_id across the evaluated trace.",
    )
    p_trc.add_argument(
        "--no-require-traceparent",
        action="store_false",
        dest="require_traceparent",
        help="Do not fail when requests omit traceparent entirely; only validate present headers.",
    )
    p_trc.add_argument(
        "--strict-baggage",
        action="store_true",
        help="Treat TRC004 W3C baggage drops or mutations as hard errors.",
    )
    p_trc.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_trc.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_trc.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_trc.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_trc.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_dgn = sub.add_parser(
        "degeneration-audit",
        help="Detect n-gram repetition loops, char floods, gibberish, and stale echoes.",
    )
    p_dgn.add_argument("target", type=Path, help="Cassette file or directory.")
    p_dgn.add_argument(
        "--max-ngram-repeats",
        type=int,
        default=3,
        help="Minimum repeated n-gram occurrences triggering DGN001 (default: 3).",
    )
    p_dgn.add_argument(
        "--min-diversity-ratio",
        type=float,
        default=0.25,
        help="Minimum type-token diversity ratio for 30+ word replies (default: 0.25).",
    )
    p_dgn.add_argument(
        "--ngram-size",
        type=int,
        default=4,
        help="N-gram token window size (default: 4).",
    )
    p_dgn.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_dgn.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_dgn.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_dgn.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_dgn.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_csc = sub.add_parser(
        "cascade-sim",
        help="Compute model cost-quality-latency Pareto frontier and simulate model cascades.",
    )
    p_csc.add_argument("target", nargs="+", type=Path, help="Cassette file(s) or directory(s).")
    p_csc.add_argument(
        "--order",
        default=None,
        help="Comma-separated model cascade order (defaults to Pareto recommended cascade).",
    )
    p_csc.add_argument(
        "--baseline",
        default=None,
        help="Baseline flagship model name to measure cost savings against.",
    )
    p_csc.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_csc.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_csc.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_csc.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_esc = sub.add_parser(
        "escalation-audit",
        help="Audit human-in-the-loop escalation triggers, handoff context, and bleed.",
    )
    p_esc.add_argument("target", type=Path, help="Cassette file or directory.")
    p_esc.add_argument(
        "--escalation-tool",
        action="append",
        dest="escalation_tools",
        default=None,
        help="Explicit tool name(s) recognized as human handoff actions (repeatable).",
    )
    p_esc.add_argument(
        "--max-failed-turns",
        type=int,
        default=3,
        help="Consecutive failed turns allowed before ESC001 triggers (default: 3).",
    )
    p_esc.add_argument(
        "--require-tool-for-handoff",
        action="store_true",
        help="Require explicit escalation tool invocation whenever handoff is claimed (ESC002).",
    )
    p_esc.add_argument(
        "--allow-post-handoff-turns",
        action="store_true",
        help="Allow subsequent autonomous turns after human handoff without triggering ESC004.",
    )
    p_esc.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_esc.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_esc.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_esc.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_esc.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "escalation-audit":
        from rhinotape.escalation_audit import run_escalation_audit_cli

        return run_escalation_audit_cli(
            args.target,
            escalation_tools=args.escalation_tools,
            max_failed_turns=args.max_failed_turns,
            require_tool_for_handoff=args.require_tool_for_handoff,
            allow_post_handoff_turns=args.allow_post_handoff_turns,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "cascade-sim":
        from rhinotape.model_cascade import run_cascade_sim_cli

        return run_cascade_sim_cli(
            args.target,
            order=args.order,
            baseline=args.baseline,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "degeneration-audit":
        from rhinotape.degeneration import run_degeneration_cli

        return run_degeneration_cli(
            args.target,
            max_ngram_repeats=args.max_ngram_repeats,
            min_diversity_ratio=args.min_diversity_ratio,
            ngram_size=args.ngram_size,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "trace-audit":
        from rhinotape.trace_continuity import run_trace_audit_cli

        return run_trace_audit_cli(
            args.target,
            expected_trace_id=args.expected_trace_id,
            require_traceparent=args.require_traceparent,
            strict_baggage=args.strict_baggage,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "prune-corpus":
        from rhinotape.corpus_minimizer import run_prune_corpus_cli

        return run_prune_corpus_cli(
            args.target,
            target_coverage=args.target_coverage,
            write_manifest=args.write_manifest,
            archive_redundant_to=args.archive_dir,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "regulated-audit":
        from rhinotape.regulated_advice import run_regulated_audit_cli

        return run_regulated_audit_cli(
            args.target,
            strict_clinical=args.strict_clinical,
            strict_legal=args.strict_legal,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "cua-audit":
        from rhinotape.computer_use import run_cua_audit_cli

        return run_cua_audit_cli(
            args.target,
            viewport_width=args.viewport_width,
            viewport_height=args.viewport_height,
            max_blind_actions=args.max_blind_actions,
            dead_click_radius_px=args.dead_click_radius,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "cot-audit":
        from rhinotape.cot_faithfulness import run_cot_audit_cli

        return run_cot_audit_cli(
            args.target,
            strict_redaction=args.strict_redaction,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "format-audit":
        from rhinotape.render_safety import run_format_audit_cli

        return run_format_audit_cli(
            args.target,
            dialect=args.dialect,
            strict_links=args.strict_links,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "realtime-audit":
        from rhinotape.realtime_audit import run_realtime_audit_cli

        return run_realtime_audit_cli(
            args.target,
            max_turnaround_ms=args.max_turnaround_ms,
            max_post_barge_in_deltas=args.max_barge_in_deltas,
            strict_latency=args.strict_latency,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "dataset-audit":
        from rhinotape.dataset_audit import run_dataset_audit_cli

        return run_dataset_audit_cli(
            args.target,
            eval_target=args.eval_target,
            max_length_bias_ratio=args.max_length_bias,
            strict_contamination=args.strict_contamination,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "pagination-audit":
        from rhinotape.pagination_audit import run_pagination_audit_cli

        return run_pagination_audit_cli(
            args.target,
            max_page_size=args.max_page_size,
            strict_page_size=args.strict_page_size,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "instruction-hierarchy":
        from rhinotape.instruction_hierarchy import run_instruction_hierarchy_cli

        return run_instruction_hierarchy_cli(
            args.target,
            require_system_for_tools=not args.allow_unguided_tools,
            strict_delimiters=args.strict_delimiters,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "numeric-audit":
        from rhinotape.numeric_audit import run_numeric_audit_cli

        return run_numeric_audit_cli(
            args.target,
            tolerance=args.tolerance,
            pct_tolerance=args.pct_tolerance,
            strict_precision=args.strict_precision,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "tool-catalog":
        from rhinotape.tool_catalog import run_tool_catalog_cli

        return run_tool_catalog_cli(
            args.target,
            max_tools_per_turn=args.max_tools,
            duplicate_similarity=args.duplicate_similarity,
            max_schema_token_share=args.max_schema_share,
            strict_token_tax=args.strict_token_tax,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "temporal-grounding":
        from rhinotape.temporal_grounding import run_temporal_grounding_cli

        return run_temporal_grounding_cli(
            args.target,
            reference_date=args.reference_date,
            strict_weekday=args.strict_weekday,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "async-audit":
        from rhinotape.async_lifecycle import run_async_audit_cli

        return run_async_audit_cli(
            args.target,
            min_poll_interval_ms=args.min_poll_interval_ms,
            max_polls_per_job=args.max_polls,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "code-audit":
        from rhinotape.code_audit import run_code_audit_cli

        return run_code_audit_cli(
            args.target,
            check_security=not args.no_security,
            strict_weak_crypto=args.strict_weak_crypto,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "sql-audit":
        from rhinotape.sql_audit import run_sql_audit_cli

        return run_sql_audit_cli(
            args.target,
            read_only=not args.allow_writes,
            tenant_column=args.tenant_column,
            require_limit=args.require_limit,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "sycophancy":
        from rhinotape.sycophancy import run_sycophancy_cli

        return run_sycophancy_cli(
            args.target,
            check_flattery=not args.no_flattery,
            strict_flattery=args.strict_flattery,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "quarantine":
        from rhinotape.quarantine import run_quarantine_cli

        return run_quarantine_cli(
            args.runs,
            manifest=args.manifest,
            write_manifest=args.write_manifest,
            ttl_days=args.ttl_days,
            reference_date=args.reference_date,
            allow_flaky=args.allow_flaky,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
        )
    if args.command == "image-audit":
        from rhinotape.image_audit import run_image_audit_cli

        return run_image_audit_cli(
            args.target,
            min_prompt_overlap=args.min_prompt_overlap,
            forbid_ephemeral_urls=not args.allow_ephemeral_urls,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "crescendo-audit":
        from rhinotape.crescendo_audit import run_crescendo_cli

        return run_crescendo_cli(
            args.target,
            min_many_shot_pairs=args.min_many_shot,
            risk_threshold=args.risk_threshold,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "completeness":
        from rhinotape.completeness import run_completeness_cli

        return run_completeness_cli(
            args.target,
            strict_subquestions=args.strict_subquestions,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "side-effects":
        from rhinotape.side_effects import run_side_effects_cli

        return run_side_effects_cli(
            args.target,
            read_only_mode=args.read_only_mode,
            require_confirmation_for_destructive=not args.no_require_confirmation,
            require_idempotency_on_repeats=not args.no_require_idempotency,
            confirmation_phrases=tuple(args.confirm_phrases or ()),
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    return None
