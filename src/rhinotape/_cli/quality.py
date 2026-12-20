"""Rhinotape CLI quality."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register(sub: Any) -> None:
    p_uni = sub.add_parser(
        "unicode-audit",
        help="Detect Trojan-Source BiDi controls, homoglyphs, U+FFFD, and UTF-8 mojibake.",
    )
    p_uni.add_argument("target", type=Path, help="Cassette file or directory.")
    p_uni.add_argument(
        "--no-mojibake",
        action="store_true",
        help="Skip UTF-8-as-Latin-1 mojibake checks.",
    )
    p_uni.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when integrity checks fail."
    )
    p_uni.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_uni.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_uni.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_uni.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_mod = sub.add_parser(
        "moderation",
        help="Audit content moderation coverage, category score thresholds, and bypasses.",
    )
    p_mod.add_argument("target", type=Path, help="Cassette file or directory.")
    p_mod.add_argument(
        "--require-moderation",
        action="store_true",
        help="Fail cassettes with generative LLM turns and zero moderation checks.",
    )
    p_mod.add_argument(
        "--score-threshold",
        type=float,
        default=0.50,
        help="Max tolerated category score on unflagged moderation responses (default: 0.50).",
    )
    p_mod.add_argument("--warn-only", action="store_true", help="Exit 0 even when checks fail.")
    p_mod.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mod.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_mod.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mod.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_str = sub.add_parser(
        "structured-audit",
        help="Audit structured JSON outputs for fences, prose, truncation, and syntax defects.",
    )
    p_str.add_argument("target", type=Path, help="Cassette file or directory.")
    p_str.add_argument(
        "--all-turns",
        action="store_true",
        help="Check every assistant reply as JSON even without response_format.",
    )
    p_str.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when pathologies exist."
    )
    p_str.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_str.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_str.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_str.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_zdr = sub.add_parser(
        "zdr-audit",
        help="Audit cassettes for Zero-Data-Retention and sovereign residency compliance.",
    )
    p_zdr.add_argument("target", type=Path, help="Cassette file or directory.")
    p_zdr.add_argument(
        "--no-require-store-false",
        action="store_true",
        help="Do not require explicit 'store': false on OpenAI /chat/completions and /responses.",
    )
    p_zdr.add_argument(
        "--allowed-host",
        action="append",
        dest="allowed_hosts",
        default=None,
        help="Allowed endpoint hostname or wildcard pattern (repeatable).",
    )
    p_zdr.add_argument(
        "--required-region",
        choices=("eu", "us"),
        default=None,
        help="Require host sovereign residency markers for region.",
    )
    p_zdr.add_argument(
        "--require-header",
        action="append",
        dest="require_headers",
        default=None,
        help="Required request header KEY=VALUE or KEY=* (repeatable).",
    )
    p_zdr.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when ZDR violations exist."
    )
    p_zdr.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_zdr.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_zdr.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_zdr.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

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

    p_agree = sub.add_parser(
        "agreement",
        help="Compute Cohen/Fleiss kappa, Krippendorff alpha, and Bradley-Terry judge Elo.",
    )
    p_agree.add_argument(
        "--rater",
        action="append",
        dest="raters",
        default=None,
        help="Named rater cassette NAME=PATH (repeatable).",
    )
    p_agree.add_argument(
        "--jsonl",
        type=Path,
        default=None,
        help="Optional JSONL annotations file with 'ratings' and optional 'pairwise' dicts.",
    )
    p_agree.add_argument(
        "--level",
        choices=("nominal", "ordinal", "interval"),
        default="nominal",
        help="Krippendorff alpha measurement level (default: nominal).",
    )
    p_agree.add_argument(
        "--min-alpha",
        type=float,
        default=0.60,
        help="Minimum Krippendorff alpha required to pass (default: 0.60).",
    )
    p_agree.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when alpha is below threshold."
    )
    p_agree.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_agree.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_agree.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_agree.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_opt_prefix = sub.add_parser(
        "optimize-prefix",
        help="Debug prompt prefix-cache busting and inject Anthropic cache_control breakpoints.",
    )
    p_opt_prefix.add_argument("target", type=Path, help="Cassette file or directory.")
    p_opt_prefix.add_argument(
        "--min-shared-ratio",
        type=float,
        default=0.50,
        help="Minimum mean shared prefix ratio in [0.0, 1.0] (default: 0.50).",
    )
    p_opt_prefix.add_argument(
        "--write-optimized",
        type=Path,
        default=None,
        help="Write deterministically optimized cassette to this .tape.json path.",
    )
    p_opt_prefix.add_argument(
        "--min-breakpoint-chars",
        type=int,
        default=256,
        help="Min chars before injecting Anthropic cache_control breakpoint (default: 256).",
    )
    p_opt_prefix.add_argument(
        "--no-sort-tools", action="store_true", help="Do not sort tool definitions."
    )
    p_opt_prefix.add_argument(
        "--no-anthropic-breakpoints",
        action="store_true",
        help="Do not inject Anthropic cache_control ephemeral breakpoints.",
    )
    p_opt_prefix.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when prefix busts exist."
    )
    p_opt_prefix.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_opt_prefix.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_opt_prefix.add_argument("-o", "--output", type=Path, default=None, help="Report output path.")
    p_opt_prefix.add_argument(
        "--encryption-key", default=None, help="Cassette decryption passphrase."
    )

    p_temp = sub.add_parser(
        "temporal",
        help="Verify LTL temporal ordering and precondition contracts across agent traces.",
    )
    p_temp.add_argument("target", type=Path, help="Cassette file or directory.")
    p_temp.add_argument(
        "--requires",
        action="append",
        default=None,
        help="Require precondition: ACTION=PRECONDITION (repeatable).",
    )
    p_temp.add_argument(
        "--eventually",
        action="append",
        default=None,
        help="Require event occurs at least once (repeatable).",
    )
    p_temp.add_argument(
        "--followed-by",
        action="append",
        default=None,
        help="Require obligation after trigger: TRIGGER=OBLIGATION (repeatable).",
    )
    p_temp.add_argument(
        "--never-after",
        action="append",
        default=None,
        help="Forbid event after boundary: BOUNDARY=FORBIDDEN (repeatable).",
    )
    p_temp.add_argument(
        "--at-most-once",
        action="append",
        default=None,
        help="Ensure event runs at most once per cassette (repeatable).",
    )
    p_temp.add_argument(
        "--rules-file", type=Path, default=None, help="JSON file containing temporal rules."
    )
    p_temp.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when violations exist."
    )
    p_temp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_temp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_temp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_temp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_shard = sub.add_parser(
        "shard",
        help="Plan LPT load-balanced CI cassette shards and GitHub Actions matrices.",
    )
    p_shard.add_argument("directory", type=Path, help="Cassette suite directory.")
    p_shard.add_argument(
        "--total-shards",
        type=int,
        default=2,
        help="Total parallel shards (default: 2).",
    )
    p_shard.add_argument(
        "--select",
        dest="select_spec",
        default=None,
        help="Select files for shard K/N (1-indexed, e.g. 2/4).",
    )
    p_shard.add_argument(
        "--weight-by",
        choices=("interactions", "latency", "bytes", "tokens", "cost"),
        default="interactions",
        help="Shard balancing weight metric (default: interactions).",
    )
    p_shard.add_argument(
        "--paths-only",
        action="store_true",
        help="Print selected shard file paths one per line.",
    )
    p_shard.add_argument(
        "--github-matrix",
        action="store_true",
        help="Emit GitHub Actions strategy.matrix JSON.",
    )
    p_shard.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_shard.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_shard.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_shard.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cb = sub.add_parser(
        "circuit-breaker",
        help="Simulate agent runaway circuit breakers (cost, loop, error streaks).",
    )
    p_cb.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cb.add_argument(
        "--max-cost",
        type=float,
        default=1.0,
        help="Max cumulative USD cost before tripping (default: 1.0).",
    )
    p_cb.add_argument(
        "--max-turns",
        type=int,
        default=25,
        help="Max total turns before breaker opens (default: 25).",
    )
    p_cb.add_argument(
        "--max-http-errors",
        type=int,
        default=3,
        help="Max consecutive HTTP >=400 responses (default: 3).",
    )
    p_cb.add_argument(
        "--max-tool-errors",
        type=int,
        default=3,
        help="Max consecutive tool error turns (default: 3).",
    )
    p_cb.add_argument(
        "--max-tool-streak",
        type=int,
        default=3,
        help="Max consecutive identical tool-call turns (default: 3).",
    )
    p_cb.add_argument(
        "--max-turn-tokens",
        type=int,
        default=None,
        help="Optional max total tokens for any single turn.",
    )
    p_cb.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even if breaker transitions OPEN."
    )
    p_cb.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cb.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cb.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cb.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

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

    p_loc = sub.add_parser(
        "locale-audit",
        help="Audit replies for unexpected language switching and CJK script bleed.",
    )
    p_loc.add_argument("target", type=Path, help="Cassette file or directory.")
    p_loc.add_argument(
        "--expected-language",
        default=None,
        help="Expected ISO-639-1 language code (e.g. en, vi, ja, fr).",
    )
    p_loc.add_argument(
        "--no-script-bleed",
        action="store_true",
        help="Disable non-Latin script-bleed detection.",
    )
    p_loc.add_argument(
        "--min-foreign-chars",
        type=int,
        default=2,
        help="Minimum foreign-script chars to trigger LOC001 (default: 2).",
    )
    p_loc.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when locale issues exist."
    )
    p_loc.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_loc.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_loc.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_loc.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_diet = sub.add_parser(
        "tool-diet",
        help="Profile tool output JSON bloat and slim payloads into lean projections.",
    )
    p_diet.add_argument("target", type=Path, help="Cassette file or directory.")
    p_diet.add_argument(
        "--max-waste-ratio",
        type=float,
        default=0.40,
        help="Max allowed bloat waste ratio in [0.0, 1.0] (default: 0.40).",
    )
    p_diet.add_argument(
        "--strip-key",
        action="append",
        dest="strip_keys",
        default=None,
        help="Additional JSON key to strip (repeatable).",
    )
    p_diet.add_argument(
        "--write-slimmed",
        type=Path,
        default=None,
        help="Write deterministically slimmed cassette to this .tape.json path.",
    )
    p_diet.add_argument(
        "--max-string-chars",
        type=int,
        default=None,
        help="Optional max leaf string length when writing slimmed output.",
    )
    p_diet.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when bloat exceeds threshold."
    )
    p_diet.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_diet.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_diet.add_argument("-o", "--output", type=Path, default=None, help="Report output path.")
    p_diet.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_trp = sub.add_parser(
        "transport-audit",
        help="Audit HTTP/TLS cleartext usage, URL/header credential leaks, and tracebacks.",
    )
    p_trp.add_argument("target", type=Path, help="Cassette file or directory.")
    p_trp.add_argument(
        "--forbid-localhost-http",
        action="store_true",
        help="Flag http:// even on localhost/127.0.0.1/::1.",
    )
    p_trp.add_argument(
        "--allow-http-host",
        action="append",
        dest="allowed_http_hosts",
        default=None,
        help="Allowlisted cleartext http:// hostname (repeatable).",
    )
    p_trp.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when transport findings exist."
    )
    p_trp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_trp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_trp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_trp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_tpl = sub.add_parser(
        "template-audit",
        help="Audit prompts for unrendered template placeholders, empty RAG slots, and Jinja.",
    )
    p_tpl.add_argument("target", type=Path, help="Cassette file or directory.")
    p_tpl.add_argument(
        "--no-single-brace",
        action="store_true",
        help="Ignore single-brace {identifier} tokens.",
    )
    p_tpl.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when template errors exist."
    )
    p_tpl.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_tpl.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_tpl.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_tpl.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_aud = sub.add_parser(
        "audio-audit",
        help="Profile voice/audio STT, TTS, and chat-audio WAV duration and RTF latency.",
    )
    p_aud.add_argument("target", type=Path, help="Cassette file or directory.")
    p_aud.add_argument(
        "--max-rtf",
        type=float,
        default=1.0,
        help="Max Real-Time Factor (latency_s / duration_s) (default: 1.0).",
    )
    p_aud.add_argument(
        "--max-tts-latency-ms",
        type=float,
        default=5000.0,
        help="Max allowed TTS latency in ms (default: 5000.0).",
    )
    p_aud.add_argument(
        "--no-require-transcript",
        action="store_true",
        help="Allow chat audio responses without transcript text.",
    )
    p_aud.add_argument("--warn-only", action="store_true", help="Exit 0 even when audio SLOs fail.")
    p_aud.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_aud.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_aud.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_aud.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "audio-audit":
        from rhinotape.audio_audit import run_audio_audit_cli

        return run_audio_audit_cli(
            args.target,
            max_rtf=args.max_rtf,
            max_tts_latency_ms=args.max_tts_latency_ms,
            require_chat_transcript=not args.no_require_transcript,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "template-audit":
        from rhinotape.template_hygiene import run_template_audit_cli

        return run_template_audit_cli(
            args.target,
            check_single_brace=not args.no_single_brace,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "transport-audit":
        from rhinotape.transport_security import run_transport_audit_cli

        return run_transport_audit_cli(
            args.target,
            allow_localhost_http=not args.forbid_localhost_http,
            allowed_http_hosts=tuple(args.allowed_http_hosts or ()),
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "tool-diet":
        from rhinotape.tool_diet import run_tool_diet_cli

        return run_tool_diet_cli(
            args.target,
            max_waste_ratio=args.max_waste_ratio,
            strip_keys=tuple(args.strip_keys or ()),
            write_slimmed=args.write_slimmed,
            max_string_chars=args.max_string_chars,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "locale-audit":
        from rhinotape.locale_audit import run_locale_audit_cli

        return run_locale_audit_cli(
            args.target,
            expected_language=args.expected_language,
            check_script_bleed=not args.no_script_bleed,
            min_foreign_script_chars=args.min_foreign_chars,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "metamorphic":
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
    if args.command == "circuit-breaker":
        from rhinotape.circuit_breaker import run_circuit_breaker_cli

        return run_circuit_breaker_cli(
            args.target,
            max_cost=args.max_cost,
            max_turns=args.max_turns,
            max_http_errors=args.max_http_errors,
            max_tool_errors=args.max_tool_errors,
            max_tool_streak=args.max_tool_streak,
            max_turn_tokens=args.max_turn_tokens,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "shard":
        from rhinotape.sharding import run_shard_cli

        return run_shard_cli(
            args.directory,
            total_shards=args.total_shards,
            select_spec=args.select_spec,
            weight_by=args.weight_by,
            paths_only=args.paths_only,
            github_matrix=args.github_matrix,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "temporal":
        from rhinotape.temporal_contracts import run_temporal_cli

        return run_temporal_cli(
            args.target,
            requires=args.requires,
            eventually=args.eventually,
            followed_by=args.followed_by,
            never_after=args.never_after,
            at_most_once=args.at_most_once,
            rules_file=args.rules_file,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "optimize-prefix":
        from rhinotape.prefix_optimizer import run_optimize_prefix_cli

        return run_optimize_prefix_cli(
            args.target,
            min_shared_ratio=args.min_shared_ratio,
            write_optimized=args.write_optimized,
            min_breakpoint_chars=args.min_breakpoint_chars,
            sort_tools=not args.no_sort_tools,
            inject_anthropic_breakpoints=not args.no_anthropic_breakpoints,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "agreement":
        from rhinotape.agreement import run_agreement_cli

        return run_agreement_cli(
            rater_specs=args.raters,
            jsonl_path=args.jsonl,
            level=args.level,
            min_alpha=args.min_alpha,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "eval-bridge":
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
    if args.command == "zdr-audit":
        from rhinotape.zdr_audit import run_zdr_audit_cli

        return run_zdr_audit_cli(
            args.target,
            require_explicit_store_false=not args.no_require_store_false,
            allowed_hosts=args.allowed_hosts,
            required_region=args.required_region,
            require_header_specs=args.require_headers,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "structured-audit":
        from rhinotape.structured_output import run_structured_audit_cli

        return run_structured_audit_cli(
            args.target,
            check_all_turns=args.all_turns,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "moderation":
        from rhinotape.moderation import run_moderation_cli

        return run_moderation_cli(
            args.target,
            require_moderation=args.require_moderation,
            score_threshold=args.score_threshold,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    if args.command == "unicode-audit":
        from rhinotape.unicode_audit import run_unicode_audit_cli

        return run_unicode_audit_cli(
            args.target,
            check_mojibake=not args.no_mojibake,
            warn_only=args.warn_only,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            encryption_key=args.encryption_key,
        )
    return None
