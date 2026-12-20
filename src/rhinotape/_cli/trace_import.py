"""Rhinotape CLI trace import."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from rhinotape._cli.workflows import _cmd_import


def register(sub: Any) -> None:
    p_iotel = sub.add_parser(
        "import-otel",
        help="Import OTel GenAI, OpenInference/Phoenix, Langfuse, or NDJSON OTLP spans.",
    )
    p_iotel.add_argument(
        "source",
        type=Path,
        help="Path to OTLP JSON/NDJSON, OpenInference, or Langfuse span export.",
    )
    p_iotel.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("imported.tape.json"),
        help="Destination cassette path (default: imported.tape.json).",
    )
    p_iotel.add_argument(
        "--llm-only",
        action="store_true",
        help="Skip non-LLM database, HTTP, or internal spans.",
    )
    p_iotel.add_argument(
        "--redact-pii",
        nargs="?",
        const="",
        default=None,
        help="Redact PII (all built-in presets by default, or comma-separated list).",
    )
    p_iotel.add_argument(
        "--codegen",
        "--gen-test",
        type=Path,
        default=None,
        dest="gen_test",
        help="Also generate a ready-to-run pytest regression file.",
    )
    p_iotel.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output cassette or generated pytest file.",
    )
    p_iotel.add_argument("--json", action="store_true", dest="as_json", help="Output JSON summary.")

    p_gc = sub.add_parser(
        "gc",
        help="Detect and delete orphaned cassettes not referenced by tests or CI reports.",
    )
    p_gc.add_argument(
        "cassette_dir",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Cassette directory or file to scan (default: current directory).",
    )
    p_gc.add_argument(
        "--tape-report",
        type=Path,
        default=None,
        help="Path to pytest --tape-json-report JSON manifest.",
    )
    p_gc.add_argument(
        "--source-dir",
        type=Path,
        action="append",
        default=[],
        dest="source_dirs",
        help="Test or config directory/file to scan for cassette references (repeatable).",
    )
    p_gc.add_argument(
        "--delete",
        action="store_true",
        help="Delete orphaned cassette files on disk (default: dry-run).",
    )
    p_gc.add_argument(
        "--fail-on-unused",
        action="store_true",
        help="Exit 1 when orphaned cassettes exist in dry-run mode.",
    )
    p_gc.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_gc.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_gc.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "import-otel":
        return _cmd_import(
            args.source,
            output=args.output,
            fmt="otel",
            llm_only=args.llm_only,
            redact_pii=args.redact_pii,
            gen_test=args.gen_test,
            force=args.force,
            as_json=args.as_json,
        )
    if args.command == "gc":
        from rhinotape.gc import run_gc_cli

        return run_gc_cli(
            args.cassette_dir,
            tape_report=args.tape_report,
            source_dirs=args.source_dirs,
            delete=args.delete,
            fail_on_unused=args.fail_on_unused,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
        )
    return None
