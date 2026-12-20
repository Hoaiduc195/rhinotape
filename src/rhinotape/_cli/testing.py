"""Rhinotape CLI testing."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from rhinotape._cli.common import (
    _add_cassette_key,
    _parse_csv_flags,
    _validate_non_negative_float,
    _write_text_atomic,
)
from rhinotape.cassette import (
    Cassette,
    is_cassette_file,
    iter_cassette_files,
)
from rhinotape.models import TapeError


def _cmd_fork(
    source: Path,
    *,
    fork_at: int,
    output: Path,
    force: bool = False,
) -> int:
    """Fork a cassette at the first N interactions into a new cassette file."""
    if not source.exists() or not source.is_file():
        print(f"Error: cassette file not found: {source}", file=sys.stderr)
        return 1
    if output.exists() and output.is_dir():
        print(f"Error: destination path is a directory: {output}", file=sys.stderr)
        return 1
    cassette = Cassette.load(source)
    try:
        forked = cassette.fork(fork_at, output_path=output)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if (output.exists() or output.is_symlink()) and not force:
        print(
            f"Error: destination file already exists: {output} (pass --force to overwrite).",
            file=sys.stderr,
        )
        return 1
    try:
        forked.save()
    except OSError as exc:
        print(f"Error: failed to write {output}: {exc}", file=sys.stderr)
        return 1
    print(f"Forked {source} at {fork_at} interaction(s) -> {output}.")
    return 0


def _cmd_gen_test(
    path: Path,
    *,
    output: Path | None = None,
    test_name: str | None = None,
    cost_headroom: float = 1.25,
    token_headroom: float = 1.25,
    include_tool_assertions: bool = True,
    include_text_assertion: bool = True,
    async_test: bool = False,
    style: str = "session",
    force: bool = False,
) -> int:
    """Generate a ready-to-run pytest regression test file from a recorded cassette."""
    from rhinotape.codegen import generate_pytest_code

    if not path.exists() or not path.is_file():
        print(f"Error: cassette file not found: {path}", file=sys.stderr)
        return 1
    cassette = Cassette.load(path)
    try:
        code = generate_pytest_code(
            cassette,
            cassette_ref=path.as_posix(),
            test_name=test_name,
            cost_headroom=cost_headroom,
            token_headroom=token_headroom,
            include_tool_assertions=include_tool_assertions,
            include_text_assertion=include_text_assertion,
            async_test=async_test,
            style=style,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if output is not None:
        if output.exists() and not force:
            print(
                f"Error: destination file already exists: {output} (pass --force to overwrite).",
                file=sys.stderr,
            )
            return 1
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(code, encoding="utf-8")
        print(f"Generated pytest test from {path} -> {output}.")
        return 0

    sys.stdout.write(code)
    return 0


def _compare_output_overlaps_input(output: Path, source: Path) -> bool:
    if not source.is_dir():
        return output.exists() and output.samefile(source)

    if is_cassette_file(output):
        # Check directory identity so aliases on case-insensitive filesystems also match.
        parent = Path(os.path.realpath(output.parent))
        if any(path.exists() and path.samefile(source) for path in (parent, *parent.parents)):
            return True
    return output.is_file() and any(
        cassette.is_symlink() and cassette.exists() and output.samefile(cassette)
        for cassette in iter_cassette_files(source)
    )


def _cmd_compare(
    baseline: Path,
    candidate: Path,
    *,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    min_similarity: float | None = None,
    max_cost_increase_pct: float | None = None,
    fail_on_tool_drift: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Compare baseline vs. candidate model cassettes and enforce optional CI gates."""
    from rhinotape.compare import (
        compare_cassettes,
        evaluate_compare_gates,
        render_compare_markdown,
        render_compare_text,
    )

    if as_markdown and as_json:
        print("Error: --markdown and --json cannot be used together.", file=sys.stderr)
        return 1
    if min_similarity is not None and (
        isinstance(min_similarity, bool)
        or not math.isfinite(min_similarity)
        or min_similarity < 0.0
        or min_similarity > 1.0
    ):
        print(
            "Error: --min-similarity must be a finite float between 0.0 and 1.0.", file=sys.stderr
        )
        return 1
    if err := _validate_non_negative_float("--max-cost-increase-pct", max_cost_increase_pct):
        print(err, file=sys.stderr)
        return 1

    try:
        report = compare_cassettes(baseline, candidate, encryption_key=encryption_key)
        violations = evaluate_compare_gates(
            report,
            min_similarity=min_similarity,
            max_cost_increase_pct=max_cost_increase_pct,
            fail_on_tool_drift=fail_on_tool_drift,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    passed = len(violations) == 0

    if as_json:
        payload = {**report.to_dict(), "passed": passed, "violations": violations}
        rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    elif as_markdown:
        rendered = render_compare_markdown(report)
    else:
        rendered = render_compare_text(report)

    if output is None:
        sys.stdout.write(rendered)
    else:
        try:
            if any(
                _compare_output_overlaps_input(output, source) for source in (baseline, candidate)
            ):
                print(
                    f"Error: output path conflicts with an input cassette: {output}",
                    file=sys.stderr,
                )
                return 1
            _write_text_atomic(output, rendered)
        except OSError as exc:
            print(f"Error: failed to write comparison report to {output}: {exc}", file=sys.stderr)
            return 1

    if not as_json:
        for msg in violations:
            print(f"Comparison gate failed: {msg}", file=sys.stderr)
    return 0 if passed else 1


def _cmd_eval(
    suite_path: Path,
    *,
    base_dir: Path | None = None,
    fmt: str = "text",
    output: Path | None = None,
    min_pass_rate: float | None = None,
) -> int:
    """Run a declarative .toml or .json LLM evaluation suite against recorded cassettes."""
    from rhinotape.eval_runner import (
        render_eval_junit,
        render_eval_markdown,
        render_eval_text,
        run_eval_suite,
    )

    if min_pass_rate is not None and (
        isinstance(min_pass_rate, bool)
        or not math.isfinite(min_pass_rate)
        or min_pass_rate < 0.0
        or min_pass_rate > 100.0
    ):
        print(
            "Error: --min-pass-rate must be a finite number between 0.0 and 100.0.",
            file=sys.stderr,
        )
        return 1
    if output is not None and output.exists() and output.is_dir():
        print(
            f"Error: output path is an existing directory: {output}",
            file=sys.stderr,
        )
        return 1

    try:
        report = run_eval_suite(suite_path, base_dir=base_dir)
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if fmt == "json":
        rendered = (
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    elif fmt == "markdown":
        rendered = render_eval_markdown(report)
    elif fmt == "junit":
        rendered = render_eval_junit(report)
    else:
        rendered = render_eval_text(report)

    if output is not None:
        try:
            _write_text_atomic(output, rendered)
        except OSError as exc:
            print(f"Error: failed to write eval report to {output}: {exc}", file=sys.stderr)
            return 1
        print(
            f"Wrote {fmt} eval report ({report.passed_cases}/{report.total_cases} passed) "
            f"to {output}."
        )
    else:
        sys.stdout.write(rendered)

    if min_pass_rate is not None:
        return 0 if report.pass_rate >= min_pass_rate else 1
    return 0 if report.failed_cases == 0 else 1


def _cmd_fuzz(
    source: Path,
    *,
    output_dir: Path,
    payloads: list[str] | None = None,
    position: str = "append",
    force: bool = False,
) -> int:
    """Generate prompt-injection / red-team fuzzed cassette variants from a source cassette."""
    from rhinotape.fuzz import FUZZ_POSITIONS, INJECTION_PAYLOADS, fuzz_cassette

    if not source.is_file():
        print(f"Error: cassette file not found: {source}", file=sys.stderr)
        return 1
    if position not in FUZZ_POSITIONS:
        valid_pos = ", ".join(FUZZ_POSITIONS)
        print(
            f"Error: invalid --position {position!r}; expected one of: {valid_pos}.",
            file=sys.stderr,
        )
        return 1
    if output_dir.exists() and not output_dir.is_dir():
        print(
            f"Error: output path exists and is not a directory: {output_dir}",
            file=sys.stderr,
        )
        return 1

    selected: list[str] | None = None
    if payloads is not None:
        raw_items = _parse_csv_flags(payloads)
        if not raw_items:
            print(
                "Error: --payloads must specify at least one non-empty payload.",
                file=sys.stderr,
            )
            return 1
        expanded: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            if item.lower() == "all":
                for preset_name in INJECTION_PAYLOADS:
                    if preset_name not in seen:
                        seen.add(preset_name)
                        expanded.append(preset_name)
            elif item not in seen:
                seen.add(item)
                expanded.append(item)
        selected = expanded

    cassette = Cassette.load(source)
    try:
        variants = fuzz_cassette(
            cassette,
            payloads=selected,
            position=position,
            output_dir=output_dir,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not force:
        for variant in variants:
            if variant.path.exists() or variant.path.is_symlink():
                print(
                    f"Error: destination file already exists: {variant.path} "
                    "(pass --force to overwrite).",
                    file=sys.stderr,
                )
                return 1

    for variant in variants:
        variant.save()

    print(f"Generated {len(variants)} fuzzed cassette(s) in {output_dir}.")
    return 0


def register(sub: Any) -> None:
    p_gen_test = sub.add_parser(
        "gen-test",
        aliases=["codegen"],
        help="Generate a ready-to-run pytest regression test file from a recorded cassette.",
        description="Generate a pytest regression test from a cassette (gen-test or codegen).",
    )
    p_gen_test.add_argument("path", type=Path, help="Source .tape.json(.gz) cassette file.")
    p_gen_test.add_argument(
        "--async", action="store_true", dest="async_test", help="Generate a pytest-asyncio test."
    )
    p_gen_test.add_argument(
        "--style",
        choices=("session", "marker"),
        default="session",
        help="Use a TapeSession context manager (default) or the pytest tape marker.",
    )
    p_gen_test.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional destination Python file (defaults to stdout).",
    )
    p_gen_test.add_argument(
        "--test-name",
        default=None,
        help="Custom pytest function name (defaults to test_<cassette_stem>).",
    )
    p_gen_test.add_argument(
        "--cost-headroom",
        type=float,
        default=1.25,
        help="Multiplier for assert_cost_under budget (default: 1.25).",
    )
    p_gen_test.add_argument(
        "--token-headroom",
        type=float,
        default=1.25,
        help="Multiplier for assert_tokens_under budget (default: 1.25).",
    )
    p_gen_test.add_argument(
        "--no-tools",
        action="store_true",
        help="Omit assert_tool_sequence from the generated test.",
    )
    p_gen_test.add_argument(
        "--no-text",
        action="store_true",
        help="Omit assert_text_contains from the generated test.",
    )
    p_gen_test.add_argument(
        "--force",
        action="store_true",
        help="Overwrite --output if it already exists.",
    )

    p_compare = sub.add_parser(
        "compare",
        help="Compare baseline vs. candidate cassettes for model migrations and CI gates.",
    )
    _add_cassette_key(p_compare)
    p_compare.add_argument("baseline", type=Path, help="Baseline cassette file or directory.")
    p_compare.add_argument("candidate", type=Path, help="Candidate cassette file or directory.")
    p_compare.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Render GitHub-Flavored Markdown report.",
    )
    p_compare.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_compare.add_argument(
        "-o", "--output", type=Path, help="Write the report atomically to a file (default: stdout)."
    )
    p_compare.add_argument(
        "--min-similarity",
        type=float,
        default=None,
        help="Fail if any matched pair has text similarity below threshold (0.0..1.0).",
    )
    p_compare.add_argument(
        "--max-cost-increase-pct",
        type=float,
        default=None,
        help="Fail if total estimated cost increases by more than percentage (>= 0).",
    )
    p_compare.add_argument(
        "--fail-on-tool-drift",
        action="store_true",
        help="Fail if any matched cassette pair changes tool call sequence.",
    )

    p_eval = sub.add_parser(
        "eval",
        help="Run a declarative .toml or .json evaluation suite across cassettes.",
    )
    p_eval.add_argument("suite", type=Path, help="Path to the .toml or .json eval suite file.")
    p_eval.add_argument(
        "--base-dir",
        type=Path,
        help="Base for relative cassette and schema paths. Defaults to the suite directory.",
    )
    p_eval.add_argument(
        "--format",
        choices=["text", "markdown", "json", "junit"],
        default="text",
        dest="fmt",
        help="Report output format (default: text).",
    )
    p_eval.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write the rendered report (defaults to stdout).",
    )
    p_eval.add_argument(
        "--min-pass-rate",
        type=float,
        default=None,
        help="Minimum passing percentage (0.0..100.0) required to exit 0.",
    )

    p_fork = sub.add_parser(
        "fork",
        help="Create a new cassette branched from the first N interactions of a source cassette.",
    )
    p_fork.add_argument("source", type=Path, help="Source .tape.json(.gz) cassette file.")
    p_fork.add_argument(
        "--at",
        type=int,
        required=True,
        dest="fork_at",
        help="Number of leading interactions (0..N) to keep in the forked cassette.",
    )
    p_fork.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Destination cassette file path (.tape.json or .tape.json.gz).",
    )
    p_fork.add_argument(
        "--force",
        action="store_true",
        help="Overwrite destination file if it already exists.",
    )

    p_fuzz = sub.add_parser(
        "fuzz",
        help="Generate indirect prompt-injection & red-team fuzzed cassette variants.",
    )
    p_fuzz.add_argument("source", type=Path, help="Source .tape.json(.gz) cassette file.")
    p_fuzz.add_argument(
        "-o",
        "--output-dir",
        dest="output_dir",
        type=Path,
        required=True,
        help="Output directory for generated fuzzed cassettes.",
    )
    p_fuzz.add_argument(
        "--payloads",
        action="append",
        default=None,
        help="Comma-separated payload preset names (or 'all'). Defaults to all presets.",
    )
    p_fuzz.add_argument(
        "--position",
        default="append",
        help="Injection position: append, prepend, or replace (default: append).",
    )
    p_fuzz.add_argument(
        "--force",
        action="store_true",
        help="Overwrite destination cassette files if they already exist.",
    )


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "fork":
        return _cmd_fork(
            args.source,
            fork_at=args.fork_at,
            output=args.output,
            force=args.force,
        )
    if args.command in {"gen-test", "codegen"}:
        return _cmd_gen_test(
            args.path,
            output=args.output,
            test_name=args.test_name,
            cost_headroom=args.cost_headroom,
            token_headroom=args.token_headroom,
            include_tool_assertions=not args.no_tools,
            include_text_assertion=not args.no_text,
            async_test=args.async_test,
            style=args.style,
            force=args.force,
        )
    if args.command == "compare":
        return _cmd_compare(
            args.baseline,
            args.candidate,
            as_markdown=args.as_markdown,
            as_json=args.as_json,
            output=args.output,
            min_similarity=args.min_similarity,
            max_cost_increase_pct=args.max_cost_increase_pct,
            fail_on_tool_drift=args.fail_on_tool_drift,
            encryption_key=args.encryption_key,
        )
    if args.command == "eval":
        return _cmd_eval(
            args.suite,
            base_dir=args.base_dir,
            fmt=args.fmt,
            output=args.output,
            min_pass_rate=args.min_pass_rate,
        )
    if args.command == "fuzz":
        return _cmd_fuzz(
            args.source,
            output_dir=args.output_dir,
            payloads=args.payloads,
            position=args.position,
            force=args.force,
        )
    return None
