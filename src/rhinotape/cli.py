"""Command-line interface for inspecting, verifying, and diffing rhinotape cassettes."""

from __future__ import annotations

import argparse
import functools
import importlib
import re
import sys
from pathlib import Path
from typing import Any

from rhinotape._cli import (
    agent_tools,
    analysis,
    catalog,
    diagnostics,
    evaluation,
    export,
    infrastructure,
    inspection,
    integrations,
    maintenance,
    operations,
    quality,
    replay,
    safety,
    storage,
    testing,
    trace_import,
    workflows,
)
from rhinotape._cli.common import PSEUDO_SALT_ENV as PSEUDO_SALT_ENV
from rhinotape._cli.common import SUPPORTED_DATASET_FORMATS as SUPPORTED_DATASET_FORMATS
from rhinotape._cli.common import _cassette_stats as _cassette_stats
from rhinotape._cli.common import _cassette_stem as _cassette_stem
from rhinotape._cli.common import _FilteredSubparsers
from rhinotape._cli.maintenance import _cmd_redact as _cmd_redact
from rhinotape._cli.workflows import _cmd_pseudonymize as _cmd_pseudonymize
from rhinotape._version import __version__ as _VERSION
from rhinotape.models import TapeError

# Registration order determines the order of commands in help output.
_COMMAND_GROUPS = (
    (inspection.register, inspection.dispatch),
    (maintenance.register, maintenance.dispatch),
    (export.register, export.dispatch),
    (catalog.register, catalog.dispatch),
    (replay.register, replay.dispatch),
    (analysis.register, analysis.dispatch),
    (testing.register, testing.dispatch),
    (storage.register, storage.dispatch),
    (workflows.register, workflows.dispatch),
    (evaluation.register, evaluation.dispatch),
    (diagnostics.register, diagnostics.dispatch),
    (agent_tools.register, agent_tools.dispatch),
    (quality.register, quality.dispatch),
    (safety.register, safety.dispatch),
    (integrations.register, integrations.dispatch),
    (infrastructure.register, infrastructure.dispatch),
    (operations.register, operations.dispatch),
    (trace_import.register, trace_import.dispatch),
)

_LAZY_CLI_ATTRS: dict[str, tuple[str, str]] = {
    "LOCKFILE_NAME": ("rhinotape.cas_store", "LOCKFILE_NAME"),
    "build_lockfile": ("rhinotape.cas_store", "build_lockfile"),
    "load_lockfile": ("rhinotape.cas_store", "load_lockfile"),
    "pull_cassettes": ("rhinotape.cas_store", "pull_cassettes"),
    "push_cassettes": ("rhinotape.cas_store", "push_cassettes"),
    "write_lockfile": ("rhinotape.cas_store", "write_lockfile"),
    "generate_pytest_code": ("rhinotape.codegen", "generate_pytest_code"),
    "compare_cassettes": ("rhinotape.compare", "compare_cassettes"),
    "evaluate_compare_gates": ("rhinotape.compare", "evaluate_compare_gates"),
    "render_compare_markdown": ("rhinotape.compare", "render_compare_markdown"),
    "render_compare_text": ("rhinotape.compare", "render_compare_text"),
    "export_dataset_jsonl": ("rhinotape.dataset", "export_dataset_jsonl"),
    "extract_dpo_pairs": ("rhinotape.dataset", "extract_dpo_pairs"),
    "extract_sft_records": ("rhinotape.dataset", "extract_sft_records"),
    "render_eval_junit": ("rhinotape.eval_runner", "render_eval_junit"),
    "render_eval_markdown": ("rhinotape.eval_runner", "render_eval_markdown"),
    "render_eval_text": ("rhinotape.eval_runner", "render_eval_text"),
    "run_eval_suite": ("rhinotape.eval_runner", "run_eval_suite"),
    "DEFAULT_CANDIDATE_MODELS": ("rhinotape.finops", "DEFAULT_CANDIDATE_MODELS"),
    "analyze_finops": ("rhinotape.finops", "analyze_finops"),
    "render_finops_markdown": ("rhinotape.finops", "render_finops_markdown"),
    "render_finops_text": ("rhinotape.finops", "render_finops_text"),
    "write_finops_output": ("rhinotape.finops", "write_finops_output"),
    "FUZZ_POSITIONS": ("rhinotape.fuzz", "FUZZ_POSITIONS"),
    "INJECTION_PAYLOADS": ("rhinotape.fuzz", "INJECTION_PAYLOADS"),
    "fuzz_cassette": ("rhinotape.fuzz", "fuzz_cassette"),
    "render_ascii_graph": ("rhinotape.graph", "render_ascii_graph"),
    "render_mermaid_graph": ("rhinotape.graph", "render_mermaid_graph"),
    "rehash_cassette": ("rhinotape.heal", "rehash_cassette"),
    "import_trace": ("rhinotape.importers", "import_trace"),
    "MCPStdioProxy": ("rhinotape.mcp", "MCPStdioProxy"),
    "compact_stream_chunks": ("rhinotape.minimize", "compact_stream_chunks"),
    "minimize_cassette": ("rhinotape.minimize", "minimize_cassette"),
    "evaluate_policy": ("rhinotape.policy", "evaluate_policy"),
    "render_policy_markdown": ("rhinotape.policy", "render_policy_markdown"),
    "render_policy_sarif": ("rhinotape.policy", "render_policy_sarif"),
    "render_policy_text": ("rhinotape.policy", "render_policy_text"),
    "write_policy_output": ("rhinotape.policy", "write_policy_output"),
    "Pseudonymizer": ("rhinotape.pseudonymize", "Pseudonymizer"),
    "SecretScanCache": ("rhinotape.sarif", "SecretScanCache"),
    "render_verify_sarif": ("rhinotape.sarif", "render_verify_sarif"),
    "SQLiteCassetteStore": ("rhinotape.sqlite_store", "SQLiteCassetteStore"),
    "search_cassettes": ("rhinotape.sqlite_store", "search_cassettes"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_CLI_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(target[0])
    val = getattr(mod, target[1])
    globals()[name] = val
    return val


_CLI_HELP_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Core Record, Replay & Lifecycle",
        (
            "inspect",
            "summary",
            "stats",
            "list",
            "search",
            "verify",
            "replay-check",
            "diff",
            "semantic-diff",
            "textconv",
            "heal",
            "reparse",
            "redact",
            "pseudonymize",
            "encrypt",
            "decrypt",
            "rekey",
            "sign",
            "convert",
            "merge",
            "split",
            "fork",
            "minimize",
            "prune",
            "gc",
            "lock",
            "lock-diff",
            "push",
            "pull",
            "bundle",
            "schema",
            "doctor",
            "pre-commit",
        ),
    ),
    (
        "Servers, Proxies & Execution",
        (
            "serve",
            "run",
            "mcp-proxy",
            "shadow",
            "benchmark",
        ),
    ),
    (
        "Import, Export & Codegen",
        (
            "import",
            "import-otel",
            "export",
            "gen-test",
            "codegen",
            "dataset",
            "batch",
            "bridge",
            "transpile",
            "synth",
            "openapi",
            "env-manifest",
        ),
    ),
    (
        "Eval, FinOps & Analytics",
        (
            "compare",
            "eval",
            "rubric",
            "agreement",
            "metamorphic",
            "experiment",
            "drift",
            "consistency",
            "finops",
            "pricing",
            "chargeback",
            "sustainability",
            "cascade",
            "semcache",
            "prefix-cache",
            "token-budget",
            "context",
            "stream-profile",
            "tool-profile",
            "tool-diet",
            "prompts",
            "compactor",
            "corpus-prune",
            "coverage",
            "dashboard",
            "report",
            "ci-report",
            "quarantine",
            "shards",
            "slo",
            "slo-burn",
            "canary",
            "quota",
            "circuit-breaker",
            "failover",
            "lineage",
            "taxonomy",
            "invariants",
        ),
    ),
)


class _CategorizedArgumentParser(argparse.ArgumentParser):
    """Root ArgumentParser that renders subcommands grouped into 5 product sections."""

    def format_help(self) -> str:
        sub_actions = [a for a in self._actions if isinstance(a, argparse._SubParsersAction)]
        if not sub_actions:
            return super().format_help()
        sub_action = sub_actions[0]
        help_by_cmd: dict[str, str] = {}
        order_cmds: list[str] = []
        for choice_action in getattr(sub_action, "_choices_actions", ()):
            cmd_name = choice_action.dest
            order_cmds.append(cmd_name)
            help_by_cmd[cmd_name] = choice_action.help or ""
        for cmd_name, sub_parser in sub_action.choices.items():
            if cmd_name not in help_by_cmd:
                order_cmds.append(cmd_name)
                help_by_cmd[cmd_name] = sub_parser.description or ""

        lines = [
            f"usage: {self.prog} [-h] [--version] <command> [args ...]",
            "",
            self.description or "",
            "",
            "options:",
            "  -h, --help            show this help message and exit",
            "  --version             show program's version number and exit",
        ]
        assigned: set[str] = set()
        col_width = max((len(c) for c in order_cmds), default=18) + 2
        for title, explicit_cmds in _CLI_HELP_CATEGORIES:
            present = [c for c in explicit_cmds if c in help_by_cmd and c not in assigned]
            if not present:
                continue
            assigned.update(present)
            lines.extend(["", f"{title}:"])
            for c in present:
                lines.append(f"  {c:<{col_width}}{help_by_cmd[c]}".rstrip())

        remaining = [c for c in order_cmds if c not in assigned]
        if remaining:
            lines.extend(["", "Security, Safety & Domain Audits:"])
            for c in remaining:
                lines.append(f"  {c:<{col_width}}{help_by_cmd[c]}".rstrip())
        lines.append("")
        return "\n".join(lines)


def _read_cassette_key(path: Path) -> str:
    try:
        key = path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        raise TapeError("Encryption key file not found.") from None
    except OSError:
        raise TapeError("Cannot read encryption key file.") from None
    except UnicodeDecodeError:
        raise TapeError("Encryption key file must be UTF-8.") from None
    if key.endswith("\n"):
        key = key[:-1].removesuffix("\r")
    if not key:
        raise TapeError("Encryption key file is empty.")
    return key


def _build_parser_internal(
    only_command: str | None = None,
) -> tuple[argparse.ArgumentParser, bool]:
    parser_cls = _CategorizedArgumentParser if only_command is None else argparse.ArgumentParser
    parser = parser_cls(
        prog="rhinotape",
        description="Inspect, verify, diff, and redact rhinotape .tape.json cassettes.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_VERSION}",
    )
    real_sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    filtered: _FilteredSubparsers | None = (
        _FilteredSubparsers(real_sub, only_command) if only_command is not None else None
    )
    sub: Any = filtered if filtered is not None else real_sub

    for register, _ in _COMMAND_GROUPS:
        register(sub)

    return parser, (filtered.matched if filtered is not None else True)


def build_parser() -> argparse.ArgumentParser:
    return _build_parser_internal(None)[0]


@functools.lru_cache(maxsize=1)
def _get_full_parser() -> argparse.ArgumentParser:
    return _build_parser_internal(None)[0]


@functools.lru_cache(maxsize=64)
def _get_command_parser(command: str) -> argparse.ArgumentParser | None:
    parser, matched = _build_parser_internal(command)
    return parser if matched else None


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    run_passthrough: list[str] | None = None
    if raw_argv and raw_argv[0] in {"run", "mcp-proxy", "minimize"} and "--" in raw_argv:
        sep_idx = raw_argv.index("--")
        run_passthrough = raw_argv[sep_idx + 1 :]
        raw_argv = raw_argv[:sep_idx]

    if raw_argv == ["--version"]:
        ver_parser = argparse.ArgumentParser(prog="rhinotape")
        ver_parser.add_argument("--version", action="version", version=f"%(prog)s {_VERSION}")
        ver_parser.parse_args(raw_argv)

    parser: argparse.ArgumentParser | None = None
    if raw_argv and not raw_argv[0].startswith("-"):
        parser = _get_command_parser(raw_argv[0])
    if parser is None:
        parser = _get_full_parser()
    args = parser.parse_args(raw_argv)
    try:
        if getattr(args, "encryption_key_file", None) is not None:
            args.encryption_key = _read_cassette_key(args.encryption_key_file)
        for _, dispatch in _COMMAND_GROUPS:
            result = dispatch(args, run_passthrough)
            if result is not None:
                return result
        raise TapeError(f"No handler registered for command {args.command!r}.")
    except (TapeError, re.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
