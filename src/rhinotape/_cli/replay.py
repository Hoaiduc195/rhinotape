"""Rhinotape CLI replay."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from rhinotape._cli.common import _add_cassette_key, _parse_csv_flags, _validate_non_negative_float
from rhinotape.scrubbing import validate_match_on


def _parse_route_specs(
    raw_routes: list[str] | None, *, auto_routes: bool = False
) -> dict[str, str]:
    from rhinotape.server import AUTO_PROVIDER_ROUTES

    merged: dict[str, str] = dict(AUTO_PROVIDER_ROUTES) if auto_routes else {}
    for item in raw_routes or []:
        if "=" not in item:
            raise ValueError(f"Invalid --route {item!r}: expected PREFIX=UPSTREAM_URL.")
        prefix, target = item.split("=", 1)
        cleaned_prefix = "/" + prefix.strip().strip("/")
        if cleaned_prefix == "/" or not target.strip():
            raise ValueError(f"Invalid --route {item!r}: expected PREFIX=UPSTREAM_URL.")
        merged[cleaned_prefix] = target.strip()
    return merged


def _build_cli_replay_server(
    source: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    mode: str = "replay",
    upstream: str | None = None,
    routes: dict[str, str] | None = None,
    admin_token: str | None = None,
    enable_cors: bool = False,
    enable_ui: bool = False,
    max_request_bytes: int = 10 * 1024 * 1024,
    redact_pii: str | None = None,
    allow_repeats: bool = True,
    latency_scale: float = 0.0,
    ignore_fields: list[str] | None = None,
    match_on: list[str] | None = None,
    auto_save: bool = True,
    fork_at: int | None = None,
    fork_output: Path | None = None,
    encryption_key: str | None = None,
) -> Any:
    from rhinotape.models import TapeMode
    from rhinotape.server import TapeReplayServer

    coerced_mode = TapeMode.coerce(mode)
    if coerced_mode is TapeMode.REPLAY and not source.exists():
        raise FileNotFoundError(f"path not found: {source}")

    effective_ignore_fields = _parse_csv_flags(ignore_fields)
    effective_match_on = (
        validate_match_on(_parse_csv_flags(match_on)) if match_on else ("method", "path", "body")
    )

    effective_pii: bool | list[str]
    if redact_pii is None:
        effective_pii = False
    else:
        parsed_pii = [p.strip() for p in redact_pii.split(",") if p.strip()]
        effective_pii = parsed_pii if parsed_pii else True

    return TapeReplayServer(
        source,
        host=host,
        port=port,
        mode=coerced_mode,
        upstream_url=upstream,
        routes=routes,
        admin_token=admin_token,
        enable_cors=enable_cors,
        enable_ui=enable_ui,
        max_request_bytes=max_request_bytes,
        redact_pii=effective_pii,
        allow_playback_repeats=allow_repeats,
        ignore_fields=effective_ignore_fields,
        match_on=effective_match_on,
        replay_latency_scale=latency_scale,
        auto_save=auto_save,
        fork_at=fork_at,
        fork_output=fork_output,
        encryption_key=encryption_key,
    )


def _cmd_serve(
    source: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    mode: str = "replay",
    upstream: str | None = None,
    route_specs: list[str] | None = None,
    auto_routes: bool = False,
    admin_token: str | None = None,
    enable_cors: bool = False,
    enable_ui: bool = False,
    max_request_bytes: int = 10 * 1024 * 1024,
    redact_pii: str | None = None,
    allow_repeats: bool = True,
    latency_scale: float = 0.0,
    ignore_fields: list[str] | None = None,
    match_on: list[str] | None = None,
    fork_at: int | None = None,
    fork_output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Start a local HTTP replay/reverse-proxy server serving cassette interaction(s)."""
    try:
        routes = _parse_route_specs(route_specs, auto_routes=auto_routes)
        server = _build_cli_replay_server(
            source,
            host=host,
            port=port,
            mode=mode,
            upstream=upstream,
            routes=routes or None,
            admin_token=admin_token,
            enable_cors=enable_cors,
            enable_ui=enable_ui,
            max_request_bytes=max_request_bytes,
            redact_pii=redact_pii,
            allow_repeats=allow_repeats,
            latency_scale=latency_scale,
            ignore_fields=ignore_fields,
            match_on=match_on,
            fork_at=fork_at,
            fork_output=fork_output,
            encryption_key=encryption_key,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    stop_event = threading.Event()
    prev_sigterm: Any = None
    sigterm_installed = False

    def _handle_sigterm(signum: int, frame: Any) -> None:
        del signum, frame
        stop_event.set()

    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)
        sigterm_installed = True

    server.start()
    st = server.stats()
    print(f"Serving {st['loaded_interactions']} interaction(s) at {server.url} (Ctrl+C to stop)...")
    if enable_ui:
        print(f"Live UI: {server.url}/__tape__/ui")
    try:
        while not stop_event.wait(timeout=0.5):
            pass
        print("\nStopping rhinotape replay server.")
    except KeyboardInterrupt:
        print("\nStopping rhinotape replay server.")
    finally:
        if sigterm_installed:
            signal.signal(signal.SIGTERM, prev_sigterm)
        server.stop()
    return 0


def _cmd_run(
    source: Path,
    command: list[str],
    *,
    mode: str = "replay",
    upstream: str | None = None,
    route_specs: list[str] | None = None,
    auto_routes: bool = False,
    admin_token: str | None = None,
    enable_cors: bool = False,
    redact_pii: str | None = None,
    allow_repeats: bool = True,
    latency_scale: float = 0.0,
    ignore_fields: list[str] | None = None,
    match_on: list[str] | None = None,
    max_cost: float | None = None,
    max_tokens: int | None = None,
    strict_unused: bool = False,
    save_on_error: bool = False,
    inject_env: bool = True,
    quiet: bool = False,
    fork_at: int | None = None,
    fork_output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run any command against an ephemeral local TapeReplayServer with zero code changes."""
    from rhinotape.models import TapeMode

    cmd = list(command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: specify a command to run after `--`.", file=sys.stderr)
        return 2
    if err := _validate_non_negative_float("--max-cost", max_cost):
        print(err, file=sys.stderr)
        return 1
    if max_tokens is not None and max_tokens < 0:
        print("Error: --max-tokens must be >= 0.", file=sys.stderr)
        return 1

    try:
        routes = _parse_route_specs(route_specs, auto_routes=auto_routes)
        server = _build_cli_replay_server(
            source,
            host="127.0.0.1",
            port=0,
            mode=mode,
            upstream=upstream,
            routes=routes or None,
            admin_token=admin_token,
            enable_cors=enable_cors,
            redact_pii=redact_pii,
            allow_repeats=allow_repeats,
            latency_scale=latency_scale,
            ignore_fields=ignore_fields,
            match_on=match_on,
            auto_save=False,
            fork_at=fork_at,
            fork_output=fork_output,
            encryption_key=encryption_key,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    server.start()
    try:
        env = dict(os.environ)
        env["RHINOTAPE_URL"] = server.url
        if inject_env:
            if "/openai" in server.routes:
                env["OPENAI_BASE_URL"] = f"{server.url}/openai/v1"
            else:
                env["OPENAI_BASE_URL"] = f"{server.url}/v1"
            env["ANTHROPIC_BASE_URL"] = (
                f"{server.url}/anthropic" if "/anthropic" in server.routes else server.url
            )
            env["GOOGLE_GEMINI_BASE_URL"] = (
                f"{server.url}/gemini" if "/gemini" in server.routes else server.url
            )
            if "/cohere" in server.routes:
                env["COHERE_BASE_URL"] = f"{server.url}/cohere"
            env["OLLAMA_HOST"] = (
                f"{server.url}/ollama" if "/ollama" in server.routes else server.url
            )
            if server.mode is TapeMode.REPLAY:
                env.setdefault("OPENAI_API_KEY", "rhinotape-replay")
                env.setdefault("ANTHROPIC_API_KEY", "rhinotape-replay")
                env.setdefault("GEMINI_API_KEY", "rhinotape-replay")
        try:
            proc = subprocess.run(cmd, env=env, check=False)
        except OSError as exc:
            print(f"Error: failed to launch command {cmd[0]!r}: {exc}", file=sys.stderr)
            return 1

        if proc.returncode == 0:
            should_persist = server._dirty or (
                server.fork_at is not None and not server._fork_in_place
            )
        elif save_on_error:
            if server.fork_at is not None and server._fork_in_place:
                should_persist = bool(server._recorded)
            else:
                should_persist = server._dirty
        else:
            should_persist = False
        if should_persist and server._active_cassette_path is not None:
            server.save_cassette()

        spec: dict[str, Any] = {}
        if max_cost is not None:
            spec["max_cost_usd"] = max_cost
        if max_tokens is not None:
            spec["max_tokens"] = max_tokens
        if strict_unused:
            spec["no_unused_interactions"] = True

        st = server.stats()
        if not quiet:
            calls = int(st["served_requests"]) + int(st["recorded_interactions"])
            print(
                f"[rhinotape run] calls={calls} tokens={st['total_tokens']} "
                f"cost=${st['estimated_cost_usd']:.6f}",
                file=sys.stderr,
            )

        if proc.returncode != 0:
            return int(proc.returncode)

        if spec:
            code, res = server.evaluate_assertions(spec)
            if code != 200:
                for msg in res.get("failures", []):
                    print(f"[rhinotape run] FAILED: {msg}", file=sys.stderr)
                return 1
        return 0
    finally:
        server.stop()


def register(sub: Any) -> None:
    from rhinotape.models import TapeMode

    p_serve = sub.add_parser(
        "serve",
        help="Start a local HTTP replay/reverse-proxy server backed by a cassette or directory.",
    )
    _add_cassette_key(p_serve)
    p_serve.add_argument("source", type=Path, help="Cassette file or directory to serve.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787).")
    p_serve.add_argument(
        "--mode",
        choices=[m.value for m in TapeMode if m != TapeMode.NONE],
        default="replay",
        help="Server mode: replay (default), once, record, or new_episodes.",
    )
    p_serve.add_argument(
        "--upstream",
        default=None,
        help="Upstream base URL (e.g. https://api.openai.com) for reverse-proxy recording.",
    )
    p_serve.add_argument(
        "--route",
        action="append",
        default=[],
        dest="routes",
        help="Path-prefix route mapping PREFIX=UPSTREAM_URL (repeatable).",
    )
    p_serve.add_argument(
        "--auto-routes",
        action="store_true",
        help="Enable /openai, /anthropic, /gemini, /cohere, and /ollama multi-upstream routes.",
    )
    p_serve.add_argument(
        "--admin-token",
        default=None,
        help="Require Bearer/X-Tape-Admin-Token auth on /__tape__/* control endpoints.",
    )
    p_serve.add_argument(
        "--cors",
        action="store_true",
        help="Enable permissive CORS headers and 204 OPTIONS preflight responses.",
    )
    p_serve.add_argument(
        "--ui",
        action="store_true",
        help="Enable interactive live console at /__tape__/ui.",
    )
    p_serve.add_argument(
        "--max-request-bytes",
        type=int,
        default=10 * 1024 * 1024,
        help="Maximum incoming request body size in bytes (default: 10485760).",
    )
    p_serve.add_argument(
        "--redact-pii",
        nargs="?",
        const="all",
        default=None,
        help=(
            "Redact built-in PII presets when recording (omit value for all, or comma-separated: "
            "email,phone,ssn,credit_card,ipv4,jwt)."
        ),
    )
    p_serve.add_argument(
        "--no-repeats",
        action="store_true",
        help="Consume each recorded interaction only once.",
    )
    p_serve.add_argument(
        "--latency-scale",
        type=float,
        default=0.0,
        help="Scale factor for replaying recorded latencies (default: 0.0).",
    )
    p_serve.add_argument(
        "--ignore-fields",
        action="append",
        default=[],
        dest="ignore_fields",
        help=(
            "JSON dot-path field(s) to ignore when matching requests "
            "(repeatable or comma-separated)."
        ),
    )
    p_serve.add_argument(
        "--match-on",
        action="append",
        default=[],
        dest="match_on",
        help="Request matching keys (repeatable or comma-separated; default: method,path,body).",
    )
    p_serve.add_argument(
        "--fork-at",
        type=int,
        default=None,
        dest="fork_at",
        help="Replay first N interactions offline, then proxy/record live from --upstream.",
    )
    p_serve.add_argument(
        "--fork-output",
        type=Path,
        default=None,
        dest="fork_output",
        help="Write forked branch cassette to this path instead of overwriting source.",
    )

    p_run = sub.add_parser(
        "run",
        help="Run any command against an ephemeral local TapeReplayServer (zero code changes).",
    )
    _add_cassette_key(p_run)
    p_run.add_argument("source", type=Path, help="Cassette file or directory.")
    p_run.add_argument(
        "--mode",
        choices=[m.value for m in TapeMode if m != TapeMode.NONE],
        default="replay",
        help="Server mode: replay (default), once, record, or new_episodes.",
    )
    p_run.add_argument("--upstream", default=None, help="Upstream base URL for recording.")
    p_run.add_argument(
        "--route",
        action="append",
        default=[],
        dest="routes",
        help="Path-prefix route mapping PREFIX=UPSTREAM_URL (repeatable).",
    )
    p_run.add_argument(
        "--auto-routes",
        action="store_true",
        help="Enable /openai, /anthropic, /gemini, /cohere, /ollama routes and inject env URLs.",
    )
    p_run.add_argument(
        "--admin-token",
        default=None,
        help="Require Bearer/X-Tape-Admin-Token auth on /__tape__/* control endpoints.",
    )
    p_run.add_argument("--cors", action="store_true", help="Enable CORS headers and preflight.")
    p_run.add_argument(
        "--redact-pii",
        nargs="?",
        const="all",
        default=None,
        help="Redact built-in PII presets when recording.",
    )
    p_run.add_argument(
        "--no-repeats", action="store_true", help="Consume each recorded interaction only once."
    )
    p_run.add_argument(
        "--latency-scale",
        type=float,
        default=0.0,
        help="Scale factor for replaying recorded latencies.",
    )
    p_run.add_argument("--ignore-fields", action="append", default=[], dest="ignore_fields")
    p_run.add_argument("--match-on", action="append", default=[], dest="match_on")
    p_run.add_argument(
        "--fork-at",
        type=int,
        default=None,
        dest="fork_at",
        help="Replay first N interactions offline, then proxy/record live from --upstream.",
    )
    p_run.add_argument(
        "--fork-output",
        type=Path,
        default=None,
        dest="fork_output",
        help="Write forked branch cassette to this path instead of overwriting source.",
    )
    p_run.add_argument("--max-cost", type=float, default=None, help="Fail if cost exceeds USD.")
    p_run.add_argument("--max-tokens", type=int, default=None, help="Fail if tokens exceed limit.")
    p_run.add_argument(
        "--strict-unused", action="store_true", help="Fail if any recorded interactions go unused."
    )
    p_run.add_argument(
        "--save-on-error", action="store_true", help="Save cassette even if child command fails."
    )
    p_run.add_argument(
        "--no-inject-env",
        action="store_true",
        help="Only set RHINOTAPE_URL; do not override provider *_BASE_URL env vars.",
    )
    p_run.add_argument("--quiet", action="store_true", help="Suppress summary line on stderr.")
    p_run.add_argument("cmd", nargs="*", help="Command to execute after `--`.")


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "serve":
        return _cmd_serve(
            args.source,
            host=args.host,
            port=args.port,
            mode=args.mode,
            upstream=args.upstream,
            route_specs=args.routes,
            auto_routes=args.auto_routes,
            admin_token=args.admin_token,
            enable_cors=args.cors,
            enable_ui=args.ui,
            max_request_bytes=args.max_request_bytes,
            redact_pii=args.redact_pii,
            allow_repeats=not args.no_repeats,
            latency_scale=args.latency_scale,
            ignore_fields=args.ignore_fields,
            match_on=args.match_on,
            fork_at=args.fork_at,
            fork_output=args.fork_output,
            encryption_key=args.encryption_key,
        )
    if args.command == "run":
        return _cmd_run(
            args.source,
            run_passthrough if run_passthrough is not None else args.cmd,
            mode=args.mode,
            upstream=args.upstream,
            route_specs=args.routes,
            auto_routes=args.auto_routes,
            admin_token=args.admin_token,
            enable_cors=args.cors,
            redact_pii=args.redact_pii,
            allow_repeats=not args.no_repeats,
            latency_scale=args.latency_scale,
            ignore_fields=args.ignore_fields,
            match_on=args.match_on,
            max_cost=args.max_cost,
            max_tokens=args.max_tokens,
            strict_unused=args.strict_unused,
            save_on_error=args.save_on_error,
            inject_env=not args.no_inject_env,
            quiet=args.quiet,
            fork_at=args.fork_at,
            fork_output=args.fork_output,
            encryption_key=args.encryption_key,
        )
    return None
