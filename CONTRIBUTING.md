# Contributing to `rhinotape`

Thank you for your interest in contributing to `rhinotape`! We welcome bug fixes, new provider parsers, framework integration guides, CLI improvements, and tests.

Looking for a place to start? Check out our open [**good first issues**](https://github.com/Hoaiduc195/rhinotape/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) and [**help wanted**](https://github.com/Hoaiduc195/rhinotape/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) issues.

---

## Architecture Overview

| Module | Responsibility |
| :--- | :--- |
| `src/rhinotape/models.py` | Core immutable data models (`Interaction`, `RecordedRequest`, `RecordedResponse`, `Usage`, `ToolCall`, `LLMCallSummary`, `TapeMode`, exceptions) |
| `src/rhinotape/cassette.py` | Schema v2 `.tape.json(.gz)` serialization, atomic writes, bounded decompression, validation, merge/filter/slice |
| `src/rhinotape/scrubbing.py` | Secret/header/URL/PII redaction, field stripping, request fingerprinting, semantic JSON diffs |
| `src/rhinotape/parsers.py` | Provider-aware JSON, SSE, and NDJSON parsers + stream chunk redaction |
| `src/rhinotape/pricing.py` | Built-in USD per-1M-token pricing table, cache read/write billing, `RHINOTAPE_PRICING_FILE` loader |
| `src/rhinotape/session.py` | Public `TapeSession`, lifecycle, context managers and decorators |
| `src/rhinotape/_session/` | Shared session state, request matching, HTTPX dispatch, streams and assertions |
| `src/rhinotape/transport.py` | Explicit `httpx` `TapeTransport` / `AsyncTapeTransport` wrappers |
| `src/rhinotape/*_adapter.py` | Optional `requests`, `aiohttp`, and stdlib `urllib.request` adapters |
| `src/rhinotape/integrations.py` | Zero-dependency ASGI/WSGI middleware, `TapeConfig`, `unittest` mixin, SDK factories, generic HTTP bridge |
| `src/rhinotape/server.py` | Public `TapeReplayServer`, handler binding, startup and shutdown |
| `src/rhinotape/_server/` | Replay sources, routing, recording, HTTP, WebSocket and control endpoints |
| `src/rhinotape/matchers.py` | Composable request matchers (`match_all`, `match_json_subset`, semantic prompt matchers, etc.) |
| `src/rhinotape/heal.py` | Runtime prompt-drift matching, candidate resolution, and `rhinotape heal` re-hashing |
| `src/rhinotape/chaos.py` | Composable fault-injection `on_replay` hooks (`fail_nth`, `truncate_stream`, etc.) |
| `src/rhinotape/fuzz.py` | Indirect prompt-injection & tool-argument red-team fuzzing hooks and variant generator |
| `src/rhinotape/eval_runner.py` | Declarative `.toml`/`.json` LLM evaluation runner (`text`, `markdown`, `json`, `junit`) |
| `src/rhinotape/crypto.py` | Zero-dep `stdlib-etm-sha256` & optional `aes-256-gcm` encryption + HMAC-SHA256 signing |
| `src/rhinotape/eventstream.py` | Pure-Python AWS EventStream (`application/vnd.amazon.eventstream`) binary codec |
| `src/rhinotape/bedrock_adapter.py` | Optional `botocore` Bedrock interception (`wrap_botocore_client`, SigV4 scrubbing) |
| `src/rhinotape/mcp.py` | MCP JSON-RPC 2.0 matcher, assertions, chaos hooks, and `MCPStdioProxy` |
| `src/rhinotape/stores.py` | `CassetteStore` protocol, `MemoryCassetteStore`, `FileCassetteStore`, remote store re-exports |
| `src/rhinotape/cas_store.py` | `HTTPCassetteStore`, `S3CassetteStore` (pure-stdlib SigV4 + XXE guard), `TieredCassetteStore`, CAS lockfile sync |
| `src/rhinotape/importers.py` | HAR 1.2, OpenTelemetry OTLP JSON, and OpenAI/Batch JSONL trace importers |
| `src/rhinotape/sarif.py` | OASIS SARIF v2.1.0 security & quality findings report builder |
| `src/rhinotape/server_ui.py` | Zero-CDN live debug Web UI & SSE event console (`/__tape__/ui`) |
| `src/rhinotape/html_report.py` | Self-contained, XSS-safe, zero-CDN HTML trace viewer |
| `src/rhinotape/_filelock.py` | Cross-process reentrant advisory OS file locks (`fcntl` / `msvcrt`) for pytest-xdist |
| `src/rhinotape/pytest_plugin.py` | Auto-discovered `pytest11` plugin, fixtures, budgets, and xdist aggregation |
| `src/rhinotape/cli.py` | CLI entry point, ordered command groups, help, parser cache and error handling |
| `src/rhinotape/_cli/` | Argument registration and dispatch by command group, plus shared helpers in `common.py` |

---

## Development Setup

`rhinotape` uses [`uv`](https://docs.astral.sh/uv/) for dependency management and targets Python `>=3.10`.

```bash
git clone https://github.com/Hoaiduc195/rhinotape.git
cd rhinotape
uv sync --extra dev
```

## Running Checks Locally

Every pull request must pass linting, formatting, strict typing, zero-warning tests, coverage (`>=93%`), and secret/PII verification:

```bash
uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv run mypy
uv run coverage run --source=rhinotape -m pytest -v -W error
uv run coverage report -m --fail-under=93
uv run rhinotape verify . --check-secrets --check-pii
```

---

## Design Principles

- **Minimal runtime dependencies:** `httpx>=0.27.0` is the sole hard runtime dependency. Optional integrations (`pytest`, `requests`, `aiohttp`) must remain optional extras and never break `import rhinotape` when absent.
- **Deterministic & offline-first:** All tests must run completely offline (`httpx.MockTransport` or local loopback sockets) with zero real API keys or external network calls.
- **Zero secret leaks:** Never commit real API keys, tokens, or PII in cassettes or tests.
- **Strict typing:** All public APIs must be fully annotated and pass `mypy --strict` (`py.typed` is shipped).
- **Lean & backwards-compatible:** Prefer small, focused changes that preserve existing public APIs and cassette schema v2 compatibility.

## Working on session and replay behavior

Keep the public imports in `session.py` and `server.py`. Each session or server
initializes its state and locks once in the corresponding private `state.py`.
The other modules share that state through inheritance.

- For a new session audit, use the relevant `_session/*_checks.py` module.
  Import the audit inside the method and use `self._assertion_cassette()`
  to get a snapshot of the current interactions.
- For HTTP endpoints, start in `_server/handler.py` or
  `_server/control_plane.py`. Each handler reaches its own server through
  `self.server_ref`. Keep connection-specific data on the handler.

## Adding a CLI command

Find a related command in `src/rhinotape/_cli/`. Add the parser to its group's
`register(sub)` and handle the command in the same module's `dispatch`.
Return the integer exit code for a handled command. Return `None` only when
the command belongs to another group. Keep heavy imports inside the handler.

For a new group, add its register and dispatch pair to `_COMMAND_GROUPS` in
`cli.py`. Check the help category and add offline tests for the command,
including a failure case. Test both the full parser and the single-command path
if the command introduces aliases or nested subcommands.

## Adding a New LLM Provider

1. Add provider detection and JSON/SSE parsing in `src/rhinotape/parsers.py`.
2. Add reference model rates (if public) in `src/rhinotape/pricing.py`.
3. Add offline E2E record/replay/streaming tests in `tests/`.
4. Update the Supported Providers table in `README.md`.
