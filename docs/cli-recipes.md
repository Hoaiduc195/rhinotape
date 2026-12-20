# CLI recipes

[Quickstart](../README.md#quickstart) · [Operations](operations.md) · [Custom pricing](custom-pricing.md)

Use `rhinotape --help` to list commands or `python -m rhinotape <command> --help`
for individual flags. These examples are independent. Substitute your own paths
and run commands that rewrite files on a working copy.

## Inspect a recording

```sh
rhinotape inspect tests/tapes/agent.tape.json --show-bodies --show-thinking
rhinotape inspect tests/tapes/agent.tape.json --graph mermaid
rhinotape summary tests/tapes --group-by dir --max-cost 0.50
rhinotape stats tests/tapes
rhinotape list tests/tapes --sort cost --limit 10
rhinotape search tests/tapes --tool web_search --status 200 --min-cost 0.001
rhinotape pricing --filter claude
```

## Generate tests and compare models

Generated tests contain a placeholder. Call your application there before running the assertions.

```sh
rhinotape gen-test tests/tapes/agent.tape.json -o tests/test_agent_generated.py
# For .enc inputs, set RHINOTAPE_ENCRYPTION_KEY when generating and running the test.
# Install pytest-asyncio in your pytest environment before running a generated async test.
rhinotape codegen tests/tapes/agent.tape.json --async --style marker -o tests/test_agent_async.py
rhinotape compare tapes_gpt4o/ tapes_gpt41_mini/ --markdown --min-similarity 0.85 --fail-on-tool-drift
rhinotape compare tapes_gpt4o/ tapes_gpt41_mini/ --json -o artifacts/comparison.json

# Infer a shared OpenAPI path for recorded URLs such as /users/42 and /users/73
rhinotape openapi examples --parameterize-paths -o artifacts/openapi.json
```

## Check a pull request

```sh
rhinotape verify tests/tapes --check-secrets --check-pii --max-age 30d --warn-deprecated-models
rhinotape replay-check tests/tapes --ignore-fields metadata.trace_id
rhinotape diff baseline/ candidate/ --max-cost-increase-pct 15 --fail-on-tool-change --show-text-diff --markdown
```

## Maintain a cassette library

```sh
rhinotape redact tests/tapes --pii email,ssn --url-pattern '/tenants/[^/]+' --dry-run
rhinotape reparse tests/tapes
rhinotape merge a.tape.json b.tape.json -o combined.tape.json --on-duplicate keep-newest --sort-by recorded_at
rhinotape merge --git-driver %O %A %B --on-conflict keep-newest
rhinotape split combined.tape.json -o split_dir/
rhinotape convert tests/tapes --to gzip
rhinotape prune tests/tapes --tests-dir tests/ --older-than-days 30
```

## Verify and encrypt recordings

```sh
rhinotape verify tests/tapes --check-secrets --check-pii --verify-signatures --format sarif -o rhinotape.sarif
rhinotape encrypt tests/tapes --key-env RHINOTAPE_ENCRYPTION_KEY
# Core inspection/comparison/replay commands also accept an explicit cassette key.
rhinotape inspect tests/tapes/chat.tape.json.enc --encryption-key "$CASSETTE_KEY"
# Alternatively, mount a UTF-8 key file. One final LF or CRLF is removed.
# All other whitespace is preserved. Either explicit source overrides
# RHINOTAPE_ENCRYPTION_KEY. Supplying both flags is an error.
rhinotape inspect tests/tapes/chat.tape.json.enc --encryption-key-file /run/secrets/cassette
```

## Evaluate and branch conversations

```sh
rhinotape heal tests/tapes --ignore-fields metadata.trace_id
rhinotape eval eval_suite.toml --format markdown --min-pass-rate 100
rhinotape fuzz tests/tapes/agent.tape.json -o tests/fuzz_tapes/
rhinotape fork tests/tapes/agent.tape.json --at 2 -o tests/tapes/branch.tape.json
```

For `rhinotape eval`, `--base-dir` sets the directory used to resolve relative
cassette and JSON Schema file paths. It defaults to the suite file's directory.
Set `json_check_formats` to `true` in the suite defaults or in a case to enforce
the validator's supported JSON Schema formats.

## Move recordings between tools

```sh
rhinotape export tests/tapes --format html -o trace.html
rhinotape export tests/tapes --format otel -o traces.otel.json
rhinotape export tests/tapes --format jsonl -o evals.jsonl
rhinotape import capture.har -o tests/tapes/imported.tape.json --llm-only --gen-test tests/test_imported.py
rhinotape mcp-proxy --tape tests/tapes/mcp.tape.json --mode once -- python mcp_server.py
```

## Share recordings and run a proxy

```sh
rhinotape push tests/tapes --remote s3://my-bucket/rhinotape-cas
rhinotape pull tests/tapes --remote s3://my-bucket/rhinotape-cas
rhinotape serve tests/tapes/ --auto-routes --mode once --ui --admin-token "$ADMIN_TOKEN"
rhinotape run tests/tapes/agent.tape.json --mode replay --max-cost 0.05 -- npm test
```

## Pre-Commit Hook

Use this pre-commit hook to check staged cassettes for secrets and PII.

```yaml
repos:
  - repo: https://github.com/Hoaiduc195/rhinotape
    rev: v1.1.0
    hooks:
      - id: rhinotape-verify-pii
```
