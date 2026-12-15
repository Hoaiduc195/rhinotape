# rhinotape GitHub Action — LLM Cost-Regression PR Comments

This document describes how to drop a single GitHub Actions step into your repo to:

1. **Verify** cassettes for secrets, PII, staleness, and deprecated models
2. **Compare** PR cassettes against the base branch with `rhinotape diff --markdown` or `rhinotape compare --markdown`
3. **Post (or update)** a sticky PR comment showing token, cache-hit, latency, and USD cost deltas
4. **Fail the PR** when tool-call sequences regress or cost budgets are exceeded

---

## Quick Start

Add a workflow file (e.g., `.github/workflows/rhinotape.yml`):

```yaml
name: rhinotape CI Gate

on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review]

permissions:
  contents: read
  pull-requests: write   # required for sticky PR comments

jobs:
  rhinotape:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0   # needed for diff/compare against base branch

      - uses: rhinotape/action@v1
        with:
          mode: verify
          target: tests/tapes
          check-secrets: true
          check-pii: true
          max-age: 30d
          warn-deprecated-models: true
          comment-on-pr: true
          github-token: ${{ secrets.GITHUB_TOKEN }}
```

This runs:
```
rhinotape verify tests/tapes --check-secrets --check-pii --max-age 30d --warn-deprecated-models
```

And posts a sticky PR comment with the verification summary.

---

## Action Inputs

| Input | Description | Required | Default |
|-------|-------------|----------|---------|
| `mode` | Action mode: `verify`, `eval`, `compare`, or `diff` | No | `verify` |
| `target` | Cassette file or directory for `verify` mode | No | `.` |
| `baseline` | Baseline cassette file/directory for `compare`/`diff` | No | `""` |
| `candidate` | Candidate cassette file/directory for `compare`/`diff` | No | `""` |
| `suite` | Path to `.toml` or `.json` eval suite for `eval` mode | No | `""` |
| `check-secrets` | Scan cassettes for unredacted API keys/secrets | No | `true` |
| `check-pii` | Scan cassettes for unredacted PII | No | `true` |
| `verify-signatures` | Verify HMAC-SHA256 cassette signatures | No | `false` |
| `max-age` | Optional max cassette age (e.g. `30d`, `12h`, `2w`) | No | `""` |
| `max-cost-increase-pct` | Max percentage cost increase allowed in `compare`/`diff` | No | `""` |
| `fail-on-tool-change` | Fail `compare`/`diff` if tool call sequences change | No | `false` |
| `sarif-file` | Optional output path for SARIF v2.1.0 findings (`verify` mode) | No | `""` |
| `markdown-summary` | Append Markdown report to `GITHUB_STEP_SUMMARY` | No | `true` |
| `comment-on-pr` | Post/update a sticky PR comment with the Markdown report | No | `false` |
| `comment-tag` | HTML marker tag to identify/update the sticky PR comment | No | `rhinotape-ci-report` |
| `github-token` | GitHub token with `pull-requests:write` permission | No | `${{ github.token }}` |
| `python-version` | Python version to install via `setup-python` | No | `3.12` |
| `rhinotape-version` | Version specifier or local path for rhinotape | No | `rhinotape` |

---

## Modes

### 1. Verify Mode (Default)

Validates cassettes for schema, secrets, PII, staleness, deprecated models, and signatures.

```yaml
- uses: rhinotape/action@v1
  with:
    mode: verify
    target: tests/tapes
    check-secrets: true
    check-pii: true
    max-age: 30d
    warn-deprecated-models: true
    comment-on-pr: true
```

**Equivalent CLI:**
```bash
rhinotape verify tests/tapes --check-secrets --check-pii --max-age 30d --warn-deprecated-models
```

**Fail PR on deprecated models:**
```yaml
    fail-on-deprecated-models: true  # (add this input to action.yml if needed)
```

### 2. Diff Mode

Compares two cassettes or directories (e.g., base branch vs. PR branch) and shows token, cache-hit, latency, and USD cost deltas.

```yaml
- uses: rhinotape/action@v1
  with:
    mode: diff
    baseline: tests/tapes          # base branch cassettes
    candidate: tests/tapes         # PR branch cassettes (after checkout)
    max-cost-increase-pct: 10      # fail if cost increases > 10%
    fail-on-tool-change: true      # fail if tool call sequences change
    comment-on-pr: true
```

**Equivalent CLI:**
```bash
rhinotape diff tests/tapes tests/tapes --markdown \
  --max-cost-increase-pct 10 --fail-on-tool-change
```

### 3. Compare Mode

Compares baseline vs. candidate model cassettes (A/B model migration) with semantic similarity and cost gates.

```yaml
- uses: rhinotape/action@v1
  with:
    mode: compare
    baseline: tests/tapes/gpt-4o
    candidate: tests/tapes/gpt-4o-mini
    max-cost-increase-pct: 5
    fail-on-tool-drift: true
    min-similarity: 0.95
    comment-on-pr: true
```

**Equivalent CLI:**
```bash
rhinotape compare tests/tapes/gpt-4o tests/tapes/gpt-4o-mini --markdown \
  --max-cost-increase-pct 5 --fail-on-tool-drift --min-similarity 0.95
```

### 4. Eval Mode

Runs an offline evaluation suite and posts the report.

```yaml
- uses: rhinotape/action@v1
  with:
    mode: eval
    suite: eval/suite.toml
    comment-on-pr: true
```

---

## Complete Example: Cost-Regression Gate on Every PR

This workflow:
1. Checks out the PR branch and the base branch
2. Runs `rhinotape verify` on PR cassettes
3. Runs `rhinotape diff` against base branch cassettes
4. Posts a sticky PR comment with the cost/token/latency delta table
5. Fails the PR if cost increases > 10% or tool calls change

```yaml
name: rhinotape Cost Regression Gate

on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review]

permissions:
  contents: read
  pull-requests: write

jobs:
  cost-regression:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout PR branch
        uses: actions/checkout@v4
        with:
          fetch-depth: 0
          ref: ${{ github.event.pull_request.head.sha }}

      - name: Checkout base branch cassettes
        uses: actions/checkout@v4
        with:
          path: base-tapes
          ref: ${{ github.event.pull_request.base.sha }}
          fetch-depth: 0

      - name: Verify PR cassettes
        uses: rhinotape/action@v1
        with:
          mode: verify
          target: tests/tapes
          check-secrets: true
          check-pii: true
          max-age: 30d
          warn-deprecated-models: true
          comment-on-pr: true
          comment-tag: rhinotape-verify

      - name: Diff against base branch
        uses: rhinotape/action@v1
        with:
          mode: diff
          baseline: base-tapes/tests/tapes
          candidate: tests/tapes
          max-cost-increase-pct: 10
          fail-on-tool-change: true
          comment-on-pr: true
          comment-tag: rhinotape-diff
```

---

## Sticky PR Comments

The action posts a **single sticky comment** per `comment-tag` on the PR. On subsequent runs, it updates the same comment instead of creating new ones.

The comment includes:
- **Token delta** (total, cached input tokens)
- **Cache-hit rate change**
- **Latency delta** (avg, p50, p95)
- **USD cost delta** (with percentage change)
- **Tool call sequence changes** (added/removed/changed tools)
- **Regression gate status** (PASS/FAIL with details)

Example comment:
```markdown
<!-- rhinotape-diff -->
### rhinotape Directory Diff (`base` -> `pr`) — FAILED

Files: **+2** added · **-1** removed · **~3** changed · **=5** unchanged

| Metric | Before | After | Delta |
| :--- | ---: | ---: | ---: |
| Calls | 42 | 45 | +3 |
| Total Tokens | 128,450 | 142,100 | +13,650 |
| Cached Tokens | 32,100 | 28,900 | -3,200 |
| Est. Cost (USD) | $0.023400 | $0.028900 | +$0.005500 |
| Latency | 1,240.5ms | 1,380.2ms | +139.7ms |

| Changed Cassette | Calls Δ | Tokens Δ | Cost Δ | Tools |
| :--- | ---: | ---: | ---: | :---: |
| `chat.tape.json` | +2 | +8,200 | +$0.003200 | changed |
| `completion.tape.json` | +1 | +5,450 | +$0.002300 | same |

> **Regression gate failed:**
> - Cost increased by +23.50% > --max-cost-increase-pct 10.00%
> - Tool call sequence changed (--fail-on-tool-change)
```

---

## Failing PRs on Regressions

### Cost Budget

Use `--max-cost-increase-pct` (or `--max-cost-increase` for absolute USD) to fail when cost increases exceed a threshold:

```yaml
- uses: rhinotape/action@v1
  with:
    mode: diff
    baseline: base-tapes/tests/tapes
    candidate: tests/tapes
    max-cost-increase-pct: 10      # fail if cost increases > 10%
    # max-cost-increase: 0.005     # or fail if cost increases > $0.005
```

### Tool Call Sequence Changes

Use `--fail-on-tool-change` (diff) or `--fail-on-tool-drift` (compare) to fail when tool call sequences change:

```yaml
- uses: rhinotape/action@v1
  with:
    mode: diff
    baseline: base-tapes/tests/tapes
    candidate: tests/tapes
    fail-on-tool-change: true
```

### Deprecated Models

Use `--fail-on-deprecated-models` in verify mode:

```yaml
- uses: rhinotape/action@v1
  with:
    mode: verify
    target: tests/tapes
    fail-on-deprecated-models: true
```

### Latency Budgets

Use `rhinotape ci-report` with `--max-latency-ms`:

```yaml
- name: CI Report with latency gate
  run: |
    rhinotape ci-report tests/tapes --max-latency-ms 2000 --format step-summary
```

---

## Zero External Dependencies

The action installs only `rhinotape` (and its declared dependencies). No additional Python packages are required.

```yaml
- uses: rhinotape/action@v1
  with:
    rhinotape-version: "rhinotape>=1.0.0"  # or a local path like "./dist/rhinotape-1.0.0.tar.gz"
```

---

## Advanced: Custom SARIF Upload

For `verify` mode, you can emit SARIF and upload to GitHub Code Scanning:

```yaml
- uses: rhinotape/action@v1
  with:
    mode: verify
    target: tests/tapes
    check-secrets: true
    check-pii: true
    sarif-file: rhinotape-results.sarif

- name: Upload SARIF to GitHub Code Scanning
  uses: github/codeql-action/upload-sarif@v3
  with:
    sarif_file: rhinotape-results.sarif
    category: rhinotape
```

---

## Reference: CLI Commands Used

| Action Mode | CLI Command |
|-------------|-------------|
| `verify` | `rhinotape verify <target> --check-secrets --check-pii --max-age 30d --warn-deprecated-models` |
| `diff` | `rhinotape diff <baseline> <candidate> --markdown --max-cost-increase-pct 10 --fail-on-tool-change` |
| `compare` | `rhinotape compare <baseline> <candidate> --markdown --max-cost-increase-pct 5 --fail-on-tool-drift --min-similarity 0.95` |
| `eval` | `rhinotape eval <suite> --format markdown` |
| `ci-report` | `rhinotape ci-report <target> --format step-summary --max-cost-usd 0.10 --max-latency-ms 2000` |

---

## Troubleshooting

### "No cassette files found"
Ensure `target`/`baseline`/`candidate` paths exist and contain `.tape.json` files. The action uses `rhinotape.cassette.iter_cassette_files` which looks for:
- `.tape.json`
- `.tape.json.gz`
- `.tape.json.enc`
- `.tape.json.gz.enc`

### PR comment not appearing
- Ensure `pull-requests: write` permission is set on the job
- Ensure `github-token` is provided (defaults to `${{ github.token }}`)
- Check that the workflow runs on `pull_request` events (not `push`)

### Cost increase percentage shows "inf%"
This happens when baseline cost is $0.00 and candidate cost > $0.00. Use `--max-cost-increase` (absolute USD) instead of percentage in this case.

---

## See Also

- [Composite Action Definition](../action.yml)
- [CI Reporters API](../src/rhinotape/ci_reporters.py)
- [Compare Engine](../src/rhinotape/compare.py)
- [CLI Reference](../src/rhinotape/cli.py)
