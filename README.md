<h1 align="center">
  <a href="assets/logo.png"><img src="assets/rhinotape.png" alt="rhinotape" width="100%"></a>
</h1>

<p align="center"><strong>Record LLM calls once. Replay them offline. Test what your agent did.</strong></p>

<p align="center">
  <a href="https://pypi.org/project/rhinotape/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/rhinotape?label=PyPI&labelColor=07363b&color=ffb652"></a>
  <a href="https://github.com/Hoaiduc195/rhinotape/actions/workflows/ci.yml"><img alt="CI status" src="https://img.shields.io/github/actions/workflow/status/Hoaiduc195/rhinotape/ci.yml?branch=master&label=CI&labelColor=07363b&color=00988c"></a>
  <a href="pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-ffb652?labelColor=07363b"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-f34e20?labelColor=07363b"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#record-your-app">Record your app</a> ·
  <a href="#test-in-ci">Test in CI</a> ·
  <a href="#integrations">Integrations</a> ·
  <a href="docs/cli-recipes.md">CLI recipes</a>
</p>

Rhinotape saves HTTP requests, responses and streaming chunks in a JSON file called a
**cassette**. Your tests can replay the same conversation on every commit, even when
the provider is offline. Check the text your app received, the tools the model called
and the estimated cost of the whole run.

## Quickstart

Install with Python 3.10 or newer. The core package depends only on `httpx`.

```sh
pip install rhinotape
```

**Try a replay without an API key.** Save this as `demo.py` in an empty directory.
The script creates a synthetic cassette, then replays it through HTTPX.

```python
import httpx
from rhinotape import CassetteBuilder, tape


def greet():
    response = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Say hello"}]},
    )
    return response.json()["choices"][0]["message"]["content"]


if __name__ == "__main__":
    builder = CassetteBuilder("demo.tape.json")
    builder.add_openai_chat("Say hello", reply="Hello!").save()
    with tape("demo.tape.json", mode="replay") as session:
        print(greet())
        session.assert_no_unused_interactions()
```

```console
$ python demo.py
Hello!
$ rhinotape inspect demo.tape.json --graph ascii
Trajectory: demo.tape.json (1 call | 15 tok | $0.000075 | 25.0ms)
=================================================================
[1] openai/gpt-4o | 200 | 25.0ms | 15 tok | $0.000075
  `-- text: Hello!
```

Try changing `"Say hello"` to `"Say goodbye"` **only inside `greet()`**. Replay raises
`UnmatchedRequestError` and shows what changed. The request never reaches the provider.
Restore the original prompt before continuing.

## Record your app

Wrap the code that calls your model in a session. With `mode="once"`, the first
run uses your provider credentials and can incur charges. Later runs reuse the file.

```python
from rhinotape import tape
from my_app import run_agent  # Replace with your application's entry point.

with tape("agent.tape.json", mode="once", redact_pii=True) as session:
    run_agent("Find the weather in Kyoto")
    session.assert_tool_sequence(["get_weather"])
    session.assert_cost_under(0.01)
```

Choose a mode based on whether the test may contact a provider.

| Mode | What happens to intercepted requests |
| --- | --- |
| `replay` | Use recorded responses. Fail on a missing cassette or unmatched request. |
| `once` | Record if the file is missing. Otherwise replay it. |
| `new_episodes` | Replay matches and record new requests. |
| `record` | Make live requests and replace the recording. |
| `none` | Pass requests through without recording. |

**Before sharing a cassette**, review the file and run the checks below. Rhinotape
scrubs common credentials. Opt in to PII detection with `redact_pii=True` and
configure extra redaction rules for sensitive fields specific to your app.

```sh
rhinotape verify agent.tape.json --check-secrets --check-pii
```

## Test in CI

Save this as `test_demo.py` alongside `demo.py` and the cassette from the quickstart.
The pytest fixture opens the recording for the duration of the test.

```python
from pathlib import Path

import pytest
from demo import greet


@pytest.mark.tape(Path("demo.tape.json"))
def test_greeting(rhinotape):
    assert greet() == "Hello!"
    rhinotape.assert_call_count(1)
    rhinotape.assert_tokens_under(20)
```

```sh
pip install "rhinotape[pytest]"
pytest test_demo.py --tape-mode=replay --tape-strict-unused --tape-report \
  --tape-max-cost=0.50 --tape-html-report=trace.html
```

Open `trace.html` to inspect the run. The budget checks **estimated cost from recorded usage**. Replaying those calls
doesn't bill the provider. Use [custom pricing](docs/custom-pricing.md) for private
deployments or models with negotiated rates.

| Regression to catch | Check |
| --- | --- |
| An agent skips a tool or calls it twice | `session.assert_tool_sequence(["search", "summarize"])` |
| A response stops being valid JSON | `session.assert_json_output()` |
| A conversation exceeds its token budget | `session.assert_tokens_under(2000)` |
| An expected request disappears | `session.assert_no_unused_interactions()` |
| A recorded stream stalls between chunks | `rhinotape stream-profile stream.tape.json --strict` |

### Run the bundled evaluation

From a checkout of this repository, run the synthetic [evaluation suite](examples/offline-eval/suite.toml).
It checks that the recorded response has a string field named `answer`.
A missing field fails the build. The check makes no judgment about factual accuracy.

```sh
rhinotape eval examples/offline-eval/suite.toml --min-pass-rate 100
```

## Integrations

### Use a different language

Run your existing test command behind a local replay server. The child process
must use the base URL supplied by Rhinotape, such as `OPENAI_BASE_URL`.
Clients with hard-coded provider URLs can bypass the proxy.

```sh
rhinotape run agent.tape.json --mode replay --strict-unused -- npm test
```

For a long-running service, use `rhinotape serve`. The [deployment guide](docs/offline-replay-smoke.md)
includes a readiness probe and an offline smoke test.

### Choose an integration

| Stack | Start here |
| --- | --- |
| Python, sync or async | [Context manager](examples/basic_openai.py) · [Synthetic cassettes](examples/offline_cassette_builder.py) |
| FastAPI, Flask, Django, unittest | [ASGI, WSGI and test helpers](docs/integrations.md) |
| LangGraph, Instructor, Vercel AI SDK | [LangGraph agent](examples/langgraph_agent.py) · [Offline extraction](examples/offline_instructor.py) · [Node.js replay](examples/vercel-ai-sdk/replay.test.mjs) |
| Custom HTTP clients | [Adapters and framework examples](examples/framework_integrations.py) |
| Retry and fallback tests | [Fault injection](examples/chaos_and_new_episodes.py) · [Circuit breakers](examples/agent_circuit_breaker.py) |

### Supported providers

Rhinotape handles streaming over SSE, NDJSON and Bedrock EventStream.
Available usage, reasoning and cache fields depend on the provider and endpoint.

| Provider | Interfaces |
| --- | --- |
| OpenAI and compatible APIs | Chat Completions, Responses, embeddings, audio and images |
| Anthropic | Messages, including streamed tool use |
| Gemini and Vertex AI | `generateContent` and `streamGenerateContent` |
| Cohere | `/v1/chat` and `/v2/chat` |
| Ollama | `/api/chat` and `/api/generate` |
| AWS Bedrock | Converse, ConverseStream and InvokeWithResponseStream |
| MCP | Streamable HTTP, SSE and the stdio proxy |

## Go further

- [CLI recipes](docs/cli-recipes.md) cover trace inspection, test generation, model comparisons, imports and exports.
- [Operations guide](docs/operations.md) covers metadata-only telemetry, Prometheus metrics and remote stores.
- [Fixture rotation](docs/offline-replay-rotation.md) explains how to publish, restore and roll back shared cassettes.
- [Custom matchers](examples/memory_store_and_matchers.py) show how to adapt replay to dynamic requests.

## Contributing

Read the [contributor guide](CONTRIBUTING.md) for the code map and offline test commands.
Pick a [good first issue](https://github.com/Hoaiduc195/rhinotape/labels/good%20first%20issue)
or [report a bug](https://github.com/Hoaiduc195/rhinotape/issues/new/choose).
Please use the [security policy](SECURITY.md) for sensitive reports.

[Changelog](CHANGELOG.md) · [MIT license](LICENSE) · [PyPI](https://pypi.org/project/rhinotape/)
