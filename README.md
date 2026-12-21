<p align="center">
  <a href="https://github.com/Hoaiduc195/rhinotape/blob/3480db3e586c0e097d2660ba21e467be012aa359/assets/logo.png"><img src="https://raw.githubusercontent.com/Hoaiduc195/rhinotape/3480db3e586c0e097d2660ba21e467be012aa359/assets/rhinotape.png" alt="rhinotape" width="100%"></a>
</p>

<p align="center"><strong>Record LLM calls once. Replay them offline. Test what your agent did.</strong></p>

<p align="center">
  <a href="https://pypi.org/project/rhinotape/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/rhinotape?label=PyPI&labelColor=07363b&color=ffb652"></a>
  <a href="https://github.com/Hoaiduc195/rhinotape/actions/workflows/ci.yml"><img alt="CI status" src="https://img.shields.io/github/actions/workflow/status/Hoaiduc195/rhinotape/ci.yml?branch=master&label=CI&labelColor=07363b&color=00988c"></a>
  <a href="https://github.com/Hoaiduc195/rhinotape/blob/master/pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-ffb652?labelColor=07363b"></a>
  <a href="https://github.com/Hoaiduc195/rhinotape/blob/master/LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-f34e20?labelColor=07363b"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#test-in-ci">Test in CI</a> ·
  <a href="#trace-viewer">Trace viewer</a> ·
  <a href="#integrations">Integrations</a> ·
  <a href="https://github.com/Hoaiduc195/rhinotape/blob/3480db3e586c0e097d2660ba21e467be012aa359/docs/cli-recipes.md">CLI recipes</a>
</p>

Rhinotape saves requests, responses and streaming chunks in a JSON file called a
**cassette**. Replay it in CI to catch prompt changes and missing tool calls without
contacting a live model. Check recorded token usage against a cost budget on every run.

## Quickstart

Use Python 3.10 or newer. The only required runtime dependency is `httpx`.

```sh
pip install rhinotape
```

<p align="center">
  <img src="https://raw.githubusercontent.com/Hoaiduc195/rhinotape/3480db3e586c0e097d2660ba21e467be012aa359/assets/offline-demo.gif" width="760" alt="The first run calls a mock provider. The second replays Hello! from disk. The pytest check passes offline.">
</p>

Save this as `demo.py` in an empty directory. The mock provider runs locally, so
you can try both recording and replay without an API key.

```python
import httpx
from rhinotape import tape

CASSETTE = "tapes/test_demo/test_greeting.tape.json"


def provider(request):
    print("Mock provider called")
    return httpx.Response(
        200,
        json={
            "model": "gpt-4o",
            "choices": [{"message": {"role": "assistant", "content": "Hello!"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


def greet():
    with httpx.Client(transport=httpx.MockTransport(provider)) as client:
        response = client.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Say hello"}]},
        )
        return response.json()["choices"][0]["message"]["content"]


if __name__ == "__main__":
    with tape(CASSETTE, mode="once") as session:
        print("Replaying" if session.is_replaying else "Recording")
        print(greet())
```

Run the same command twice. The second run reads the saved response and skips
the mock provider entirely.

```console
$ python demo.py
Recording
Mock provider called
Hello!
$ python demo.py
Replaying
Hello!
```

### Catch a prompt change

After recording, change `"Say hello"` to `"Say goodbye"` in `greet()` and run
`python demo.py` again. Rhinotape raises `UnmatchedRequestError` and highlights
the changed field in the closest recorded request.

```diff
-      "content": "Say hello",
+      "content": "Say goodbye",
```

Restore the prompt before continuing.

## How it works

![Recording saves a scrubbed provider response. Replay matches the test request to the cassette and returns the response for assertions.](https://raw.githubusercontent.com/Hoaiduc195/rhinotape/3480db3e586c0e097d2660ba21e467be012aa359/assets/record-replay.png)

Rhinotape intercepts matching HTTP requests, including streaming responses.
Replay checks how your code handles a known reply. To measure how a provider’s
answers have changed, capture a fresh recording and [compare the two](https://github.com/Hoaiduc195/rhinotape/blob/3480db3e586c0e097d2660ba21e467be012aa359/docs/cli-recipes.md#generate-tests-and-compare-models).

### Record your app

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

Save `test_demo.py` next to `demo.py`. The plugin uses the test file and function
names to find `tapes/test_demo/test_greeting.tape.json`, the cassette created above.
Commit the reviewed cassette with the test so CI can run in replay mode.

```python
import pytest
from demo import greet


@pytest.mark.tape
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

### Catch a cost regression

The demo records 10 input tokens and 5 output tokens. Try setting the budget
below the estimated cost of that call.

```sh
pytest -q test_demo.py --tape-mode=replay --tape-max-cost=0.00005
```

The test assertions pass, but the budget check makes pytest exit with code 1.

```text
FAILED: LLM cost budget exceeded: $0.000075 > --tape-max-cost $0.000050
```

The estimate uses recorded usage and model pricing. Replaying the call incurs no
provider charge. Set [custom pricing](https://github.com/Hoaiduc195/rhinotape/blob/master/docs/custom-pricing.md) for private deployments
or negotiated rates.

### Trace viewer

Open `trace.html` from the first pytest run in a browser. Filter by model or
status, then expand a call to see the prompt, response, latency and token counts.
Review the report for sensitive content before sharing it.

![Rhinotape HTML report showing one successful GPT-4o call, 15 tokens and the recorded Hello! response.](https://raw.githubusercontent.com/Hoaiduc195/rhinotape/3480db3e586c0e097d2660ba21e467be012aa359/assets/trace-viewer.png)

### More checks for agents

| Regression to catch | Check |
| --- | --- |
| An agent skips a tool or calls it twice | `session.assert_tool_sequence(["search", "summarize"])` |
| A response stops being valid JSON | `session.assert_json_output()` |
| A conversation exceeds its token budget | `session.assert_tokens_under(2000)` |
| An expected request disappears | `session.assert_no_unused_interactions()` |
| A recorded stream stalls between chunks | `rhinotape stream-profile stream.tape.json --strict` |

To catch sustained delays in CI, set a budget for the 95th percentile of all
measured gaps between chunks across the recorded streams.

```sh
rhinotape stream-profile recordings/ --stall-ms 500 --max-p95-gap-ms 150 --strict
```

Repeated 200 ms gaps exceed this budget even though none counts as a stall.
A p95 of exactly 150 ms passes. The profiler skips the budget when there are
no measured gaps. Omit `--strict` to report violations without failing the build.

### Run the bundled evaluation

From a checkout of this repository, run the synthetic [evaluation suite](https://github.com/Hoaiduc195/rhinotape/blob/master/examples/offline-eval/suite.toml).
It checks that the recorded response has a string field named `answer`.
A missing field fails the build. The check makes no judgment about factual accuracy.

```sh
rhinotape eval examples/offline-eval/suite.toml --min-pass-rate 100
```

## Integrations

### Replay from Node.js, Go or Rust

Run your existing test command behind a local replay server. The child process
must use the base URL supplied by Rhinotape, such as `OPENAI_BASE_URL`.
Clients with hard-coded provider URLs can bypass the proxy.

```sh
rhinotape run agent.tape.json --mode replay --strict-unused -- npm test
```

For a long-running service, use `rhinotape serve`. The [deployment guide](https://github.com/Hoaiduc195/rhinotape/blob/master/docs/offline-replay-smoke.md)
includes a readiness probe and an offline smoke test.

### Choose an integration

| Stack | Start here |
| --- | --- |
| Python, sync or async | [Context manager](https://github.com/Hoaiduc195/rhinotape/blob/master/examples/basic_openai.py) · [Synthetic cassettes](https://github.com/Hoaiduc195/rhinotape/blob/master/examples/offline_cassette_builder.py) |
| FastAPI, Flask, Django, unittest | [ASGI, WSGI and test helpers](https://github.com/Hoaiduc195/rhinotape/blob/master/docs/integrations.md) |
| LangGraph, Instructor, Vercel AI SDK | [LangGraph agent](https://github.com/Hoaiduc195/rhinotape/blob/master/examples/langgraph_agent.py) · [Offline extraction](https://github.com/Hoaiduc195/rhinotape/blob/master/examples/offline_instructor.py) · [Node.js replay](https://github.com/Hoaiduc195/rhinotape/blob/master/examples/vercel-ai-sdk/replay.test.mjs) |
| Custom HTTP clients | [Adapters and framework examples](https://github.com/Hoaiduc195/rhinotape/blob/master/examples/framework_integrations.py) |
| Retry and fallback tests | [Fault injection](https://github.com/Hoaiduc195/rhinotape/blob/master/examples/chaos_and_new_episodes.py) · [Circuit breakers](https://github.com/Hoaiduc195/rhinotape/blob/master/examples/agent_circuit_breaker.py) |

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

- [CLI recipes](https://github.com/Hoaiduc195/rhinotape/blob/3480db3e586c0e097d2660ba21e467be012aa359/docs/cli-recipes.md) cover trace inspection, test generation, model comparisons, imports and exports.
- [Operations guide](https://github.com/Hoaiduc195/rhinotape/blob/3480db3e586c0e097d2660ba21e467be012aa359/docs/operations.md) covers metadata-only telemetry, Prometheus metrics and remote stores.
- [Fixture rotation](https://github.com/Hoaiduc195/rhinotape/blob/master/docs/offline-replay-rotation.md) explains how to publish, restore and roll back shared cassettes.
- [Custom matchers](https://github.com/Hoaiduc195/rhinotape/blob/master/examples/memory_store_and_matchers.py) show how to adapt replay to dynamic requests.

## Contributing

Read the [contributor guide](https://github.com/Hoaiduc195/rhinotape/blob/master/CONTRIBUTING.md) for the code map and offline test commands.
Pick a [good first issue](https://github.com/Hoaiduc195/rhinotape/labels/good%20first%20issue)
or [report a bug](https://github.com/Hoaiduc195/rhinotape/issues/new/choose).
Please use the [security policy](https://github.com/Hoaiduc195/rhinotape/blob/master/SECURITY.md) for sensitive reports.

[Changelog](https://github.com/Hoaiduc195/rhinotape/blob/master/CHANGELOG.md) · [MIT license](https://github.com/Hoaiduc195/rhinotape/blob/master/LICENSE) · [PyPI](https://pypi.org/project/rhinotape/)
