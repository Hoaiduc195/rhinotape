# Running Rhinotape in shared environments

[Quickstart](../README.md#quickstart) · [CLI recipes](cli-recipes.md) · [Fixture rotation](offline-replay-rotation.md)

## Metadata-only telemetry

To share trace timing without sending prompts, opt in when creating the collector.

```python
from rhinotape import TelemetryCollector, tape

collector = TelemetryCollector(metadata_only=True)
with tape("chat.tape.json", on_interaction=collector.make_hook()):
    ...  # application calls
collector.export_otlp("trace.json")
collector.export_openinference_jsonl("trace.jsonl")
```

By default the collector includes content. With `metadata_only=True`, returned and
retained spans, both exports and the optional tracer omit `http.request.body`,
`url.full` (the entire URL), `gen_ai.output.text`, `gen_ai.output.thinking` and
all `gen_ai.tool.call` events (name, call ID and arguments). Model IDs can come
from URL paths, so the span is named `llm <provider>` and omits `gen_ai.request.model`.
OpenInference also omits `llm.model_name` and `output.value`.

Spans keep trace IDs, timestamps, status, provider, HTTP method and status code,
all token counts, estimated cost, record/stream flags, time to first token and
tokens per second when available. This mode also includes `gen_ai.rhinotape.latency_ms`
so an attached tracer receives the original duration. Keep service and provider
labels free of sensitive data. This setting does not redact cassettes, other
hooks or the separate CLI export command.

## Store resource lifetimes

`HTTPCassetteStore`, `S3CassetteStore`, and `TieredCassetteStore` support
`with ... as store:`. HTTP and S3 stores close their internal HTTP client
on normal or exceptional exit without suppressing the body exception.
A tiered store's `close()` (also called on context exit) closes both backends
when they expose `close`, including the remote backend if local cleanup
fails. Repeated tiered cleanup is harmless, and a backend used for both
tiers is closed only once. Use separate store instances if another caller
needs to retain ownership beyond the context.

## Scraping replay-session metrics

`GET /__tape__/metrics` exports Prometheus text gauges without consuming a replay
or increasing request counts. `HEAD` returns the same headers with no body.
Use the same admin token as `/__tape__/stats` when one is configured.

```sh
curl -H 'Authorization: Bearer YOUR_ADMIN_TOKEN' http://127.0.0.1:8080/__tape__/metrics
```

The fixed, label-free gauges are `rhinotape_loaded_interactions`,
`rhinotape_served_requests`, `rhinotape_unmatched_requests` and
`rhinotape_recorded_interactions`. They contain only session counts, with no
paths, models, payloads or authentication values. Counts match the JSON stats
endpoint. Reset clears served, unmatched and recorded counts and rebuilds the
loaded interactions. Loading a cassette starts a new session with its interaction
count and zero request/recorded counts. These are gauges because reset/reload can
decrease them. They are not cumulative across server restarts or workers. Scrape
each worker separately.


## Remote store throttling

HTTP and S3 stores keep their existing retry policy by default. Opt in to
`Retry-After` handling for shared artifact endpoints with the following option.

```python
from rhinotape import HTTPCassetteStore

with HTTPCassetteStore(
    "https://artifacts.example/tapes", max_retries=2, respect_retry_after=True
) as store:
    cassette = store.load("example.tape.json")
```

`S3CassetteStore(..., respect_retry_after=True)` accepts the same option.
It adds HTTP 429 to the retryable statuses and honors delta-seconds or HTTP-date
`Retry-After` values on 429 and 503. Missing, malformed or past dates use the
existing exponential backoff. Server-requested waits above **60 seconds** return
the final response immediately rather than retrying early. There are at most
`max_retries + 1` attempts, with no sleep after the last. S3 signs each attempt.
