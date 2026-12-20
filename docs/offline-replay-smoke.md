# Offline replay smoke test

Run this short check before the application test suite. It starts a replay
server on an ephemeral loopback port and uses a synthetic cassette in a
temporary directory. The server and client close when the check exits.

Run this command from the repository root with Rhinotape available in your CI environment.

```sh
python examples/offline_replay_smoke.py
```

A successful run prints only `Offline replay smoke check passed.` and exits
with code 0. It checks health, one matching replay with the expected reply,
one intentional HTTP 404 replay miss, and the replay counters. The stats
endpoint must return HTTP 401 without a token and HTTP 200 with the disposable
token.

| Failure stage | What to check |
| --- | --- |
| `health` | The local server should report HTTP 200 and status `ok`. |
| `replay-hit` | The recorded request and response should match the synthetic fixture. |
| `replay-miss` | The unrecorded request should return HTTP 404. |
| `admin-stats` | Check that the stats endpoint rejects a request without a token with HTTP 401, then accepts the matching token with HTTP 200. |
| `stats-counters` | The fixture should produce one loaded interaction, one hit, and one miss. |

For a failed run, retain the exit code and any failure stage, HTTP status,
or synthetic counter values the example reports. Omit the disposable admin
token, request headers, and cassette contents from stored diagnostics.


## Deployment readiness

Use `GET /__tape__/ready` to decide whether to send replay traffic to
`rhinotape serve`. The response contains one JSON field. A ready server returns HTTP 200
with `{"ready":true}`. An unready server returns HTTP 503 with `{"ready":false}`. `HEAD` returns the
same status and headers without a body. The probe requires no admin token,
contains no cassette information, and does not change replay counters.
Keep using `/__tape__/health` for liveness.

- The listener becomes ready after the initial replay source has been loaded.
  A valid empty cassette or an empty directory explicitly accepted for replay
  counts as a loaded source. Consuming the last interaction does not change
  readiness.
- Record-only operation, including fallback to recording with no replay source
  in `once` or `new_episodes` mode, reports 503. If startup rejects the source,
  the listener does not start.
- During a reload, the previous readiness remains in effect until the new
  source is installed. A failed reload leaves the previous source and its
  readiness in place. A reset that successfully loads a cassette from disk
  can also make the server ready.
- Shutdown makes the listener unready as it starts to drain, then closes it.

For a replay container listening on port 8080, the Kubernetes container spec
can use this probe.

```yaml
readinessProbe:
  httpGet:
    path: /__tape__/ready
    port: 8080
```
