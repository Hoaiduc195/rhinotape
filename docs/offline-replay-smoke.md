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
