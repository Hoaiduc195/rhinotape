# Rotate and roll back offline replay fixtures

Both releases answer the same request. A successful HTTP response alone won't
identify the release: expect `Blue.` on v1, `Red.` on v2, then `Blue.` again
on rollback. Run the Bash blocks in order in one fresh shell from the repository
root with `python` and `rhinotape` on PATH in the same environment. Only local
files and loopback sockets are used.

## Publish two synthetic releases

Keep each lockfile **and** its referenced blobs for the rollback window.
`push` uploads the unique blobs, then atomically writes the local lockfile
named by `--lock`. It doesn't upload the lockfile. Give each release a new
lock path, then archive the resulting lock separately with the release.
Never push a candidate to the previous lock path.

```bash
set -eu
work=$(mktemp -d)
work=$(cd "$work" && pwd -P)
remote="file://$work/blobs"
python - "$work" <<'PY'
import sys
from pathlib import Path

from rhinotape import CassetteBuilder

for version, reply in [("v1", "Blue."), ("v2", "Red.")]:
    source = Path(sys.argv[1]) / version
    source.mkdir()
    CassetteBuilder(source / "color.tape.json").add_openai_chat(
        "Name a primary color.", reply=reply, model="gpt-4o-mini"
    ).save()
PY
for version in v1 v2; do
    source_dir="$work/$version"
    lock="$work/$version.lock.json"
    rhinotape verify "$source_dir" --check-secrets --check-pii
    rhinotape push "$source_dir" --lock "$lock" --remote "$remote"
done
```

Expect `Pushed 1 unique blob(s)` per release. If remote setup or an upload
fails, `push` leaves the previous lockfile untouched or, on a first push,
leaves it absent. Blobs already uploaded remain available. Fix the failure
and retry the same `push` before promoting the release.

## Compare the archived locks

`lock-diff` reads only the two manifests. It doesn't write files or check
whether the blobs are still available. Exit `0` means the entries match,
`1` means they differ, and `2` means a usage or input error (on stderr).
Handle the expected difference explicitly under `set -e`:

```bash
rhinotape lock-diff "$work/v1.lock.json" "$work/v2.lock.json" || test "$?" -eq 1
```

Expect `MODIFIED: 'color.tape.json'` with the old and new byte sizes and
SHA-256 digests. Add `--json` for a `changes` array sorted by `path`. Each
change has a `status` (`added`, `removed` or `modified`) and `old` and `new`
entries (`size` and `sha256`), with `null` for an absent side.

## Restore into empty directories

`pull` checks blob size and SHA-256 but doesn't prune unrelated files. Start
clean even on rollback. Check against the saved lock, **not** a new lock
generated from the restored files.

```bash
restore() {
    local lock="$work/$1.lock.json" dest="$work/$2"
    mkdir "$dest"
    rhinotape pull "$dest" --lock "$lock" --remote "$remote"
    rhinotape lock "$dest" -o "$lock" --check
    rhinotape verify "$dest" --check-secrets --check-pii
}
restore v1 baseline
restore v2 candidate
restore v1 rollback
```

Each restore should report `Pulled 1 cassette(s)` and a lock that
`matches 1 cassette(s).` The rollback uses only the original v1 lock and
blob store, not a copy of the running service's directory.

## Check before switching clients

The [smoke test](offline-replay-smoke.md) builds its own fixture. Expect
`Offline replay smoke check passed.` Then probe the actual restored servers
before changing the client's base URL. This drill keeps the old servers
running until the Python block exits.

```bash
python examples/offline_replay_smoke.py
python - "$work" <<'PY'
import sys
from contextlib import ExitStack
from pathlib import Path

import httpx

from rhinotape import TapeReplayServer

request = {
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "Name a primary color."}],
}


def check(client, expected):
    response = client.post("/v1/chat/completions", json=request)
    response.raise_for_status()
    reply = response.json()["choices"][0]["message"]["content"]
    if reply != expected:
        raise SystemExit(f"Expected {expected!r}, got {reply!r}")
    return reply


releases = [("baseline", "Blue."), ("candidate", "Red."), ("rollback", "Blue.")]
with ExitStack() as servers, httpx.Client(trust_env=False) as client:
    for name, expected in releases:
        directory = Path(sys.argv[1]) / name
        server = servers.enter_context(
            TapeReplayServer(directory, host="127.0.0.1", port=0)
        )
        with httpx.Client(base_url=server.url, trust_env=False) as probe:
            check(probe, expected)
        client.base_url = server.url
        print(f"{name}: {check(client, expected)}")
PY
```

Expect `baseline: Blue.`, `candidate: Red.`, `rollback: Blue.` in order.
Remove the temporary directory printed by `echo "$work"` when finished.

For a shared service, start a separate replay instance on the verified
directory. Probe its URL, switch clients to that URL, then repeat the probe
through the client configuration. Keep the previous instance available until
clients have drained. If the post-switch check fails, route clients back to
the healthy instance. If it's gone, restore the retained v1 lock into a fresh
directory and repeat both checks before routing clients there.

## If a check fails

Stop before switching. Leave the active directory untouched.

| Symptom | Recovery |
| --- | --- |
| Missing blob or checksum mismatch | Confirm the remote and release lock. Restore the original blob from backup and retry in a new directory. |
| `MISSING`, `UNTRACKED`, or `MODIFIED` | Check the selected lock and staging directory. Pull into an empty directory; don't regenerate the lock to hide drift. |
| Secret or PII finding | Withhold the release, replace the flagged data with synthetic values, and publish under a new version. |
| Smoke failure, HTTP 404, or wrong color | Check the [smoke failure stage](offline-replay-smoke.md), then the server's source, URL, model, and prompt. Restart on the verified directory and retry. |
