"""Offline contract tests for the replay-server readiness probe."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from rhinotape import Cassette, TapeReplayServer, WSCassette
from rhinotape.models import Interaction, RecordedRequest, RecordedResponse

_READY_PATH = "/__tape__/ready"
_ADMIN = {"X-Tape-Admin-Token": "synthetic-test-token"}


def _assert_readiness(client: httpx.Client, *, ready: bool) -> None:
    expected_status = 200 if ready else 503
    response = client.get(_READY_PATH)
    assert response.status_code == expected_status
    assert response.json() == {"ready": ready}

    head = client.head(_READY_PATH)
    assert head.status_code == expected_status
    assert head.content == b""
    assert head.headers["content-type"] == response.headers["content-type"]
    assert head.headers["content-length"] == str(len(response.content))


def test_ready_probe_leaves_health_and_replay_counters_alone(tmp_path: Path) -> None:
    source = tmp_path / "synthetic.tape.json"
    Cassette(
        path=source,
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="GET",
                    url="https://replay.invalid/ping",
                    headers={},
                    body=None,
                    fingerprint="synthetic",
                ),
                response=RecordedResponse(
                    status_code=200,
                    headers={"Content-Type": "application/json"},
                    body={"answer": "pong"},
                ),
                latency_ms=0,
            ),
        ],
    ).save()

    with (
        TapeReplayServer(
            source,
            admin_token=_ADMIN["X-Tape-Admin-Token"],
            allow_playback_repeats=False,
        ) as server,
        httpx.Client(base_url=server.url, trust_env=False) as client,
    ):
        health_before = client.get("/__tape__/health")
        assert health_before.status_code == 200
        assert health_before.json()["status"] == "ok"
        assert client.get("/__tape__/stats").status_code == 401
        before = client.get("/__tape__/stats", headers=_ADMIN).json()
        _assert_readiness(client, ready=True)
        assert client.get("/__tape__/stats", headers=_ADMIN).json() == before
        assert client.get("/ping").json() == {"answer": "pong"}
        assert client.get("/missing").status_code == 404
        after = client.get("/__tape__/stats", headers=_ADMIN).json()
        assert after["served_requests"] == 1
        assert after["unmatched_requests"] == 1
        _assert_readiness(client, ready=True)
        assert client.get("/__tape__/stats", headers=_ADMIN).json() == after
        assert client.get("/__tape__/health").json() == health_before.json()


@pytest.mark.parametrize(
    ("source_kind", "mode", "ready"),
    [
        ("empty_file", "replay", True),
        ("empty_directory", "replay", True),
        ("empty_websocket", "replay", True),
        ("empty_directory", "once", False),
        ("missing_file", "once", False),
        ("missing_file", "new_episodes", False),
        ("empty_file", "record", False),
    ],
)
def test_readiness_distinguishes_empty_sources_from_recording_fallback(
    tmp_path: Path,
    source_kind: str,
    mode: str,
    ready: bool,
) -> None:
    source = tmp_path / "empty.tape.json"
    if source_kind == "empty_file":
        Cassette(path=source, interactions=[]).save()
    elif source_kind == "empty_directory":
        source = tmp_path
    elif source_kind == "empty_websocket":
        source = tmp_path / "empty.ws.tape.json"
        WSCassette(path=source, url="wss://replay.invalid", headers={}, frames=[]).save()

    with (
        TapeReplayServer(source, mode=mode) as server,
        httpx.Client(base_url=server.url, trust_env=False) as client,
    ):
        _assert_readiness(client, ready=ready)
        assert client.get("/__tape__/health").status_code == 200


def test_readiness_on_successful_and_failed_load(tmp_path: Path) -> None:
    original = tmp_path / "pending.tape.json"
    valid = tmp_path / "valid.tape.json"
    corrupt = tmp_path / "corrupt.tape.json"
    Cassette(path=valid, interactions=[]).save()
    corrupt.write_text("{", encoding="utf-8")

    with (
        TapeReplayServer(original, mode="once", cassette_dir=tmp_path) as server,
        httpx.Client(base_url=server.url, trust_env=False) as client,
    ):
        _assert_readiness(client, ready=False)
        assert client.post("/__tape__/load", json={"cassette": valid.name}).status_code == 200
        _assert_readiness(client, ready=True)
        assert client.post("/__tape__/load", json={"cassette": corrupt.name}).status_code == 400
        _assert_readiness(client, ready=True)
        load_recording = {"cassette": original.name, "mode": "record"}
        assert client.post("/__tape__/load", json=load_recording).status_code == 200
        _assert_readiness(client, ready=False)


def test_failed_fingerprinting_keeps_active_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = tmp_path / "original.tape.json"
    replacement = tmp_path / "replacement.tape.json"

    def interaction(path: str, answer: str) -> Interaction:
        return Interaction(
            request=RecordedRequest(
                method="GET",
                url=f"https://replay.invalid/{path}",
                headers={},
                body=None,
                fingerprint="synthetic",
            ),
            response=RecordedResponse(
                status_code=200,
                headers={"Content-Type": "application/json"},
                body={"answer": answer},
            ),
            latency_ms=0,
        )

    Cassette(path=original, interactions=[interaction("ping", "original")]).save()
    Cassette(
        path=replacement,
        interactions=[interaction("ping", "replacement"), interaction("other", "other")],
    ).save()

    with (
        TapeReplayServer(
            original,
            admin_token=_ADMIN["X-Tape-Admin-Token"],
            allow_playback_repeats=True,
        ) as server,
        httpx.Client(base_url=server.url, trust_env=False) as client,
    ):
        _assert_readiness(client, ready=True)
        assert client.get("/ping").json() == {"answer": "original"}
        before = server.stats()
        compute_fp = server._compute_interaction_fp

        def fail_on_second_request(inter: Interaction) -> str:
            if inter.request.url.endswith("/other"):
                raise ValueError("synthetic fingerprint failure")
            return compute_fp(inter)

        monkeypatch.setattr(server, "_compute_interaction_fp", fail_on_second_request)
        rejected = client.post(
            "/__tape__/load", json={"cassette": replacement.name}, headers=_ADMIN
        )
        assert rejected.status_code == 400
        assert rejected.json()["error"] == "corrupt_cassette"
        _assert_readiness(client, ready=True)
        assert server.stats() == before
        assert client.get("/ping").json() == {"answer": "original"}


def test_reset_can_load_a_newly_available_cassette(tmp_path: Path) -> None:
    source = tmp_path / "appears.tape.json"
    with (
        TapeReplayServer(source, mode="once") as server,
        httpx.Client(base_url=server.url, trust_env=False) as client,
    ):
        _assert_readiness(client, ready=False)
        Cassette(path=source, interactions=[]).save()
        assert client.post("/__tape__/reset").status_code == 200
        _assert_readiness(client, ready=True)


def test_readiness_keeps_the_committed_source_during_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = tmp_path / "original.tape.json"
    replacement = tmp_path / "replacement.tape.json"
    Cassette(path=original, interactions=[]).save()
    Cassette(path=replacement, interactions=[]).save()
    started = threading.Event()
    release = threading.Event()
    real_load = Cassette.load

    def pause_load(path: Path, **kwargs: object) -> Cassette:
        if path == replacement:
            started.set()
            assert release.wait(timeout=5)
        return real_load(path, **kwargs)

    with (
        TapeReplayServer(original) as server,
        httpx.Client(base_url=server.url, trust_env=False) as client,
        ThreadPoolExecutor(max_workers=1) as executor,
    ):
        monkeypatch.setattr(Cassette, "load", staticmethod(pause_load))
        reload = executor.submit(client.post, "/__tape__/load", json={"cassette": replacement.name})
        try:
            assert started.wait(timeout=5)
            _assert_readiness(client, ready=True)
        finally:
            release.set()
        assert reload.result(timeout=5).status_code == 200
        _assert_readiness(client, ready=True)


def test_readiness_returns_unavailable_while_shutdown_drains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "empty.tape.json"
    Cassette(path=source, interactions=[]).save()
    started = threading.Event()
    release = threading.Event()

    with (
        TapeReplayServer(source) as server,
        httpx.Client(base_url=server.url, trust_env=False) as client,
        ThreadPoolExecutor(max_workers=1) as executor,
    ):
        httpd = server._httpd
        assert httpd is not None
        real_shutdown = httpd.shutdown

        def pause_shutdown() -> None:
            started.set()
            assert release.wait(timeout=5)
            real_shutdown()

        _assert_readiness(client, ready=True)
        monkeypatch.setattr(httpd, "shutdown", pause_shutdown)
        stop = executor.submit(server.stop)
        try:
            assert started.wait(timeout=5)
            _assert_readiness(client, ready=False)
        finally:
            release.set()
        stop.result(timeout=5)

    with server, httpx.Client(base_url=server.url, trust_env=False) as client:
        _assert_readiness(client, ready=True)


def _reset_interaction(url: str, answer: str) -> Interaction:
    return Interaction(
        request=RecordedRequest(
            method="GET", url=url, headers={}, body=None, fingerprint="synthetic"
        ),
        response=RecordedResponse(
            status_code=200, headers={"Content-Type": "application/json"}, body={"answer": answer}
        ),
        latency_ms=0,
    )


@pytest.mark.parametrize("mode", ["once", "new_episodes"])
def test_failed_reset_can_retry_corrected_source(tmp_path: Path, mode: str) -> None:
    source = tmp_path / "appears.tape.json"
    with (
        TapeReplayServer(source, mode=mode) as server,
        httpx.Client(base_url=server.url, trust_env=False) as client,
    ):
        _assert_readiness(client, ready=False)
        before = server.stats()
        Cassette(path=source, interactions=[_reset_interaction("http://[", "bad")]).save()
        rejected = client.post("/__tape__/reset")
        assert rejected.status_code == 400
        assert rejected.json()["error"] == "corrupt_cassette"
        assert server.stats() == before
        _assert_readiness(client, ready=False)
        Cassette(
            path=source,
            interactions=[_reset_interaction("https://replay.invalid/ping", "corrected")],
        ).save()
        assert client.post("/__tape__/reset").status_code == 200
        _assert_readiness(client, ready=True)
        assert client.get("/ping").json() == {"answer": "corrected"}


def test_failed_directory_reset_preserves_active_replay_and_counters(tmp_path: Path) -> None:
    seed = tmp_path / "seed.tape.json"
    destination = tmp_path / "recorded.tape.json"
    Cassette(
        path=seed, interactions=[_reset_interaction("https://replay.invalid/seed", "seed")]
    ).save()
    Cassette(path=destination, interactions=[]).save()

    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"answer": "recorded"})

    with (
        TapeReplayServer(
            tmp_path,
            mode="new_episodes",
            allow_playback_repeats=True,
            upstream_url="https://replay.invalid",
            upstream_transport=httpx.MockTransport(upstream),
        ) as server,
        httpx.Client(base_url=server.url, trust_env=False) as client,
    ):
        assert client.get("/seed").json() == {"answer": "seed"}
        assert client.get("/new").json() == {"answer": "recorded"}
        before = server.stats()
        Cassette(path=destination, interactions=[_reset_interaction("http://[", "bad")]).save()
        _assert_readiness(client, ready=True)
        rejected = client.post("/__tape__/reset")
        assert rejected.status_code == 400
        assert rejected.json()["error"] == "corrupt_cassette"
        assert server.stats() == before
        _assert_readiness(client, ready=True)
        assert client.get("/seed").json() == {"answer": "seed"}
        Cassette(
            path=destination,
            interactions=[_reset_interaction("https://replay.invalid/new", "corrected")],
        ).save()
        assert client.post("/__tape__/reset").status_code == 200
        _assert_readiness(client, ready=True)
        assert client.get("/seed").json() == {"answer": "seed"}
        assert client.get("/new").json() == {"answer": "corrected"}


def test_running_servers_keep_separate_replay_and_control_state(tmp_path: Path) -> None:
    def source(answer: str) -> Cassette:
        return Cassette(
            path=tmp_path / f"{answer}.tape.json",
            interactions=[_reset_interaction("https://replay.invalid/ping", answer)],
        )

    with (
        TapeReplayServer(source("first"), allow_playback_repeats=False) as first,
        TapeReplayServer(source("second"), allow_playback_repeats=False) as second,
        httpx.Client(trust_env=False) as client,
    ):
        assert client.get(f"{first.url}/ping").json() == {"answer": "first"}
        assert client.get(f"{second.url}/ping").json() == {"answer": "second"}
        assert client.post(f"{first.url}/__tape__/reset").status_code == 200
        assert client.get(f"{second.url}/ping").status_code == 404
        assert client.get(f"{first.url}/ping").json() == {"answer": "first"}
