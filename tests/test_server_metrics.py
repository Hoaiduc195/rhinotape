"""Offline control-plane metrics checks."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from rhinotape import CassetteBuilder, TapeReplayServer


def _gauges(response: httpx.Response) -> dict[str, int]:
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/plain; version=0.0.4; charset=utf-8"
    assert response.text.endswith("\n")
    lines = response.text.splitlines()
    assert len(lines) == 12
    result: dict[str, int] = {}
    for index in range(0, len(lines), 3):
        help_line, type_line, sample = lines[index : index + 3]
        name, value = sample.split()
        assert help_line.startswith(f"# HELP {name} ")
        assert type_line == f"# TYPE {name} gauge"
        assert name in {
            "rhinotape_loaded_interactions",
            "rhinotape_served_requests",
            "rhinotape_unmatched_requests",
            "rhinotape_recorded_interactions",
        }
        result[name.removeprefix("rhinotape_")] = int(value)
    assert len(result) == 4
    return result


@pytest.mark.parametrize("token", [None, "synthetic-admin"])
def test_metrics_auth_hit_miss_reset_and_reload(tmp_path: Path, token: str | None) -> None:
    path = tmp_path / "fixture.tape.json"
    CassetteBuilder(path).add_openai_chat("hello", reply="synthetic reply").save()
    replacement = tmp_path / "replacement.tape.json"
    CassetteBuilder(replacement).add_openai_chat("one", reply="1").add_openai_chat(
        "two", reply="2"
    ).save()
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    with (
        TapeReplayServer(path, admin_token=token) as server,
        httpx.Client(base_url=server.url) as client,
    ):
        if token:
            for method in ["GET", "HEAD"]:
                unauthorized = client.request(method, "/__tape__/metrics")
                assert unauthorized.status_code == 401
                assert unauthorized.headers["www-authenticate"] == "Bearer"
                assert (
                    client.request(
                        method, "/__tape__/metrics", headers={"Authorization": "Bearer wrong"}
                    ).status_code
                    == 401
                )
        before = _gauges(client.get("/__tape__/metrics", headers=headers))
        assert before == dict(
            loaded_interactions=1, served_requests=0, unmatched_requests=0, recorded_interactions=0
        )
        assert _gauges(client.get("/__tape__/metrics", headers=headers)) == before
        head = client.head("/__tape__/metrics", headers=headers)
        assert head.status_code == 200 and head.content == b""
        assert head.headers["content-type"] == "text/plain; version=0.0.4; charset=utf-8"
        assert int(head.headers["content-length"]) > 0
        assert (
            client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]},
            ).status_code
            == 200
        )
        assert client.post("/missing", json={}).status_code == 404
        after = _gauges(client.get("/__tape__/metrics", headers=headers))
        stats = client.get("/__tape__/stats", headers=headers).json()
        assert after == {name: stats[name] for name in after}
        assert after["served_requests"] == 1 and after["unmatched_requests"] == 1
        assert _gauges(client.get("/__tape__/metrics", headers=headers)) == after
        assert client.post("/__tape__/reset", headers=headers).status_code == 200
        assert _gauges(client.get("/__tape__/metrics", headers=headers)) == before
        assert (
            client.post(
                "/__tape__/load", headers=headers, json={"cassette": replacement.name}
            ).status_code
            == 200
        )
        loaded = _gauges(client.get("/__tape__/metrics", headers=headers))
        assert loaded == dict(before, loaded_interactions=2)


def test_metrics_do_not_scan_history(tmp_path: Path) -> None:
    class NoIteration(list[object]):
        def __iter__(self) -> Iterator[object]:
            raise AssertionError("Metrics must not scan interaction history")

    path = tmp_path / "fixture.tape.json"
    CassetteBuilder(path).add_openai_chat("hello", reply="synthetic reply").save()
    with TapeReplayServer(path) as server, httpx.Client(base_url=server.url) as client:
        original = server._observed_interactions
        server._observed_interactions = NoIteration()  # type: ignore[assignment]
        try:
            values = _gauges(client.get("/__tape__/metrics"))
            assert values["served_requests"] == 0
        finally:
            server._observed_interactions = original


def test_metrics_recording_and_reset(tmp_path: Path) -> None:
    path = tmp_path / "recorded.tape.json"
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, json={"choices": [{"message": {"content": "synthetic reply"}}]}
        )
    )
    with (
        TapeReplayServer(
            path,
            mode="record",
            upstream_url="https://synthetic.example",
            upstream_transport=transport,
            auto_save=False,
            admin_token="synthetic-admin",
        ) as server,
        httpx.Client(base_url=server.url) as client,
    ):
        headers = {"X-Tape-Admin-Token": "synthetic-admin"}
        assert (
            _gauges(client.get("/__tape__/metrics", headers=headers))["recorded_interactions"] == 0
        )
        assert client.post("/v1/chat/completions", json={"input": "synthetic"}).status_code == 200
        values = _gauges(client.get("/__tape__/metrics", headers=headers))
        assert values == dict(
            loaded_interactions=0, served_requests=0, unmatched_requests=0, recorded_interactions=1
        )
        assert _gauges(client.get("/__tape__/metrics", headers=headers)) == values
        assert client.post("/__tape__/reset", headers=headers).status_code == 200
        assert _gauges(client.get("/__tape__/metrics", headers=headers)) == dict(
            loaded_interactions=0,
            served_requests=0,
            unmatched_requests=0,
            recorded_interactions=0,
        )
