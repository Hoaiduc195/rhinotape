"""Exercise full jitter without real network calls, randomness or sleeping."""

from typing import Any

import httpx
import pytest

from rhinotape import HTTPCassetteStore, S3CassetteStore, TapeError, cas_store


@pytest.mark.parametrize("backend", ["http", "s3"])
@pytest.mark.parametrize(
    "jitter, responses, header, bounds, sleeps",
    [
        (False, (503,) * 3, None, [], [0.25, 0.5]),
        (True, (503,) * 3, "invalid", [0.25, 0.5], [0.125, 0.25]),
        (True, (429,) * 3, "0", [], []),
        (True, (503,) * 3, "60", [], [60.0, 60.0]),
        (True, (429,), "61", [], []),
        (True, (400,), None, [], []),
        (True, (500,), None, [], []),
        (True, (None, 502, 200), None, [0.25, 0.5], [0.125, 0.25]),
    ],
)
def test_retry_jitter(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    jitter: bool,
    responses: tuple[int | None, ...],
    header: str | None,
    bounds: list[float],
    sleeps: list[float],
) -> None:
    requests: list[httpx.Request] = []
    sampled: list[float] = []
    waits: list[float] = []

    def uniform(low: float, high: float) -> float:
        assert low == 0.0
        sampled.append(high)
        return high / 2

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        status = responses[len(requests) - 1]
        if status is None:
            raise httpx.ConnectError("offline", request=request)
        return httpx.Response(status, headers={} if header is None else {"Retry-After": header})

    monkeypatch.setattr(cas_store, "uniform", uniform)
    monkeypatch.setattr(cas_store.time, "sleep", waits.append)
    options: dict[str, Any] = {
        "transport": httpx.MockTransport(respond),
        "max_retries": 2,
        "backoff_base_s": 0.25,
        "respect_retry_after": True,
    }
    if jitter:
        options["retry_jitter"] = True
    store: HTTPCassetteStore | S3CassetteStore
    if backend == "http":
        store = HTTPCassetteStore("https://store.example", **options)
    else:
        store = S3CassetteStore(
            "synthetic", access_key="example", secret_key="synthetic-test-secret", **options
        )

    with store:
        if responses[-1] == 200:
            assert store.exists("a.tape.json")
        else:
            with pytest.raises(TapeError, match=f"status {responses[-1]}"):
                store.exists("a.tape.json")
    assert len(requests) == len({id(req) for req in requests}) == len(responses)
    assert sampled == bounds
    assert waits == sleeps
