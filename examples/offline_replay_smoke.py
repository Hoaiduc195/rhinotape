"""Standalone offline replay smoke example using a local TapeReplayServer."""

from __future__ import annotations

import secrets
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx

from rhinotape import CassetteBuilder, TapeReplayServer

MODEL = "gpt-4o-mini"
PROMPT = "Name a primary color."
MISS_PROMPT = "Name a secondary color."
REPLY = "Blue."
CHAT_PATH = "/v1/chat/completions"
HEALTH_PATH = "/__tape__/health"
STATS_PATH = "/__tape__/stats"
EXPECTED_STATS: dict[str, int] = {
    "loaded_interactions": 1,
    "served_requests": 1,
    "unmatched_requests": 1,
}
REQUEST_TIMEOUT_SECONDS = 5.0
MAX_DIAGNOSTIC_CHARS = 200


def _bounded_text(response: httpx.Response) -> str:
    text = response.text.strip().replace("\n", " ")
    if len(text) > MAX_DIAGNOSTIC_CHARS:
        return f"{text[:MAX_DIAGNOSTIC_CHARS]}..."
    return text


def _request(
    client: httpx.Client,
    stage: str,
    method: str,
    path: str,
    *,
    json: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    try:
        return client.request(method, path, json=json, headers=headers)
    except httpx.HTTPError as exc:
        detail = str(exc).strip().replace("\n", " ")[:MAX_DIAGNOSTIC_CHARS]
        raise RuntimeError(f"{stage} failed: {type(exc).__name__}: {detail}") from exc


def _parse_json_object(response: httpx.Response, stage: str) -> dict[Any, Any]:
    try:
        payload: Any = response.json()
    except ValueError as exc:
        raise RuntimeError(
            f"{stage} failed: invalid JSON response ({_bounded_text(response)})"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"{stage} failed: expected JSON object, got {type(payload).__name__}")
    return payload


def _extract_chat_reply(payload: dict[Any, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("replay-hit failed: response missing non-empty 'choices' list")
    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        raise RuntimeError("replay-hit failed: first choice is not a JSON object")
    message = first_choice.get("message")
    if not isinstance(message, dict):
        raise RuntimeError("replay-hit failed: first choice missing 'message' object")
    content = message.get("content")
    if not isinstance(content, str):
        raise RuntimeError("replay-hit failed: message missing string 'content'")
    return content


def check_replay(client: httpx.Client, admin_token: str) -> None:
    """Check health, replay hit and miss, and authenticated counters."""
    health_resp = _request(client, "health", "GET", HEALTH_PATH)
    if health_resp.status_code != 200:
        raise RuntimeError(
            f"health failed: expected HTTP 200, got {health_resp.status_code} "
            f"({_bounded_text(health_resp)})"
        )
    health_data = _parse_json_object(health_resp, "health")
    status = health_data.get("status")
    if status != "ok":
        raise RuntimeError(f"health failed: expected status 'ok', got {status!r}")

    hit_payload: dict[str, Any] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
    }
    hit_resp = _request(client, "replay-hit", "POST", CHAT_PATH, json=hit_payload)
    if hit_resp.status_code != 200:
        raise RuntimeError(
            f"replay-hit failed: expected HTTP 200, got {hit_resp.status_code} "
            f"({_bounded_text(hit_resp)})"
        )
    hit_data = _parse_json_object(hit_resp, "replay-hit")
    reply = _extract_chat_reply(hit_data)
    if reply != REPLY:
        raise RuntimeError(f"replay-hit failed: expected reply {REPLY!r}, got {reply!r}")

    miss_payload: dict[str, Any] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": MISS_PROMPT}],
    }
    miss_resp = _request(client, "replay-miss", "POST", CHAT_PATH, json=miss_payload)
    if miss_resp.status_code != 404:
        raise RuntimeError(
            f"replay-miss failed: expected HTTP 404, got {miss_resp.status_code} "
            f"({_bounded_text(miss_resp)})"
        )

    unauthenticated_stats = _request(client, "admin-stats", "GET", STATS_PATH)
    if unauthenticated_stats.status_code != 401:
        raise RuntimeError(
            "admin-stats failed: expected HTTP 401 without a token, "
            f"got {unauthenticated_stats.status_code}"
        )

    stats_resp = _request(
        client,
        "admin-stats",
        "GET",
        STATS_PATH,
        headers={"X-Tape-Admin-Token": admin_token},
    )
    if stats_resp.status_code != 200:
        raise RuntimeError(
            f"admin-stats failed: expected HTTP 200, got {stats_resp.status_code} "
            f"({_bounded_text(stats_resp)})"
        )
    stats_data = _parse_json_object(stats_resp, "admin-stats")
    actual_stats = {key: stats_data.get(key) for key in EXPECTED_STATS}
    if actual_stats != EXPECTED_STATS:
        raise RuntimeError(f"stats-counters failed: expected {EXPECTED_STATS}, got {actual_stats}")


def main() -> None:
    """Build a synthetic cassette, run a local replay server, and verify replay behavior."""
    admin_token = secrets.token_urlsafe(32)
    with TemporaryDirectory() as directory:
        cassette_path = Path(directory) / "offline_replay_smoke.tape.json"
        CassetteBuilder(cassette_path).add_openai_chat(PROMPT, reply=REPLY, model=MODEL).save()
        with (
            TapeReplayServer(
                cassette_path,
                host="127.0.0.1",
                port=0,
                admin_token=admin_token,
            ) as server,
            httpx.Client(
                base_url=server.url,
                timeout=REQUEST_TIMEOUT_SECONDS,
                trust_env=False,
            ) as client,
        ):
            check_replay(client, admin_token)
    print("Offline replay smoke check passed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Offline replay smoke check failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
