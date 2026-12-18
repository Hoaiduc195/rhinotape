"""Regression tests for Phase 6: proxy server, UI, WebSocket, and MCP hardening."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import socket
import sys
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    CorruptCassetteError,
    Interaction,
    MCPStdioProxy,
    RecordedRequest,
    RecordedResponse,
    TapeMode,
    TapeReplayServer,
    WSCassette,
    WSFrame,
    fail_mcp_tool,
    match_mcp_jsonrpc,
    rewrite_mcp_interaction_id,
    summarize_ws_realtime,
    ws_tape,
)


def _raw_http_exchange(host: str, port: int, raw_request: bytes) -> bytes:
    with socket.create_connection((host, port), timeout=5.0) as sock:
        sock.sendall(raw_request)
        sock.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
        return b"".join(chunks)


def test_server_redirect_ssrf_smuggling_headers_and_observability(tmp_path: Path) -> None:
    tape_path = tmp_path / "srv.tape.json"
    CassetteBuilder(tape_path).add_openai_chat("hi", reply="hello", model="gpt-4o-mini").save()

    redirected_to_evil = False

    def _upstream(req: httpx.Request) -> httpx.Response:
        nonlocal redirected_to_evil
        if req.url.host == "169.254.169.254":
            redirected_to_evil = True
            return httpx.Response(200, text="AWS_CREDS")
        if req.url.path == "/v1/redirect":
            return httpx.Response(
                302,
                headers={"Location": "http://169.254.169.254/latest/meta-data"},
            )
        if req.url.path == "/v1/ndjson":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/x-ndjson"},
                content=b'{"n":1}\n{"n":2}\n{"n":3}\n',
            )
        return httpx.Response(
            200,
            headers={
                "Content-Type": "application/json",
                "Connection": "x-custom-hop",
                "X-Custom-Hop": "should-be-stripped",
                "X-Keep": "ok",
            },
            json={"forwarded_hop": req.headers.get("x-req-hop")},
        )

    rec_path = tmp_path / "rec.tape.json"
    with TapeReplayServer(
        rec_path,
        mode=TapeMode.RECORD,
        cassette_dir=tmp_path,
        upstream_url="https://api.openai.com",
        upstream_transport=httpx.MockTransport(_upstream),
        allow_header_upstream=True,
        allowed_upstream_hosts=("api.openai.com",),
        admin_token="tok-123",
        enable_cors=True,
        enable_ui=True,
        require_auth_for_tape_header=True,
    ) as srv:
        # 1. Default follow_redirects=False does NOT follow 302 into internal metadata IP
        r302 = httpx.get(f"{srv.url}/v1/redirect", follow_redirects=False)
        assert r302.status_code == 302
        assert redirected_to_evil is False

        # 2. Hop-by-hop Connection-nominated headers stripped on request & response
        r_hop = httpx.get(
            f"{srv.url}/v1/echo",
            headers={"Connection": "x-req-hop", "X-Req-Hop": "secret-hop"},
        )
        assert r_hop.status_code == 200
        assert r_hop.json()["forwarded_hop"] is None
        assert "x-custom-hop" not in {k.lower() for k in r_hop.headers}
        assert r_hop.headers.get("x-keep") == "ok"

        # 3. /__tape__/health redacts full filesystem path when unauthenticated
        h_unauth = httpx.get(f"{srv.url}/__tape__/health")
        assert h_unauth.status_code == 200
        assert h_unauth.json()["active_cassette"] == "rec.tape.json"
        assert "access-control-allow-origin" not in {k.lower() for k in h_unauth.headers}

        h_auth = httpx.get(
            f"{srv.url}/__tape__/health", headers={"Authorization": "Bearer tok-123"}
        )
        assert h_auth.json()["active_cassette"] == str(rec_path.resolve())

        # 4. /__tape__/ready and /__tape__/metrics
        ready = httpx.get(f"{srv.url}/__tape__/ready")
        assert ready.status_code == 200
        assert ready.json()["ready"] is True

        assert httpx.get(f"{srv.url}/__tape__/metrics").status_code == 401
        metrics = httpx.get(
            f"{srv.url}/__tape__/metrics", headers={"Authorization": "Bearer tok-123"}
        )
        assert metrics.status_code == 200
        assert "rhinotape_server_requests_recorded_total" in metrics.text
        assert "text/plain" in metrics.headers["content-type"]

        # 5. /__tape__/ui serves static auth shell even when admin_token is set
        ui = httpx.get(f"{srv.url}/__tape__/ui")
        assert ui.status_code == 200
        assert 'data-requires-auth="1"' in ui.text

        # 6. require_auth_for_tape_header=True protects X-Tape-Name
        assert httpx.get(f"{srv.url}/v1/echo", headers={"X-Tape-Name": "srv"}).status_code == 401

        # 7. Malformed X-Tape-Upstream (bad port / userinfo / query) rejected with 403
        for bad_up in (
            "https://api.openai.com:99999",
            "https://user:pass@api.openai.com",
            "https://api.openai.com?x=1",
            "https://api.openai.com#frag",
        ):
            r_bad = httpx.get(f"{srv.url}/v1/echo", headers={"X-Tape-Upstream": bad_up})
            assert r_bad.status_code == 403

        # 8. Dot-segment path normalization catches /foo/../__tape__/stats
        r_dot = _raw_http_exchange(
            "127.0.0.1",
            srv.port,
            b"GET /foo/../__tape__/stats HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        )
        assert b"401" in r_dot.splitlines()[0]

        # 9. HTTP request smuggling defenses (CL+TE, conflicting CL, bad TE, truncated body)
        smuggle_payloads = [
            (
                b"POST /v1/echo HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
            ),
            (
                b"POST /v1/echo HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Length: 4\r\nContent-Length: 5\r\n\r\n1234"
            ),
            (
                b"POST /v1/echo HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Transfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n"
            ),
            (b"POST /v1/echo HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 10\r\n\r\nshort"),
        ]
        for raw_req in smuggle_payloads:
            resp_raw = _raw_http_exchange("127.0.0.1", srv.port, raw_req)
            assert b"400" in resp_raw.splitlines()[0]

        # 10. NDJSON truncation splits on single newline
        assert (
            httpx.post(
                f"{srv.url}/__tape__/chaos",
                headers={"Authorization": "Bearer tok-123"},
                json={"enabled": True, "truncate_stream_chunks": 1},
            ).status_code
            == 200
        )
        r_nd = httpx.get(f"{srv.url}/v1/ndjson")
        assert r_nd.text.strip() == '{"n":1}'


def test_websocket_hardening_symmetric_redaction_json_string_and_guards(tmp_path: Path) -> None:
    # Reject non-finite delay_ms, gzip bombs, invalid base64 binary
    bad_json = json.dumps(
        {
            "ws_schema_version": 1,
            "frames": [{"direction": "recv", "opcode": "text", "payload": "hi", "delay_ms": 1e999}],
        }
    )
    with pytest.raises(CorruptCassetteError):
        WSCassette.from_json(bad_json)

    bad_b64_cass = WSCassette(
        path=tmp_path / "b64.ws.tape.json",
        frames=[WSFrame(direction="recv", opcode="binary", payload="!!!not-base64!!!")],
    )
    bad_b64_cass.save()

    async def _check_b64() -> None:
        async with ws_tape(tmp_path / "b64.ws.tape.json", mode="replay") as ws:
            with pytest.raises(CorruptCassetteError):
                await ws.recv()

    asyncio.run(_check_b64())

    # Gzip decompression cap check (oversized bomb rejected cleanly)
    bomb_path = tmp_path / "bomb.ws.tape.json.gz"
    bomb_path.write_bytes(gzip.compress(b"not-valid-utf8-\xff\xfe"))
    with pytest.raises(CorruptCassetteError):
        WSCassette.load(bomb_path)

    # Symmetric nested secret redaction + JSON string round-trip + ConnectionClosedOK handling
    class ConnectionClosedOK(Exception):
        pass

    class _FakeWS:
        def __init__(self) -> None:
            self.recvs = [
                '"quoted-json-string"',
                '{"type":"response.done","response":{"usage":{"input_tokens":"bad","output_tokens":true}}}',
            ]

        async def send(self, data: str | bytes) -> None:
            del data

        async def recv(self) -> str | bytes:
            if not self.recvs:
                raise ConnectionClosedOK("normal close")
            return self.recvs.pop(0)

        async def close(self) -> None:
            pass

    ws_path = tmp_path / "sym.ws.tape.json"

    async def _roundtrip() -> None:
        async with ws_tape(
            ws_path,
            url="wss://api.openai.com/v1/realtime",
            mode="record",
            connect=lambda _u: _FakeWS(),
        ) as rec:
            await rec.send_json({"nested": {"authorization": "Bearer live-secret-1"}})
            got = [m async for m in rec]
            assert got[0] == '"quoted-json-string"'

        # Verify nested secret was redacted on disk
        assert "live-secret-1" not in ws_path.read_text(encoding="utf-8")

        # Replay with DIFFERENT nested secret still matches due to symmetric sanitization!
        async with ws_tape(ws_path, mode="replay") as rep:
            await rep.send_json({"nested": {"authorization": "Bearer different-secret-2"}})
            assert await rep.recv() == '"quoted-json-string"'

    asyncio.run(_roundtrip())

    # summarize_ws_realtime tolerates malformed usage fields without crashing
    loaded = WSCassette.load(ws_path)
    summary = summarize_ws_realtime(loaded.url, loaded.frames)
    assert summary.usage.input_tokens == 0
    assert summary.usage.output_tokens == 0


def test_mcp_hardening_unsolicited_notifications_batches_and_new_episodes_init(
    tmp_path: Path,
) -> None:
    # 1. Request vs notification distinction when ignore_rpc_id=True
    matcher = match_mcp_jsonrpc(ignore_rpc_id=True)
    req_with_id = RecordedRequest(
        method="POST",
        url="mcp://stdio/ping",
        headers={},
        body={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        fingerprint="a",
    )
    notif_no_id = RecordedRequest(
        method="POST",
        url="mcp://stdio/ping",
        headers={},
        body={"jsonrpc": "2.0", "method": "ping"},
        fingerprint="b",
    )
    assert matcher(req_with_id, notif_no_id) is False

    # 2. Multi-event SSE chunk ID rewriting
    sse_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://mcp.local/rpc",
            headers={},
            body={"jsonrpc": "2.0", "id": 1, "method": "tools/call"},
            fingerprint="f",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            body_encoding="stream",
            stream_chunks=(
                'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
                'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n\n',
            ),
        ),
    )
    rewritten = rewrite_mcp_interaction_id(sse_inter, 42)
    assert rewritten.response.stream_chunks is not None
    assert '"id": 42' in rewritten.response.stream_chunks[0]

    # 3. fail_mcp_tool supports JSON-RPC batches
    batch_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="mcp://stdio/batch",
            headers={},
            body=[
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "keep"}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "boom"}},
            ],
            fingerprint="b",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body=[
                {"jsonrpc": "2.0", "id": 1, "result": {"ok": 1}},
                {"jsonrpc": "2.0", "id": 2, "result": {"ok": 2}},
            ],
            body_encoding="json",
        ),
    )
    hook = fail_mcp_tool("boom", code=-32005, message="broken")
    failed_batch = hook(batch_inter, 0)
    assert failed_batch is not None
    assert failed_batch.response.body[0]["result"] == {"ok": 1}
    assert failed_batch.response.body[1]["error"]["code"] == -32005

    # 4. MCPStdioProxy handles unsolicited server notifications, notification batches,
    #    malformed stdin JSON (-32700), and NEW_EPISODES initialize handshake replay
    server_script = tmp_path / "mock_mcp_srv.py"
    server_script.write_text(
        "import json, sys\n"
        "initialized = False\n"
        "for line in sys.stdin:\n"
        "    line = line.strip()\n"
        "    if not line:\n"
        "        continue\n"
        "    msg = json.loads(line)\n"
        "    if isinstance(msg, list):\n"
        "        if all('id' not in x for x in msg):\n"
        "            continue\n"
        "    elif 'id' not in msg or ('method' not in msg):\n"
        "        continue\n"
        "    m = msg.get('method')\n"
        "    if m == 'initialize':\n"
        "        initialized = True\n"
        "        reply = {'jsonrpc': '2.0', 'id': msg['id'], 'result': {'ok': True}}\n"
        "        print(json.dumps(reply), flush=True)\n"
        "    elif m == 'tools/call':\n"
        "        # Emit unsolicited notification BEFORE actual reply!\n"
        "        notif = {'jsonrpc':'2.0','method':'notifications/progress','params':{'p':1}}\n"
        "        print(json.dumps(notif), flush=True)\n"
        "        res = {'jsonrpc':'2.0','id':msg['id'],'result':{'initialized':initialized}}\n"
        "        print(json.dumps(res), flush=True)\n",
        encoding="utf-8",
    )

    tape_path = tmp_path / "mcp_notify.tape.json"
    stdin_buf = io.StringIO(
        "\ufeff"
        + json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        + "\n"
        + json.dumps([{"jsonrpc": "2.0", "method": "notifications/batch_only"}])
        + "\n"
        + "not-valid-json\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "t1"}})
        + "\n"
    )
    stdout_buf = io.StringIO()
    proxy = MCPStdioProxy(
        tape_path,
        command=[sys.executable, str(server_script)],
        mode="record",
        response_timeout=5.0,
    )
    assert proxy.run_stdio(stdin=stdin_buf, stdout=stdout_buf) == 0
    out_lines = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
    # 0: initialize reply; 1: -32700 parse error; 2: notification; 3: tools/call reply
    assert out_lines[0]["id"] == 1
    assert out_lines[1]["error"]["code"] == -32700
    assert out_lines[2]["method"] == "notifications/progress"
    assert out_lines[3]["id"] == 2
    assert out_lines[3]["result"]["initialized"] is True

    # 5. NEW_EPISODES replays initialize handshake onto lazily spawned child
    with MCPStdioProxy(
        tape_path,
        command=[sys.executable, str(server_script)],
        mode="new_episodes",
        response_timeout=5.0,
    ) as ep_proxy:
        r_init = ep_proxy.handle_line(
            json.dumps({"jsonrpc": "2.0", "id": 10, "method": "initialize"})
        )
        assert r_init is not None and json.loads(r_init)["id"] == 10
        assert (
            ep_proxy.handle_line(
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
            )
            is None
        )
        # Brand new tool call triggers lazy spawn -> child MUST have received initialize handshake!
        r_new = ep_proxy.handle_line(
            json.dumps(
                {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "t2"}}
            )
        )
        assert r_new is not None
        assert json.loads(r_new)["result"]["initialized"] is True
