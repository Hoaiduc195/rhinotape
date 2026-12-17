"""Offline Gemini inline video round trip. See docs/gemini-inline-video.md."""

import base64
import hashlib
import json
from pathlib import Path

import httpx
import pytest

from rhinotape import Cassette, TapeMode, UnmatchedRequestError, tape
from rhinotape.cli import main as cli_main

# One synthetic black 16x16 VP8 frame. No video decoder is needed to run the test.
_VIDEO = base64.b64decode(
    "GkXfo59ChoEBQveBAULygQRC84EIQoKEd2VibUKHgQJChYECGFOAZwEAAAAAAAGrEU2bdLpNu4tTq4QV"
    "SalmU6yBoU27i1OrhBZUrmtTrIHGTbuMU6uEElTDZ1OsggETTbuMU6uEHFO7a1OsggGV7AEAAAAAAABZ"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAVSalmoCrXsYMPQkBNgIRMYXZmV0GETGF2ZkSJiECP"
    "QAAAAAAAFlSua8iuAQAAAAAAAD/XgQFzxYgAAAAAAAAAAZyBACK1nIN1bmSIgQCGhVZfVlA4g4EBI+OD"
    "hDuaygDgkLCBELqBEJqBAlWwhFW5gQESVMNn0HNzzWPAi2PFiAAAAAAAAAABZ8iYRaOHRU5DT0RFUkSH"
    "i0xhdmMgbGlidnB4Z8ihRaOIRFVSQVRJT05Eh5MwMDowMDowMS4wMDAwMDAwMDAAH0O2dajngQCjo4EA"
    "AIAQAgCdASoQABAAAEcIhYWImYSIAgIADA1gAP7/q1CAHFO7a5G7j7OBALeK94EB8YIBaPCBAw=="
)
_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"


@pytest.mark.parametrize(
    ("inline", "mime"), [("inlineData", "mimeType"), ("inline_data", "mime_type")]
)
def test_gemini_inline_video(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], inline: str, mime: str
) -> None:
    path = tmp_path / "video.tape.json"
    part = {mime: "video/webm", "data": base64.b64encode(_VIDEO).decode("ascii")}
    payload = {"contents": [{"role": "user", "parts": [{inline: part}]}]}
    response = {"candidates": [{"content": {"parts": [{"text": "Black frame"}]}}]}

    def record(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == payload
        return httpx.Response(200, json=response)

    def offline(request: httpx.Request) -> httpx.Response:
        pytest.fail("Replay reached the transport")

    with tape(path, mode=TapeMode.RECORD):
        with httpx.Client(transport=httpx.MockTransport(record)) as client:
            assert client.post(_URL, json=payload).json() == response

    saved = Cassette.load(path).interactions[0].request.body["contents"][0]["parts"][0][inline]
    assert saved[mime] == "video/webm"
    assert base64.b64decode(saved["data"], validate=True) == _VIDEO
    assert cli_main(["media", str(path), "--json"]) == 0
    (attachment,) = json.loads(capsys.readouterr().out)["attachments"]
    assert attachment["mime_type"] == "video/webm"
    assert attachment["size_bytes"] == len(_VIDEO)
    assert attachment["sha256"] == hashlib.sha256(_VIDEO).hexdigest()

    with tape(path, mode=TapeMode.REPLAY, match_on=("method", "url", "body")):
        with httpx.Client(transport=httpx.MockTransport(offline)) as client:
            assert client.post(_URL, json=payload).json() == response

    # Use a fresh replay session so exhaustion cannot explain the miss.
    part["data"] = base64.b64encode(_VIDEO[:-1] + bytes([_VIDEO[-1] ^ 1])).decode("ascii")
    with tape(path, mode=TapeMode.REPLAY, match_on=("method", "url", "body")):
        with httpx.Client(transport=httpx.MockTransport(offline)) as client:
            with pytest.raises(UnmatchedRequestError):
                client.post(_URL, json=payload)
