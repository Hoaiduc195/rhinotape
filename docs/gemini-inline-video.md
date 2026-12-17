# Replay an inline Gemini video offline

Run the [executable example](../tests/test_gemini_inline_video.py) from the repository root.

```sh
uv run pytest -q tests/test_gemini_inline_video.py
```

The test embeds a single black VP8 frame in a WebM container. It sends the base64 bytes in a Gemini `generateContent` request using both `inlineData.mimeType` and `inline_data.mime_type`. An HTTPX mock supplies the recorded answer. The test loads the saved request and checks that `rhinotape media <cassette> --json` reports the original MIME type, decoded byte count and SHA-256 digest.

Each replay uses a transport that fails if called. The original request replays successfully. In a fresh session, changing one byte of the video produces an `UnmatchedRequestError` when matching on method, URL and body.

This example covers inline request bodies only. It requires no credentials, file uploads, external media references, video decoder or live provider.
