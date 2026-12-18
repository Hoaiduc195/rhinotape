"""Tests for Wave 30 multimodal attachment inspector & inline base64 compactor."""

from __future__ import annotations

import base64
import json
import struct
import zlib
from pathlib import Path

import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    MediaAuditReport,
    audit_media,
    compact_inline_media,
    parse_image_dimensions,
)
from rhinotape.cli import main as cli_main
from rhinotape.multimodal import MINIMAL_1X1_PNG_B64


def _make_png(width: int, height: int, pad_bytes: int = 0) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + (b"\x7f\x00\x00\xff" * width) for _ in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw_rows))
    )
    if pad_bytes > 0:
        png += _chunk(b"tEXt", b"Comment\x00" + (b"x" * pad_bytes))
    return png + _chunk(b"IEND", b"")


def test_parse_image_dimensions_png_gif_and_jpeg() -> None:
    png_bytes = _make_png(320, 240)
    assert parse_image_dimensions(png_bytes) == (320, 240)

    gif_hdr = b"GIF89a" + struct.pack("<HH", 640, 480) + b"\x00\x00\x00"
    assert parse_image_dimensions(gif_hdr) == (640, 480)

    # Minimal JPEG SOI + SOF0 marker segment (height=120, width=200)
    sof0_payload = struct.pack(">BHHB", 8, 120, 200, 3) + (b"\x01\x11\x00" * 3)
    jpg_bytes = (
        b"\xff\xd8\xff\xc0" + struct.pack(">H", len(sof0_payload) + 2) + sof0_payload + b"\xff\xd9"
    )
    assert parse_image_dimensions(jpg_bytes) == (200, 120)
    assert parse_image_dimensions(b"not an image") is None


def test_audit_and_compact_inline_media_across_providers_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    big_png = _make_png(64, 64, pad_bytes=2048)
    big_b64 = base64.b64encode(big_png).decode("ascii")
    oai_uri = f"data:image/png;base64,{big_b64}"

    cas_path = tmp_path / "vision.tape.json"
    cas = (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect"},
                        {"type": "image_url", "image_url": {"url": oai_uri}},
                    ],
                }
            ],
            reply="Looks crisp.",
        )
        .add_anthropic_message(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": big_b64,
                            },
                        }
                    ],
                }
            ],
            reply="Anthropic vision ok.",
        )
        .build()
    )
    cas.save()

    rep = audit_media(cas_path)
    assert isinstance(rep, MediaAuditReport)
    assert rep.total_attachments == 2
    assert rep.total_media_bytes == 2 * len(big_png)
    assert all(a.dimensions == (64, 64) for a in rep.attachments)

    compacted, saved = compact_inline_media(cas, min_bytes=1024, rehash=True)
    assert saved > 3000
    assert compacted.interactions[0].request.fingerprint != cas.interactions[0].request.fingerprint
    assert len(compacted.metadata["compacted_media"]) == 2

    re_audit = audit_media(compacted)
    assert re_audit.total_attachments == 2
    assert all(a.dimensions == (1, 1) for a in re_audit.attachments)

    out_path = tmp_path / "vision_compact.tape.json"
    rc = cli_main(["media", str(cas_path), "--compact", "-o", str(out_path), "--json"])
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["bytes_saved"] == saved
    assert Cassette.load(out_path).metadata["compacted_media"]


def test_compact_inline_media_multiturn_cow_preserves_source_cassette_isolation(
    tmp_path: Path,
) -> None:
    big_png = _make_png(32, 32, pad_bytes=2048)
    big_b64 = base64.b64encode(big_png).decode("ascii")
    oai_uri = f"data:image/png;base64,{big_b64}"
    msg0 = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Inspect"},
            {"type": "image_url", "image_url": {"url": oai_uri, "detail": "high"}},
        ],
    }
    cas = (
        CassetteBuilder(tmp_path / "mt_vision.tape.json")
        .add_openai_chat([msg0], reply="Turn 0")
        .add_openai_chat(
            [msg0, {"role": "assistant", "content": "Turn 0"}, {"role": "user", "content": "Next"}],
            reply="Turn 1",
        )
        .build()
    )
    compacted, saved = compact_inline_media(cas, min_bytes=1024, rehash=True)
    assert saved > 3000
    for inter in cas.interactions:
        iu = inter.request.body["messages"][0]["content"][1]["image_url"]
        assert iu["url"] == oai_uri
        assert iu["detail"] == "high"
    for inter in compacted.interactions:
        iu = inter.request.body["messages"][0]["content"][1]["image_url"]
        assert iu["url"] != oai_uri
        assert iu["detail"] == "high"


def test_compact_inline_media_preserves_non_image_payloads_byte_for_byte(tmp_path: Path) -> None:
    big_png = _make_png(32, 32, pad_bytes=2048)
    png_b64 = base64.b64encode(big_png).decode("ascii")
    audio_b64 = base64.b64encode(b"ID3" + b"\x00" * 2048).decode("ascii")
    pdf_b64 = base64.b64encode(b"%PDF-1.4\n" + b"0" * 2048).decode("ascii")
    video_b64 = base64.b64encode(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 2048).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "mp3"}},
        {
            "type": "document",
            "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64},
        },
        {"inlineData": {"mimeType": "video/mp4", "data": video_b64}},
    ]
    cas = (
        CassetteBuilder(tmp_path / "mixed_media.tape.json")
        .add_openai_chat([{"role": "user", "content": content}], reply="Mixed")
        .build()
    )

    compacted, saved = compact_inline_media(cas, min_bytes=1024, rehash=True)
    out = compacted.interactions[0].request.body["messages"][0]["content"]
    assert out[1:] == content[1:], "non-image payload was not preserved byte-for-byte"
    assert out[0]["image_url"]["url"].startswith("data:image/png;base64,")
    stub_len = len(base64.b64decode(MINIMAL_1X1_PNG_B64))
    assert saved == len(big_png) - stub_len
    assert [r["kind"] for r in compacted.metadata["compacted_media"]] == ["openai_image_url"]


def test_compact_inline_media_all_provider_formats_and_json_dump_memo(tmp_path: Path) -> None:
    from rhinotape.sqlite_store import _body_to_text, _JsonDumpMemo

    big_png = _make_png(16, 16, pad_bytes=1500)
    big_b64 = base64.b64encode(big_png).decode("ascii")
    oai_uri = f"data:image/png;base64,{big_b64}"

    cas = (
        CassetteBuilder(tmp_path / "all_media.tape.json")
        .add_openai_chat(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": oai_uri},
                        {"type": "image_url", "image_url": "data:image/png;base64,!!!bad!!!"},
                        {"type": "image_url", "image_url": "data:image/png;base64,!!!bad!!!"},
                        {
                            "type": "input_audio",
                            "input_audio": {"data": big_b64, "format": "mp3"},
                        },
                        {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": big_b64,
                        },
                        {"inlineData": {"mimeType": "image/jpeg", "data": big_b64}},
                        {"inline_data": {"mime_type": "image/webp", "data": big_b64}},
                    ],
                }
            ],
            reply="All formats",
        )
        .build()
    )
    rep = audit_media(cas)
    assert rep.total_attachments == 5

    compacted_no_rehash, saved = compact_inline_media(cas, min_bytes=512, rehash=False)
    assert saved > 4000
    assert (
        compacted_no_rehash.interactions[0].request.fingerprint
        == cas.interactions[0].request.fingerprint
    )

    memo = _JsonDumpMemo()
    assert memo.dump(None) == ""
    assert memo.dump("plain") == "plain"
    assert memo.dump({}) == "{}"
    assert memo.dump({"messages": [], "tools": []}) == '{"messages": [], "tools": []}'
    t1 = [{"name": "a"}]
    b1 = {"messages": [{"role": "user", "content": "1"}], "tools": t1}
    b2 = {
        "messages": [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"}],
        "tools": [{"name": "a"}],
    }
    assert memo.dump(b1) == json.dumps(b1, ensure_ascii=False)
    assert memo.dump(b2) == json.dumps(b2, ensure_ascii=False)
    assert "object" in _body_to_text({"bad": object()}, memo)


@pytest.mark.parametrize("case", ["audio", "small", "mixed"])
def test_media_cli_reports_only_new_image_replacements(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    big = _make_png(16, 16, pad_bytes=2048)
    small = _make_png(1, 1)

    def image(data: bytes) -> dict[str, object]:
        return {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()},
        }

    audio = {
        "type": "input_audio",
        "input_audio": {"data": base64.b64encode(b"ID3" + b"x" * 2048).decode(), "format": "mp3"},
    }
    content = {
        "audio": [audio],
        "small": [image(small)],
        "mixed": [image(big), image(small), audio],
    }[case]
    path, output, second = [tmp_path / f"{name}.tape.json" for name in ("input", "out", "second")]
    source = (
        CassetteBuilder(path)
        .add_openai_chat([{"role": "user", "content": content}], reply="synthetic")
        .build()
    )
    source.save()
    expected_count = int(case == "mixed")
    expected_saved = len(big) - len(base64.b64decode(MINIMAL_1X1_PNG_B64)) if expected_count else 0

    assert cli_main(["media", str(path), "--compact", "-o", str(output), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["total_attachments"] == len(content)
    assert result["compacted_attachments"] == expected_count
    assert result["bytes_saved"] == expected_saved
    saved = Cassette.load(output)
    saved_content = saved.interactions[0].request.body["messages"][0]["content"]
    expected_content = (
        [image(base64.b64decode(MINIMAL_1X1_PNG_B64)), *content[1:]] if expected_count else content
    )
    assert saved_content == expected_content
    assert len(saved.metadata.get("compacted_media", [])) == expected_count

    assert cli_main(["media", str(output), "--compact", "-o", str(second), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["total_attachments"] == len(content)
    assert result["compacted_attachments"] == result["bytes_saved"] == 0
    repeated = Cassette.load(second)
    assert repeated.metadata == saved.metadata
    assert repeated.interactions == saved.interactions

    assert cli_main(["media", str(path), "--compact", "-o", str(output)]) == 0
    assert f"Compacted {expected_count} attachment(s)" in capsys.readouterr().out


def test_media_compact_help_is_image_only(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["media", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "image payloads" in help_text
    assert "non-image" in help_text


@pytest.mark.parametrize("as_json", [True, False])
@pytest.mark.parametrize("with_large", [False, True])
def test_low_threshold_skips_existing_stubs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], as_json: bool, with_large: bool
) -> None:
    path, first, second = [tmp_path / f"{name}.tape.json" for name in ("in", "one", "two")]
    stub = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + MINIMAL_1X1_PNG_B64},
    }
    content = [stub]
    large = _make_png(16, 16, pad_bytes=2048)
    if with_large:
        url = "data:image/png;base64," + base64.b64encode(large).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    source = (
        CassetteBuilder(path)
        .add_openai_chat([{"role": "user", "content": content}], reply="offline")
        .build()
    )
    source.save()

    def compact(src: Path, dst: Path, count: int, saved: int) -> Cassette:
        args = ["media", str(src), "--compact", "--min-bytes", "1", "-o", str(dst)]
        assert cli_main(args + (["--json"] if as_json else [])) == 0
        out = capsys.readouterr().out
        if as_json:
            report = json.loads(out)
            assert report["compacted_attachments"] == count
            assert report["bytes_saved"] == saved
        else:
            assert f"Compacted {count} attachment(s), saved {saved} byte(s)" in out
        return Cassette.load(dst)

    saved = len(large) - len(base64.b64decode(MINIMAL_1X1_PNG_B64)) if with_large else 0
    once = compact(path, first, int(with_large), saved)
    assert len(once.metadata.get("compacted_media", [])) == int(with_large)
    assert once.interactions[0].request.body["messages"][0]["content"] == [stub] * len(content)
    twice = compact(first, second, 0, 0)
    assert twice.metadata == once.metadata
    assert twice.interactions == once.interactions
