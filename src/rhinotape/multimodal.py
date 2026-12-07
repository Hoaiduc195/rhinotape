"""Multimodal image/audio attachment inspector and inline base64 cassette compactor."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, _CanonicalJsonMemo
from rhinotape.models import Interaction, RecordedRequest
from rhinotape.scrubbing import fingerprint_request

__all__ = [
    "MINIMAL_1X1_PNG_B64",
    "MediaAttachment",
    "MediaAuditReport",
    "audit_media",
    "compact_inline_media",
    "parse_image_dimensions",
]


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


_MINIMAL_1X1_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n"
    + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
    + _png_chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00\x00"))
    + _png_chunk(b"IEND", b"")
)
MINIMAL_1X1_PNG_B64: str = base64.b64encode(_MINIMAL_1X1_PNG_BYTES).decode("ascii")
_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,([A-Za-z0-9+/=\s]+)$", re.IGNORECASE)
_JPEG_SOF_MARKERS = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)


@dataclass(frozen=True)
class MediaAttachment:
    """Metadata describing a single base64 media attachment found in a request."""

    turn_index: int
    kind: str
    mime_type: str
    size_bytes: int
    sha256: str
    dimensions: tuple[int, int] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "kind": self.kind,
            "mime_type": self.mime_type,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "dimensions": list(self.dimensions) if self.dimensions is not None else None,
        }


@dataclass(frozen=True)
class MediaAuditReport:
    """Summary of embedded base64 images and audio payloads across a cassette."""

    path: str
    total_attachments: int
    total_media_bytes: int
    attachments: tuple[MediaAttachment, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "total_attachments": self.total_attachments,
            "total_media_bytes": self.total_media_bytes,
            "attachments": [a.to_dict() for a in self.attachments],
        }


def parse_image_dimensions(raw: bytes) -> tuple[int, int] | None:
    """Parse `(width, height)` from PNG, GIF, or JPEG image headers without third-party libs."""
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        w, h = struct.unpack(">II", raw[16:24])
        return (w, h) if w > 0 and h > 0 else None

    if len(raw) >= 10 and raw[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", raw[6:10])
        return (w, h) if w > 0 and h > 0 else None

    if len(raw) >= 4 and raw[:2] == b"\xff\xd8":
        pos = 2
        n = len(raw)
        while pos < n:
            while pos < n and raw[pos] == 0xFF:
                pos += 1
            if pos >= n:
                break
            marker = raw[pos]
            pos += 1
            if marker in (0xD8, 0xD9, 0xDA) or (0xD0 <= marker <= 0xD7) or marker == 0x01:
                if marker in (0xD9, 0xDA):
                    break
                continue
            if marker in _JPEG_SOF_MARKERS:
                if pos + 7 <= n:
                    h, w = struct.unpack(">HH", raw[pos + 3 : pos + 7])
                    return (w, h) if w > 0 and h > 0 else None
                break
            if pos + 2 > n:
                break
            seg_len = struct.unpack(">H", raw[pos : pos + 2])[0]
            if seg_len < 2:
                break
            pos += seg_len

    return None


def _decode_b64_safe(b64_text: str) -> bytes | None:
    try:
        cleaned = "".join(b64_text.split())
        if not cleaned:
            return b""
        return base64.b64decode(cleaned, validate=True)
    except Exception:
        return None


_MediaMeta = tuple[int, str, tuple[int, int] | None]
_NEW_PNG_DATA_URI = f"data:image/png;base64,{MINIMAL_1X1_PNG_B64}"


def _inspect_b64_cached(
    b64_text: str,
    *,
    need_dims: bool,
    b64_memo: dict[str, _MediaMeta | None],
) -> _MediaMeta | None:
    if b64_text in b64_memo:
        return b64_memo[b64_text]
    raw_bytes = _decode_b64_safe(b64_text)
    if raw_bytes is None:
        b64_memo[b64_text] = None
        return None
    digest = hashlib.sha256(raw_bytes).hexdigest()
    dims = parse_image_dimensions(raw_bytes)
    entry: _MediaMeta = (len(raw_bytes), digest, dims)
    b64_memo[b64_text] = entry
    return entry


def _scan_or_compact_node(
    node: Any,
    *,
    turn_index: int,
    attachments: list[MediaAttachment],
    min_bytes: int | None,
    compacted_records: list[dict[str, Any]],
    b64_memo: dict[str, _MediaMeta | None] | None = None,
) -> int:
    """Recursively inspect (and optionally compact) base64 media payloads; return bytes saved."""
    memo = b64_memo if b64_memo is not None else {}
    saved = 0
    if isinstance(node, list):
        for item in node:
            saved += _scan_or_compact_node(
                item,
                turn_index=turn_index,
                attachments=attachments,
                min_bytes=min_bytes,
                compacted_records=compacted_records,
                b64_memo=memo,
            )
        return saved

    if not isinstance(node, dict):
        return 0

    # 1. OpenAI image_url (string or {"url": "data:...;base64,..."})
    if "image_url" in node:
        raw_iu = node["image_url"]
        url_str: str | None = (
            raw_iu
            if isinstance(raw_iu, str)
            else raw_iu.get("url")
            if isinstance(raw_iu, dict) and isinstance(raw_iu.get("url"), str)
            else None
        )
        if url_str and "base64," in url_str:
            m = _DATA_URI_RE.match(url_str.strip())
            if m:
                mime, b64_part = m.group(1).lower(), m.group(2)
                info = _inspect_b64_cached(b64_part, need_dims=True, b64_memo=memo)
                if info is not None:
                    size_bytes, digest, dims = info
                    attachments.append(
                        MediaAttachment(
                            turn_index=turn_index,
                            kind="openai_image_url",
                            mime_type=mime,
                            size_bytes=size_bytes,
                            sha256=digest,
                            dimensions=dims,
                        )
                    )
                    if min_bytes is not None and size_bytes >= min_bytes:
                        if isinstance(raw_iu, dict):
                            node["image_url"] = {**raw_iu, "url": _NEW_PNG_DATA_URI}
                        else:
                            node["image_url"] = _NEW_PNG_DATA_URI
                        saved += max(0, size_bytes - len(_MINIMAL_1X1_PNG_BYTES))
                        compacted_records.append(
                            {
                                "turn_index": turn_index,
                                "kind": "openai_image_url",
                                "orig_sha256": digest,
                                "orig_bytes": size_bytes,
                                "mime_type": mime,
                            }
                        )

    # 2. OpenAI input_audio
    if node.get("type") == "input_audio" and isinstance(node.get("input_audio"), dict):
        ia = node["input_audio"]
        b64_data = ia.get("data")
        if isinstance(b64_data, str):
            info = _inspect_b64_cached(b64_data, need_dims=False, b64_memo=memo)
            if info is not None:
                size_bytes, digest, _ = info
                fmt = str(ia.get("format") or "wav").lower()
                mime = f"audio/{fmt}"
                attachments.append(
                    MediaAttachment(
                        turn_index=turn_index,
                        kind="openai_input_audio",
                        mime_type=mime,
                        size_bytes=size_bytes,
                        sha256=digest,
                        dimensions=None,
                    )
                )
                if min_bytes is not None and size_bytes >= min_bytes:
                    node["input_audio"] = {**ia, "data": ""}
                    saved += size_bytes
                    compacted_records.append(
                        {
                            "turn_index": turn_index,
                            "kind": "openai_input_audio",
                            "orig_sha256": digest,
                            "orig_bytes": size_bytes,
                            "mime_type": mime,
                        }
                    )

    # 3. Anthropic base64 source block
    if node.get("type") == "base64" and isinstance(node.get("data"), str):
        info = _inspect_b64_cached(node["data"], need_dims=True, b64_memo=memo)
        if info is not None:
            size_bytes, digest, dims = info
            mime = str(node.get("media_type") or "application/octet-stream").lower()
            attachments.append(
                MediaAttachment(
                    turn_index=turn_index,
                    kind="anthropic_base64",
                    mime_type=mime,
                    size_bytes=size_bytes,
                    sha256=digest,
                    dimensions=dims,
                )
            )
            if min_bytes is not None and size_bytes >= min_bytes:
                node["data"] = MINIMAL_1X1_PNG_B64
                if mime.startswith("image/"):
                    node["media_type"] = "image/png"
                saved += max(0, size_bytes - len(_MINIMAL_1X1_PNG_BYTES))
                compacted_records.append(
                    {
                        "turn_index": turn_index,
                        "kind": "anthropic_base64",
                        "orig_sha256": digest,
                        "orig_bytes": size_bytes,
                        "mime_type": mime,
                    }
                )

    # 4. Gemini inlineData / inline_data
    for gd_key in ("inlineData", "inline_data"):
        if gd_key in node and isinstance(node[gd_key], dict):
            gd = node[gd_key]
            b64_data = gd.get("data")
            if isinstance(b64_data, str):
                info = _inspect_b64_cached(b64_data, need_dims=True, b64_memo=memo)
                if info is not None:
                    size_bytes, digest, dims = info
                    mime = str(
                        gd.get("mimeType") or gd.get("mime_type") or "application/octet-stream"
                    ).lower()
                    attachments.append(
                        MediaAttachment(
                            turn_index=turn_index,
                            kind="gemini_inline_data",
                            mime_type=mime,
                            size_bytes=size_bytes,
                            sha256=digest,
                            dimensions=dims,
                        )
                    )
                    if min_bytes is not None and size_bytes >= min_bytes:
                        new_gd = {**gd, "data": MINIMAL_1X1_PNG_B64}
                        if "mimeType" in new_gd and mime.startswith("image/"):
                            new_gd["mimeType"] = "image/png"
                        elif "mime_type" in new_gd and mime.startswith("image/"):
                            new_gd["mime_type"] = "image/png"
                        node[gd_key] = new_gd
                        saved += max(0, size_bytes - len(_MINIMAL_1X1_PNG_BYTES))
                        compacted_records.append(
                            {
                                "turn_index": turn_index,
                                "kind": "gemini_inline_data",
                                "orig_sha256": digest,
                                "orig_bytes": size_bytes,
                                "mime_type": mime,
                            }
                        )

    for v in node.values():
        if isinstance(v, (dict, list)):
            saved += _scan_or_compact_node(
                v,
                turn_index=turn_index,
                attachments=attachments,
                min_bytes=min_bytes,
                compacted_records=compacted_records,
                b64_memo=memo,
            )
    return saved


def audit_media(
    cassette_or_path: Cassette | str | Path,
    *,
    encryption_key: str | bytes | None = None,
) -> MediaAuditReport:
    """Inspect all inline base64 image/audio attachments across a cassette."""
    cas = (
        cassette_or_path
        if isinstance(cassette_or_path, Cassette)
        else Cassette.load(cassette_or_path, encryption_key=encryption_key)
    )
    attachments: list[MediaAttachment] = []
    b64_memo: dict[str, _MediaMeta | None] = {}
    for idx, inter in enumerate(cas.interactions):
        if inter.request.body_encoding in {"empty", "base64"}:
            continue
        _scan_or_compact_node(
            inter.request.body,
            turn_index=idx,
            attachments=attachments,
            min_bytes=None,
            compacted_records=[],
            b64_memo=b64_memo,
        )

    total_bytes = sum(a.size_bytes for a in attachments)
    return MediaAuditReport(
        path=str(cas.path),
        total_attachments=len(attachments),
        total_media_bytes=total_bytes,
        attachments=tuple(attachments),
    )


def _compact_node_cow(
    node: Any,
    *,
    turn_index: int,
    min_bytes: int,
    compacted_records: list[dict[str, Any]],
    b64_memo: dict[str, _MediaMeta | None],
) -> tuple[Any, int]:
    """Single-pass bottom-up copy-on-write inline media compactor."""
    if isinstance(node, list):
        out_list: list[Any] | None = None
        saved_total = 0
        for idx, item in enumerate(node):
            if not isinstance(item, (dict, list)):
                continue
            new_item, item_saved = _compact_node_cow(
                item,
                turn_index=turn_index,
                min_bytes=min_bytes,
                compacted_records=compacted_records,
                b64_memo=b64_memo,
            )
            if new_item is not item:
                if out_list is None:
                    out_list = list(node)
                out_list[idx] = new_item
                saved_total += item_saved
        return (out_list, saved_total) if out_list is not None else (node, 0)

    if not isinstance(node, dict):
        return (node, 0)

    out_dict: dict[str, Any] | None = None
    saved = 0

    if "image_url" in node:
        raw_iu = node["image_url"]
        url_str = (
            raw_iu
            if isinstance(raw_iu, str)
            else raw_iu.get("url")
            if isinstance(raw_iu, dict) and isinstance(raw_iu.get("url"), str)
            else None
        )
        if url_str and "base64," in url_str:
            m = _DATA_URI_RE.match(url_str.strip())
            if m:
                mime, b64_part = m.group(1).lower(), m.group(2)
                info = _inspect_b64_cached(b64_part, need_dims=False, b64_memo=b64_memo)
                if info is not None and info[0] >= min_bytes:
                    size_bytes, digest, _ = info
                    if out_dict is None:
                        out_dict = dict(node)
                    out_dict["image_url"] = (
                        {**raw_iu, "url": _NEW_PNG_DATA_URI}
                        if isinstance(raw_iu, dict)
                        else _NEW_PNG_DATA_URI
                    )
                    saved += max(0, size_bytes - len(_MINIMAL_1X1_PNG_BYTES))
                    compacted_records.append(
                        {
                            "turn_index": turn_index,
                            "kind": "openai_image_url",
                            "orig_sha256": digest,
                            "orig_bytes": size_bytes,
                            "mime_type": mime,
                        }
                    )

    if node.get("type") == "input_audio" and isinstance(node.get("input_audio"), dict):
        ia = node["input_audio"]
        b64_data = ia.get("data")
        if isinstance(b64_data, str):
            info = _inspect_b64_cached(b64_data, need_dims=False, b64_memo=b64_memo)
            if info is not None and info[0] >= min_bytes:
                size_bytes, digest, _ = info
                fmt = str(ia.get("format") or "wav").lower()
                if out_dict is None:
                    out_dict = dict(node)
                out_dict["input_audio"] = {**ia, "data": ""}
                saved += size_bytes
                compacted_records.append(
                    {
                        "turn_index": turn_index,
                        "kind": "openai_input_audio",
                        "orig_sha256": digest,
                        "orig_bytes": size_bytes,
                        "mime_type": f"audio/{fmt}",
                    }
                )

    if node.get("type") == "base64" and isinstance(node.get("data"), str):
        info = _inspect_b64_cached(node["data"], need_dims=False, b64_memo=b64_memo)
        if info is not None and info[0] >= min_bytes:
            size_bytes, digest, _ = info
            mime = str(node.get("media_type") or "application/octet-stream").lower()
            if out_dict is None:
                out_dict = dict(node)
            out_dict["data"] = MINIMAL_1X1_PNG_B64
            if mime.startswith("image/"):
                out_dict["media_type"] = "image/png"
            saved += max(0, size_bytes - len(_MINIMAL_1X1_PNG_BYTES))
            compacted_records.append(
                {
                    "turn_index": turn_index,
                    "kind": "anthropic_base64",
                    "orig_sha256": digest,
                    "orig_bytes": size_bytes,
                    "mime_type": mime,
                }
            )

    for gd_key in ("inlineData", "inline_data"):
        if gd_key in node and isinstance(node[gd_key], dict):
            gd = node[gd_key]
            b64_data = gd.get("data")
            if isinstance(b64_data, str):
                info = _inspect_b64_cached(b64_data, need_dims=False, b64_memo=b64_memo)
                if info is not None and info[0] >= min_bytes:
                    size_bytes, digest, _ = info
                    mime = str(
                        gd.get("mimeType") or gd.get("mime_type") or "application/octet-stream"
                    ).lower()
                    if out_dict is None:
                        out_dict = dict(node)
                    new_gd = {**gd, "data": MINIMAL_1X1_PNG_B64}
                    if "mimeType" in new_gd and mime.startswith("image/"):
                        new_gd["mimeType"] = "image/png"
                    elif "mime_type" in new_gd and mime.startswith("image/"):
                        new_gd["mime_type"] = "image/png"
                    out_dict[gd_key] = new_gd
                    saved += max(0, size_bytes - len(_MINIMAL_1X1_PNG_BYTES))
                    compacted_records.append(
                        {
                            "turn_index": turn_index,
                            "kind": "gemini_inline_data",
                            "orig_sha256": digest,
                            "orig_bytes": size_bytes,
                            "mime_type": mime,
                        }
                    )

    source_items = out_dict if out_dict is not None else node
    for k, v in list(source_items.items()):
        if not isinstance(v, (dict, list)):
            continue
        new_v, child_saved = _compact_node_cow(
            v,
            turn_index=turn_index,
            min_bytes=min_bytes,
            compacted_records=compacted_records,
            b64_memo=b64_memo,
        )
        if new_v is not v:
            if out_dict is None:
                out_dict = dict(node)
            out_dict[k] = new_v
            saved += child_saved

    return (out_dict, saved) if out_dict is not None else (node, 0)


def compact_inline_media(
    cassette: Cassette,
    *,
    min_bytes: int = 1024,
    rehash: bool = True,
) -> tuple[Cassette, int]:
    """Replace large inline base64 media payloads with 1x1 PNG stubs, returning byte savings."""
    min_obj: object = min_bytes
    if isinstance(min_obj, bool) or not isinstance(min_obj, int) or min_obj < 0:
        raise ValueError(f"min_bytes must be an integer >= 0, got {min_bytes!r}")

    new_interactions: list[Interaction] = []
    total_saved = 0
    compacted_records: list[dict[str, Any]] = []
    b64_memo: dict[str, _MediaMeta | None] = {}
    canon_memo = _CanonicalJsonMemo() if rehash else None

    for idx, inter in enumerate(cassette.interactions):
        req = inter.request
        if req.body_encoding in {"empty", "base64"} or not isinstance(req.body, (dict, list)):
            new_interactions.append(inter)
            continue

        body_copy, saved = _compact_node_cow(
            req.body,
            turn_index=idx,
            min_bytes=min_bytes,
            compacted_records=compacted_records,
            b64_memo=b64_memo,
        )
        if saved <= 0:
            new_interactions.append(inter)
            continue

        total_saved += saved
        if not rehash:
            new_fp = req.fingerprint
        elif canon_memo is not None and isinstance(body_copy, (dict, list)):
            prefix_b = f"{req.method.upper()}\n{req.url}\n".encode()
            new_fp = hashlib.sha256(prefix_b + canon_memo.body_bytes(body_copy)).hexdigest()[:24]
        else:
            new_fp = fingerprint_request(req.method, req.url, body_copy, headers=req.headers)
        new_req = RecordedRequest(
            method=req.method,
            url=req.url,
            headers=dict(req.headers),
            body=body_copy,
            fingerprint=new_fp,
            body_encoding=req.body_encoding,
        )
        new_interactions.append(
            Interaction(
                request=new_req,
                response=inter.response,
                latency_ms=inter.latency_ms,
                llm=inter.llm,
            )
        )

    meta_copy = copy.deepcopy(cassette.metadata)
    if compacted_records:
        existing = meta_copy.get("compacted_media")
        prior = list(existing) if isinstance(existing, list) else []
        meta_copy["compacted_media"] = [*prior, *compacted_records]

    out_cas = Cassette(
        path=cassette.path,
        interactions=new_interactions,
        recorded_at=cassette.recorded_at,
        metadata=meta_copy,
    )
    return out_cas, total_saved


def run_media_cli(
    target: Path,
    *,
    compact: bool = False,
    output: Path | None = None,
    min_bytes: int = 1024,
    no_rehash: bool = False,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape media` CLI subcommand."""
    cas = Cassette.load(target, encryption_key=encryption_key)
    report = audit_media(cas)
    if compact:
        if output is None:
            raise ValueError("-o/--output is required when --compact is set.")
        compacted, bytes_saved = compact_inline_media(
            cas,
            min_bytes=min_bytes,
            rehash=not no_rehash,
        )
        compacted.clone(output).save(encryption_key=encryption_key)
        if as_json:
            payload = report.to_dict()
            payload["bytes_saved"] = bytes_saved
            payload["output"] = str(output)
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Compacted {report.total_attachments} attachment(s), "
                f"saved {bytes_saved} byte(s) -> {output}"
            )
        return 0

    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"Media Audit: {report.path} | attachments={report.total_attachments} | "
            f"total_bytes={report.total_media_bytes}"
        )
        for att in report.attachments:
            dim_s = f" {att.dimensions[0]}x{att.dimensions[1]}" if att.dimensions else ""
            print(
                f"  - turn {att.turn_index} [{att.kind}] {att.mime_type}{dim_s} "
                f"{att.size_bytes}B sha256={att.sha256[:12]}"
            )
    return 0
