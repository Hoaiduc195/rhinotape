"""Rhinotape CLI export."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from rhinotape._cli.common import (
    _add_cassette_key,
    _cassette_stats,
    _cassette_stem,
    _get_header_ci,
    _write_text_atomic,
)
from rhinotape._version import __version__ as _VERSION
from rhinotape.cassette import (
    Cassette,
    iter_cassette_files,
)
from rhinotape.crypto import is_encrypted_cassette_path


def _render_har(cassettes: list[Cassette]) -> str:
    entries: list[dict[str, Any]] = []
    for cassette in cassettes:
        started = cassette.recorded_at or datetime.now(timezone.utc).isoformat()
        for inter in cassette.interactions:
            req_mime = _get_header_ci(inter.request.headers, "content-type", "application/json")
            req_text = (
                json.dumps(inter.request.body, ensure_ascii=False)
                if isinstance(inter.request.body, (dict, list))
                else ("" if inter.request.body is None else str(inter.request.body))
            )
            resp_mime = _get_header_ci(inter.response.headers, "content-type", "application/json")
            if inter.response.stream_chunks is not None:
                resp_text = "".join(inter.response.stream_chunks)
                resp_encoding: str | None = None
                resp_size = len(resp_text.encode("utf-8"))
            elif inter.response.body_encoding == "base64":
                resp_text = str(inter.response.body or "")
                resp_encoding = "base64"
                try:
                    resp_size = len(base64.b64decode(resp_text))
                except (ValueError, TypeError):
                    resp_size = len(resp_text.encode("utf-8"))
            elif isinstance(inter.response.body, (dict, list)):
                resp_text = json.dumps(inter.response.body, ensure_ascii=False)
                resp_encoding = None
                resp_size = len(resp_text.encode("utf-8"))
            else:
                resp_text = "" if inter.response.body is None else str(inter.response.body)
                resp_encoding = None
                resp_size = len(resp_text.encode("utf-8"))

            resp_content: dict[str, Any] = {
                "size": resp_size,
                "mimeType": resp_mime,
                "text": resp_text,
            }
            if resp_encoding is not None:
                resp_content["encoding"] = resp_encoding

            query_pairs = parse_qsl(urlsplit(inter.request.url).query, keep_blank_values=True)
            har_req: dict[str, Any] = {
                "method": inter.request.method,
                "url": inter.request.url,
                "httpVersion": "HTTP/1.1",
                "headers": [{"name": k, "value": v} for k, v in inter.request.headers.items()],
                "queryString": [{"name": k, "value": v} for k, v in query_pairs],
                "cookies": [],
                "headersSize": -1,
                "bodySize": len(req_text.encode("utf-8")),
            }
            if req_text:
                har_req["postData"] = {"mimeType": req_mime, "text": req_text}

            entries.append(
                {
                    "startedDateTime": started,
                    "time": round(inter.latency_ms, 2),
                    "request": har_req,
                    "response": {
                        "status": inter.response.status_code,
                        "statusText": "",
                        "httpVersion": "HTTP/1.1",
                        "headers": [
                            {"name": k, "value": v} for k, v in inter.response.headers.items()
                        ],
                        "cookies": [],
                        "content": resp_content,
                        "redirectURL": "",
                        "headersSize": -1,
                        "bodySize": resp_content["size"],
                    },
                    "cache": {},
                    "timings": {"send": 0, "wait": round(inter.latency_ms, 2), "receive": 0},
                    "comment": f"{inter.llm.provider}:{inter.llm.model or 'unknown'}",
                }
            )
    payload = {
        "log": {
            "version": "1.2",
            "creator": {"name": "rhinotape", "version": _VERSION},
            "entries": entries,
        }
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _otel_attr(key: str, val: Any) -> dict[str, Any]:
    if isinstance(val, bool):
        return {"key": key, "value": {"boolValue": val}}
    elif isinstance(val, int):
        return {"key": key, "value": {"intValue": val}}
    elif isinstance(val, float):
        return {"key": key, "value": {"doubleValue": val}}
    elif isinstance(val, (dict, list)):
        return {"key": key, "value": {"stringValue": json.dumps(val, ensure_ascii=False)}}
    else:
        return {"key": key, "value": {"stringValue": str(val)}}


def _render_otel(cassettes: list[Cassette]) -> str:
    import hashlib

    spans: list[dict[str, Any]] = []

    for c_idx, cassette in enumerate(cassettes):
        cassette_name = cassette.path.name if cassette.path else f"cassette_{c_idx}"
        if cassette.recorded_at:
            try:
                dt = datetime.fromisoformat(cassette.recorded_at.replace("Z", "+00:00"))
                curr_ns = int(dt.timestamp() * 1_000_000_000)
            except Exception:
                curr_ns = int(datetime.now(timezone.utc).timestamp() * 1_000_000_000)
        else:
            curr_ns = int(datetime.now(timezone.utc).timestamp() * 1_000_000_000)

        trace_seed = f"{cassette_name}:{cassette.recorded_at or c_idx}".encode()
        trace_id = hashlib.sha256(trace_seed).hexdigest()[:32]

        for i_idx, inter in enumerate(cassette.interactions):
            span_seed = f"{trace_id}:{i_idx}:{inter.request.method}:{inter.request.url}".encode()
            span_id = hashlib.sha256(span_seed).hexdigest()[:16]

            duration_ns = int(max(inter.latency_ms, 0.0) * 1_000_000)
            start_ns = curr_ns
            end_ns = start_ns + max(duration_ns, 1_000)
            curr_ns = end_ns + 1_000_000

            model_name = inter.llm.model or "unknown"
            span_name = f"chat {model_name}"

            attrs = [
                _otel_attr("gen_ai.system", inter.llm.provider or "unknown"),
                _otel_attr("gen_ai.request.model", model_name),
                _otel_attr("gen_ai.usage.input_tokens", inter.llm.usage.input_tokens),
                _otel_attr("gen_ai.usage.output_tokens", inter.llm.usage.output_tokens),
                _otel_attr("http.response.status_code", inter.response.status_code),
                _otel_attr("http.request.method", inter.request.method),
                _otel_attr("url.full", inter.request.url),
                _otel_attr("cassette.file", cassette_name),
            ]
            if inter.llm.usage.cached_input_tokens > 0:
                attrs.append(
                    _otel_attr(
                        "gen_ai.usage.cached_input_tokens", inter.llm.usage.cached_input_tokens
                    )
                )
            if inter.llm.usage.reasoning_tokens > 0:
                attrs.append(
                    _otel_attr("gen_ai.usage.reasoning_tokens", inter.llm.usage.reasoning_tokens)
                )
            if inter.llm.estimated_cost_usd > 0.0:
                attrs.append(
                    _otel_attr("gen_ai.usage.cost_usd", round(inter.llm.estimated_cost_usd, 6))
                )

            events: list[dict[str, Any]] = []
            for tc in inter.llm.tool_calls:
                tc_attrs = [_otel_attr("gen_ai.tool.name", tc.name)]
                if tc.call_id:
                    tc_attrs.append(_otel_attr("gen_ai.tool.call_id", tc.call_id))
                if tc.arguments:
                    args_repr = (
                        json.dumps(tc.arguments, ensure_ascii=False)
                        if isinstance(tc.arguments, (dict, list))
                        else str(tc.arguments)
                    )
                    tc_attrs.append(_otel_attr("gen_ai.tool.arguments", args_repr))
                events.append(
                    {
                        "timeUnixNano": start_ns,
                        "name": "gen_ai.tool.call",
                        "attributes": tc_attrs,
                    }
                )

            status = (
                {"code": 1}
                if inter.response.status_code < 400
                else {"code": 2, "message": f"HTTP {inter.response.status_code}"}
            )

            spans.append(
                {
                    "traceId": trace_id,
                    "spanId": span_id,
                    "name": span_name,
                    "kind": 3,
                    "startTimeUnixNano": start_ns,
                    "endTimeUnixNano": end_ns,
                    "attributes": attrs,
                    "events": events,
                    "status": status,
                }
            )

    payload = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        _otel_attr("service.name", "rhinotape"),
                        _otel_attr("service.version", _VERSION),
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {
                            "name": "rhinotape",
                            "version": _VERSION,
                        },
                        "spans": spans,
                    }
                ],
            }
        ]
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _render_jsonl(cassettes: list[Cassette], base_dir: Path) -> str:
    lines: list[str] = []
    for cassette in cassettes:
        rel_cassette = str(cassette.path.relative_to(base_dir)) if cassette.path else ""
        for inter in cassette.interactions:
            row: dict[str, Any] = {
                "cassette": rel_cassette,
                "provider": inter.llm.provider,
                "model": inter.llm.model,
                "request": {
                    "method": inter.request.method,
                    "url": inter.request.url,
                    "headers": inter.request.headers,
                    "body": inter.request.body,
                },
                "response_text": inter.llm.text,
                "thinking": inter.llm.thinking,
                "tool_calls": [tc.to_dict() for tc in inter.llm.tool_calls],
                "usage": inter.llm.usage.to_dict(),
                "estimated_cost_usd": inter.llm.estimated_cost_usd,
                "latency_ms": round(inter.latency_ms, 2),
            }
            lines.append(json.dumps(row, ensure_ascii=False))
    return "\n".join(lines) + ("\n" if lines else "")


def _render_junit(cassettes: list[Cassette], base_dir: Path) -> str:
    failures = 0
    total_time_s = 0.0
    suite = ET.Element("testsuite", name="rhinotape", tests=str(len(cassettes)))
    for c in cassettes:
        s = _cassette_stats(c)
        rel = str(c.path.relative_to(base_dir))
        t_sec = round(float(s["latency_ms"]) / 1000.0, 6)
        total_time_s += t_sec
        tc = ET.SubElement(
            suite,
            "testcase",
            classname="rhinotape",
            name=rel,
            time=f"{t_sec:.6f}",
        )
        err_codes = [
            f"{i.request.method} {i.request.url} -> {i.response.status_code}"
            for i in c.interactions
            if i.response.status_code >= 400
        ]
        if err_codes:
            failures += 1
            fail_el = ET.SubElement(
                tc,
                "failure",
                message=f"{len(err_codes)} HTTP error interaction(s)",
            )
            fail_el.text = "\n".join(err_codes)
        sys_out = ET.SubElement(tc, "system-out")
        sys_out.text = (
            f"calls={s['calls']} tokens={s['total_tokens']} cost_usd={s['estimated_cost_usd']:.6f}"
        )
    suite.set("failures", str(failures))
    suite.set("time", f"{total_time_s:.6f}")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(suite, encoding="unicode") + "\n"
    )


def _cmd_export(
    target: Path, *, fmt: str, output: Path | None = None, encryption_key: str | None = None
) -> int:
    """Export cassette(s) as Markdown PR summary, CSV cost report, or HAR 1.2 archive."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1

    files = [target] if target.is_file() else iter_cassette_files(target)
    base_dir = target.parent if target.is_file() else target
    cassettes = [Cassette.load(p, encryption_key=encryption_key) for p in files]

    if fmt == "har":
        rendered = _render_har(cassettes)
    elif fmt in ("otel", "otlp"):
        rendered = _render_otel(cassettes)
    elif fmt == "jsonl":
        rendered = _render_jsonl(cassettes, base_dir)
    elif fmt == "html":
        from rhinotape.html_report import render_html_report

        rendered = render_html_report(cassettes, title=f"rhinotape Trace ({target})")
    elif fmt == "junit":
        rendered = _render_junit(cassettes, base_dir)
    elif fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(
            [
                "cassette",
                "calls",
                "input_tokens",
                "cached_input_tokens",
                "output_tokens",
                "reasoning_tokens",
                "total_tokens",
                "estimated_cost_usd",
                "latency_ms",
            ]
        )
        for c in cassettes:
            s = _cassette_stats(c)
            rel = str(c.path.relative_to(base_dir))
            writer.writerow(
                [
                    rel,
                    s["calls"],
                    s["input_tokens"],
                    s["cached_input_tokens"],
                    s["output_tokens"],
                    s["reasoning_tokens"],
                    s["total_tokens"],
                    f"{s['estimated_cost_usd']:.8f}",
                    f"{s['latency_ms']:.2f}",
                ]
            )
        rendered = buf.getvalue()
    else:  # markdown
        lines = [
            "| Cassette | Calls | Tokens | Cached | Reasoning | Est. Cost | Latency |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        t_calls = t_tokens = t_cached = t_reasoning = 0
        t_cost = 0.0
        t_latency = 0.0
        for c in cassettes:
            s = _cassette_stats(c)
            rel = str(c.path.relative_to(base_dir)).replace("|", "\\|")
            lines.append(
                f"| `{rel}` | {s['calls']} | {s['total_tokens']} | "
                f"{s['cached_input_tokens']} | {s['reasoning_tokens']} | "
                f"${s['estimated_cost_usd']:.6f} | {s['latency_ms']:.1f}ms |"
            )
            t_calls += int(s["calls"])
            t_tokens += int(s["total_tokens"])
            t_cached += int(s["cached_input_tokens"])
            t_reasoning += int(s["reasoning_tokens"])
            t_cost += float(s["estimated_cost_usd"])
            t_latency += float(s["latency_ms"])
        lines.append(
            f"| **TOTAL ({len(cassettes)} files)** | **{t_calls}** | **{t_tokens}** | "
            f"**{t_cached}** | **{t_reasoning}** | **${t_cost:.6f}** | **{t_latency:.1f}ms** |"
        )
        rendered = "\n".join(lines) + "\n"

    if output is not None:
        _write_text_atomic(output, rendered)
        print(f"Exported {fmt} report ({len(cassettes)} cassette(s)) to {output}.")
    else:
        sys.stdout.write(rendered)
    return 0


def _cmd_convert(
    target: Path,
    *,
    to_format: str,
    delete_source: bool = False,
    dry_run: bool = False,
    force: bool = False,
) -> int:
    """Convert cassettes between plain .tape.json and gzip-compressed .tape.json.gz."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1

    if target.is_file():
        files = [target]
    else:
        resolved_root = target.resolve()
        files = [
            p
            for p in iter_cassette_files(target)
            if not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(resolved_root)
        ]

    converted = 0
    conflicts = 0
    for file_path in files:
        if is_encrypted_cassette_path(file_path.name):
            continue
        is_gz = file_path.name.lower().endswith(".gz")
        if (to_format == "gzip" and is_gz) or (to_format == "json" and not is_gz):
            continue
        stem = _cassette_stem(file_path)
        new_ext = ".tape.json.gz" if to_format == "gzip" else ".tape.json"
        dest_path = file_path.with_name(f"{stem}{new_ext}")
        if (dest_path.exists() or dest_path.is_symlink()) and not force:
            conflicts += 1
            print(
                f"CONFLICT: destination already exists: {dest_path} (pass --force to overwrite)",
                file=sys.stderr,
            )
            continue
        converted += 1
        if dry_run:
            print(f"WOULD CONVERT: {file_path} -> {dest_path}")
            continue
        cassette = Cassette.load(file_path)
        cassette.path = dest_path
        cassette.save()
        if delete_source and dest_path.resolve() != file_path.resolve():
            file_path.unlink(missing_ok=True)
        print(f"CONVERTED: {file_path} -> {dest_path}")

    suffix = " (dry-run)" if dry_run else ""
    print(f"Done: {converted}/{len(files)} cassette(s) converted to {to_format}{suffix}.")
    return 1 if conflicts else 0


def register(sub: Any) -> None:
    p_export = sub.add_parser(
        "export",
        help="Export cassette(s) to Markdown PR summary, CSV cost report, or HAR 1.2 archive.",
    )
    _add_cassette_key(p_export)
    p_export.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Cassette file or directory to export (default: current directory).",
    )
    p_export.add_argument(
        "--format",
        choices=["markdown", "csv", "har", "html", "junit", "otel", "otlp", "jsonl"],
        default="markdown",
        dest="fmt",
        help="Output format: markdown (default), csv, har, html, junit, otel, otlp, or jsonl.",
    )
    p_export.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write output (defaults to stdout).",
    )

    p_convert = sub.add_parser(
        "convert",
        help="Convert cassettes between plain .tape.json and gzip-compressed .tape.json.gz.",
    )
    p_convert.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Cassette file or directory to convert (default: current directory).",
    )
    p_convert.add_argument(
        "--to",
        choices=["gzip", "json"],
        required=True,
        dest="to_format",
        help="Target cassette format: gzip (.tape.json.gz) or json (.tape.json).",
    )
    p_convert.add_argument(
        "--delete-source",
        action="store_true",
        help="Delete the original file after successful conversion.",
    )
    p_convert.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview conversions without modifying files.",
    )
    p_convert.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing destination cassette files on collision.",
    )


def dispatch(args: argparse.Namespace, run_passthrough: list[str] | None) -> int | None:
    if args.command == "export":
        return _cmd_export(
            args.target, fmt=args.fmt, output=args.output, encryption_key=args.encryption_key
        )
    if args.command == "convert":
        return _cmd_convert(
            args.target,
            to_format=args.to_format,
            delete_source=args.delete_source,
            dry_run=args.dry_run,
            force=args.force,
        )
    return None
