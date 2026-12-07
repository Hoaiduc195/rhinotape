"""Internal shared multi-provider extraction, cassette discovery, and CLI/Markdown audit helpers."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

_SKIP_BLOCK_TYPES = frozenset(
    {"tool_use", "function_call", "thinking", "redacted_thinking", "image", "image_url", "audio"}
)


class AuditReportProtocol(Protocol):
    """Structural protocol satisfied by domain audit report dataclasses."""

    @property
    def passed(self) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...


_ReportT = TypeVar("_ReportT", bound=AuditReportProtocol)


@dataclass(frozen=True)
class ToolPayload:
    """Normalized tool invocation extracted from an LLM response, MCP call, or history."""

    name: str
    arguments: dict[str, Any]
    call_id: str | None = None
    result: Any = None
    is_error: bool = False
    source: str = "llm"


def _as_seq(val: Any) -> Sequence[Any]:
    return val if isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)) else ()


def load_audit_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
    label: str = "Audit",
) -> list[Cassette]:
    """Load one Cassette or all sorted `.tape.json*` cassettes under a directory."""
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"{label} target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def cassette_target_label(target: Cassette | Path | str) -> str:
    """Return display path string for a Cassette instance or filesystem path."""
    return str(target.path) if isinstance(target, Cassette) else str(target)


def parse_json_mapping(raw: Any) -> dict[str, Any]:
    """Normalize a Mapping or JSON object string into a `dict[str, Any]` (empty on failure)."""
    if type(raw) is dict:
        return {k if type(k) is str else str(k): v for k, v in raw.items()}
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, str):
        s = raw.lstrip()
        if not s.startswith("{"):
            return {}
        try:
            parsed = json.loads(s)
        except ValueError:
            return {}
        if type(parsed) is dict:
            return parsed
        if isinstance(parsed, Mapping):
            return {str(k): v for k, v in parsed.items()}
    return {}


def split_csv(raw: str | None) -> list[str] | None:
    """Parse an optional comma-separated CLI option into non-empty stripped items or None."""
    if raw is None:
        return None
    return [s.strip() for s in raw.split(",") if s.strip()] or None


def first_int(mapping: Mapping[str, Any], keys: Sequence[str]) -> int | None:
    """Return the first non-bool integer value found under `keys` in `mapping`."""
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def flatten_message_text(value: Any) -> str:
    """Flatten multi-provider message/system/block content into plain text."""
    if isinstance(value, str):
        return value
    if seq := _as_seq(value):
        return "\n".join(txt for item in seq if (txt := flatten_message_text(item)))
    if isinstance(value, Mapping):
        if (
            value.get("thought") is True
            or str(value.get("type") or "").lower() in _SKIP_BLOCK_TYPES
        ):
            return ""
        if isinstance(value.get("text"), str):
            return str(value["text"])
        for key in ("parts", "content", "output"):
            if key in value:
                return flatten_message_text(value[key])
        if isinstance(value.get("json"), Mapping):
            return json.dumps(value["json"], sort_keys=True, ensure_ascii=False)
    return ""


def flatten_json_strings(value: Any) -> str:
    """Join all string leaf values inside nested JSON mappings/lists separated by spaces."""
    if isinstance(value, str):
        return value
    items = value.values() if isinstance(value, Mapping) else _as_seq(value)
    return " ".join(s for x in items if x is not None and (s := flatten_json_strings(x)))


def _tool_text(raw: Any) -> str:
    return flatten_message_text(raw) or (
        json.dumps(raw, sort_keys=True, ensure_ascii=False) if isinstance(raw, Mapping) else ""
    )


def _tool_payloads_from_blocks(
    blocks: Any,
    *,
    source: str,
    name_filter: Callable[[str], bool] | None = None,
) -> Iterator[ToolPayload]:
    if not isinstance(blocks, Sequence) or isinstance(blocks, (str, bytes, bytearray)):
        return
    for blk in blocks:
        if not isinstance(blk, Mapping):
            continue
        btype, fc, tu = blk.get("type"), blk.get("functionCall"), blk.get("toolUse")
        if btype in {"function_call", "tool_use"}:
            spec, arg_k = blk, ("arguments" if btype == "function_call" else "input")
        elif isinstance(fc, Mapping):
            spec, arg_k = fc, "args"
        elif isinstance(tu, Mapping):
            spec, arg_k = tu, "input"
        else:
            continue
        name = spec.get("name")
        if isinstance(name, str) and name:
            if name_filter is not None and not name_filter(name):
                continue
            cid = spec.get("call_id") or spec.get("toolUseId") or spec.get("id")
            yield ToolPayload(
                name,
                parse_json_mapping(spec.get(arg_k)),
                str(cid) if isinstance(cid, str) else None,
                source=source,
            )


def _tool_payloads_from_message(
    msg: Any,
    *,
    source: str,
    name_filter: Callable[[str], bool] | None = None,
) -> Iterator[ToolPayload]:
    if not isinstance(msg, Mapping):
        return
    tcs = msg.get("tool_calls")
    if isinstance(tcs, Sequence) and not isinstance(tcs, (str, bytes, bytearray)):
        for tc in tcs:
            fn = tc.get("function") if isinstance(tc, Mapping) else None
            if isinstance(fn, Mapping) and isinstance(fn.get("name"), str) and fn["name"]:
                fname = fn["name"]
                if name_filter is not None and not name_filter(fname):
                    continue
                cid = tc.get("id") if isinstance(tc, Mapping) else None
                yield ToolPayload(
                    fname,
                    parse_json_mapping(fn.get("arguments")),
                    str(cid) if isinstance(cid, str) else None,
                    source=source,
                )
    content = msg.get("content")
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        yield from _tool_payloads_from_blocks(content, source=source, name_filter=name_filter)


def _extract_body_tool_payloads(
    body: Mapping[str, Any],
    *,
    source: str,
    name_filter: Callable[[str], bool] | None = None,
) -> Iterator[ToolPayload]:
    if "messages" in body:
        for msg in _as_seq(body.get("messages")):
            yield from _tool_payloads_from_message(msg, source=source, name_filter=name_filter)
    if "choices" in body:
        for ch in _as_seq(body.get("choices")):
            if isinstance(ch, Mapping):
                yield from _tool_payloads_from_message(
                    ch.get("message"), source=source, name_filter=name_filter
                )
    items_key = "input" if source == "history" else "output"
    if items_key in body:
        items = body.get(items_key)
        if isinstance(items, Mapping):
            yield from _tool_payloads_from_message(
                items.get("message"), source=source, name_filter=name_filter
            )
        else:
            yield from _tool_payloads_from_blocks(items, source=source, name_filter=name_filter)
    if "content" in body:
        yield from _tool_payloads_from_blocks(
            body.get("content"), source=source, name_filter=name_filter
        )
    cand_key = "contents" if source == "history" else "candidates"
    if cand_key in body:
        for entry in _as_seq(body.get(cand_key)):
            if isinstance(entry, Mapping):
                ec = entry.get("content")
                inner = ec if isinstance(ec, Mapping) else entry
                yield from _tool_payloads_from_blocks(
                    inner.get("parts"), source=source, name_filter=name_filter
                )


def iter_interaction_tool_payloads(
    inter: Interaction,
    *,
    include_request_history: bool = False,
    name_filter: Callable[[str], bool] | None = None,
) -> Iterator[ToolPayload]:
    """Yield normalized tool invocations across OpenAI, Anthropic, Gemini, Bedrock, and MCP."""
    req_body = inter.request.body
    if include_request_history and isinstance(req_body, Mapping):
        yield from _extract_body_tool_payloads(req_body, source="history", name_filter=name_filter)
    if inter.llm.tool_calls:
        for tc in inter.llm.tool_calls:
            if name_filter is not None and not name_filter(tc.name):
                continue
            yield ToolPayload(tc.name, parse_json_mapping(tc.arguments), tc.call_id, source="llm")
    elif isinstance(inter.response.body, Mapping):
        yield from _extract_body_tool_payloads(
            inter.response.body, source="llm", name_filter=name_filter
        )
    if not (type(req_body) is dict and "jsonrpc" not in req_body):
        for mc in extract_mcp_tool_calls([inter]):
            if name_filter is not None and not name_filter(mc.name):
                continue
            cid = str(mc.rpc_id) if mc.rpc_id is not None else None
            yield ToolPayload(
                mc.name, dict(mc.arguments), cid, mc.result, mc.is_error, source="mcp"
            )


def extract_assistant_text(inter: Interaction) -> str:
    """Extract assistant reply text from `inter.llm.text` or multi-provider response bodies."""
    if inter.llm.text or not isinstance(inter.response.body, Mapping):
        return inter.llm.text
    resp = inter.response.body
    parts = [
        txt
        for ch in _as_seq(resp.get("choices"))
        if isinstance(ch, Mapping)
        and isinstance(ch.get("message"), Mapping)
        and (txt := flatten_message_text(ch["message"].get("content")))
    ]
    out = resp.get("output")
    if isinstance(resp.get("output_text"), str) and resp["output_text"]:
        parts.append(resp["output_text"])
    elif isinstance(out, Mapping) and isinstance(out.get("message"), Mapping):
        if txt := flatten_message_text(out["message"].get("content")):
            parts.append(txt)
    else:
        parts.extend(
            txt
            for item in _as_seq(out)
            if isinstance(item, Mapping)
            and item.get("type") == "message"
            and (txt := flatten_message_text(item.get("content")))
        )
    if txt := flatten_message_text(_as_seq(resp.get("content"))):
        parts.append(txt)
    parts.extend(
        txt
        for cand in _as_seq(resp.get("candidates"))
        if isinstance(cand, Mapping) and (txt := flatten_message_text(cand.get("content")))
    )
    return "\n".join(parts)


def iter_prompt_and_response_texts(inter: Interaction) -> Iterator[tuple[str, str]]:
    """Yield `(role, text)` across OpenAI Chat/Responses, Anthropic, Gemini, and Bedrock."""
    body = inter.request.body
    if isinstance(body, Mapping):
        for sk in ("instructions", "system", "systemInstruction", "system_instruction"):
            if stxt := flatten_message_text(body.get(sk)):
                yield ("system", stxt)
        for msg in _as_seq(body.get("messages")):
            if not isinstance(msg, Mapping):
                continue
            r_raw = str(msg.get("role") or "user").lower()
            role = "system" if r_raw == "developer" else ("tool" if r_raw == "function" else r_raw)
            content = msg.get("content")
            if role == "tool":
                if ttxt := _tool_text(content):
                    yield ("tool", ttxt)
            elif blocks := _as_seq(content):
                for blk in blocks:
                    if isinstance(blk, Mapping) and (
                        blk.get("type") == "tool_result" or "toolResult" in blk
                    ):
                        tr = blk.get("toolResult")
                        src = tr.get("content") if isinstance(tr, Mapping) else blk.get("content")
                        if ttxt := _tool_text(src):
                            yield ("tool", ttxt)
                    elif btxt := flatten_message_text(blk):
                        yield (role, btxt)
            elif mtxt := flatten_message_text(content):
                yield (role, mtxt)
        inp = body.get("input")
        if isinstance(inp, str) and inp:
            yield ("user", inp)
        for item in _as_seq(inp):
            if isinstance(item, str) and item:
                yield ("user", item)
            elif isinstance(item, Mapping):
                if item.get("type") == "function_call_output":
                    if otxt := _tool_text(item.get("output")):
                        yield ("tool", otxt)
                elif item.get("type") != "function_call":
                    ir = str(item.get("role") or "user").lower()
                    if itxt := flatten_message_text(item.get("content")):
                        yield ("system" if ir == "developer" else ir, itxt)
        for entry in _as_seq(body.get("contents")):
            if not isinstance(entry, Mapping):
                continue
            erole = str(entry.get("role") or "user").lower()
            crole = "assistant" if erole == "model" else erole
            for part in _as_seq(entry.get("parts")):
                if isinstance(part, Mapping) and isinstance(part.get("functionResponse"), Mapping):
                    fr = part["functionResponse"]
                    if ftxt := _tool_text(fr.get("response", fr)):
                        yield ("tool", ftxt)
                elif ptxt := flatten_message_text(part):
                    yield (crole, ptxt)
        if isinstance(body.get("prompt"), str) and body["prompt"]:
            yield ("user", body["prompt"])
    if reply := extract_assistant_text(inter):
        yield ("assistant", reply)


def iter_tool_result_mappings(inter: Interaction) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON dict tool outputs from request history across all supported providers."""
    body = inter.request.body
    if not isinstance(body, Mapping):
        return
    if "messages" in body:
        for msg in _as_seq(body.get("messages")):
            if not isinstance(msg, Mapping):
                continue
            r_raw = str(msg.get("role") or "user").lower()
            content = msg.get("content")
            if r_raw in {"tool", "function"}:
                if (ttxt := _tool_text(content)) and (parsed := parse_json_mapping(ttxt)):
                    yield parsed
            elif blocks := _as_seq(content):
                for blk in blocks:
                    if isinstance(blk, Mapping) and (
                        blk.get("type") == "tool_result" or "toolResult" in blk
                    ):
                        tr = blk.get("toolResult")
                        src = tr.get("content") if isinstance(tr, Mapping) else blk.get("content")
                        if (ttxt := _tool_text(src)) and (parsed := parse_json_mapping(ttxt)):
                            yield parsed
    if "input" in body:
        for item in _as_seq(body.get("input")):
            if isinstance(item, Mapping) and item.get("type") == "function_call_output":
                if (otxt := _tool_text(item.get("output"))) and (
                    parsed := parse_json_mapping(otxt)
                ):
                    yield parsed
    if "contents" in body:
        for entry in _as_seq(body.get("contents")):
            if not isinstance(entry, Mapping):
                continue
            for part in _as_seq(entry.get("parts")):
                if isinstance(part, Mapping) and isinstance(part.get("functionResponse"), Mapping):
                    fr = part["functionResponse"]
                    if (ftxt := _tool_text(fr.get("response", fr))) and (
                        parsed := parse_json_mapping(ftxt)
                    ):
                        yield parsed


def latest_user_prompt(inter: Interaction) -> str:
    """Return the latest user turn text (falling back to system instructions when absent)."""
    body = inter.request.body
    if not isinstance(body, Mapping):
        return ""
    if "input" not in body and "contents" not in body and "prompt" not in body:
        msgs = _as_seq(body.get("messages"))
        for msg in reversed(msgs):
            if not isinstance(msg, Mapping):
                continue
            r_raw = str(msg.get("role") or "user").lower()
            if r_raw != "user":
                continue
            content = msg.get("content")
            if blocks := _as_seq(content):
                for blk in reversed(blocks):
                    if isinstance(blk, Mapping) and (
                        blk.get("type") == "tool_result" or "toolResult" in blk
                    ):
                        continue
                    if (btxt := flatten_message_text(blk)) and (stripped := btxt.strip()):
                        return stripped
            elif (mtxt := flatten_message_text(content)) and (stripped := mtxt.strip()):
                return stripped

    last_user = last_sys = ""
    for role, text in iter_prompt_and_response_texts(inter):
        if stripped := text.strip():
            if role == "user":
                last_user = stripped
            elif role == "system":
                last_sys = stripped
    return last_user or last_sys


def render_markdown_issue_section(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    alignments: Sequence[str] | None = None,
) -> list[str]:
    """Render a Markdown pipe-table section (with leading blank line) when `rows` is non-empty."""
    if not rows:
        return []
    seps = list(alignments) if alignments is not None else ["---"] * len(headers)
    return [
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(seps) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def render_audit_text_summary(
    title: str,
    *,
    cassette_path: str,
    passed: bool,
    metrics: Sequence[tuple[str, int]],
    issues: Sequence[tuple[int, str, str, str, str]],
) -> str:
    """Render standard human-readable text report for domain safety auditors."""
    status = "PASS" if passed else "FAIL"
    summary = " | ".join([*(f"{k}: {v}" for k, v in metrics), f"Issues: {len(issues)}"])
    return "\n".join(
        [
            f"{title} [{status}] ({cassette_path})",
            summary,
            *(f"- turn {t} [{r}/{sev}] ({subj}): {det}" for t, r, sev, subj, det in issues),
        ]
    )


def render_audit_markdown_summary(
    heading: str,
    *,
    cassette_path: str,
    passed: bool,
    metrics: Sequence[tuple[str, int]],
    subject_header: str,
    issues: Sequence[tuple[int, str, str, str, str]],
) -> str:
    """Render standard Markdown summary and issue table for domain safety auditors."""
    status = "PASS" if passed else "FAIL"
    rows = [(str(t), f"`{r}`", sev, f"`{subj}`", det) for t, r, sev, subj, det in issues]
    return "\n".join(
        [
            f"## {heading}",
            "",
            f"- **Target**: `{cassette_path}`",
            f"- **Status**: **{status}**",
            *(f"- **{k}**: {v}" for k, v in metrics),
            f"- **Issues**: {len(issues)}",
            *render_markdown_issue_section(
                ("Turn", "Rule", "Severity", subject_header, "Detail"), rows
            ),
        ]
    )


def write_or_print_audit_output(
    report: _ReportT,
    *,
    as_json: bool = False,
    as_markdown: bool = False,
    output: Path | None = None,
    render_markdown: Callable[[_ReportT], str],
    render_text: Callable[[_ReportT], str],
    warn_only: bool = False,
) -> int:
    """Format an audit report as JSON/Markdown/text, write or print it, and return CLI exit code."""
    rendered = (
        json.dumps(report.to_dict(), indent=2)
        if as_json
        else (render_markdown(report) if as_markdown else render_text(report))
    )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            rendered if rendered.endswith("\n") else rendered + "\n", encoding="utf-8"
        )
    else:
        print(rendered)
    return 0 if (warn_only or report.passed) else 1


def execute_audit_cli(
    build_report: Callable[[], _ReportT],
    *,
    render_markdown: Callable[[_ReportT], str],
    render_text: Callable[[_ReportT], str],
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    warn_only: bool = False,
) -> int:
    """Run `build_report()`, handle `TapeError`/`ValueError` on stderr, and emit CLI output."""
    try:
        report = build_report()
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return write_or_print_audit_output(
        report,
        as_json=as_json,
        as_markdown=as_markdown,
        output=output,
        render_markdown=render_markdown,
        render_text=render_text,
        warn_only=warn_only,
    )
