"""Staged priority-preserving input token budget trimmer for recorded cassettes."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, _CanonicalJsonMemo
from rhinotape.models import Interaction, RecordedRequest, TapeNotFoundError
from rhinotape.scrubbing import fingerprint_request

__all__ = [
    "TokenBudgetTrimReport",
    "enforce_input_token_budget",
    "render_token_budget_markdown",
    "render_token_budget_text",
]


@dataclass(frozen=True)
class TokenBudgetTrimReport:
    """Summary of staged priority-preserving trimming across recorded requests."""

    source: str
    output: str
    max_input_tokens: int
    interactions_processed: int
    interactions_trimmed: int
    tool_descriptions_condensed: int
    documents_dropped: int
    messages_dropped: int
    est_tokens_before: int
    est_tokens_after: int
    all_within_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "output": self.output,
            "max_input_tokens": self.max_input_tokens,
            "interactions_processed": self.interactions_processed,
            "interactions_trimmed": self.interactions_trimmed,
            "tool_descriptions_condensed": self.tool_descriptions_condensed,
            "documents_dropped": self.documents_dropped,
            "messages_dropped": self.messages_dropped,
            "est_tokens_before": self.est_tokens_before,
            "est_tokens_after": self.est_tokens_after,
            "all_within_budget": self.all_within_budget,
        }


def _jlen(val: Any) -> int:
    return len(json.dumps(val, ensure_ascii=False))


class _JsonCharLenMemo:
    """Incremental character-length memo matching `len(json.dumps(body, ensure_ascii=False))`."""

    def __init__(self) -> None:
        self._keys: dict[str, int] = {}
        self._last_tools: list[Any] | None = None
        self._last_tools_len = 0
        self._seqs: dict[str, tuple[list[Any], list[int]]] = {}

    def key_len(self, key: str) -> int:
        cached = self._keys.get(key)
        if cached is None:
            cached = _jlen(key) + 2
            self._keys[key] = cached
        return cached

    def seq_elem_lens(self, name: str, val: list[Any]) -> list[int]:
        prev = self._seqs.get(name)
        shared = 0
        if prev is not None:
            prev_list, prev_lens = prev
            limit = min(len(prev_list), len(val))
            while shared < limit and val[shared] == prev_list[shared]:
                shared += 1
            lens = prev_lens[:shared]
        else:
            lens = []
        for item in val[shared:]:
            lens.append(_jlen(item))
        self._seqs[name] = (val, lens)
        return lens

    def dict_char_len(self, body: dict[str, Any]) -> int:
        if not body:
            return 2
        total = 2 + 2 * (len(body) - 1)
        for k, v in body.items():
            total += self.key_len(k)
            if k == "tools" and type(v) is list:
                if self._last_tools is not None and v == self._last_tools:
                    vlen = self._last_tools_len
                else:
                    vlen = _jlen(v)
                    self._last_tools = v
                    self._last_tools_len = vlen
                total += vlen
            elif k in ("messages", "contents", "input") and type(v) is list:
                elens = self.seq_elem_lens(k, v)
                total += 2 + sum(elens) + (2 * (len(elens) - 1) if elens else 0)
            else:
                total += _jlen(v)
        return total


def _chars_to_tokens(char_len: int) -> int:
    return 0 if char_len <= 0 else max(1, (char_len + 3) // 4)


def _estimate_request_tokens(body: Any) -> int:
    if body is None:
        return 0
    raw = json.dumps(body, ensure_ascii=False) if isinstance(body, (dict, list)) else str(body)
    if not raw:
        return 0
    return max(1, (len(raw) + 3) // 4)


def _condense_tool_descriptions(
    body: dict[str, Any],
    max_input_tokens: int,
    cur_chars: int,
) -> tuple[int, int]:
    condensed = 0

    def _shrink_dict_desc(obj: dict[str, Any]) -> None:
        nonlocal condensed, cur_chars
        desc = obj.get("description")
        if isinstance(desc, str) and len(desc) > 80:
            new_desc = desc[:77].rstrip() + "..."
            cur_chars += _jlen(new_desc) - _jlen(desc)
            obj["description"] = new_desc
            condensed += 1

    for key in ("tools", "functions"):
        raw = body.get(key)
        if not isinstance(raw, list):
            continue
        copied_list = copy.deepcopy(raw)
        body[key] = copied_list
        for item in copied_list:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("function"), dict):
                _shrink_dict_desc(item["function"])
            else:
                _shrink_dict_desc(item)
            if isinstance(item.get("functionDeclarations"), list):
                for decl in item["functionDeclarations"]:
                    if isinstance(decl, dict):
                        _shrink_dict_desc(decl)
            if _chars_to_tokens(cur_chars) <= max_input_tokens:
                return condensed, cur_chars
    return condensed, cur_chars


def _trim_dict_to_budget(
    body: dict[str, Any],
    max_input_tokens: int,
    initial_chars: int | None = None,
    memo: _JsonCharLenMemo | None = None,
) -> tuple[dict[str, Any], int, int, int, int]:
    cur_chars = (
        initial_chars
        if initial_chars is not None
        else (
            memo.dict_char_len(body)
            if (memo is not None and type(body) is dict and all(type(k) is str for k in body))
            else _jlen(body)
        )
    )
    if _chars_to_tokens(cur_chars) <= max_input_tokens:
        return (copy.deepcopy(body), 0, 0, 0, cur_chars)

    out = dict(body)
    tool_cond = 0
    docs_dropped = 0
    msgs_dropped = 0

    # Stage 1: Condense verbose tool descriptions first (cheapest semantic loss).
    tc_inc, cur_chars = _condense_tool_descriptions(out, max_input_tokens, cur_chars)
    tool_cond += tc_inc
    if _chars_to_tokens(cur_chars) <= max_input_tokens:
        return (copy.deepcopy(out), tool_cond, docs_dropped, msgs_dropped, cur_chars)

    # Stage 2: Drop lowest-ranked trailing retrieved documents.
    docs = out.get("documents")
    if isinstance(docs, list):
        docs_work = list(docs)
        out["documents"] = docs_work
        while docs_work and _chars_to_tokens(cur_chars) > max_input_tokens:
            popped = docs_work.pop()
            cur_chars -= _jlen(popped) + (2 if docs_work else 0)
            docs_dropped += 1
        if _chars_to_tokens(cur_chars) <= max_input_tokens:
            return (copy.deepcopy(out), tool_cond, docs_dropped, msgs_dropped, cur_chars)

    # Stage 3: Drop oldest non-system messages while keeping final user/prompt message.
    msgs_orig = out.get("messages")
    msgs: list[Any] | None = None
    if isinstance(msgs_orig, list):
        msgs = list(msgs_orig)
        out["messages"] = msgs
        if _chars_to_tokens(cur_chars) > max_input_tokens:
            msg_lens = (
                list(memo.seq_elem_lens("messages", msgs_orig))
                if (memo is not None and type(msgs_orig) is list)
                else [_jlen(m) for m in msgs]
            )
            non_sys_indices = [
                i
                for i, m in enumerate(msgs)
                if not isinstance(m, dict)
                or str(m.get("role", "")).lower().strip() not in {"system", "developer"}
            ]
            drop_mask = [False] * len(msgs)
            remaining_count = len(msgs)
            cursor = 0
            while (
                len(non_sys_indices) - cursor > 1 and _chars_to_tokens(cur_chars) > max_input_tokens
            ):
                drop_idx = non_sys_indices[cursor]
                cursor += 1
                drop_mask[drop_idx] = True
                remaining_count -= 1
                cur_chars -= msg_lens[drop_idx] + (2 if remaining_count > 0 else 0)
                msgs_dropped += 1
            if cursor > 0:
                msgs[:] = [m for i, m in enumerate(msgs) if not drop_mask[i]]

    contents_orig = out.get("contents")
    if isinstance(contents_orig, list) and _chars_to_tokens(cur_chars) > max_input_tokens:
        contents = list(contents_orig)
        out["contents"] = contents
        c_lens = (
            list(memo.seq_elem_lens("contents", contents_orig))
            if (memo is not None and type(contents_orig) is list)
            else [_jlen(c) for c in contents]
        )
        c_cursor = 0
        rem_c = len(contents)
        while rem_c > 1 and _chars_to_tokens(cur_chars) > max_input_tokens:
            rem_c -= 1
            cur_chars -= c_lens[c_cursor] + (2 if rem_c > 0 else 0)
            c_cursor += 1
            msgs_dropped += 1
        if c_cursor > 0:
            del contents[:c_cursor]

    # Stage 4: Truncate final user message content as last resort if still above cap.
    if _chars_to_tokens(cur_chars) > max_input_tokens and msgs is not None and msgs:
        last = msgs[-1]
        if isinstance(last, dict) and isinstance(last.get("content"), str):
            full_tok = _chars_to_tokens(cur_chars)
            excess_chars = max(0, (full_tok - max_input_tokens) * 4 + 24)
            txt = last["content"]
            keep = max(16, len(txt) - excess_chars)
            if keep < len(txt):
                new_txt = txt[:keep].rstrip() + "... [truncated]"
                cur_chars += _jlen(new_txt) - _jlen(txt)
                msgs[-1] = {**last, "content": new_txt}

    return (copy.deepcopy(out), tool_cond, docs_dropped, msgs_dropped, cur_chars)


def enforce_input_token_budget(
    source: Cassette | Path | str,
    *,
    max_input_tokens: int,
    output_path: Path | str | None = None,
    encryption_key: str | None = None,
) -> tuple[Cassette, TokenBudgetTrimReport]:
    """Trim request payloads over `max_input_tokens` using staged priority rules."""
    mit_obj: object = max_input_tokens
    if isinstance(mit_obj, bool) or max_input_tokens < 1:
        raise ValueError("max_input_tokens must be a positive integer >= 1.")

    if isinstance(source, Cassette):
        cas = source
    else:
        src_path = Path(source)
        if not src_path.exists():
            raise TapeNotFoundError(f"Source cassette not found: {src_path}")
        cas = Cassette.load(src_path, encryption_key=encryption_key)

    before_total = 0
    after_total = 0
    trimmed_turns = 0
    tool_cond_total = 0
    docs_drop_total = 0
    msgs_drop_total = 0
    all_ok = True
    new_interactions: list[Interaction] = []
    len_memo = _JsonCharLenMemo()
    fp_memo = _CanonicalJsonMemo()

    for inter in cas.interactions:
        req = inter.request
        if type(req.body) is dict and all(type(k) is str for k in req.body):
            raw_chars = len_memo.dict_char_len(req.body)
            b_chars: int | None = raw_chars
            b_tok = _chars_to_tokens(raw_chars)
        else:
            b_chars = None
            b_tok = _estimate_request_tokens(req.body)
        before_total += b_tok

        if b_tok <= max_input_tokens or req.body is None:
            after_total += b_tok
            if b_tok > max_input_tokens:
                all_ok = False
            new_interactions.append(inter)
            continue

        trimmed_turns += 1
        new_body: Any
        if isinstance(req.body, dict):
            new_body, tc, dd, md, a_chars = _trim_dict_to_budget(
                req.body, max_input_tokens, b_chars, len_memo
            )
            tool_cond_total += tc
            docs_drop_total += dd
            msgs_drop_total += md
            a_tok = _chars_to_tokens(a_chars)
        elif isinstance(req.body, str):
            keep = max(8, max_input_tokens * 4 - 16)
            new_body = req.body[:keep].rstrip() + "... [truncated]"
            a_tok = _estimate_request_tokens(new_body)
        else:
            new_body = req.body
            a_tok = _estimate_request_tokens(new_body)

        after_total += a_tok
        if a_tok > max_input_tokens:
            all_ok = False

        fp = fingerprint_request(
            req.method, req.url, new_body, headers=req.headers, _body_memo=fp_memo
        )
        new_req = RecordedRequest(
            method=req.method,
            url=req.url,
            headers=dict(req.headers),
            body=new_body,
            fingerprint=fp,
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

    dest = Path(output_path) if output_path is not None else cas.path
    out_cas = Cassette(
        path=dest,
        interactions=new_interactions,
        recorded_at=cas.recorded_at,
        metadata=copy.deepcopy(cas.metadata),
    )
    if output_path is not None:
        out_cas.save(encryption_key=encryption_key)

    report = TokenBudgetTrimReport(
        source=str(cas.path),
        output=str(dest),
        max_input_tokens=max_input_tokens,
        interactions_processed=len(cas.interactions),
        interactions_trimmed=trimmed_turns,
        tool_descriptions_condensed=tool_cond_total,
        documents_dropped=docs_drop_total,
        messages_dropped=msgs_drop_total,
        est_tokens_before=before_total,
        est_tokens_after=after_total,
        all_within_budget=all_ok,
    )
    return (out_cas, report)


def render_token_budget_text(report: TokenBudgetTrimReport) -> str:
    """Render concise plain-text input token budget trim report."""
    status = "OK" if report.all_within_budget else "OVER_BUDGET"
    return (
        f"Input Token Budget Trimmer [{status}]: {report.source} -> {report.output}\n"
        f"Limit: {report.max_input_tokens} tok/turn | "
        f"Trimmed Turns: {report.interactions_trimmed}/{report.interactions_processed}\n"
        f"Tool Descs Condensed: {report.tool_descriptions_condensed} | "
        f"Docs Dropped: {report.documents_dropped} | Messages Dropped: {report.messages_dropped}\n"
        f"Estimated Input Tokens: {report.est_tokens_before} -> {report.est_tokens_after}\n"
    )


def render_token_budget_markdown(report: TokenBudgetTrimReport) -> str:
    """Render GFM Markdown input token budget trim report."""
    status = "OK" if report.all_within_budget else "OVER_BUDGET"
    return (
        f"## Input Token Budget Trim (`{report.source}`) — {status}\n\n"
        "| Metric | Value |\n"
        "| --- | ---: |\n"
        f"| Max Input Tokens / Turn | {report.max_input_tokens} |\n"
        f"| Interactions Trimmed | "
        f"{report.interactions_trimmed}/{report.interactions_processed} |\n"
        f"| Tool Descriptions Condensed | {report.tool_descriptions_condensed} |\n"
        f"| Documents Dropped | {report.documents_dropped} |\n"
        f"| Messages Dropped | {report.messages_dropped} |\n"
        f"| Est. Tokens (Before -> After) | "
        f"{report.est_tokens_before} -> {report.est_tokens_after} |\n"
    )


def run_trim_budget_cli(
    source: Path,
    *,
    output: Path,
    max_input_tokens: int,
    strict: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape trim-budget` CLI subcommand."""
    _, report = enforce_input_token_budget(
        source,
        max_input_tokens=max_input_tokens,
        output_path=output,
        encryption_key=encryption_key,
    )
    if as_json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    elif as_markdown:
        print(render_token_budget_markdown(report), end="")
    else:
        print(render_token_budget_text(report), end="")

    if strict and not report.all_within_budget:
        return 1
    return 0
