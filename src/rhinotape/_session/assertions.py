"""Assertions over session calls, model output, tools, usage and latency."""

from __future__ import annotations

import fnmatch
import json
import math
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from rhinotape._session.markdown import (
    _extract_external_image_host,
    _extract_markdown_image_urls,
    _is_host_allowed,
    _normalize_allowed_domains,
)
from rhinotape._session.state import _SessionState
from rhinotape.models import TapeAssertionError
from rhinotape.parsers import strip_json_fence
from rhinotape.scrubbing import (
    BUILTIN_SECRET_PATTERNS,
    PII_PRESETS,
)


def _require_non_empty_pattern(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("pattern must be a non-empty string.")
    return value


def _collect_tool_arg_strings(value: Any, out: list[str]) -> None:
    if isinstance(value, str):
        if value:
            out.append(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str) and k:
                out.append(k)
            _collect_tool_arg_strings(v, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_tool_arg_strings(item, out)


def _validate_non_neg_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0.0")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0.0")
    return fval


def _has_non_empty_error_key(obj: dict[str, Any]) -> bool:
    if "error" not in obj:
        return False
    err_val = obj["error"]
    if isinstance(err_val, str):
        return bool(err_val.strip())
    return bool(err_val)


def _content_is_tool_error(content: Any) -> bool:
    if isinstance(content, dict):
        return _has_non_empty_error_key(content)
    if isinstance(content, str):
        stripped = content.lstrip()
        if stripped.startswith("Error:"):
            return True
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                return False
            if isinstance(parsed, dict):
                return _has_non_empty_error_key(parsed)
        return False
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                if _content_is_tool_error(item.get("text")):
                    return True
    return False


def _request_has_tool_error(body: Any) -> bool:
    """Return True if an LLM request body carries a tool error in the latest turn."""
    if not isinstance(body, dict):
        return False

    raw_messages = body.get("messages")
    if isinstance(raw_messages, list):
        msg_dicts = [m for m in raw_messages if isinstance(m, dict)]
        last_non_asst = -1
        for idx, msg in enumerate(msg_dicts):
            if msg.get("role") != "assistant":
                last_non_asst = idx
        if last_non_asst >= 0:
            start_idx = 0
            for idx in range(last_non_asst - 1, -1, -1):
                if msg_dicts[idx].get("role") == "assistant":
                    start_idx = idx + 1
                    break
            for msg in msg_dicts[start_idx : last_non_asst + 1]:
                role = msg.get("role")
                content = msg.get("content")
                if isinstance(content, list):
                    for block in content:
                        if (
                            isinstance(block, dict)
                            and block.get("type") == "tool_result"
                            and block.get("is_error") is True
                        ):
                            return True
                if role == "tool" and _content_is_tool_error(content):
                    return True

    raw_input = body.get("input")
    if isinstance(raw_input, list):
        input_dicts = [item for item in raw_input if isinstance(item, dict)]
        start_idx = 0
        for idx in range(len(input_dicts) - 1, -1, -1):
            item_type = input_dicts[idx].get("type")
            if item_type == "function_call" or (
                item_type == "message" and input_dicts[idx].get("role") == "assistant"
            ):
                start_idx = idx + 1
                break
        for item in input_dicts[start_idx:]:
            if item.get("type") == "function_call_output" and _content_is_tool_error(
                item.get("output")
            ):
                return True

    return False


class _SessionAssertions(_SessionState):
    def assert_call_count(self, expected: int) -> None:
        actual = self.call_count
        if actual != expected:
            raise TapeAssertionError(
                f"Expected {expected} LLM/HTTP call(s), but observed {actual}."
            )

    def assert_tokens_under(self, max_tokens: int) -> None:
        actual = self.total_tokens
        if actual > max_tokens:
            raise TapeAssertionError(
                f"Token budget exceeded: used {actual} tokens (limit: {max_tokens})."
            )

    def assert_cost_under(self, max_usd: float) -> None:
        if isinstance(max_usd, bool) or not math.isfinite(max_usd) or max_usd < 0.0:
            raise ValueError("max_usd must be a finite number >= 0.0")
        interactions = self.interactions
        if any(not math.isfinite(i.llm.estimated_cost_usd) for i in interactions):
            raise TapeAssertionError(
                "Cost budget check failed: observed non-finite interaction cost."
            )
        actual = sum(i.llm.estimated_cost_usd for i in interactions)
        if not math.isfinite(actual) or round(actual, 8) > max_usd:
            raise TapeAssertionError(
                f"Cost budget exceeded: estimated ${actual:.6f} (limit: ${max_usd:.6f})."
            )

    def assert_cached_tokens_at_least(self, min_cached: int) -> None:
        actual = self.total_usage.cached_input_tokens
        if actual < min_cached:
            raise TapeAssertionError(
                f"Expected at least {min_cached} cached input token(s), but observed {actual}."
            )

    def assert_model(self, expected_model: str) -> None:
        interactions = self.interactions
        if not interactions:
            raise TapeAssertionError(
                f"Expected model {expected_model!r}, but no interactions were recorded/replayed."
            )
        mismatched = [i.llm.model for i in interactions if i.llm.model != expected_model]
        if mismatched:
            raise TapeAssertionError(
                f"Model mismatch: expected {expected_model!r} for all calls, "
                f"but observed {[i.llm.model for i in interactions]}."
            )

    def assert_provider(self, expected_provider: str) -> None:
        interactions = self.interactions
        if not interactions:
            raise TapeAssertionError(
                f"Expected provider {expected_provider!r}, "
                "but no interactions were recorded/replayed."
            )
        mismatched = [i.llm.provider for i in interactions if i.llm.provider != expected_provider]
        if mismatched:
            raise TapeAssertionError(
                f"Provider mismatch: expected {expected_provider!r} for all calls, "
                f"but observed {[i.llm.provider for i in interactions]}."
            )

    def assert_no_errors(self) -> None:
        failed = [
            f"{i.request.method} {i.request.url} -> {i.response.status_code}"
            for i in self.interactions
            if i.response.status_code >= 400
        ]
        if failed:
            raise TapeAssertionError(
                f"Expected all HTTP calls to succeed (< 400), but got error(s): {failed}."
            )

    def assert_text_contains(self, substring: str, *, case_sensitive: bool = True) -> None:
        texts = self.all_texts
        needle = substring if case_sensitive else substring.lower()
        found = any((needle in t) if case_sensitive else (needle in t.lower()) for t in texts)
        if not found:
            raise TapeAssertionError(
                f"Expected LLM response text to contain {substring!r}, "
                f"but observed texts: {texts!r}."
            )

    def assert_text_matches(self, pattern: str | re.Pattern[str]) -> None:
        regex = pattern if isinstance(pattern, re.Pattern) else re.compile(pattern)
        texts = self.all_texts
        if not any(regex.search(t) for t in texts):
            raise TapeAssertionError(
                f"Expected LLM response text to match pattern {regex.pattern!r}, "
                f"but observed texts: {texts!r}."
            )

    def assert_text_not_contains(self, substring: str, *, case_sensitive: bool = True) -> None:
        """Assert that no observed LLM response contains the substring."""
        needle = substring if case_sensitive else substring.lower()
        if any(needle in (text if case_sensitive else text.lower()) for text in self.all_texts):
            raise TapeAssertionError(f"Expected no LLM response text to contain {substring!r}.")

    def assert_text_not_matches(self, pattern: str | re.Pattern[str], *, flags: int = 0) -> None:
        """Assert that no observed response matches the regex. Use flags with string patterns."""
        regex = re.compile(pattern, flags)
        if any(regex.search(text) for text in self.all_texts):
            raise TapeAssertionError(
                f"Expected no LLM response text to match pattern {regex.pattern!r}."
            )

    def assert_no_tool_called(self, name: str) -> None:
        calls = self.tool_calls
        count = sum(1 for tc in calls if tc.name == name)
        if count > 0:
            raise TapeAssertionError(
                f"Expected tool {name!r} NOT to be called, but it was called {count} time(s)."
            )

    def assert_thinking_present(self) -> None:
        if not any(i.llm.thinking for i in self.interactions):
            raise TapeAssertionError(
                "Expected at least one LLM call to include non-empty thinking output, "
                "but none was observed."
            )

    def assert_reasoning_tokens_under(self, max_tokens: int) -> None:
        actual = self.total_usage.reasoning_tokens
        if actual > max_tokens:
            raise TapeAssertionError(
                f"Reasoning token budget exceeded: used {actual} tokens (limit: {max_tokens})."
            )

    def assert_tool_called(self, name: str, *, min_times: int = 1) -> None:
        calls = self.tool_calls
        count = sum(1 for tc in calls if tc.name == name)
        if count < min_times:
            raise TapeAssertionError(
                f"Expected tool {name!r} to be called at least {min_times} time(s), "
                f"but it was called {count} time(s). Observed tools: {[tc.name for tc in calls]}"
            )

    def assert_tool_sequence(self, expected_names: list[str] | tuple[str, ...]) -> None:
        actual = self.tool_names
        expected = list(expected_names)
        if actual != expected:
            raise TapeAssertionError(
                f"Tool call sequence mismatch: expected {expected}, got {actual}."
            )

    def assert_tool_args(
        self,
        name: str,
        expected: dict[str, Any],
        *,
        exact: bool = False,
    ) -> None:
        """Assert a call matches the arguments, allowing extra dictionary keys unless exact."""
        matching_calls = [tc for tc in self.tool_calls if tc.name == name]
        if not matching_calls:
            raise TapeAssertionError(
                f"Expected tool {name!r} to be called with {expected!r}, "
                f"but it was never called. Observed tools: {self.tool_names}"
            )
        for tc in matching_calls:
            if not isinstance(tc.arguments, dict):
                continue
            if exact:
                matches = tc.arguments == expected
            else:
                from rhinotape.mcp import _match_arguments_subset

                matches = _match_arguments_subset(tc.arguments, expected)
            if matches:
                return
        observed = [tc.arguments for tc in matching_calls]
        mode_label = "exact" if exact else "subset"
        raise TapeAssertionError(
            f"Tool {name!r} arguments did not match ({mode_label}): "
            f"expected {expected!r}, observed {observed!r}."
        )

    def assert_no_unused_interactions(self) -> None:
        """Assert that all recorded interactions in the cassette were consumed during replay."""
        if not self._is_replaying and self.fork_at is None:
            return
        with self._lock:
            remaining = max(0, self._total_loaded_count - len(self._consumed_indices))
        if remaining > 0:
            raise TapeAssertionError(
                f"Cassette {self.cassette_path} has {remaining} unused recorded interaction(s). "
                "Re-record with mode='record' if the test no longer makes those calls."
            )

    def assert_max_latency_ms(self, max_ms: float) -> None:
        """Assert that no recorded/replayed call exceeded `max_ms` milliseconds."""
        if isinstance(max_ms, bool) or not math.isfinite(max_ms) or max_ms < 0.0:
            raise ValueError("max_ms must be a finite number >= 0.0")
        with self._lock:
            latencies = [i.latency_ms for i in self._interactions]
        for idx, lat in enumerate(latencies):
            if not math.isfinite(lat):
                raise TapeAssertionError(
                    f"Latency budget check failed: call[{idx}] has non-finite latency "
                    f"{lat!r}ms (limit: {max_ms:.2f}ms)."
                )
        slow = [lat for lat in latencies if lat > max_ms]
        if slow:
            raise TapeAssertionError(
                f"Latency budget exceeded: slowest call took {max(slow):.2f}ms "
                f"(limit: {max_ms:.2f}ms)."
            )

    def assert_ttft_under(self, max_ttft_ms: float) -> None:
        """Assert that at least one call recorded TTFT and no call exceeded `max_ttft_ms`."""
        limit = _validate_non_neg_float("max_ttft_ms", max_ttft_ms)
        interactions = self.interactions
        measured: list[tuple[int, float]] = []
        for idx, inter in enumerate(interactions):
            ttft = inter.llm.ttft_ms
            if ttft is None:
                continue
            if not math.isfinite(ttft):
                raise TapeAssertionError(
                    f"TTFT SLA check failed: call[{idx}] has non-finite ttft_ms={ttft!r}."
                )
            measured.append((idx, ttft))
        if not measured:
            raise TapeAssertionError(
                "Expected TTFT metric (ttft_ms) on at least one interaction, but none was recorded."
            )
        over = [(idx, val) for idx, val in measured if val > limit]
        if over:
            worst_idx, worst_val = max(over, key=lambda pair: pair[1])
            raise TapeAssertionError(
                f"TTFT SLA exceeded: call[{worst_idx}] had ttft_ms={worst_val:.2f}ms "
                f"(limit: {limit:.2f}ms)."
            )

    def assert_tps_at_least(self, min_tps: float) -> None:
        """Assert that at least one call recorded tok/s and none fell below `min_tps`."""
        floor = _validate_non_neg_float("min_tps", min_tps)
        interactions = self.interactions
        measured: list[tuple[int, float]] = []
        for idx, inter in enumerate(interactions):
            tps = inter.llm.tokens_per_second
            if tps is None:
                continue
            if not math.isfinite(tps):
                raise TapeAssertionError(
                    f"Throughput SLA check failed: call[{idx}] has non-finite "
                    f"tokens_per_second={tps!r}."
                )
            measured.append((idx, tps))
        if not measured:
            raise TapeAssertionError(
                "Expected throughput metric (tokens_per_second) on at least one interaction, "
                "but none was recorded."
            )
        under = [(idx, val) for idx, val in measured if val < floor]
        if under:
            worst_idx, worst_val = min(under, key=lambda pair: pair[1])
            raise TapeAssertionError(
                f"Throughput SLA missed: call[{worst_idx}] achieved {worst_val:.2f} tok/s "
                f"(minimum: {floor:.2f} tok/s)."
            )

    def assert_p95_latency_under(self, max_p95_ms: float) -> None:
        """Assert that p95 latency across observed interactions is <= `max_p95_ms`."""
        limit = _validate_non_neg_float("max_p95_ms", max_p95_ms)
        interactions = self.interactions
        if not interactions:
            raise TapeAssertionError(
                "Expected interactions to evaluate p95 latency, but none occurred."
            )
        for idx, inter in enumerate(interactions):
            if not math.isfinite(inter.latency_ms):
                raise TapeAssertionError(
                    f"p95 latency check failed: call[{idx}] has non-finite latency "
                    f"{inter.latency_ms!r}ms."
                )
        ordered = sorted(i.latency_ms for i in interactions)
        p95_idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
        p95_val = ordered[p95_idx]
        if p95_val > limit:
            raise TapeAssertionError(
                f"p95 latency SLA exceeded: p95={p95_val:.2f}ms (limit: {limit:.2f}ms)."
            )

    def assert_json_output(
        self,
        *,
        required_keys: Iterable[str] = (),
        predicate: Callable[[Any], bool] | None = None,
        call_index: int = -1,
    ) -> Any:
        """Assert that an LLM response text is valid JSON (optionally checking keys/predicate)."""
        interactions = self.interactions
        if not interactions:
            raise TapeAssertionError(
                "Expected JSON LLM output, but no interactions were recorded/replayed."
            )
        try:
            target = interactions[call_index]
        except IndexError as exc:
            raise TapeAssertionError(
                f"call_index {call_index} out of range for {len(interactions)} interaction(s)."
            ) from exc

        raw_text = strip_json_fence(target.llm.text)
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise TapeAssertionError(
                f"Expected valid JSON in LLM response text, got decode error: {exc}. "
                f"Raw text: {target.llm.text!r}"
            ) from exc

        req_keys = list(required_keys)
        if req_keys:
            if not isinstance(parsed, dict):
                raise TapeAssertionError(
                    f"Expected JSON object with keys {req_keys}, got {type(parsed).__name__}."
                )
            missing = [k for k in req_keys if k not in parsed]
            if missing:
                raise TapeAssertionError(
                    f"JSON output missing required key(s): {missing}. "
                    f"Present keys: {sorted(parsed.keys())}"
                )
        if predicate is not None and not predicate(parsed):
            raise TapeAssertionError(f"JSON output failed predicate check: {parsed!r}")
        return parsed

    def assert_json_schema(
        self,
        schema: dict[str, Any] | bool | str | Path | None = None,
        *,
        call_index: int = -1,
        check_formats: bool = False,
    ) -> Any:
        """Assert that an LLM JSON response matches a JSON Schema (or declared request schema)."""
        from rhinotape.jsonschema_validator import (
            extract_declared_response_schema,
            load_json_schema,
            validate_json_schema,
        )

        parsed = self.assert_json_output(call_index=call_index)
        target = self.interactions[call_index]
        if schema is None:
            resolved_schema: dict[str, Any] | bool | None = extract_declared_response_schema(
                target.request.body
            )
            if resolved_schema is None:
                raise TapeAssertionError(
                    "No schema passed to assert_json_schema() and no structured response schema "
                    "was found on request.body (response_format / text.format / generationConfig)."
                )
        else:
            resolved_schema = load_json_schema(schema)

        issues = validate_json_schema(parsed, resolved_schema, check_formats=check_formats)
        if issues:
            preview = "; ".join(f"{iss.path}: {iss.message}" for iss in issues[:5])
            raise TapeAssertionError(
                f"LLM JSON output failed schema validation ({len(issues)} issue(s)): {preview}"
            )
        return parsed

    def assert_tool_args_schema(
        self,
        tool_name: str,
        schema: dict[str, Any] | bool | str | Path,
        *,
        check_formats: bool = False,
    ) -> list[dict[str, Any]]:
        """Assert that every call to `tool_name` passes arguments matching `schema`."""
        from rhinotape.jsonschema_validator import load_json_schema, validate_json_schema

        resolved_schema = load_json_schema(schema)
        matching_calls = [tc for tc in self.tool_calls if tc.name == tool_name]
        if not matching_calls:
            raise TapeAssertionError(
                f"Expected tool {tool_name!r} to be called for schema validation, "
                f"but it was never called. Observed tools: {self.tool_names}"
            )
        results: list[dict[str, Any]] = []
        for idx, tc in enumerate(matching_calls):
            issues = validate_json_schema(
                tc.arguments, resolved_schema, check_formats=check_formats
            )
            if issues:
                preview = "; ".join(f"{iss.path}: {iss.message}" for iss in issues[:5])
                raise TapeAssertionError(
                    f"Tool {tool_name!r} call #{idx} arguments failed schema validation: {preview}"
                )
            if isinstance(tc.arguments, dict):
                results.append(tc.arguments)
            else:
                results.append({"value": tc.arguments})
        return results

    def assert_max_cost_per_call(self, max_usd: float) -> None:
        """Assert that no individual LLM call exceeded `max_usd`."""
        if isinstance(max_usd, bool) or not math.isfinite(max_usd) or max_usd < 0.0:
            raise ValueError("max_usd must be a finite number >= 0.0")
        interactions = self.interactions
        for idx, inter in enumerate(interactions):
            cost = inter.llm.estimated_cost_usd
            if not math.isfinite(cost):
                raise TapeAssertionError(
                    f"Per-call cost budget check failed: call[{idx}] has non-finite cost "
                    f"{cost!r} (limit: ${max_usd:.6f})."
                )
        over = [
            (idx, i.llm.estimated_cost_usd)
            for idx, i in enumerate(interactions)
            if round(i.llm.estimated_cost_usd, 8) > max_usd
        ]
        if over:
            worst_idx, worst_cost = max(over, key=lambda x: x[1])
            raise TapeAssertionError(
                f"Per-call cost budget exceeded: call[{worst_idx}] cost ${worst_cost:.6f} "
                f"(limit: ${max_usd:.6f})."
            )

    def assert_max_tokens_per_call(self, max_tokens: int) -> None:
        """Assert that no individual LLM call exceeded `max_tokens` total tokens."""
        over = [
            (idx, i.llm.usage.total_tokens)
            for idx, i in enumerate(self.interactions)
            if i.llm.usage.total_tokens > max_tokens
        ]
        if over:
            worst_idx, worst_tok = max(over, key=lambda x: x[1])
            raise TapeAssertionError(
                f"Per-call token budget exceeded: call[{worst_idx}] used {worst_tok} tokens "
                f"(limit: {max_tokens})."
            )

    def assert_streamed(self) -> None:
        """Assert that at least one interaction occurred and all interactions used SSE streaming."""
        interactions = self.interactions
        if not interactions:
            raise TapeAssertionError("Expected streamed call(s), but no interactions occurred.")
        non_stream = [idx for idx, i in enumerate(interactions) if not i.llm.is_stream]
        if non_stream:
            raise TapeAssertionError(
                f"Expected all calls to be streamed, but call(s) {non_stream} were non-streaming."
            )

    def assert_not_streamed(self) -> None:
        """Assert that no recorded/replayed interaction used SSE streaming."""
        streamed = [idx for idx, i in enumerate(self.interactions) if i.llm.is_stream]
        if streamed:
            raise TapeAssertionError(
                f"Expected no streamed calls, but call(s) {streamed} used SSE streaming."
            )

    def assert_status_codes(self, expected: Sequence[int]) -> None:
        """Assert that the sequence of HTTP status codes matches `expected`."""
        actual = [i.response.status_code for i in self.interactions]
        expected_list = list(expected)
        if actual != expected_list:
            raise TapeAssertionError(
                f"HTTP status code sequence mismatch: expected {expected_list}, got {actual}."
            )

    def assert_tool_call_count(self, expected: int) -> None:
        """Assert that the total number of LLM tool calls equals `expected`."""
        actual = len(self.tool_calls)
        if actual != expected:
            raise TapeAssertionError(
                f"Expected {expected} tool call(s), but observed {actual}: {self.tool_names}."
            )

    def assert_cache_hit_rate_at_least(self, min_pct: float) -> None:
        """Assert that prompt cache hit rate (cached_input / input * 100) is >= `min_pct`."""
        if not math.isfinite(min_pct) or min_pct < 0.0 or min_pct > 100.0:
            raise ValueError("min_pct must be a finite number between 0.0 and 100.0")
        usage = self.total_usage
        if usage.input_tokens <= 0:
            if min_pct > 0.0:
                raise TapeAssertionError(
                    f"Expected cache hit rate >= {min_pct:.1f}%, but total input_tokens is 0."
                )
            return
        pct = (usage.cached_input_tokens / usage.input_tokens) * 100.0
        if pct + 1e-9 < min_pct:
            raise TapeAssertionError(
                f"Prompt cache hit rate {pct:.1f}% is below minimum {min_pct:.1f}% "
                f"({usage.cached_input_tokens}/{usage.input_tokens} cached input tokens)."
            )

    def assert_no_tool_loop(self, max_consecutive: int = 2, *, include_args: bool = True) -> None:
        """Assert that no tool call repeats consecutively more than `max_consecutive` times."""
        if isinstance(max_consecutive, bool) or max_consecutive < 1:
            raise ValueError("max_consecutive must be an integer >= 1")

        prev_key: str | tuple[str, str] | None = None
        prev_name = ""
        run_count = 0

        for inter in self.interactions:
            for tc in inter.llm.tool_calls:
                key: str | tuple[str, str] = (
                    (tc.name, json.dumps(tc.arguments, sort_keys=True, default=str))
                    if include_args
                    else tc.name
                )
                if run_count > 0 and key == prev_key:
                    run_count += 1
                else:
                    if run_count > max_consecutive:
                        raise TapeAssertionError(
                            f"Tool loop detected: tool {prev_name!r} was called {run_count} "
                            f"consecutive times (limit: {max_consecutive})."
                        )
                    prev_key = key
                    prev_name = tc.name
                    run_count = 1

        if run_count > max_consecutive:
            raise TapeAssertionError(
                f"Tool loop detected: tool {prev_name!r} was called {run_count} "
                f"consecutive times (limit: {max_consecutive})."
            )

    def assert_tool_recovery(
        self, *, min_recovery_calls: int = 1, require_error: bool = False
    ) -> None:
        """Assert that after any HTTP/tool error turn, the agent recovers with successful calls."""
        if isinstance(min_recovery_calls, bool) or min_recovery_calls < 1:
            raise ValueError("min_recovery_calls must be an integer >= 1")

        interactions = self.interactions
        error_indices = [
            idx
            for idx, inter in enumerate(interactions)
            if inter.response.status_code >= 400 or _request_has_tool_error(inter.request.body)
        ]

        if not error_indices:
            if require_error:
                raise TapeAssertionError(
                    "Expected at least one HTTP or tool error turn to verify recovery, "
                    "but none was observed."
                )
            return

        last_error_idx = error_indices[-1]
        last_error_inter = interactions[last_error_idx]
        # If the final error was a tool error in the request and the LLM itself answered
        # successfully with final text (no unresolved follow-up tool calls), that turn counts
        # as a completed recovery call.
        inline_recovery = (
            last_error_inter.response.status_code < 400
            and not last_error_inter.llm.tool_calls
            and bool(last_error_inter.llm.text.strip())
        )
        recovery_slice = (
            interactions[last_error_idx:] if inline_recovery else interactions[last_error_idx + 1 :]
        )
        successful_after = [i for i in recovery_slice if i.response.status_code < 400]
        if len(successful_after) < min_recovery_calls or (
            recovery_slice and recovery_slice[-1].response.status_code >= 400
        ):
            raise TapeAssertionError(
                f"Tool recovery failed: last error occurred at call[{last_error_idx}], "
                f"followed by {len(successful_after)} successful recovery call(s) "
                f"(required: >= {min_recovery_calls})."
            )

    def assert_no_tool_matching(self, pattern: str, *, case_sensitive: bool = False) -> None:
        """Assert that no replayed/recorded tool call name matches the given glob pattern."""
        pat = _require_non_empty_pattern(pattern)
        if not isinstance(case_sensitive, bool):
            raise ValueError("case_sensitive must be a bool.")
        matches: list[str] = []
        for idx, inter in enumerate(self.interactions):
            for tc in inter.llm.tool_calls:
                matched = (
                    fnmatch.fnmatchcase(tc.name, pat)
                    if case_sensitive
                    else fnmatch.fnmatchcase(tc.name.lower(), pat.lower())
                )
                if matched:
                    matches.append(f"call[{idx}]: {tc.name!r}")
        if matches:
            joined = ", ".join(matches)
            raise TapeAssertionError(f"Forbidden tool call(s) matching {pat!r} detected: {joined}")

    def assert_no_secret_in_output(
        self,
        *,
        extra_patterns: Iterable[str | re.Pattern[str]] = (),
        check_pii: bool = False,
    ) -> None:
        """Assert no secret/token (or optional PII) appears in LLM text, thinking, or tool args."""
        if not isinstance(check_pii, bool):
            raise ValueError("check_pii must be a bool.")
        if isinstance(extra_patterns, (str, bytes)):
            raise ValueError("extra_patterns must be an iterable of patterns, not a bare string.")
        from rhinotape.sarif import SecretScanCache

        rules: list[tuple[str, re.Pattern[str]]] = list(BUILTIN_SECRET_PATTERNS)
        for p_idx, raw_pat in enumerate(extra_patterns):
            if isinstance(raw_pat, re.Pattern):
                if not raw_pat.pattern:
                    raise ValueError(f"extra_patterns[{p_idx}] must not be an empty regex.")
                compiled = raw_pat
            elif isinstance(raw_pat, str):
                if not raw_pat:
                    raise ValueError(f"extra_patterns[{p_idx}] must be a non-empty regex string.")
                compiled = re.compile(raw_pat)
            else:
                raise ValueError(
                    f"extra_patterns[{p_idx}] must be a regex string or compiled Pattern."
                )
            rules.append((f"extra_pattern[{p_idx}]", compiled))
        if check_pii:
            for pii_name, pii_re in PII_PRESETS.items():
                rules.append((f"pii_{pii_name}", pii_re))

        scanner = SecretScanCache(rules)
        for idx, inter in enumerate(self.interactions):
            arg_pieces: list[str] = []
            for tc in inter.llm.tool_calls:
                _collect_tool_arg_strings(tc.arguments, arg_pieces)
            tool_args_text = "\n".join(arg_pieces)
            targets = (
                ("text", inter.llm.text),
                ("thinking", inter.llm.thinking),
                ("tool_args", tool_args_text),
            )
            for location, content in targets:
                if not content:
                    continue
                hits = scanner.scan_string(content)
                if hits:
                    raise TapeAssertionError(
                        f"Potential secret leak detected at call[{idx}] in {location} "
                        f"(pattern={hits[0]!r})."
                    )

    def assert_no_markdown_exfil(self, *, allowed_domains: Iterable[str] = ()) -> None:
        """Assert LLM output text contains no Markdown image links to unapproved external hosts."""
        allowed = _normalize_allowed_domains(allowed_domains)
        for idx, inter in enumerate(self.interactions):
            text = inter.llm.text
            if not text:
                continue
            for raw_target in _extract_markdown_image_urls(text):
                host = _extract_external_image_host(raw_target)
                if not host:
                    continue
                if not _is_host_allowed(host, allowed):
                    raise TapeAssertionError(
                        f"Markdown image exfiltration detected at call[{idx}]: "
                        f"external host {host!r} is not in allowed_domains."
                    )

    def assert_mcp_tool_called(
        self,
        name: str,
        *,
        arguments_subset: dict[str, Any] | None = None,
        times: int | None = None,
    ) -> None:
        """Assert an MCP `tools/call` invoked `name` (optionally matching args & count)."""
        if times is not None and (isinstance(times, bool) or times < 0):
            raise ValueError("times must be a non-negative integer")
        calls = self.mcp_tool_calls
        named = [tc for tc in calls if tc.name == name]
        if arguments_subset is not None:
            from rhinotape.mcp import _match_arguments_subset

            matched = [
                tc for tc in named if _match_arguments_subset(tc.arguments, arguments_subset)
            ]
        else:
            matched = named

        if times is not None:
            if len(matched) != times:
                raise TapeAssertionError(
                    f"Expected MCP tool {name!r} to be called {times} time(s)"
                    + (
                        f" matching arguments {arguments_subset!r}"
                        if arguments_subset is not None
                        else ""
                    )
                    + f", but observed {len(matched)} match(es) across {[c.name for c in calls]}."
                )
            return

        if not matched:
            raise TapeAssertionError(
                f"Expected MCP tool {name!r} to be called"
                + (
                    f" with arguments subset {arguments_subset!r}"
                    if arguments_subset is not None
                    else ""
                )
                + f", but observed calls: {[c.to_dict() for c in calls]}."
            )

    def assert_mcp_no_errors(self) -> None:
        """Assert that no MCP JSON-RPC error or `result.isError=True` occurred."""
        bad_tools = [
            f"call[{tc.interaction_index}] {tc.name}: {tc.result!r}"
            for tc in self.mcp_tool_calls
            if tc.is_error
        ]
        if bad_tools:
            raise TapeAssertionError(
                f"Expected no MCP tool errors, but observed: {'; '.join(bad_tools)}."
            )
        from rhinotape.mcp import _mcp_request_has_error_response

        rpc_errs = [
            f"call[{idx}] {i.request.url}"
            for idx, i in enumerate(self.interactions)
            if _mcp_request_has_error_response(i)
        ]
        if rpc_errs:
            raise TapeAssertionError(
                f"Expected no MCP JSON-RPC errors, but observed error response(s) at: {rpc_errs}."
            )
