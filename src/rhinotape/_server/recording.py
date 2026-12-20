"""Record live interactions and persist the active cassette."""

from __future__ import annotations

import copy
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from rhinotape._server.state import _ReplayState
from rhinotape._version import __version__
from rhinotape.cassette import (
    CASSETTE_EXTENSIONS,
    Cassette,
    is_cassette_file,
)
from rhinotape.models import (
    CorruptCassetteError,
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeMode,
)
from rhinotape.parsers import parse_llm_interaction, redact_stream_chunks, split_sse_chunks
from rhinotape.scrubbing import (
    DEFAULT_MATCH_ON,
    decode_body_with_encoding,
    fingerprint_request,
    redact_body,
    scrub_headers,
    scrub_url,
)


class _Recording(_ReplayState):
    def _switch_cassette_for_header(self, raw_name: str) -> tuple[int, dict[str, Any] | None]:
        cleaned = raw_name.strip()
        lower = cleaned.lower()
        if not any(lower.endswith(ext) for ext in CASSETTE_EXTENSIONS):
            cleaned = f"{cleaned}.tape.json"
        candidate = self._resolve_safe_cassette_path(cleaned)
        if candidate is None:
            return 400, {"error": "invalid_tape_name", "cassette": raw_name}
        with self._lock:
            cur_active = self._active_cassette_path
            should_flush = self._dirty and cur_active is not None and self.auto_save
        if cur_active is not None and cur_active.resolve() == candidate.resolve():
            return 200, None
        if should_flush:
            self.save_cassette()
        try:
            self._configure_source(candidate, self.mode)
        except FileNotFoundError:
            return 404, {"error": "cassette_not_found", "cassette": raw_name}
        except CorruptCassetteError as exc:
            return 400, {"error": "corrupt_cassette", "detail": str(exc)}
        return 200, None

    def _current_cassette_interactions_locked(self) -> list[Interaction]:
        if self.fork_at is not None:
            return [*self._fork_replayed_prefix, *self._recorded]
        if self.mode is TapeMode.NEW_EPISODES:
            return [*self._initial_interactions, *self._recorded]
        if self._is_recording:
            return list(self._recorded)
        return list(self._initial_interactions)

    def save_cassette(self, target_path: Path | None = None) -> tuple[Path, int]:
        """Atomically persist current session interactions to `target_path` or active cassette."""
        with self._save_lock:
            with self._lock:
                dest = target_path if target_path is not None else self._active_cassette_path
                if dest is None:
                    raise ValueError("No active cassette file path configured to save.")
                interactions = self._current_cassette_interactions_locked()
                if (
                    self._recording_source_indices is not None
                    and dest.resolve() == self._active_cassette_path
                ):
                    # Other directory tapes are replay inputs, not recording output.
                    interactions = [
                        interaction
                        for index, interaction in enumerate(self._initial_interactions)
                        if index in self._recording_source_indices
                    ] + self._recorded
                meta = copy.deepcopy(self._existing_metadata)
                if self.fork_at is not None:
                    meta["forked_from"] = {
                        "source": self._fork_source_ref,
                        "fork_at": self.fork_at,
                    }
                meta["rhinotape_version"] = __version__
                if target_path is None:
                    self._dirty = False
            Cassette(path=dest, interactions=interactions, metadata=meta).save(
                encryption_key=self.encryption_key
            )
            return dest, len(interactions)

    def _record_live_interaction(
        self,
        *,
        method: str,
        target_url: str,
        req_headers: Iterable[tuple[str, str]],
        req_body_bytes: bytes,
        status_code: int,
        resp_headers: Iterable[tuple[str, str]],
        resp_bytes: bytes | None,
        latency_ms: float,
        stream_chunks: list[str] | None = None,
    ) -> Interaction:
        clean_url = scrub_url(
            target_url,
            self.extra_sensitive_query_params,
            redact_url_patterns=self._compiled_url_patterns,
        )
        clean_req_headers = scrub_headers(req_headers, compiled=self._compiled_sensitive_headers)
        decoded_req_body, req_enc = decode_body_with_encoding(req_body_bytes)
        if self._has_body_redaction and req_enc not in {"base64", "empty"}:
            decoded_req_body = redact_body(
                decoded_req_body,
                redact_fields=self.redact_fields,
                redact_patterns=self._compiled_redact_patterns,
            )
        stored_match_on = (
            DEFAULT_MATCH_ON if self.match_on == ("method", "path", "body") else self.match_on
        )
        with self._fp_lock:
            fp = fingerprint_request(
                method,
                clean_url,
                decoded_req_body,
                headers=clean_req_headers,
                ignore_fields=self.ignore_fields,
                ignore_query_params=self.ignore_query_params,
                ignore_json_array_order=self.ignore_json_array_order,
                match_on=stored_match_on,
                match_headers=self.match_headers,
                _body_memo=self._req_fp_memo,
            )
        recorded_req = RecordedRequest(
            method=method.upper(),
            url=clean_url,
            headers=clean_req_headers,
            body=decoded_req_body,
            fingerprint=fp,
            body_encoding=req_enc,
        )

        resp_headers_list = list(resp_headers)
        clean_resp_headers = scrub_headers(
            resp_headers_list, compiled=self._compiled_sensitive_headers
        )
        content_type = ""
        for k, v in resp_headers_list:
            if k.lower() == "content-type":
                content_type = v
                break

        if stream_chunks is not None:
            chunks = (
                split_sse_chunks(stream_chunks[0])
                if len(stream_chunks) == 1
                else list(stream_chunks)
            )
            chunks_tuple = tuple(redact_stream_chunks(chunks, self._compiled_redact_patterns))
            recorded_resp = RecordedResponse(
                status_code=status_code,
                headers=clean_resp_headers,
                body=None,
                body_encoding="stream",
                stream_chunks=chunks_tuple,
            )
            llm_summary = parse_llm_interaction(
                url=clean_url,
                request_body=decoded_req_body,
                response_body=None,
                custom_pricing=self.custom_pricing,
                stream_chunks=chunks_tuple,
                content_type=content_type,
            )
        else:
            decoded_resp_body, resp_enc = decode_body_with_encoding(resp_bytes or b"")
            if self._has_body_redaction and resp_enc not in {"base64", "empty"}:
                decoded_resp_body = redact_body(
                    decoded_resp_body,
                    redact_fields=self.redact_fields,
                    redact_patterns=self._compiled_redact_patterns,
                )
            recorded_resp = RecordedResponse(
                status_code=status_code,
                headers=clean_resp_headers,
                body=decoded_resp_body,
                body_encoding=resp_enc,
            )
            llm_summary = parse_llm_interaction(
                url=clean_url,
                request_body=decoded_req_body,
                response_body=decoded_resp_body,
                custom_pricing=self.custom_pricing,
                content_type=content_type,
            )

        inter = Interaction(
            request=recorded_req,
            response=recorded_resp,
            latency_ms=latency_ms,
            llm=llm_summary,
        )
        should_autosave = False
        with self._lock:
            self._recorded.append(inter)
            self._observed_interactions.append(inter)
            self._dirty = True
            should_autosave = self.auto_save and self._active_cassette_path is not None
        if should_autosave:
            self.save_cassette()
        self._publish_interaction_event(inter, source="live")
        return inter

    def _resolve_safe_cassette_path(self, raw_rel: Any) -> Path | None:
        if not isinstance(raw_rel, str):
            return None
        cleaned = raw_rel.strip()
        if not cleaned or "\x00" in cleaned or cleaned.startswith(("/", "\\")):
            return None
        rel_path = Path(cleaned)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            return None
        base_dir = self.cassette_dir.resolve()
        candidate = (base_dir / rel_path).resolve()
        if candidate == base_dir or not candidate.is_relative_to(base_dir):
            return None
        if not is_cassette_file(candidate):
            return None
        if candidate.exists() and candidate.is_dir():
            return None
        return candidate
