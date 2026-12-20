"""Rhinotape CLI verification."""

from __future__ import annotations

import base64
import json
import math
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rhinotape.cassette import (
    Cassette,
    iter_cassette_files,
)
from rhinotape.models import TapeError
from rhinotape.pricing import get_deprecation_notice
from rhinotape.scrubbing import (
    BUILTIN_SECRET_PATTERNS as _BUILTIN_SECRET_PATTERNS,
)
from rhinotape.scrubbing import PII_PRESETS

if TYPE_CHECKING:
    from rhinotape.sarif import SecretScanCache

from rhinotape._cli.common import _write_text_atomic


def _body_to_scan_text(body: Any) -> str:
    if body is None:
        return ""
    if isinstance(body, str):
        return body
    try:
        return json.dumps(body, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(body)


def _scan_text_for_secrets(
    text: str,
    location: str,
    patterns: list[tuple[str, re.Pattern[str]]],
) -> list[dict[str, str]]:
    if not text:
        return []
    hits: list[dict[str, str]] = []
    for name, regex in patterns:
        if regex.search(text):
            hits.append({"pattern": name, "location": location})
    return hits


def _body_to_secret_scan_text(body: Any, encoding: str) -> str:
    if encoding == "empty" or body is None:
        return ""
    if encoding == "base64":
        if not isinstance(body, str) or not body:
            return ""
        try:
            decoded = base64.b64decode(body, validate=False)
        except (ValueError, TypeError):
            return body
        return decoded.decode("utf-8", errors="ignore")
    return _body_to_scan_text(body)


def _scan_cassette_secrets(
    cassette: Cassette,
    patterns: list[tuple[str, re.Pattern[str]]],
    *,
    cache: SecretScanCache | None = None,
) -> list[dict[str, str]]:
    if cache is not None:
        return cache.scan_cassette(cassette)
    from rhinotape.sarif import SecretScanCache

    return SecretScanCache(patterns).scan_cassette(cassette)


def _parse_age_to_timedelta(raw: str) -> timedelta:
    """Parse a duration string like '30d', '12h', '2w', or plain numeric days '30'."""
    text = raw.strip().lower()
    if not text:
        raise ValueError("--max-age must be a non-negative duration like '30d', '12h', or '30'.")
    unit = "d"
    num_str = text
    if text[-1] in ("d", "h", "w"):
        unit = text[-1]
        num_str = text[:-1].strip()
    try:
        value = float(num_str)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --max-age value {raw!r}; expected e.g. '30d', '12h', '2w', or '30'."
        ) from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"--max-age must be finite and >= 0, got {raw!r}.")
    try:
        if unit == "h":
            return timedelta(hours=value)
        if unit == "w":
            return timedelta(weeks=value)
        return timedelta(days=value)
    except OverflowError as exc:
        raise ValueError(f"--max-age value {raw!r} is out of range.") from exc


def _cassette_recorded_datetime(cassette: Cassette, path: Path) -> datetime:
    if cassette.recorded_at:
        raw = cassette.recorded_at
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def _cmd_verify(
    targets: list[Path],
    *,
    check_secrets: bool = False,
    check_pii: bool = False,
    secret_patterns: list[str] | None = None,
    max_age: str | None = None,
    warn_deprecated_models: bool = False,
    fail_on_deprecated_models: bool = False,
    verify_signatures: bool = False,
    signing_key: str | None = None,
    as_json: bool = False,
    fmt: str | None = None,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Validate .tape.json(.gz/.enc) cassettes for schema, secrets, staleness, and signatures."""
    from rhinotape.sarif import SecretScanCache, render_verify_sarif

    eff_fmt = "json" if as_json else (fmt or "text")
    is_machine = eff_fmt in {"json", "sarif"}
    if output is not None and output.exists() and output.is_dir():
        print(f"Error: output path is an existing directory: {output}", file=sys.stderr)
        return 1
    if not targets:
        targets = [Path(".")]
    for target in targets:
        if not target.exists():
            print(f"Error: path not found: {target}", file=sys.stderr)
            return 1

    max_age_delta: timedelta | None = None
    if max_age is not None:
        try:
            max_age_delta = _parse_age_to_timedelta(max_age)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    compiled_patterns: list[tuple[str, re.Pattern[str]]] = []
    if check_secrets or secret_patterns:
        compiled_patterns.extend(_BUILTIN_SECRET_PATTERNS)
        for idx, pat in enumerate(secret_patterns or (), start=1):
            compiled_patterns.append((f"custom_{idx}", re.compile(pat)))
    if check_pii:
        for pii_name, pii_pat in PII_PRESETS.items():
            compiled_patterns.append((f"pii_{pii_name}", pii_pat))

    files_set: set[Path] = set()
    for target in targets:
        if target.is_file():
            files_set.add(target)
        else:
            files_set.update(iter_cassette_files(target))
    files = sorted(files_set)
    schema_errors: list[dict[str, str]] = []
    secret_findings: list[dict[str, str]] = []
    stale_findings: list[dict[str, Any]] = []
    deprecated_findings: list[dict[str, str]] = []
    signature_errors: list[dict[str, str]] = []
    now_utc = datetime.now(timezone.utc)
    check_deprecated = warn_deprecated_models or fail_on_deprecated_models
    secret_scanner = SecretScanCache(compiled_patterns) if compiled_patterns else None

    for file_path in files:
        try:
            cassette = Cassette.load(file_path, encryption_key=encryption_key)
        except TapeError as exc:
            schema_errors.append({"path": str(file_path), "error": str(exc)})
            if not is_machine:
                print(f"FAIL {file_path}: {exc}", file=sys.stderr)
            continue
        for issue in cassette.validate():
            schema_errors.append({"path": str(file_path), "error": issue})
            if not is_machine:
                print(f"FAIL {file_path}: {issue}", file=sys.stderr)
        if verify_signatures or signing_key is not None:
            try:
                sig_ok = cassette.verify_signature(signing_key)
            except TapeError as exc:
                sig_ok = False
                err_msg = str(exc)
            else:
                err_msg = "missing or invalid HMAC-SHA256 cassette signature" if not sig_ok else ""
            if not sig_ok:
                signature_errors.append({"path": str(file_path), "error": err_msg})
                if not is_machine:
                    print(f"SIGNATURE FAIL {file_path}: {err_msg}", file=sys.stderr)
        if secret_scanner is not None:
            for hit in secret_scanner.scan_cassette(cassette):
                entry = {"path": str(file_path), **hit}
                secret_findings.append(entry)
                if not is_machine:
                    print(
                        f"SECRET {file_path} [{hit['pattern']}] at {hit['location']}",
                        file=sys.stderr,
                    )
        if max_age_delta is not None:
            recorded_dt = _cassette_recorded_datetime(cassette, file_path)
            age = now_utc - recorded_dt
            if age > max_age_delta:
                age_days = round(age.total_seconds() / 86400.0, 2)
                stale_findings.append(
                    {
                        "path": str(file_path),
                        "recorded_at": recorded_dt.isoformat(),
                        "age_days": age_days,
                        "max_age": max_age,
                    }
                )
                if not is_machine:
                    print(
                        f"STALE {file_path}: recorded {age_days:.2f}d ago "
                        f"(exceeds --max-age {max_age})",
                        file=sys.stderr,
                    )
        if check_deprecated:
            seen_models: set[str] = set()
            for inter in cassette.interactions:
                model = inter.llm.model
                if not model:
                    continue
                model_key = model.lower().strip()
                if model_key in seen_models:
                    continue
                seen_models.add(model_key)
                notice = get_deprecation_notice(model)
                if notice is not None:
                    deprecated_findings.append(
                        {"path": str(file_path), "model": model, "notice": notice}
                    )
                    if not is_machine:
                        level = "FAIL" if fail_on_deprecated_models else "WARN"
                        print(
                            f"{level} DEPRECATED {file_path} [{model}]: {notice}",
                            file=sys.stderr,
                        )

    ok = (
        not schema_errors
        and not secret_findings
        and not stale_findings
        and not signature_errors
        and (not fail_on_deprecated_models or not deprecated_findings)
    )
    if eff_fmt == "sarif":
        sarif_text = render_verify_sarif(
            schema_errors=schema_errors,
            secret_findings=secret_findings,
            stale_findings=stale_findings,
            deprecated_findings=deprecated_findings,
            signature_errors=signature_errors,
            fail_on_deprecated_models=fail_on_deprecated_models,
        )
        if output is not None:
            _write_text_atomic(output, sarif_text)
        else:
            sys.stdout.write(sarif_text)
        return 0 if ok else 1

    if eff_fmt == "json":
        json_text = (
            json.dumps(
                {
                    "ok": ok,
                    "checked_files": len(files),
                    "schema_errors": schema_errors,
                    "secret_findings": secret_findings,
                    "stale_findings": stale_findings,
                    "deprecated_findings": deprecated_findings,
                    "signature_errors": signature_errors,
                },
                indent=2,
            )
            + "\n"
        )
        if output is not None:
            _write_text_atomic(output, json_text)
        else:
            sys.stdout.write(json_text)
        return 0 if ok else 1

    if not ok:
        parts = [
            f"{len(schema_errors)} invalid cassette(s)",
            f"{len(secret_findings)} secret finding(s)",
        ]
        if stale_findings:
            parts.append(f"{len(stale_findings)} stale cassette(s)")
        if signature_errors:
            parts.append(f"{len(signature_errors)} signature failure(s)")
        if fail_on_deprecated_models and deprecated_findings:
            parts.append(f"{len(deprecated_findings)} deprecated model(s)")
        print(
            f"Verification failed: {', '.join(parts)} across {len(files)} file(s).",
            file=sys.stderr,
        )
        return 1
    label = str(targets[0]) if len(targets) == 1 else f"{len(targets)} targets"
    suffix = (
        f" ({len(deprecated_findings)} deprecated model warning(s))" if deprecated_findings else ""
    )
    print(f"OK: verified {len(files)} cassette(s) in {label}{suffix}.")
    return 0
