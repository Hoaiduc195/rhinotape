"""Rhinotape CLI common."""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.crypto import (
    is_encrypted_cassette_path,
    is_encrypted_envelope,
    resolve_encryption_key,
)
from rhinotape.scrubbing import resolve_pii_patterns

PSEUDO_SALT_ENV = "RHINOTAPE_PSEUDO_SALT"
SUPPORTED_DATASET_FORMATS: tuple[str, ...] = (
    "openai",
    "anthropic",
    "sharegpt",
    "alpaca",
    "dpo",
)


class _NoopParser:
    """Zero-allocation sink skipping non-target subparsers during single-command CLI runs."""

    __slots__ = ()

    def add_argument(self, *args: Any, **kwargs: Any) -> _NoopParser:
        return self

    def add_subparsers(self, *args: Any, **kwargs: Any) -> _NoopParser:
        return self

    def add_parser(self, *args: Any, **kwargs: Any) -> _NoopParser:
        return self


_NOOP_PARSER = _NoopParser()


class _FilteredSubparsers:
    __slots__ = ("_real_sub", "_target", "matched")

    def __init__(self, real_sub: Any, target_command: str) -> None:
        self._real_sub = real_sub
        self._target = target_command
        self.matched = False

    def add_parser(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if name == self._target or self._target in kwargs.get("aliases", ()):
            self.matched = True
            return self._real_sub.add_parser(name, *args, **kwargs)
        return _NOOP_PARSER


def _add_cassette_key(parser: argparse.ArgumentParser | _NoopParser) -> None:
    if isinstance(parser, _NoopParser):
        return
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--encryption-key",
        help="Cassette decryption passphrase (defaults to RHINOTAPE_ENCRYPTION_KEY).",
    )
    group.add_argument(
        "--encryption-key-file",
        type=Path,
        help="Read a UTF-8 passphrase from a file instead of RHINOTAPE_ENCRYPTION_KEY.",
    )


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _validate_non_negative_float(flag: str, value: float | None) -> str | None:
    if value is not None and (not math.isfinite(value) or value < 0.0):
        return f"Error: {flag} must be a finite number >= 0."
    return None


def _parse_csv_flags(raw_values: list[str] | None) -> list[str]:
    result: list[str] = []
    for item in raw_values or ():
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned:
                result.append(cleaned)
    return result


def _cassette_stats(cassette: Cassette) -> dict[str, Any]:
    return cassette.stats()


def _cassette_stem(path: Path) -> str:
    name = path.name
    lower = name.lower()
    for suffix in (".tape.json.gz.enc", ".tape.json.enc", ".tape.json.gz", ".tape.json"):
        if lower.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _get_header_ci(headers: dict[str, str], name: str, default: str = "") -> str:
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            return v
    return default


def _rewrite_encryption_key(path: Path, key: str | None) -> str | bytes | None:
    """Keep encrypted envelopes encrypted without encrypting plain siblings."""
    if is_encrypted_cassette_path(path.name) or is_encrypted_envelope(path.read_bytes()):
        return key if key is not None else resolve_encryption_key()
    return None


def _pii_presets_invalid(effective_pii: bool | list[str]) -> bool:
    """Print an error and return True when --redact-pii names an unknown preset."""
    try:
        resolve_pii_patterns(effective_pii)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return True
    return False
