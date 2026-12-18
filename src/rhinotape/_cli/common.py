"""Shared CLI I/O, validation, and cassette discovery helpers."""

from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from rhinotape.cassette import Cassette


def write_text_atomic(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Atomically write text to ``path`` via a same-directory temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            handle.write(text)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Atomically write raw bytes to ``path`` via a same-directory temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def ensure_safe_stdio() -> None:
    """Prevent UnicodeEncodeError when emitting non-ASCII JSON/text under C/ASCII locales."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        encoding = (getattr(stream, "encoding", None) or "").lower()
        errors = getattr(stream, "errors", None) or ""
        try:
            if encoding and encoding.replace("_", "-") not in {"utf-8", "utf8"}:
                if errors != "replace":
                    reconfigure(errors="replace")
        except (OSError, ValueError, AttributeError):
            pass


def validate_non_negative_float(flag: str, value: float | None) -> str | None:
    if value is not None and (not math.isfinite(value) or value < 0.0):
        return f"Error: {flag} must be a finite number >= 0."
    return None


def parse_csv_flags(raw_values: list[str] | None) -> list[str]:
    result: list[str] = []
    for item in raw_values or ():
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned:
                result.append(cleaned)
    return result


def cassette_stats(cassette: Cassette) -> dict[str, Any]:
    return cassette.stats()


def cassette_stem(path: Path) -> str:
    name = path.name
    lower = name.lower()
    for suffix in (".tape.json.gz.enc", ".tape.json.enc", ".tape.json.gz", ".tape.json"):
        if lower.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def collect_safe_cassettes(target: Path) -> list[Path]:
    """Return cassette files under ``target``, rejecting symlinks escaping ``target``."""
    from rhinotape.cassette import iter_cassette_files

    if target.is_file():
        return [target]
    root_resolved = target.resolve()
    safe: list[Path] = []
    for cand in iter_cassette_files(target):
        if cand.is_symlink():
            if not cand.resolve().is_relative_to(root_resolved):
                continue
            # Also skip symlinks to avoid replacing links during mutating writes.
            continue
        if cand.resolve().is_relative_to(root_resolved):
            safe.append(cand)
    return safe
