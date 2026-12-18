"""Tests for PEP 562 lazy exports, CLI modular registry, and startup hygiene."""

from __future__ import annotations

import subprocess
import sys

import pytest

import rhinotape
from rhinotape._cli.extensions import EXTENSION_COMMAND_NAMES, EXTENSION_ORDER
from rhinotape.cli import _CORE_COMMANDS, build_parser


def test_lazy_getattr_caches_and_raises_on_unknown() -> None:
    assert "TapeSession" in dir(rhinotape)
    assert hasattr(rhinotape, "TapeSession")
    with pytest.raises(AttributeError, match="has no attribute 'definitely_not_a_symbol'"):
        _ = rhinotape.definitely_not_a_symbol


def test_import_rhinotape_does_not_eagerly_load_audit_modules() -> None:
    code = (
        "import sys, rhinotape; "
        "loaded = [m for m in sys.modules if m.startswith('rhinotape.')]; "
        "assert 'rhinotape.a2a_audit' not in loaded, loaded; "
        "assert 'rhinotape.server' not in loaded, loaded; "
        "assert 'rhinotape.cas_store' not in loaded, loaded; "
        "assert rhinotape.__version__; "
        "print(len(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert int(proc.stdout.strip()) <= 3


def test_build_parser_single_command_fast_path() -> None:
    for cmd in ("verify", "inspect", "serve", "run", "merge", "doctor", "bundle", "lineage"):
        parser = build_parser(only_command=cmd)
        sub_actions = [
            a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)
        ]
        assert len(sub_actions) == 1
        assert list(sub_actions[0].choices.keys()) == [cmd]

    assert not (_CORE_COMMANDS & EXTENSION_COMMAND_NAMES)
    assert len(EXTENSION_ORDER) == len(EXTENSION_COMMAND_NAMES)
