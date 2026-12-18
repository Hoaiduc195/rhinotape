"""Tests for modern model pricing rates, ft: normalization, and `rhinotape pricing --resolve`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhinotape.cli import main as cli_main
from rhinotape.pricing import (
    DEFAULT_PRICING,
    PRICING_FILE_ENV,
    load_pricing_file,
    resolve_model_price,
    resolve_model_pricing_entry,
)


@pytest.mark.parametrize(
    ("model", "expected_key"),
    [
        ("claude-opus-4-5-20251101", "claude-opus-4-5"),
        ("claude-sonnet-4-5-20250929", "claude-sonnet-4-5"),
        ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
        ("gemini-2.0-flash-lite-001", "gemini-2.0-flash-lite"),
        ("gpt-5", "gpt-5"),
        ("gpt-5-mini-2025-08-07", "gpt-5-mini"),
        ("gpt-5-nano", "gpt-5-nano"),
        ("o1-2024-12-17", "o1"),
        ("o3-pro-2025-06-10", "o3-pro"),
        ("deepseek-v3", "deepseek-v3"),
        ("deepseek-r1", "deepseek-r1"),
    ],
)
def test_modern_models_resolve_to_exact_family(model: str, expected_key: str) -> None:
    entry = resolve_model_pricing_entry(model)
    assert entry is not None
    matched_key, price = entry
    assert matched_key == expected_key
    assert price == DEFAULT_PRICING[expected_key]


def test_gemini_flash_lite_does_not_overbill_as_flash() -> None:
    lite = resolve_model_price("gemini-2.0-flash-lite-001")
    standard = resolve_model_price("gemini-2.0-flash")
    assert lite is not None and standard is not None
    assert lite.input_per_million == 0.075
    assert lite.output_per_million == 0.30
    assert lite.input_per_million < standard.input_per_million


def test_fine_tuned_ft_prefix_normalization() -> None:
    entry = resolve_model_pricing_entry("ft:gpt-4o-mini-2024-07-18:my-org:custom:abc123")
    assert entry == ("gpt-4o-mini", DEFAULT_PRICING["gpt-4o-mini"])
    prefixed = resolve_model_pricing_entry("openai/ft:gpt-4o-mini-2024-07-18:org:suffix:id")
    assert prefixed == ("gpt-4o-mini", DEFAULT_PRICING["gpt-4o-mini"])


@pytest.mark.parametrize("bad_key", ["", "   ", "\t\n"])
def test_load_pricing_file_rejects_blank_model_keys(tmp_path: Path, bad_key: str) -> None:
    path = tmp_path / "pricing.json"
    path.write_text(
        json.dumps({bad_key: {"input_per_million": 1.0, "output_per_million": 2.0}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-empty"):
        load_pricing_file(path)


def test_cli_pricing_resolve_text_and_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli_main(["pricing", "--resolve", "gemini-2.0-flash-lite-001"]) == 0
    out = capsys.readouterr().out
    assert "Matched key: gemini-2.0-flash-lite" in out
    assert "$0.0750" in out

    assert cli_main(["pricing", "--resolve", "ft:gpt-4o-mini-2024-07-18:org:s:1", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["matched_key"] == "gpt-4o-mini"
    assert payload["pricing"]["input_per_million"] == 0.15
    assert payload["deprecation_notice"] is None

    assert cli_main(["pricing", "--resolve", "claude-3-5-sonnet-20240620", "--json"]) == 0
    dep_payload = json.loads(capsys.readouterr().out)
    assert dep_payload["matched_key"] == "claude-3-5-sonnet"
    assert dep_payload["deprecation_notice"] is not None

    assert cli_main(["pricing", "--resolve", "gpt-4.5-preview", "--json"]) == 1
    unpriced_dep = json.loads(capsys.readouterr().out)
    assert unpriced_dep["matched_key"] is None
    assert unpriced_dep["deprecation_notice"] is not None

    custom_file = tmp_path / "custom.json"
    custom_file.write_text(
        json.dumps({"my-internal-llm": {"input_per_million": 0.42, "output_per_million": 0.84}}),
        encoding="utf-8",
    )
    monkeypatch.setenv(PRICING_FILE_ENV, str(custom_file))
    assert cli_main(["pricing", "--resolve", "my-internal-llm-v2", "--json"]) == 0
    custom_payload = json.loads(capsys.readouterr().out)
    assert custom_payload["matched_key"] == "my-internal-llm"
    assert custom_payload["pricing"]["input_per_million"] == 0.42

    assert cli_main(["pricing", "--resolve", "totally-unknown-model"]) == 1
    assert "No pricing entry found" in capsys.readouterr().out
