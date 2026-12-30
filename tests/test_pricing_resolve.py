"""Tests for modern model pricing rates, ft: normalization, and `rhinotape pricing --resolve`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape.pricing as pricing_mod
from rhinotape.cli import main as cli_main
from rhinotape.pricing import (
    DEFAULT_PRICING,
    PRICING_FILE_ENV,
    ModelPrice,
    estimate_cost_usd,
    load_pricing_file,
    resolve_model_price,
    resolve_model_pricing_entry,
)


@pytest.fixture(autouse=True)
def _clear_pricing_file_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ignore any ``RHINOTAPE_PRICING_FILE`` inherited from the environment."""
    monkeypatch.delenv(PRICING_FILE_ENV, raising=False)


@pytest.mark.parametrize(
    ("model", "expected_key"),
    [
        ("claude-opus-4-5-20251101", "claude-opus-4-5"),
        ("claude-sonnet-4-5-20250929", "claude-sonnet-4-5"),
        ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
        ("gemini-2.0-flash-lite-001", "gemini-2.0-flash-lite"),
        ("gpt-5", "gpt-5"),
        ("gpt-5-2025-08-07", "gpt-5"),
        ("gpt-5-mini-2025-08-07", "gpt-5-mini"),
        ("gpt-5-nano", "gpt-5-nano"),
        ("o1-2024-12-17", "o1"),
        ("o3-pro-2025-06-10", "o3-pro"),
        ("deepseek-v3", "deepseek-v3"),
        ("deepseek-v3-0324", "deepseek-v3"),
        ("deepseek-ai/DeepSeek-V3-0324", "deepseek-v3"),
        ("deepseek-r1", "deepseek-r1"),
        ("deepseek-r1-0528", "deepseek-r1"),
        ("deepseek-ai/DeepSeek-R1-0528", "deepseek-r1"),
        ("deepseek-r1-20250528", "deepseek-r1"),
        ("deepseek-r1-2025-05-28", "deepseek-r1"),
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

    assert cli_main(["pricing", "--resolve", "gpt-5-2025-08-07", "--json"]) == 0
    gpt5_snap = json.loads(capsys.readouterr().out)
    assert gpt5_snap["matched_key"] == "gpt-5"
    assert gpt5_snap["pricing"]["input_per_million"] == 1.25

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


@pytest.mark.parametrize(
    "model",
    [
        "gpt-5-pro",
        "gpt-5-pro-2025-10-06",
        "o1-mini",
        "o1-mini-2024-09-12",
        "gpt-5.2",
        "gpt-5.2-2025-12-11",
        "openai/gpt-5.2-2025-12-11",
        "ft:gpt-5.2-2025-12-11:my-org:custom:abc123",
        "deepseek-v3.1",
        "deepseek-v3-base",
        "deepseek-ai/DeepSeek-V3-Base",
        "claude-opus-4.6",
        "deepseek-r1-distill-qwen-7b",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "deepseek-r1-distill-llama-70b",
        "deepseek-r1-0528-qwen3-8b",
        "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    ],
)
def test_unpriced_variants_and_dotted_versions_do_not_inherit_base_rates(model: str) -> None:
    assert resolve_model_pricing_entry(model) is None
    assert resolve_model_price(model) is None
    assert estimate_cost_usd(model, 1_000_000, 1_000_000) == 0.0


def test_unpriced_variant_and_dotted_version_cli_exit_code_and_deprecation_notice(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for dotted_model in ("gpt-5.2", "gpt-5.2-2025-12-11"):
        assert cli_main(["pricing", "--resolve", dotted_model, "--json"]) == 1
        dotted_payload = json.loads(capsys.readouterr().out)
        assert dotted_payload["model"] == dotted_model
        assert dotted_payload["matched_key"] is None
        assert dotted_payload["pricing"] is None

    assert cli_main(["pricing", "--resolve", "gpt-5-pro", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["matched_key"] is None

    assert cli_main(["pricing", "--resolve", "o1-mini", "--json"]) == 1
    deprecated = json.loads(capsys.readouterr().out)
    assert deprecated["matched_key"] is None
    assert deprecated["deprecation_notice"] is not None


def test_distill_cli_exit_code_and_explicit_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    distill = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    qwen3 = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
    for model in (distill, "deepseek-r1-distill-qwen-7b", qwen3, "deepseek-r1-0528-qwen3-8b"):
        assert cli_main(["pricing", "--resolve", model, "--json"]) == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["matched_key"] is None
        assert payload["pricing"] is None

    assert cli_main(["pricing", "--resolve", "deepseek-r1-0528", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["matched_key"] == "deepseek-r1"

    own = ModelPrice(input_per_million=0.1, output_per_million=0.2)
    assert resolve_model_pricing_entry(distill, {"deepseek-r1-distill-qwen-7b": own}) == (
        "deepseek-r1-distill-qwen-7b",
        own,
    )
    # A user-defined family key keeps prefix matching for its own Distill variants.
    assert resolve_model_pricing_entry("deepseek-r1-distill-llama-70b", {"deepseek-r1": own}) == (
        "deepseek-r1",
        own,
    )
    assert resolve_model_pricing_entry(qwen3, {"deepseek-r1-0528-qwen3-8b": own}) == (
        "deepseek-r1-0528-qwen3-8b",
        own,
    )

    override = tmp_path / "pricing.json"
    override.write_text(
        json.dumps(
            {"deepseek-r1-distill-qwen-7b": {"input_per_million": 0.1, "output_per_million": 0.2}}
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(PRICING_FILE_ENV, str(override))
    assert cli_main(["pricing", "--resolve", distill, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["matched_key"] == "deepseek-r1-distill-qwen-7b"
    assert payload["pricing"]["input_per_million"] == 0.1


def test_dated_snapshots_and_explicit_overrides_still_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert resolve_model_pricing_entry("gpt-5-2025-08-07") == ("gpt-5", DEFAULT_PRICING["gpt-5"])
    assert resolve_model_pricing_entry("o1-2024-12-17") == ("o1", DEFAULT_PRICING["o1"])

    override = tmp_path / "pricing.json"
    override.write_text(
        json.dumps(
            {
                "gpt-5-pro": {"input_per_million": 15.0, "output_per_million": 120.0},
                "gpt-5.2": {"input_per_million": 1.75, "output_per_million": 14.0},
            }
        ),
        encoding="utf-8",
    )
    calls = 0
    orig_load = pricing_mod.load_pricing_file

    def counting_load(path: str | Path) -> dict[str, ModelPrice]:
        nonlocal calls
        calls += 1
        return orig_load(path)

    monkeypatch.setattr(pricing_mod, "load_pricing_file", counting_load)
    monkeypatch.setenv(PRICING_FILE_ENV, str(override))

    assert cli_main(["pricing", "--resolve", "gpt-5.2", "--json"]) == 0
    gpt52_cli = json.loads(capsys.readouterr().out)
    assert gpt52_cli["matched_key"] == "gpt-5.2"
    assert gpt52_cli["pricing"]["input_per_million"] == 1.75
    assert calls == 1

    assert cli_main(["pricing", "--resolve", "gpt-5.2-2025-12-11", "--json"]) == 0
    gpt52_snap_cli = json.loads(capsys.readouterr().out)
    assert gpt52_snap_cli["matched_key"] == "gpt-5.2"
    assert gpt52_snap_cli["pricing"]["output_per_million"] == 14.0
    assert calls == 1

    # User-defined keys keep their prefix matching, including for tier suffixes.
    assert cli_main(["pricing", "--resolve", "gpt-5.2-pro", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["matched_key"] == "gpt-5.2"

    for model in ("gpt-5-pro", "gpt-5-pro-2025-10-06"):
        entry = resolve_model_pricing_entry(model)
        assert entry is not None
        assert entry[0] == "gpt-5-pro"
        assert entry[1].input_per_million == 15.0

    custom_52 = ModelPrice(input_per_million=2.0, output_per_million=16.0)
    assert resolve_model_pricing_entry("gpt-5.2-2025-12-11", {"gpt-5.2": custom_52}) == (
        "gpt-5.2",
        custom_52,
    )
    assert estimate_cost_usd(
        "gpt-5.2-2025-12-11", 1_000_000, 1_000_000, {"gpt-5.2": custom_52}
    ) == pytest.approx(18.0)

    custom = resolve_model_pricing_entry(
        "o1-mini", {"o1-mini": ModelPrice(input_per_million=1.1, output_per_million=4.4)}
    )
    assert custom is not None and custom[0] == "o1-mini"


@pytest.mark.parametrize("model", ["acme.v1", "acme-mini"])
def test_programmatic_custom_key_keeps_prefix_matching(model: str) -> None:
    price = ModelPrice(7.0, 8.0)
    assert resolve_model_price(model, {"acme": price}) == price


@pytest.mark.parametrize("model", ["acme.v1", "acme-mini"])
def test_pricing_file_custom_key_keeps_prefix_matching(
    model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pricing_file = tmp_path / "pricing.json"
    pricing_file.write_text(
        json.dumps({"acme": {"input_per_million": 7.0, "output_per_million": 8.0}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("RHINOTAPE_PRICING_FILE", str(pricing_file))
    assert resolve_model_price(model) == ModelPrice(7.0, 8.0)


def test_unrelated_custom_key_leaves_builtin_safeguards() -> None:
    custom = {"acme": ModelPrice(7.0, 8.0)}
    assert resolve_model_price("gpt-5.2", custom) is None
    assert resolve_model_price("gpt-5-pro", custom) is None


def test_provider_prefixed_fine_tuned_override_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ft_key = "ft:gpt-4o-mini-2024-07-18:org:suffix:id"
    pricing_file = tmp_path / "ft_pricing.json"
    pricing_file.write_text(
        json.dumps({ft_key: {"input_per_million": 9.0, "output_per_million": 12.0}}),
        encoding="utf-8",
    )
    monkeypatch.setenv(PRICING_FILE_ENV, str(pricing_file))

    for spelling in (ft_key, f"openai/{ft_key}"):
        assert estimate_cost_usd(spelling, 1_000_000, 1_000_000) == pytest.approx(21.0)
        assert cli_main(["pricing", "--resolve", spelling, "--json"]) == 0
        resolved = json.loads(capsys.readouterr().out)
        assert resolved["matched_key"] == ft_key
        assert resolved["pricing"]["input_per_million"] == 9.0
        assert resolved["pricing"]["output_per_million"] == 12.0

    # A different fine-tuned job ID does not match `:id` and still falls back to base `gpt-4o-mini`.
    other_ft = "openai/ft:gpt-4o-mini-2024-07-18:org:suffix:id2"
    assert estimate_cost_usd(other_ft, 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert cli_main(["pricing", "--resolve", other_ft, "--json"]) == 0
    fallback = json.loads(capsys.readouterr().out)
    assert fallback["matched_key"] == "gpt-4o-mini"

    # Prefix override on `ft:gpt-4o-mini` also applies equally to bare and provider-prefixed IDs.
    ft_family_rate = ModelPrice(input_per_million=3.0, output_per_million=12.0)
    for spelling in (other_ft, other_ft.removeprefix("openai/")):
        assert resolve_model_pricing_entry(spelling, {"ft:gpt-4o-mini": ft_family_rate}) == (
            "ft:gpt-4o-mini",
            ft_family_rate,
        )


def test_deepseek_v3_base_cli_exit_code_and_explicit_override(
    capsys: pytest.CaptureFixture[str],
) -> None:
    own = ModelPrice(7.0, 8.0)
    for model in ("deepseek-v3-base", "deepseek-ai/DeepSeek-V3-Base"):
        assert cli_main(["pricing", "--resolve", model, "--json"]) == 1
        assert json.loads(capsys.readouterr().out)["matched_key"] is None
        assert resolve_model_pricing_entry(model, {"deepseek-v3-base": own}) == (
            "deepseek-v3-base",
            own,
        )
