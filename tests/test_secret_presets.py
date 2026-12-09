"""Secret presets selectable through redact_pii (issue #15)."""

from __future__ import annotations

import time

import pytest

from rhinotape.scrubbing import (
    BUILTIN_SECRET_PATTERNS,
    PII_PRESETS,
    SECRET_PRESETS,
    redact_text,
    resolve_pii_patterns,
)

# Fake values built at runtime so no literal credential is committed.
_BODY = "Ab3dE5gH7jK9mN1pQ2rS4tU6vW8xY0z" * 3
FAKES = {
    "openai_key": "sk-" + "proj-" + _BODY[:48],
    "anthropic_key": "sk-" + "ant-api03-" + _BODY[:40],
    "aws_access_key": "AK" + "IA" + "IOSFODNN7EXAMPLE",
    "github_token": "gh" + "p_" + _BODY[:36],
    "google_api_key": "AI" + "za" + _BODY[:35],
}


@pytest.mark.parametrize(("preset", "secret"), sorted(FAKES.items()))
def test_each_preset_redacts_its_secret_in_a_body(preset: str, secret: str) -> None:
    text = f'{{"tool_output": "OPENAI_API_KEY={secret} loaded"}}'
    out = redact_text(text, resolve_pii_patterns(preset))
    assert secret not in out
    assert "[REDACTED" in out


def test_secrets_alias_expands_to_every_builtin_secret_pattern() -> None:
    patterns = resolve_pii_patterns("secrets")
    assert patterns == tuple(p for _, p in BUILTIN_SECRET_PATTERNS)
    assert set(SECRET_PRESETS) == {name for name, _ in BUILTIN_SECRET_PATTERNS}
    text = " ".join(FAKES.values())
    out = redact_text(text, patterns)
    assert not any(secret in out for secret in FAKES.values())


def test_secrets_combine_with_pii_presets_without_duplicates() -> None:
    patterns = resolve_pii_patterns(("secrets", "email", "SECRETS", "openai_key", " email "))
    assert len(patterns) == len(SECRET_PRESETS) + 1
    out = redact_text(f"me@example.com {FAKES['github_token']}", patterns)
    assert "me@example.com" not in out and FAKES["github_token"] not in out


def test_aws_key_is_an_alias_for_aws_access_key() -> None:
    assert resolve_pii_patterns("aws_key") == resolve_pii_patterns("aws_access_key")


def test_all_and_true_keep_meaning_the_pii_presets() -> None:
    assert resolve_pii_patterns("all") == tuple(PII_PRESETS.values())
    assert resolve_pii_patterns(True) == tuple(PII_PRESETS.values())
    combined = resolve_pii_patterns(("all", "secrets"))
    assert combined == (*PII_PRESETS.values(), *SECRET_PRESETS.values())
    assert set(resolve_pii_patterns(("secrets", "all"))) == set(combined)


def test_unknown_preset_error_lists_the_secret_presets() -> None:
    with pytest.raises(ValueError, match="secrets") as exc:
        resolve_pii_patterns("not_a_preset")
    assert "openai_key" in str(exc.value)


@pytest.mark.parametrize(
    "benign",
    [
        "The quick brown fox jumps over the lazy dog; task-ant-shaped prose.",
        "550e8400-e29b-41d4-a716-446655440000",
        "sha256: 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
        "ghp_short",
        "AKIA123",
        "risk-assessment notes and sk-short",
    ],
)
def test_secrets_do_not_over_redact_ordinary_text(benign: str) -> None:
    assert redact_text(benign, resolve_pii_patterns("secrets")) == benign


def test_secret_presets_stay_linear_on_adversarial_input() -> None:
    hostile = ("sk-" + "a" * 5000 + "!") * 20 + ("ghp_" + "b" * 5000 + "-") * 20 + "AIza" * 20000
    start = time.perf_counter()
    redact_text(hostile, resolve_pii_patterns("secrets"))
    assert time.perf_counter() - start < 2.0
