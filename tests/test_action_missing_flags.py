"""Reproduction test for missing flags in action.yml composite workflow.

This test demonstrates that the action.yml is missing:
1. --warn-deprecated-models flag for verify mode
2. --max-cost-increase flag for diff/compare mode (absolute cost increase)
"""

from pathlib import Path


def test_action_yml_has_warn_deprecated_models_input():
    """Test that action.yml has warn-deprecated-models input for verify mode."""
    repo_root = Path(__file__).resolve().parents[1]
    action_yml = repo_root / "action.yml"
    raw = action_yml.read_text(encoding="utf-8")

    # Check that warn-deprecated-models input exists
    assert "warn-deprecated-models:" in raw, (
        "action.yml missing 'warn-deprecated-models' input for verify mode"
    )
    # Check it has description and default
    assert "description:" in raw
    assert "default:" in raw


def test_action_yml_has_max_cost_increase_input():
    """Test that action.yml has max-cost-increase input for diff/compare mode."""
    repo_root = Path(__file__).resolve().parents[1]
    action_yml = repo_root / "action.yml"
    raw = action_yml.read_text(encoding="utf-8")

    # Check that max-cost-increase input exists (absolute cost increase)
    assert "max-cost-increase:" in raw, (
        "action.yml missing 'max-cost-increase' input for diff/compare mode"
    )


def test_action_yml_verify_uses_warn_deprecated_models():
    """Test that verify mode in action.yml passes --warn-deprecated-models flag."""
    repo_root = Path(__file__).resolve().parents[1]
    action_yml = repo_root / "action.yml"
    raw = action_yml.read_text(encoding="utf-8")

    # Check that verify case uses WARN_DEPRECATED_MODELS env var
    assert "WARN_DEPRECATED_MODELS" in raw, (
        "action.yml verify mode doesn't use WARN_DEPRECATED_MODELS env var"
    )
    assert "--warn-deprecated-models" in raw, (
        "action.yml verify mode doesn't pass --warn-deprecated-models flag"
    )


def test_action_yml_diff_uses_max_cost_increase():
    """Test that diff mode in action.yml passes --max-cost-increase flag."""
    repo_root = Path(__file__).resolve().parents[1]
    action_yml = repo_root / "action.yml"
    raw = action_yml.read_text(encoding="utf-8")

    # Check that diff case uses MAX_COST_INCREASE env var
    assert "MAX_COST_INCREASE" in raw, "action.yml diff mode doesn't use MAX_COST_INCREASE env var"
    assert "--max-cost-increase" in raw, (
        "action.yml diff mode doesn't pass --max-cost-increase flag"
    )


def test_action_yml_compare_uses_max_cost_increase():
    """Test that compare mode in action.yml passes --max-cost-increase-pct flag."""
    repo_root = Path(__file__).resolve().parents[1]
    action_yml = repo_root / "action.yml"
    raw = action_yml.read_text(encoding="utf-8")

    # Check that compare case uses MAX_COST_INCREASE_PCT env var (already exists)
    assert "MAX_COST_INCREASE_PCT" in raw, (
        "action.yml compare mode doesn't use MAX_COST_INCREASE_PCT env var"
    )
    assert "--max-cost-increase-pct" in raw, (
        "action.yml compare mode doesn't pass --max-cost-increase-pct flag"
    )
