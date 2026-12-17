"""Tests for LPT load-balanced CI cassette suite sharding and matrix planner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape.cli import main as cli_main
from rhinotape.mock import CassetteBuilder
from rhinotape.sharding import (
    plan_suite_shards,
    render_github_shard_matrix,
    select_shard_files,
)


def _populate_skewed_suite(suite_dir: Path) -> list[Path]:
    suite_dir.mkdir(parents=True, exist_ok=True)
    heavy = suite_dir / "a_heavy.tape.json"
    b_heavy = CassetteBuilder(heavy)
    for idx in range(6):
        b_heavy.add_openai_chat(f"h{idx}", reply="ok", latency_ms=200.0)
    b_heavy.save()

    med = suite_dir / "b_medium.tape.json"
    b_med = CassetteBuilder(med)
    for idx in range(4):
        b_med.add_openai_chat(f"m{idx}", reply="ok", latency_ms=100.0)
    b_med.save()

    light1 = suite_dir / "c_light.tape.json"
    CassetteBuilder(light1).add_openai_chat("l1", reply="ok", latency_ms=50.0).add_openai_chat(
        "l2", reply="ok", latency_ms=50.0
    ).save()

    light2 = suite_dir / "d_tiny.tape.json"
    CassetteBuilder(light2).add_openai_chat("t1", reply="ok", latency_ms=25.0).add_openai_chat(
        "t2", reply="ok", latency_ms=25.0
    ).save()

    return [heavy, med, light1, light2]


def test_lpt_balancing_interactions_and_latency(tmp_path: Path) -> None:
    suite_dir = tmp_path / "suite"
    _populate_skewed_suite(suite_dir)

    plan = plan_suite_shards(suite_dir, total_shards=2, weight_by="interactions")
    assert plan.total_files == 4
    assert plan.total_shards == 2
    counts = sorted(s.interaction_count for s in plan.shards)
    assert counts == [6, 8]
    assert plan.imbalance_ratio < 1.20

    lat_plan = plan_suite_shards(suite_dir, total_shards=2, weight_by="latency")
    assert lat_plan.shards[0].estimated_latency_ms > 0
    assert lat_plan.imbalance_ratio < 1.40


def test_select_shard_files_disjoint_complete_union(tmp_path: Path) -> None:
    suite_dir = tmp_path / "suite"
    expected = {p.resolve() for p in _populate_skewed_suite(suite_dir)}

    s1 = [p.resolve() for p in select_shard_files(suite_dir, "1/3")]
    s2 = [p.resolve() for p in select_shard_files(suite_dir, "2/3")]
    s3 = [p.resolve() for p in select_shard_files(suite_dir, "3/3")]

    combined = [*s1, *s2, *s3]
    assert len(combined) == len(expected)
    assert len(set(combined)) == len(expected)
    assert set(combined) == expected


@pytest.mark.parametrize(("file_count", "counts"), [(6, [2, 2, 2]), (2, [1, 1, 0])])
def test_unpriced_chats_share_idle_shards(
    tmp_path: Path, file_count: int, counts: list[int]
) -> None:
    paths = [tmp_path / f"{i}.tape.json" for i in range(file_count)]
    for path in paths:
        CassetteBuilder(path).add_openai_chat("hi", reply="ok", model="unpriced-model").save()

    plan = plan_suite_shards(tmp_path, total_shards=3, weight_by="cost")
    assert [len(s.files) for s in plan.shards] == counts
    assert all(s.total_weight == 0 for s in plan.shards)
    selected = []
    for shard in plan.shards:
        files = select_shard_files(tmp_path, f"{shard.shard_index}/3", weight_by="cost")
        assert files == [tmp_path / name for name in shard.files]
        selected.extend(files)
    assert sorted(selected) == paths


@pytest.mark.parametrize(("last_ms", "expected_shard"), [(0, 2), (1, 1)])
def test_only_zero_weight_breaks_load_ties_by_file_count(
    tmp_path: Path, last_ms: int, expected_shard: int
) -> None:
    # Both shards reach 7 ms, with three files on shard 1 and two on shard 2.
    for i, latency in enumerate([5, 4, 3, 1, 1, last_ms]):
        CassetteBuilder(tmp_path / f"{i}.tape.json").add_openai_chat(
            "hi", reply="ok", latency_ms=latency
        ).save()

    plan = plan_suite_shards(tmp_path, total_shards=2, weight_by="latency")
    assert [s.total_weight for s in plan.shards] == [7 + last_ms, 7]
    assert "5.tape.json" in plan.shards[expected_shard - 1].files


def test_lpt_determinism_and_bytes_weight(tmp_path: Path) -> None:
    suite_a = tmp_path / "suite_a"
    _populate_skewed_suite(suite_a)
    plan_bytes_1 = plan_suite_shards(suite_a, total_shards=3, weight_by="bytes")
    plan_bytes_2 = plan_suite_shards(suite_a, total_shards=3, weight_by="bytes")
    assert plan_bytes_1.to_dict() == plan_bytes_2.to_dict()


def test_github_shard_matrix_structure(tmp_path: Path) -> None:
    suite_dir = tmp_path / "suite"
    _populate_skewed_suite(suite_dir)
    plan = plan_suite_shards(suite_dir, total_shards=2)
    matrix = render_github_shard_matrix(plan)
    assert matrix["shard"] == ["1/2", "2/2"]
    assert len(matrix["include"]) == 2
    assert matrix["include"][0]["file_count"] == len(matrix["include"][0]["files"])


def test_shard_validation_errors(tmp_path: Path) -> None:
    suite_dir = tmp_path / "empty_suite"
    suite_dir.mkdir()
    empty_plan = plan_suite_shards(suite_dir, total_shards=2)
    assert empty_plan.total_files == 0
    assert empty_plan.imbalance_ratio == 1.0

    with pytest.raises(ValueError, match="total_shards"):
        plan_suite_shards(suite_dir, total_shards=0)
    with pytest.raises(ValueError, match="weight_by"):
        plan_suite_shards(suite_dir, total_shards=2, weight_by="bogus")
    for bad_spec in ("0/3", "4/3", "bad"):
        with pytest.raises(ValueError, match="Invalid shard spec"):
            select_shard_files(suite_dir, bad_spec)


def test_shard_cli_select_paths_and_github_matrix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite_dir = tmp_path / "suite"
    _populate_skewed_suite(suite_dir)

    assert cli_main(["shard", str(suite_dir), "--total-shards", "2", "--github-matrix"]) == 0
    mat = json.loads(capsys.readouterr().out)
    assert mat["shard"] == ["1/2", "2/2"]

    assert cli_main(["shard", str(suite_dir), "--select", "1/2", "--paths-only"]) == 0
    lines_1 = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert cli_main(["shard", str(suite_dir), "--select", "2/2", "--paths-only"]) == 0
    lines_2 = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(lines_1) + len(lines_2) == 4


def test_bytes_select_fast_path_skips_cassette_load_and_tokens_cost_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from rhinotape.cassette import Cassette

    suite_dir = tmp_path / "weighted_suite"
    suite_dir.mkdir()
    CassetteBuilder(suite_dir / "big_tok.tape.json").add_openai_chat(
        "p1", reply="r1", model="gpt-4o", input_tokens=4000, output_tokens=2000
    ).save()
    CassetteBuilder(suite_dir / "mid_tok.tape.json").add_openai_chat(
        "p2", reply="r2", model="gpt-4o", input_tokens=2000, output_tokens=1000
    ).save()
    CassetteBuilder(suite_dir / "low_tok_a.tape.json").add_openai_chat(
        "p3", reply="r3", model="gpt-4o", input_tokens=1000, output_tokens=500
    ).save()
    CassetteBuilder(suite_dir / "low_tok_b.tape.json").add_openai_chat(
        "p4", reply="r4", model="gpt-4o", input_tokens=1000, output_tokens=500
    ).save()

    expected_plan = plan_suite_shards(suite_dir, total_shards=2, weight_by="bytes")

    def _forbid_load(*args: object, **kwargs: object) -> Cassette:
        raise AssertionError("Cassette.load must not be called for weight_by='bytes' fast path")

    monkeypatch.setattr(Cassette, "load", _forbid_load)
    for k in (1, 2):
        selected = select_shard_files(suite_dir, f"{k}/2", weight_by="bytes")
        assert [p.name for p in selected] == expected_plan.shards[k - 1].files

    assert (
        cli_main(
            ["shard", str(suite_dir), "--select", "1/2", "--weight-by", "bytes", "--paths-only"]
        )
        == 0
    )
    cli_paths = [Path(ln).name for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert cli_paths == expected_plan.shards[0].files

    monkeypatch.undo()

    tok_plan = plan_suite_shards(suite_dir, total_shards=2, weight_by="tokens")
    assert sorted(s.total_weight for s in tok_plan.shards) == [6000.0, 6000.0]
    assert tok_plan.imbalance_ratio == pytest.approx(1.0)

    cost_plan = plan_suite_shards(suite_dir, total_shards=2, weight_by="cost")
    assert all(s.total_weight > 0.0 for s in cost_plan.shards)
    assert cost_plan.imbalance_ratio == pytest.approx(1.0)

    assert (
        cli_main(["shard", str(suite_dir), "--total-shards", "2", "--weight-by", "cost", "--json"])
        == 0
    )
    cost_json = json.loads(capsys.readouterr().out)
    assert cost_json["weight_by"] == "cost"


def test_sharding_public_exports() -> None:
    for sym in (
        "ShardAssignment",
        "SuiteShardPlan",
        "plan_suite_shards",
        "render_github_shard_matrix",
        "render_shards_markdown",
        "render_shards_text",
        "select_shard_files",
    ):
        assert sym in rhinotape.__all__
