"""Periodic collection with one atomic boundary between batches."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import MagicMock

import pytest

from rhinotape import CassetteBuilder, GenAISpan, Interaction, TelemetryCollector


@pytest.fixture
def sample(tmp_path: Path) -> Interaction:
    builder = CassetteBuilder(tmp_path / "batch.tape.json")
    return builder.add_openai_chat("synthetic").build().interactions[0]


@pytest.mark.parametrize("limit, kept", [(None, 4), (2, 2), (0, 0)])
def test_drain_preserves_capacity_and_snapshots(
    sample: Interaction, limit: int | None, kept: int
) -> None:
    collector = TelemetryCollector(max_spans=limit)
    assert collector.drain() == ([], 0)
    for _ in range(2):
        recorded = [collector.record_interaction(sample, False) for _ in range(4)]
        snapshot = collector.spans
        batch, dropped = collector.drain()
        assert batch == snapshot == recorded[4 - kept :]
        assert dropped == 4 - kept
        assert collector.spans == []
        assert collector.dropped_spans == 0
        assert collector.drain() == ([], 0)


def test_concurrent_record_belongs_to_exactly_one_batch(sample: Interaction) -> None:
    collector = TelemetryCollector()
    start = Barrier(2, timeout=5)
    first = collector.record_interaction(sample, True)

    def produce() -> GenAISpan:
        start.wait()
        return collector.record_interaction(sample, False)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(produce)
        start.wait()
        before, dropped = collector.drain()
        second = pending.result()

    last = collector.record_interaction(sample, True)
    after, later_dropped = collector.drain()
    assert before + after == [first, second, last]
    assert last in after
    assert dropped == later_dropped == 0
    assert collector.drain() == ([], 0)


def test_drain_keeps_tracer_at_zero_capacity(sample: Interaction) -> None:
    tracer = MagicMock()
    collector = TelemetryCollector(max_spans=0, tracer=tracer)
    for _ in range(2):
        collector.record_interaction(sample, True)
        assert collector.drain() == ([], 1)
    assert tracer.start_as_current_span.call_count == 2
