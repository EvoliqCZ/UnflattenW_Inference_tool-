"""Telemetry aggregator tests -- RFC004-ERRATA-005 E3 (§22.7/§43.1)."""

from __future__ import annotations

import pytest

from unflatten.model.reasoning.telemetry import ReasoningRecord, ReasoningTelemetryAggregator


def _record(**kwargs) -> ReasoningRecord:
    kwargs.setdefault("slice_id", "s")
    return ReasoningRecord(**kwargs)


def test_record_rejects_activated_without_eligible():
    with pytest.raises(ValueError, match="ineligible"):
        ReasoningRecord(
            activated=True, eligible=False, gate_probability=0.9, slice_id="s"
        )


def test_activation_rate_overall_counts_only_eligible():
    agg = ReasoningTelemetryAggregator()
    agg.record(ReasoningRecord(activated=True, eligible=True, gate_probability=0.9, slice_id="s"))
    agg.record(ReasoningRecord(activated=False, eligible=True, gate_probability=0.1, slice_id="s"))
    agg.record(ReasoningRecord(activated=False, eligible=False, gate_probability=0.0, slice_id="s"))
    report = agg.report()
    assert report.call_count == 3
    assert report.eligible_count == 2
    assert report.activation_rate_overall == pytest.approx(0.5)


def test_activation_rate_per_slice():
    agg = ReasoningTelemetryAggregator()
    agg.record(_record(activated=True, eligible=True, gate_probability=0.9, slice_id="table"))
    agg.record(_record(activated=False, eligible=True, gate_probability=0.1, slice_id="table"))
    agg.record(_record(activated=True, eligible=True, gate_probability=0.9, slice_id="list"))
    report = agg.report()
    expected = {"table": pytest.approx(0.5), "list": pytest.approx(1.0)}
    assert report.activation_rate_per_slice == expected


def test_activation_rate_per_class():
    agg = ReasoningTelemetryAggregator()
    agg.record(_record(activated=True, eligible=True, gate_probability=0.9, failure_class="merge"))
    agg.record(_record(activated=False, eligible=True, gate_probability=0.1, failure_class="merge"))
    report = agg.report()
    assert report.activation_rate_per_class == {"merge": pytest.approx(0.5)}


def test_dead_path_detection_flags_slice_with_zero_activation():
    agg = ReasoningTelemetryAggregator()
    agg.record(_record(activated=False, eligible=True, gate_probability=0.2, slice_id="dead"))
    agg.record(_record(activated=False, eligible=True, gate_probability=0.2, slice_id="dead"))
    agg.record(_record(activated=True, eligible=True, gate_probability=0.8, slice_id="alive"))
    report = agg.report()
    assert report.dead_paths == frozenset({"dead"})


def test_gate_entropy_is_zero_for_confident_gates_and_positive_for_uncertain():
    confident = ReasoningTelemetryAggregator()
    confident.record(_record(activated=True, eligible=True, gate_probability=0.999))
    uncertain = ReasoningTelemetryAggregator()
    uncertain.record(_record(activated=True, eligible=True, gate_probability=0.5))
    assert confident.report().gate_entropy_mean < uncertain.report().gate_entropy_mean


def test_latency_and_vram_are_none_when_never_reported():
    agg = ReasoningTelemetryAggregator()
    agg.record(ReasoningRecord(activated=False, eligible=True, gate_probability=0.1, slice_id="s"))
    report = agg.report()
    assert report.mean_latency_ms is None
    assert report.mean_vram_bytes is None


def test_latency_and_vram_are_averaged_when_reported():
    agg = ReasoningTelemetryAggregator()
    agg.record(
        ReasoningRecord(
            activated=False,
            eligible=True,
            gate_probability=0.1,
            slice_id="s",
            latency_ms=10.0,
            vram_bytes=1000,
        )
    )
    agg.record(
        ReasoningRecord(
            activated=False,
            eligible=True,
            gate_probability=0.1,
            slice_id="s",
            latency_ms=20.0,
            vram_bytes=3000,
        )
    )
    report = agg.report()
    assert report.mean_latency_ms == pytest.approx(15.0)
    assert report.mean_vram_bytes == pytest.approx(2000.0)


def test_empty_aggregator_reports_zero_without_dividing_by_zero():
    agg = ReasoningTelemetryAggregator()
    report = agg.report()
    assert report.call_count == 0
    assert report.activation_rate_overall == 0.0
    assert report.dead_paths == frozenset()
