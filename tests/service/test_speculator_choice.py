"""The settings page's speed-up choice (`service.speculator_choice`)."""

from __future__ import annotations

import dataclasses
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from tests.model.test_candidate_runtime_decode_bindings import _decode_policy

from unflatten.model.candidate_runtime import SERVICE_SPECULATORS  # noqa: E402
from unflatten.model.speculative import dflash2  # noqa: E402
from unflatten.service import speculator_choice as sc  # noqa: E402
from unflatten.service.job_store import JobStore  # noqa: E402
from unflatten.service.model_runtime import DiagnosticModelRuntime  # noqa: E402

_STATE = {"default": "ngram", "locked": False, "choices": ["off", "ngram"]}


@dataclasses.dataclass
class _FakeRuntime:
    speculator: str = "ngram"
    drafter: Any = None
    kv_cache_mode: str = "static_graph"
    decode_policy: Any = dataclasses.field(default_factory=_decode_policy)
    model: Any = dataclasses.field(default_factory=lambda: SimpleNamespace(sparse_adapter=object()))


def _jobs(tmp_path: Path) -> JobStore:
    jobs = JobStore(
        tmp_path / "jobs.sqlite3",
        lease_duration_seconds=10,
        max_attempts=2,
        global_active_jobs=4,
        active_jobs_per_principal=2,
    )
    jobs.initialize()
    return jobs


def test_values_equal_service_speculators() -> None:
    assert sc.VALUES == SERVICE_SPECULATORS


@pytest.mark.parametrize("stored", [None, "off", "ngram"])
def test_effective_offered_or_unset_value_is_used(stored: str | None) -> None:
    assert sc.effective(stored, _STATE) == (stored or "ngram")


@pytest.mark.parametrize("stored", ["fast", "ngram+dflash2", 5, {"value": "off"}])
def test_effective_damaged_value_default_with_log(
    stored: Any, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        assert sc.effective(stored, _STATE) == "ngram"

    assert len(caplog.records) == 1


def test_effective_locked_ignores_stored_value() -> None:
    assert sc.effective("off", {**_STATE, "locked": True}) == "ngram"


@pytest.mark.parametrize(
    "state", [None, "none", {}, {**_STATE, "choices": []}, {**_STATE, "default": "fast"}]
)
def test_effective_no_usable_state_returns_none(state: Any) -> None:
    assert sc.effective("off", state) is None


def test_get_option_damaged_row_returns_none_with_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    jobs = _jobs(tmp_path)
    with closing(sqlite3.connect(jobs.path)) as connection, connection:
        connection.execute("INSERT INTO service_options VALUES ('speculator', '{', 1.0)")

    with caplog.at_level(logging.WARNING):
        assert jobs.get_option("speculator") is None

    assert len(caplog.records) == 1


def test_set_option_unknown_key_is_refused_by_the_table(tmp_path: Path) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        _jobs(tmp_path).set_option("other", "off", now=1.0)


def test_speculator_state_dense_model_returns_none() -> None:
    model = DiagnosticModelRuntime(_FakeRuntime(model=SimpleNamespace(sparse_adapter=None)))

    assert sc.speculator_state(model) is None


def test_speculator_state_moe_model_lists_usable_choices() -> None:
    assert sc.speculator_state(DiagnosticModelRuntime(_FakeRuntime())) == _STATE


def test_speculator_state_cache_without_verify_graph_offers_off_only() -> None:
    model = DiagnosticModelRuntime(_FakeRuntime(speculator="off", kv_cache_mode="static"))

    assert sc.speculator_state(model)["choices"] == ["off"]


@pytest.mark.parametrize(("status", "offered"), [("RATIFIED", True), ("PROPOSED", False)])
def test_speculator_state_drafter_offers_hybrid_only_when_ratified(
    monkeypatch: pytest.MonkeyPatch, status: str, offered: bool
) -> None:
    monkeypatch.setattr(dflash2, "POLICY_STATUS", status)
    drafter = SimpleNamespace(config=SimpleNamespace(block_size=4))

    state = sc.speculator_state(DiagnosticModelRuntime(_FakeRuntime(drafter=drafter)))

    assert ("ngram+dflash2" in state["choices"]) is offered


@pytest.mark.parametrize("stored", [None, "fast", "ngram"])
def test_apply_speculator_default_value_keeps_the_loaded_runtime_object(
    stored: str | None,
) -> None:
    loaded = _FakeRuntime()
    model = DiagnosticModelRuntime(loaded)

    sc.apply_speculator(model, stored)

    assert model.candidate_runtime is loaded


def test_apply_speculator_dense_model_is_left_alone() -> None:
    loaded = _FakeRuntime(speculator="off", model=SimpleNamespace(sparse_adapter=None))
    model = DiagnosticModelRuntime(loaded)

    sc.apply_speculator(model, "ngram")

    assert model.candidate_runtime is loaded and model.loaded_runtime is None
