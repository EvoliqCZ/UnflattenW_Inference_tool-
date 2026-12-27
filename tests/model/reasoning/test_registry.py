"""Specialization registry tests -- RFC004-ERRATA-005 E1 rules 7-8."""

from __future__ import annotations

import pytest

from tests.model.reasoning.conftest import FixtureReasoningModule
from unflatten.model.reasoning import registry
from unflatten.model.reasoning.registry import (
    ReasoningSpecializationNotRegistered,
    ReasoningSpecializationRejected,
    instantiate,
    register,
)


def test_register_accepts_well_formed_spec_id():
    register("reasoning.table.v0", lambda: FixtureReasoningModule(d_model=4))
    assert "reasoning.table.v0" in registry.registered_spec_ids()


@pytest.mark.parametrize(
    "spec_id",
    [
        "table.v0",  # missing "reasoning." prefix
        "reasoning.table",  # missing version segment
        "reasoning..v0",  # empty family
        "reasoning.Table.v0",  # uppercase family
        "reasoning.table.",  # empty version
    ],
)
def test_register_rejects_malformed_spec_id(spec_id):
    with pytest.raises(ReasoningSpecializationRejected):
        register(spec_id, lambda: FixtureReasoningModule(d_model=4))


def test_register_rejects_continuation_family():
    # E1 rule 8: continuation.* belongs to the deterministic assembler
    # (DEC-033) and is not selectable until a separate decision reopens it.
    with pytest.raises(ReasoningSpecializationRejected, match="continuation"):
        register("reasoning.continuation.v0", lambda: FixtureReasoningModule(d_model=4))


def test_instantiate_unregistered_id_raises():
    with pytest.raises(ReasoningSpecializationNotRegistered):
        instantiate("reasoning.table.v0")


def test_instantiate_returns_explicitly_selected_module_only():
    register("reasoning.table.v0", lambda: FixtureReasoningModule(d_model=4))
    register("reasoning.list.v0", lambda: FixtureReasoningModule(d_model=8))
    module = instantiate("reasoning.table.v0")
    assert module.output_projection.proj.in_features == 4


def test_instantiate_never_falls_back_to_any_default():
    register("reasoning.table.v0", lambda: FixtureReasoningModule(d_model=4))
    with pytest.raises(ReasoningSpecializationNotRegistered):
        instantiate("reasoning.list.v0")


def test_instantiate_rejects_continuation_even_if_somehow_present():
    # Defence in depth: instantiate() re-validates, it does not trust that
    # only register() is ever the entry point into _REGISTRY.
    registry._REGISTRY["reasoning.continuation.v0"] = lambda: FixtureReasoningModule(d_model=4)
    with pytest.raises(ReasoningSpecializationRejected, match="continuation"):
        instantiate("reasoning.continuation.v0")
