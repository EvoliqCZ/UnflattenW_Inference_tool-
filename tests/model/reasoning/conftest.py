"""Shared fixtures for `tests/model/reasoning/`.

`FixtureReasoningModule` is the "generic tiny residual block `R(h, V)`" the
Wave 1 task calls for as a test fixture only (RFC004-ERRATA-005 E1 §19):
it implements the `ReasoningModule` protocol well enough to exercise the
gate/registry/telemetry machinery, but it is not registered anywhere in
production code and names no real specialization family.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from unflatten.model.reasoning import registry
from unflatten.model.reasoning.gate import HardReasoningGate, ZeroInitOutputProjection
from unflatten.model.reasoning.module import ReasoningResult, ReasoningTelemetry


class FixtureReasoningModule(nn.Module):
    """`R(h, V) = ZeroInitOutputProjection(h + mean(V))` -- a placeholder,
    not a specialization. Its only job is to have a non-trivial forward path
    so gate/zero-init tests have something real to gate."""

    spec_id = "reasoning.fixture_family.v0"

    def __init__(self, d_model: int, attach_point: str = "token") -> None:
        super().__init__()
        self.attach_point = attach_point
        self.output_projection = ZeroInitOutputProjection(d_model)

    def forward(
        self,
        document_state: Tensor,
        visual_state: Tensor,
        attention_mask: Tensor,
        eligibility_mask: Tensor,
        context: Mapping[str, Any],
    ) -> ReasoningResult:
        pooled_visual = visual_state.mean(dim=1, keepdim=True).expand_as(document_state)
        raw = document_state + pooled_visual
        residual = self.output_projection(raw)
        gate = eligibility_mask.to(residual.dtype)
        return ReasoningResult(
            residual=residual,
            gate=gate,
            auxiliary_predictions={},
            confidence=torch.full(eligibility_mask.shape, 0.5),
            telemetry=ReasoningTelemetry(
                gate_activated=bool(gate.any()),
                eligibility_masked=bool((eligibility_mask == 0).any()),
                attach_point=self.attach_point,
            ),
        )


@pytest.fixture(autouse=True)
def _clean_reasoning_registry():
    registry._unregister_all_for_tests()
    yield
    registry._unregister_all_for_tests()


@pytest.fixture
def hard_gate() -> HardReasoningGate:
    torch.manual_seed(0)
    return HardReasoningGate(d_model=4, attach_point="token", enabled=True)
