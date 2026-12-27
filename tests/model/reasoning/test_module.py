"""`ReasoningModule` contract tests -- RFC004-ERRATA-005 E1 §19."""

from __future__ import annotations

import inspect

import pytest
import torch

from unflatten.model.reasoning.module import ReasoningModule, ReasoningResult, ReasoningTelemetry


def test_reasoning_telemetry_rejects_bad_attach_point():
    with pytest.raises(ValueError, match="attach_point"):
        ReasoningTelemetry(gate_activated=False, eligibility_masked=False, attach_point="page")


def test_reasoning_telemetry_rejects_negative_latency():
    with pytest.raises(ValueError, match="latency_ms"):
        ReasoningTelemetry(
            gate_activated=False,
            eligibility_masked=False,
            attach_point="token",
            latency_ms=-1.0,
        )


def test_reasoning_telemetry_carries_no_document_content_fields():
    # E1 rule 3 / §43.2: telemetry may not carry document content. Pinned by
    # enumerating the dataclass fields, so a future field addition is a
    # visible diff here, not a silent leak.
    fields = {f for f in ReasoningTelemetry.__dataclass_fields__}
    assert fields == {
        "gate_activated",
        "eligibility_masked",
        "attach_point",
        "latency_ms",
        "vram_bytes",
    }


def test_reasoning_result_accepts_matching_gate_and_residual_shape():
    residual = torch.zeros(2, 3, 4)
    gate = torch.zeros(2, 3)
    result = ReasoningResult(
        residual=residual,
        gate=gate,
        auxiliary_predictions={},
        confidence=torch.zeros(2, 3),
        telemetry=ReasoningTelemetry(
            gate_activated=False, eligibility_masked=False, attach_point="node"
        ),
    )
    assert result.residual.shape == (2, 3, 4)


def test_reasoning_result_rejects_mismatched_gate_shape():
    with pytest.raises(ValueError, match="gate shape"):
        ReasoningResult(
            residual=torch.zeros(2, 3, 4),
            gate=torch.zeros(5, 5),
            auxiliary_predictions={},
            confidence=torch.zeros(2, 3),
            telemetry=ReasoningTelemetry(
                gate_activated=False, eligibility_masked=False, attach_point="node"
            ),
        )


def test_reasoning_result_rejects_soft_gate_values():
    with pytest.raises(ValueError, match="hard"):
        ReasoningResult(
            residual=torch.zeros(2, 3),
            gate=torch.full((2,), 0.5),
            auxiliary_predictions={},
            confidence=torch.zeros(2),
            telemetry=ReasoningTelemetry(
                gate_activated=True, eligibility_masked=False, attach_point="token"
            ),
        )


def test_reasoning_module_protocol_forward_signature_excludes_forbidden_fields():
    # E1 rule 5: no split, source, label grade, TaskView id, target values,
    # hidden PDF text, filename or provenance may reach a specialization's
    # inputs. Pinned structurally: the protocol's parameter names are the
    # closed set below, so adding a forbidden-looking parameter later fails
    # this test rather than silently widening the contract.
    params = list(inspect.signature(ReasoningModule.forward).parameters)
    assert params == [
        "self",
        "document_state",
        "visual_state",
        "attention_mask",
        "eligibility_mask",
        "context",
    ]
