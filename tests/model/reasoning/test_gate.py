"""Hard gate tests -- RFC004-ERRATA-005 E1 rules 1, 4, 6, variant 1."""

from __future__ import annotations

import pytest
import torch

from tests.model.reasoning.conftest import FixtureReasoningModule
from unflatten.model.reasoning.gate import HardReasoningGate, ZeroInitOutputProjection

D_MODEL = 4


def _document_state(batch: int = 2, slots: int = 3) -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(batch, slots, D_MODEL)


def _full_eligibility(batch: int = 2, slots: int = 3) -> torch.Tensor:
    return torch.ones(batch, slots)


def test_off_forces_gate_to_zero_regardless_of_logits():
    gate = HardReasoningGate(d_model=D_MODEL, attach_point="token", enabled=False)
    with torch.no_grad():
        gate.gate_logit_proj.bias.fill_(100.0)  # would be all-1 if enabled
    g = gate(_document_state(), _full_eligibility())
    assert torch.all(g == 0)


def test_off_path_is_bit_identical_to_no_module_pipeline():
    # E1 rule 1: reasoning=off must produce the same output as a checkpoint
    # with no reasoning module at all, wired through the full residual path.
    document_state = _document_state()
    visual_state = torch.randn(2, 5, D_MODEL)
    eligibility_mask = _full_eligibility()
    attention_mask = torch.ones(2, 3)

    off_gate = HardReasoningGate(d_model=D_MODEL, attach_point="token", enabled=False)
    specialization = FixtureReasoningModule(d_model=D_MODEL)
    g = off_gate(document_state, eligibility_mask)
    result = specialization.forward(
        document_state, visual_state, attention_mask, eligibility_mask, {}
    )
    gated_residual = g.unsqueeze(-1) * result.residual
    with_module_off = document_state + gated_residual

    no_module_baseline = document_state  # the pipeline with no reasoning path at all

    assert torch.equal(with_module_off, no_module_baseline)


def test_on_at_step_zero_matches_off_because_output_projection_is_zero_init():
    # E1 rule 4: zero-initialized output projection makes "on" == "off" at
    # step 0, before any gradient update touches the specialization.
    document_state = _document_state()
    visual_state = torch.randn(2, 5, D_MODEL)
    eligibility_mask = _full_eligibility()
    attention_mask = torch.ones(2, 3)

    torch.manual_seed(2)
    on_gate = HardReasoningGate(d_model=D_MODEL, attach_point="token", enabled=True)
    specialization = FixtureReasoningModule(d_model=D_MODEL)

    g_on = on_gate(document_state, eligibility_mask)
    result = specialization.forward(
        document_state, visual_state, attention_mask, eligibility_mask, {}
    )
    h_on = document_state + g_on.unsqueeze(-1) * result.residual
    h_off = document_state  # reasoning=off baseline

    assert torch.equal(h_on, h_off)


def test_zero_init_output_projection_starts_at_exact_zero():
    proj = ZeroInitOutputProjection(d_model=D_MODEL)
    x = torch.randn(2, 3, D_MODEL)
    assert torch.equal(proj(x), torch.zeros_like(x))


def test_gradient_reaches_gate_logits_through_straight_through_estimator():
    gate = HardReasoningGate(d_model=D_MODEL, attach_point="token", enabled=True)
    document_state = _document_state().requires_grad_(False)
    eligibility_mask = _full_eligibility()

    g = gate(document_state, eligibility_mask)
    loss = g.sum()
    loss.backward()

    assert gate.gate_logit_proj.weight.grad is not None
    assert torch.any(gate.gate_logit_proj.weight.grad != 0)


def test_masked_ineligible_positions_never_activate():
    gate = HardReasoningGate(d_model=D_MODEL, attach_point="token", enabled=True)
    with torch.no_grad():
        gate.gate_logit_proj.bias.fill_(100.0)  # logits push every slot toward 1
    eligibility_mask = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    g = gate(_document_state(), eligibility_mask)
    assert torch.all(g[eligibility_mask == 0] == 0)
    assert torch.all(g[eligibility_mask == 1] == 1)


def test_gate_decision_is_batch_independent():
    # E1 rule 6: per-sample and deterministic; must not depend on what else
    # is in the batch.
    gate = HardReasoningGate(d_model=D_MODEL, attach_point="token", enabled=True)
    sample = _document_state(batch=1, slots=3)
    mask = _full_eligibility(batch=1, slots=3)

    solo = gate(sample, mask)

    batched_state = torch.cat([sample, _document_state(batch=3, slots=3)], dim=0)
    batched_mask = torch.cat([mask, _full_eligibility(batch=3, slots=3)], dim=0)
    batched = gate(batched_state, batched_mask)

    assert torch.equal(solo, batched[:1])


def test_attach_point_rejects_unknown_value():
    with pytest.raises(ValueError, match="attach_point"):
        HardReasoningGate(d_model=D_MODEL, attach_point="page")
