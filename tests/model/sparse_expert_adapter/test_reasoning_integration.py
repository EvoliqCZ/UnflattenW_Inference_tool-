"""Tests for `reasoning_integration` -- RFC004-ERRATA-005 E1 W3-5."""

from __future__ import annotations

import pytest
import torch

from tests.model.reasoning.conftest import FixtureReasoningModule
from unflatten.model.expert_adapter import DenseExpertAdapter
from unflatten.model.reasoning import registry
from unflatten.model.sparse_expert_adapter.adapter import SparseExpertAdapter
from unflatten.model.sparse_expert_adapter.manifest import (
    ExpertRole,
    SparseExpertAdapterManifest,
)
from unflatten.model.sparse_expert_adapter.reasoning_integration import (
    DenseAdapterNotSupportedError,
    SparseExpertAdapterWithReasoning,
)

D_MODEL = 8
SPEC_ID = "reasoning.fixture_family.v0"


@pytest.fixture(autouse=True)
def _register_fixture_specialization():
    registry._unregister_all_for_tests()
    registry.register(SPEC_ID, lambda: FixtureReasoningModule(d_model=D_MODEL))
    yield
    registry._unregister_all_for_tests()


def _manifest(**overrides) -> SparseExpertAdapterManifest:
    kwargs = dict(
        d_model=D_MODEL,
        hidden_multiplier=2,
        layers=1,
        dropout=0.0,
        top_k=2,
        alpha_shared=1.0,
        specialist_roles=(
            ExpertRole("e0", "table_grid"),
            ExpertRole("e1", "text_ocr"),
            ExpertRole("e2", "table_grid"),
        ),
        insertion_point="node_level_bank",
        eligible_logical_roles_by_context={},
    )
    kwargs.update(overrides)
    return SparseExpertAdapterManifest(**kwargs)


def _sparse_adapter() -> SparseExpertAdapter:
    torch.manual_seed(0)
    return SparseExpertAdapter(_manifest())


def _inputs(batch: int = 2, slots: int = 3):
    torch.manual_seed(1)
    hidden = torch.randn(batch, slots, D_MODEL)
    visual_state = torch.randn(batch, 5, D_MODEL)
    attention_mask = torch.ones(batch, slots)
    eligibility_mask = torch.ones(batch, slots)
    return hidden, visual_state, attention_mask, eligibility_mask


def test_construction_refuses_dense_expert_adapter():
    dense = DenseExpertAdapter(d_model=D_MODEL, hidden_multiplier=2, layers=1, dropout=0.0)
    with pytest.raises(DenseAdapterNotSupportedError, match="DenseExpertAdapter"):
        SparseExpertAdapterWithReasoning(
            dense, spec_id=SPEC_ID, attach_point="token", enabled=True
        )


def test_construction_rejects_non_adapter_object():
    with pytest.raises(TypeError, match="SparseExpertAdapter"):
        SparseExpertAdapterWithReasoning(
            object(), spec_id=SPEC_ID, attach_point="token", enabled=True
        )


def test_reasoning_off_is_bit_identical_to_bare_sparse_adapter():
    sparse = _sparse_adapter()
    sparse.eval()
    integration = SparseExpertAdapterWithReasoning(
        sparse, spec_id=SPEC_ID, attach_point="token", enabled=False
    )
    hidden, visual_state, attention_mask, eligibility_mask = _inputs()

    bare_output = sparse(hidden)
    result = integration(
        hidden,
        visual_state=visual_state,
        attention_mask=attention_mask,
        eligibility_mask=eligibility_mask,
    )

    assert torch.equal(result.hidden, bare_output)
    assert result.telemetry.gate_activated is False


def test_reasoning_on_at_step_zero_matches_off():
    torch.manual_seed(2)
    sparse_off = _sparse_adapter()
    sparse_off.eval()
    off = SparseExpertAdapterWithReasoning(
        sparse_off, spec_id=SPEC_ID, attach_point="token", enabled=False
    )

    torch.manual_seed(2)
    sparse_on = _sparse_adapter()
    sparse_on.eval()
    on = SparseExpertAdapterWithReasoning(
        sparse_on, spec_id=SPEC_ID, attach_point="token", enabled=True
    )

    hidden, visual_state, attention_mask, eligibility_mask = _inputs()

    off_result = off(
        hidden,
        visual_state=visual_state,
        attention_mask=attention_mask,
        eligibility_mask=eligibility_mask,
    )
    on_result = on(
        hidden,
        visual_state=visual_state,
        attention_mask=attention_mask,
        eligibility_mask=eligibility_mask,
    )

    assert torch.equal(on_result.hidden, off_result.hidden)


def test_gradient_reaches_gate_logits_through_ste():
    sparse = _sparse_adapter()
    integration = SparseExpertAdapterWithReasoning(
        sparse, spec_id=SPEC_ID, attach_point="token", enabled=True
    )
    # Away from step 0: a non-zero output projection is required for the
    # residual to carry any gradient signal to the gate at all.
    with torch.no_grad():
        integration.reasoning_module.output_projection.proj.weight.fill_(0.1)

    hidden, visual_state, attention_mask, eligibility_mask = _inputs()
    result = integration(
        hidden,
        visual_state=visual_state,
        attention_mask=attention_mask,
        eligibility_mask=eligibility_mask,
    )
    result.hidden.sum().backward()

    assert integration.gate.gate_logit_proj.weight.grad is not None
    assert torch.any(integration.gate.gate_logit_proj.weight.grad != 0)


def test_telemetry_is_produced_when_enabled():
    sparse = _sparse_adapter()
    integration = SparseExpertAdapterWithReasoning(
        sparse, spec_id=SPEC_ID, attach_point="token", enabled=True
    )
    hidden, visual_state, attention_mask, eligibility_mask = _inputs()
    result = integration(
        hidden,
        visual_state=visual_state,
        attention_mask=attention_mask,
        eligibility_mask=eligibility_mask,
    )
    assert result.telemetry.attach_point == "token"


def test_batch_independence_sample_alone_vs_cobatched():
    sparse = _sparse_adapter()
    sparse.eval()
    integration = SparseExpertAdapterWithReasoning(
        sparse, spec_id=SPEC_ID, attach_point="token", enabled=True
    )
    with torch.no_grad():
        integration.reasoning_module.output_projection.proj.weight.fill_(0.1)

    torch.manual_seed(3)
    sample_hidden = torch.randn(1, 3, D_MODEL)
    sample_visual = torch.randn(1, 5, D_MODEL)
    sample_attn = torch.ones(1, 3)
    sample_mask = torch.ones(1, 3)

    solo = integration(
        sample_hidden,
        visual_state=sample_visual,
        attention_mask=sample_attn,
        eligibility_mask=sample_mask,
    )

    torch.manual_seed(4)
    rest_hidden = torch.randn(3, 3, D_MODEL)
    rest_visual = torch.randn(3, 5, D_MODEL)
    rest_attn = torch.ones(3, 3)
    rest_mask = torch.ones(3, 3)

    batched_hidden = torch.cat([sample_hidden, rest_hidden], dim=0)
    batched_visual = torch.cat([sample_visual, rest_visual], dim=0)
    batched_attn = torch.cat([sample_attn, rest_attn], dim=0)
    batched_mask = torch.cat([sample_mask, rest_mask], dim=0)

    batched = integration(
        batched_hidden,
        visual_state=batched_visual,
        attention_mask=batched_attn,
        eligibility_mask=batched_mask,
    )

    assert torch.allclose(solo.hidden, batched.hidden[:1], atol=1e-6)
