"""Tests for `sparse_expert_adapter.adapter` -- RFC004 §22.3-22.6, §23, DEC-047."""

from __future__ import annotations

import pytest
import torch

from unflatten.model.expert_adapter import DenseExpertAdapter
from unflatten.model.sparse_expert_adapter.adapter import SparseExpertAdapter
from unflatten.model.sparse_expert_adapter.manifest import (
    ExpertRole,
    SparseExpertAdapterManifest,
    SparseExpertAdapterManifestError,
)

torch.manual_seed(0)


def _roles(*ids: str, logical_role: str = "table_grid") -> tuple[ExpertRole, ...]:
    return tuple(ExpertRole(expert_id=i, logical_role=logical_role) for i in ids)


def _manifest(**overrides) -> SparseExpertAdapterManifest:
    kwargs = dict(
        d_model=8,
        hidden_multiplier=2,
        layers=1,
        dropout=0.0,
        top_k=2,
        alpha_shared=1.0,
        specialist_roles=_roles("e0", "e1", "e2"),
        insertion_point="node_level_bank",
        eligible_logical_roles_by_context={},
    )
    kwargs.update(overrides)
    return SparseExpertAdapterManifest(**kwargs)


def test_from_dense_matches_dense_output_exactly():
    dense = DenseExpertAdapter(d_model=8, hidden_multiplier=2, layers=2, dropout=0.0)
    manifest = _manifest(layers=2)
    sparse = SparseExpertAdapter.from_dense(dense, manifest)

    dense.eval()
    sparse.eval()
    hidden = torch.randn(3, 5, 8)
    dense_out = dense(hidden)
    sparse_out = sparse(hidden)
    assert torch.allclose(dense_out, sparse_out, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_from_dense_trained_multilayer_output_is_bit_exact(dtype):
    """Subtracting the shared input and adding it back loses trained readout bits."""
    torch.manual_seed(41)
    dense = DenseExpertAdapter(d_model=16, hidden_multiplier=4, layers=2, dropout=0.0)
    dense = dense.to(dtype).eval()
    sparse = SparseExpertAdapter.from_dense(
        dense, _manifest(d_model=16, hidden_multiplier=4, layers=2, top_k=1)
    ).to(dtype).eval()
    hidden = torch.randn(3, 40, 16).to(dtype)
    with torch.inference_mode():
        assert torch.equal(dense(hidden), sparse(hidden))


def test_from_dense_rejects_alpha_shared_not_one():
    dense = DenseExpertAdapter(d_model=8, hidden_multiplier=2, layers=1, dropout=0.0)
    manifest = _manifest(alpha_shared=0.5)
    with pytest.raises(SparseExpertAdapterManifestError, match="alpha_shared"):
        SparseExpertAdapter.from_dense(dense, manifest)


def test_from_dense_rejects_mismatched_hidden_multiplier():
    dense = DenseExpertAdapter(d_model=8, hidden_multiplier=4, layers=1, dropout=0.0)
    manifest = _manifest(hidden_multiplier=2)
    with pytest.raises(SparseExpertAdapterManifestError, match="hidden_multiplier"):
        SparseExpertAdapter.from_dense(dense, manifest)


def test_from_dense_rejects_mismatched_layers():
    dense = DenseExpertAdapter(d_model=8, hidden_multiplier=2, layers=3, dropout=0.0)
    manifest = _manifest(layers=1)
    with pytest.raises(SparseExpertAdapterManifestError, match="layers"):
        SparseExpertAdapter.from_dense(dense, manifest)


def test_forward_rejects_wrong_last_dim():
    manifest = _manifest(d_model=8)
    adapter = SparseExpertAdapter(manifest)
    with pytest.raises(ValueError, match="last dim"):
        adapter(torch.randn(2, 4))


def test_output_independent_of_co_batching():
    manifest = _manifest()
    adapter = SparseExpertAdapter(manifest)
    adapter.eval()
    tokens = torch.randn(6, 8)

    alone_outputs = torch.stack([adapter(tokens[i : i + 1])[0] for i in range(6)])
    batched_output = adapter(tokens)
    assert torch.allclose(alone_outputs, batched_output, atol=1e-6)


def test_zero_dropped_tokens_under_adversarial_routing():
    """All tokens' logits favor one expert: every token must still be transformed."""
    manifest = _manifest(top_k=1)
    adapter = SparseExpertAdapter(manifest)
    # Force the router to prefer expert index 0 for every input, regardless
    # of hidden state, by replacing the router's forward with a constant.
    n_experts = len(manifest.specialist_roles)

    def _always_expert_0(hidden: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(hidden.shape[:-1] + (n_experts,))
        logits[..., 0] = 10.0
        return logits

    adapter.router.forward = _always_expert_0
    with torch.no_grad():
        # give the winning specialist a non-zero, deterministic transform
        adapter.specialists[0].blocks[0].down.weight.fill_(0.01)
        adapter.specialists[0].blocks[0].down.bias.fill_(0.0)

    adapter.eval()
    hidden = torch.randn(50, 8)
    routing = adapter.route(hidden)
    # every token selected expert 0, none dropped
    assert bool(routing.selected[:, 0].all())
    output = adapter(hidden)
    dense_only_shared = hidden + adapter.shared_expert(hidden)
    # every token's output differs from the shared-only baseline: expert 0 ran for all
    assert not torch.allclose(output, dense_only_shared)
    assert torch.isfinite(output).all()


def test_eligibility_mask_respected_in_routing():
    roles = (
        ExpertRole("e0", "table_grid"),
        ExpertRole("e1", "text_ocr"),
        ExpertRole("e2", "table_grid"),
    )
    manifest = _manifest(
        specialist_roles=roles,
        top_k=2,
        eligible_logical_roles_by_context={"TABLE_OPEN": frozenset({"table_grid"})},
    )
    adapter = SparseExpertAdapter(manifest)
    hidden = torch.randn(4, 8)
    routing = adapter.route(hidden, context="TABLE_OPEN")
    # text_ocr specialist (index 1) must never be selected under TABLE_OPEN
    assert not bool(routing.selected[:, 1].any())


def test_eligibility_mask_per_token_context_sequence():
    roles = (
        ExpertRole("e0", "table_grid"),
        ExpertRole("e1", "text_ocr"),
    )
    manifest = _manifest(
        specialist_roles=roles,
        top_k=1,
        eligible_logical_roles_by_context={
            "TABLE_OPEN": frozenset({"table_grid"}),
            "TEXT": frozenset({"text_ocr"}),
        },
    )
    adapter = SparseExpertAdapter(manifest)
    hidden = torch.randn(2, 8)
    routing = adapter.route(hidden, context=["TABLE_OPEN", "TEXT"])
    assert bool(routing.selected[0, 0]) and not bool(routing.selected[0, 1])
    assert bool(routing.selected[1, 1]) and not bool(routing.selected[1, 0])


def test_eligibility_mask_context_length_mismatch_raises():
    manifest = _manifest()
    adapter = SparseExpertAdapter(manifest)
    with pytest.raises(ValueError, match="leading tokens"):
        adapter.route(torch.randn(3, 8), context=["TEXT", "TEXT"])


def test_deterministic_tie_break_picks_ascending_expert_id():
    """Exactly tied logits: top-1 must pick the specialist with lowest expert_id."""
    manifest = _manifest(specialist_roles=_roles("z9", "a1", "m5"), top_k=1)
    adapter = SparseExpertAdapter(manifest)
    with torch.no_grad():
        adapter.router.linear.weight.zero_()  # identical logits (all zero) for every input
    hidden = torch.randn(5, 8)
    routing = adapter.route(hidden)
    a1_index = routing.expert_ids.index("a1")
    assert bool(routing.selected[:, a1_index].all())


def test_deterministic_tie_break_is_reproducible_across_calls():
    manifest = _manifest(specialist_roles=_roles("z9", "a1", "m5"), top_k=2)
    adapter = SparseExpertAdapter(manifest)
    with torch.no_grad():
        adapter.router.linear.weight.zero_()
    hidden = torch.randn(4, 8)
    first = adapter.route(hidden).selected
    second = adapter.route(hidden).selected
    assert torch.equal(first, second)


def test_shared_expert_always_contributes_regardless_of_routing():
    manifest = _manifest(alpha_shared=1.0)
    adapter = SparseExpertAdapter(manifest)
    with torch.no_grad():
        for specialist in adapter.specialists:
            specialist.zero_output_()
    hidden = torch.randn(3, 8)
    output = adapter(hidden)
    expected = hidden + adapter.shared_expert(hidden)
    assert torch.allclose(output, expected, atol=1e-6)
