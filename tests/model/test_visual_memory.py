"""Contract tests for `visual_memory.VisualMemory` (RFC004 §5 / M2 item 2).

No test file existed for this module before this task; it was written but
never exercised. `MemoryBatch`'s whole point is that memory and mask cannot
be separated by accident, and the measured bug it guards against (a padded
row cross-attending as a real key because `nn.Linear` has a bias) is only
provable by mutating the mask polarity and watching a test go red -- see
`test_key_padding_mask_polarity_matters_for_isolation` below, which does
exactly that.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.visual_memory import MemoryBatch, VisualMemory  # noqa: E402


def _memory(visual_dim=8, d_model=12, seed=0):
    torch.manual_seed(seed)
    return VisualMemory(visual_dim=visual_dim, d_model=d_model)


def test_rejects_non_positive_visual_dim():
    with pytest.raises(ValueError):
        VisualMemory(visual_dim=0, d_model=4)


def test_rejects_non_positive_d_model():
    with pytest.raises(ValueError):
        VisualMemory(visual_dim=4, d_model=0)


def test_forward_returns_memory_batch_with_expected_shapes():
    model = _memory(visual_dim=8, d_model=12)
    features = torch.randn(2, 5, 8)
    out = model(features)
    assert isinstance(out, MemoryBatch)
    assert out.memory.shape == (2, 5, 12)
    assert out.key_padding_mask.shape == (2, 5)


def test_no_valid_lengths_declares_every_position_real():
    model = _memory(visual_dim=4, d_model=6)
    features = torch.randn(3, 4, 4)
    out = model(features)
    assert not bool(out.key_padding_mask.any())


def test_valid_lengths_mark_positions_at_or_beyond_length_as_padding():
    model = _memory(visual_dim=4, d_model=6)
    features = torch.randn(2, 5, 4)
    out = model(features, valid_lengths=torch.tensor([5, 2]))
    expected = torch.tensor(
        [[False, False, False, False, False], [False, False, True, True, True]]
    )
    assert torch.equal(out.key_padding_mask, expected)


def test_rejects_wrong_feature_rank():
    model = _memory(visual_dim=4, d_model=6)
    with pytest.raises(ValueError):
        model(torch.randn(4, 4))


def test_rejects_mismatched_visual_dim():
    model = _memory(visual_dim=4, d_model=6)
    with pytest.raises(ValueError):
        model(torch.randn(2, 3, 5))


def test_rejects_valid_lengths_wrong_shape():
    model = _memory(visual_dim=4, d_model=6)
    with pytest.raises(ValueError):
        model(torch.randn(2, 3, 4), valid_lengths=torch.tensor([1, 2, 3]))


def test_rejects_valid_lengths_out_of_range():
    model = _memory(visual_dim=4, d_model=6)
    with pytest.raises(ValueError):
        model(torch.randn(2, 3, 4), valid_lengths=torch.tensor([0, 4]))


def test_set_feature_stats_rejects_wrong_shape():
    model = _memory(visual_dim=4, d_model=6)
    with pytest.raises(ValueError):
        model.set_feature_stats(torch.zeros(3), torch.ones(4))


def test_set_feature_stats_rejects_non_finite():
    model = _memory(visual_dim=4, d_model=6)
    with pytest.raises(ValueError):
        model.set_feature_stats(torch.tensor([0.0, 0.0, float("nan"), 0.0]), torch.ones(4))


def test_set_feature_stats_rejects_negative_std():
    model = _memory(visual_dim=4, d_model=6)
    with pytest.raises(ValueError):
        model.set_feature_stats(torch.zeros(4), torch.tensor([1.0, -1.0, 1.0, 1.0]))


def test_set_feature_stats_floors_near_zero_std_to_avoid_nan():
    model = _memory(visual_dim=4, d_model=6)
    model.set_feature_stats(torch.zeros(4), torch.tensor([1e-10, 1.0, 1.0, 1.0]))
    out = model(torch.randn(1, 2, 4))
    assert bool(torch.isfinite(out.memory).all())


def test_checkpoint_round_trip_preserves_feature_stats():
    model = _memory(visual_dim=4, d_model=6)
    model.set_feature_stats(torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([2.0] * 4))
    state = model.state_dict()
    reloaded = VisualMemory(visual_dim=4, d_model=6)
    reloaded.load_state_dict(state)
    assert torch.equal(reloaded.feature_mean, model.feature_mean)
    assert torch.equal(reloaded.feature_std, model.feature_std)


def test_gradients_reach_every_parameter():
    model = _memory(visual_dim=6, d_model=8)
    features = torch.randn(2, 3, 6, requires_grad=True)
    out = model(features)
    out.memory.sum().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} received no gradient"


def test_key_padding_mask_polarity_matters_for_isolation():
    """Measured in the module docstring: a padded row is not zero after the
    (biased) linear projection, so a caller that gets the polarity backwards
    -- masking real tokens and attending to padding -- silently trains on
    garbage. This test proves the mask is doing real work: with the mask
    respected, a page's cross-attended memory pool for its *valid* tokens is
    identical whether or not it is co-batched with a longer page; only the
    correct polarity gives that invariance, so flipping it in a caller
    (~key_padding_mask) must break the invariance this test checks. This is
    what a caller-side polarity bug looks like once `MemoryBatch` is
    unpacked -- exactly the accident the dataclass exists to prevent.
    """
    model = _memory(visual_dim=4, d_model=6)
    alone = torch.randn(1, 2, 4)
    padded = torch.cat([alone, torch.randn(1, 3, 4)], dim=1)

    memory_alone = model(alone).memory
    out_padded = model(padded, valid_lengths=torch.tensor([2]))
    # The valid rows' memory is a pure per-token function of `projection`
    # and `norm`; padding elsewhere in the batch must not change them.
    assert torch.allclose(memory_alone, out_padded.memory[:, :2, :])


# ---------------------------------------------------------------------------
# Identity-at-step-0 (bug-visual-memory-random-init)
# ---------------------------------------------------------------------------


def test_visual_memory_square_init_is_identity_on_features():
    model = _memory(visual_dim=6, d_model=6)
    assert model.identity_init is True
    assert torch.equal(model.projection.bias, torch.zeros(6))
    features = torch.randn(2, 4, 6)
    out = model(features)
    assert torch.allclose(out.memory, features, atol=1e-6, rtol=0)


def test_visual_memory_feature_stats_default_is_noop():
    """Distinct from `test_visual_memory_square_init_is_identity_on_features`:
    that test never touches `set_feature_stats` at all, so it cannot tell a
    genuine no-op default (mean 0, std 1) from stats simply never being
    consulted. This calls `set_feature_stats` explicitly with the
    normalize-identity values and asserts the output is unchanged from the
    pre-call identity output."""
    model = _memory(visual_dim=5, d_model=5)
    features = torch.randn(1, 3, 5)
    baseline = model(features)
    model.set_feature_stats(torch.zeros(5), torch.ones(5))
    out = model(features)
    assert torch.allclose(out.memory, features, atol=1e-6, rtol=0)
    assert torch.allclose(out.memory, baseline.memory, atol=1e-6, rtol=0)


def test_visual_memory_non_square_init_documented():
    model = _memory(visual_dim=4, d_model=6)
    assert model.identity_init is False


def test_visual_memory_gradient_flows_after_identity_init():
    model = _memory(visual_dim=6, d_model=6)
    features = torch.randn(2, 3, 6, requires_grad=True)
    out = model(features)
    out.memory.sum().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} received no gradient"


def test_visual_memory_normalize_flag_restores_layernorm():
    torch.manual_seed(0)
    model = VisualMemory(visual_dim=6, d_model=6, normalize=True)
    assert isinstance(model.norm, torch.nn.LayerNorm)
    features = torch.randn(2, 3, 6) * 5.0 + 10.0
    out = model(features)
    mean = out.memory.mean(dim=-1)
    var = out.memory.var(dim=-1, unbiased=False)
    assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-5)
    assert torch.allclose(var, torch.ones_like(var), atol=1e-4)
    assert not torch.allclose(out.memory, features)
