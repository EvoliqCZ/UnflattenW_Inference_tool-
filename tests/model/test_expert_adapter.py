"""Contract tests for `expert_adapter.DenseExpertAdapter` (RFC004 §22, DEC-005
R4-5 dense baseline).

Fixtures use small, arbitrary `d_model`/`hidden_multiplier` values -- RFC004
requires the backbone (and therefore the shared hidden width the adapter
transforms) to stay swappable, so no test may assume a specific width.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.expert_adapter import DenseExpertAdapter


def _adapter(d_model=16, hidden_multiplier=4, layers=1, seed=0):
    torch.manual_seed(seed)
    return DenseExpertAdapter(
        d_model=d_model, hidden_multiplier=hidden_multiplier, layers=layers
    )


def test_forward_returns_same_shape_and_dtype():
    model = _adapter(d_model=16)
    hidden = torch.randn(2, 5, 16)
    out = model(hidden)
    assert out.shape == hidden.shape
    assert out.dtype == hidden.dtype


def test_forward_is_a_transform_of_shared_hidden_state_not_a_separate_tree():
    """§22.1: experts transform shared hidden representations, they do not
    produce a separate structure to merge later -- the contract this test
    can check at the module boundary is that shape/rank are preserved
    (one hidden state in, one hidden state out, same node axis)."""
    model = _adapter(d_model=8)
    hidden = torch.randn(3, 7, 8)
    out = model(hidden)
    assert out.ndim == hidden.ndim
    assert out.shape[:2] == hidden.shape[:2]


@pytest.mark.parametrize("d_model", [4, 16, 96])
def test_d_model_is_not_hardcoded(d_model):
    model = _adapter(d_model=d_model)
    hidden = torch.randn(1, 3, d_model)
    out = model(hidden)
    assert out.shape == (1, 3, d_model)


def test_determinism_same_input_config_seed_gives_identical_output():
    hidden = torch.randn(2, 4, 12)
    model_a = _adapter(d_model=12, seed=7)
    out_a = model_a(hidden)
    model_b = _adapter(d_model=12, seed=7)
    out_b = model_b(hidden)
    assert torch.equal(out_a, out_b)


def test_multiple_calls_on_same_model_are_identical():
    model = _adapter(d_model=10).eval()
    hidden = torch.randn(1, 2, 10)
    assert torch.equal(model(hidden), model(hidden))


def test_gradients_reach_every_adapter_parameter():
    model = _adapter(d_model=16, layers=2)
    hidden = torch.randn(2, 5, 16, requires_grad=True)
    out = model(hidden)
    out.sum().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} received no gradient"
        assert bool(torch.isfinite(param.grad).all()), f"{name} gradient is non-finite"


def test_gradients_do_not_reach_a_frozen_upstream_projection():
    """Gradient scope stays inside the adapter's own parameters -- an
    upstream frozen module feeding it must not accumulate a grad."""
    frozen = torch.nn.Linear(16, 16)
    for p in frozen.parameters():
        p.requires_grad_(False)
    model = _adapter(d_model=16)

    raw = torch.randn(2, 3, 16)
    hidden = frozen(raw)
    out = model(hidden)
    out.sum().backward()

    for p in frozen.parameters():
        assert p.grad is None
    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} received no gradient"


def test_layers_is_configurable_not_a_fixed_depth():
    for layers in (1, 3):
        model = _adapter(d_model=8, layers=layers)
        assert len(model.layers) == layers


def test_rejects_non_positive_layers():
    with pytest.raises(ValueError):
        DenseExpertAdapter(d_model=8, layers=0)
