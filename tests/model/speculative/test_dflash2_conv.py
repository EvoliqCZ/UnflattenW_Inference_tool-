"""`InBlockConv`: grouped dynamic convolution inside one draft block (DFlash 2, F3)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.speculative.dflash2 import InBlockConv  # noqa: E402


def test_in_block_conv_fresh_module_is_identity() -> None:
    conv = InBlockConv(d_model=8, block_size=4, taps=2, group_size=2)
    x = torch.randn(3, 4, 8)
    y, delta = conv.prepare(x)
    assert torch.equal(y, x) and torch.equal(conv.finish(x, delta), x)


def test_in_block_conv_two_taps_literal_values() -> None:
    conv = InBlockConv(d_model=2, block_size=3, taps=2, group_size=1)
    with torch.no_grad():
        conv.base_kernel[0, 1] = 0.5
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    y, _ = conv.prepare(x)
    assert y.tolist() == [[[1.0, 2.0], [3.5, 5.0], [6.5, 8.0]]]


def _mixing_conv() -> InBlockConv:
    conv = InBlockConv(d_model=8, block_size=5, taps=3, group_size=2)
    with torch.no_grad():
        conv.base_kernel.copy_(torch.randn_like(conv.base_kernel))
        conv.kernel_projection.weight.copy_(0.3 * torch.randn_like(conv.kernel_projection.weight))
    return conv


def test_in_block_conv_later_slot_changed_earlier_slots_unchanged() -> None:
    conv = _mixing_conv()
    x = torch.randn(2, 5, 8)
    y, delta = conv.prepare(x)
    out = conv.finish(y, delta)
    x2 = x.clone()
    x2[:, 3] += 1.0
    y2, delta2 = conv.prepare(x2)
    out2 = conv.finish(y2, delta2)
    assert torch.equal(y[:, :3], y2[:, :3]) and torch.equal(out[:, :3], out2[:, :3])
    assert not torch.equal(out[:, 3:], out2[:, 3:])


def test_in_block_conv_taps_reach_back_only_taps_minus_one_slots() -> None:
    conv = InBlockConv(d_model=4, block_size=6, taps=2, group_size=2)
    with torch.no_grad():
        conv.base_kernel[0, 1] = 1.0
    x = torch.zeros(1, 6, 4)
    x[0, 0] = 1.0
    y, _ = conv.prepare(x)
    # slot 0 reaches slot 1 (one tap back) but never slot 2.
    assert y[0, 1].tolist() == [1.0] * 4 and y[0, 2].tolist() == [0.0] * 4


def test_in_block_conv_batch_rows_do_not_leak_into_each_other() -> None:
    conv = _mixing_conv()
    x = torch.randn(3, 5, 8)
    y, delta = conv.prepare(x)
    out = conv.finish(y, delta)
    x2 = x.clone()
    x2[1] += 5.0
    y2, delta2 = conv.prepare(x2)
    out2 = conv.finish(y2, delta2)
    assert torch.equal(out[0], out2[0]) and torch.equal(out[2], out2[2])
    assert not torch.equal(out[1], out2[1])


def test_in_block_conv_group_delta_changes_only_its_channels() -> None:
    conv = InBlockConv(d_model=4, block_size=3, taps=2, group_size=2)
    x = torch.randn(1, 3, 4)
    _, delta = conv.prepare(x)
    bumped = delta.clone()
    bumped[..., 1, 1] += 1.0  # tap 1, group 1 -> channels 2, 3
    base = conv.finish(x, delta)
    got = conv.finish(x, bumped)
    assert torch.equal(base[..., :2], got[..., :2])
    assert not torch.equal(base[..., 2:], got[..., 2:])


def test_in_block_conv_gradients_reach_base_kernel_and_projection() -> None:
    conv = InBlockConv(d_model=4, block_size=3, taps=2, group_size=2)
    x = torch.randn(2, 3, 4)
    y, delta = conv.prepare(x)
    conv.finish(y, delta).sum().backward()
    assert conv.base_kernel.grad is not None and conv.base_kernel.grad.abs().sum() > 0
    # The projection starts at zero, so its own gradient is what trains the dynamic part.
    assert conv.kernel_projection.weight.grad is not None
    assert conv.kernel_projection.weight.grad.abs().sum() > 0


def test_in_block_conv_group_size_not_dividing_refused() -> None:
    with pytest.raises(ValueError, match="group_size"):
        InBlockConv(d_model=8, block_size=4, taps=2, group_size=3)


@pytest.mark.parametrize("taps", [0, 5])
def test_in_block_conv_taps_out_of_range_refused(taps: int) -> None:
    with pytest.raises(ValueError, match="conv_kernel_size"):
        InBlockConv(d_model=8, block_size=4, taps=taps, group_size=2)
