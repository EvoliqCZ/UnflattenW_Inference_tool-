"""Contract tests for `composite_head.CompositeDecodeHead` (M2 item 4,
design §5.2 D2 "one shared structural/text decode stream").
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.composite_head import CompositeDecodeHead
from unflatten.model.composite_vocab import packed_ranges  # noqa: E402


def _head(d_model=8, qwen_vocab_size=10, seed=0):
    torch.manual_seed(seed)
    ranges = packed_ranges(qwen_vocab_size)
    qwen_embedding = torch.randn(qwen_vocab_size, d_model)
    qwen_embedding.requires_grad_(False)
    qwen_lm_head = torch.randn(qwen_vocab_size, d_model)
    qwen_lm_head.requires_grad_(False)
    head = CompositeDecodeHead(
        d_model=d_model,
        ranges=ranges,
        qwen_embedding_weight=qwen_embedding,
        qwen_lm_head_weight=qwen_lm_head,
    )
    return head, ranges


def test_forward_output_spans_the_full_packed_range():
    head, ranges = _head(d_model=8, qwen_vocab_size=10)
    hidden = torch.randn(2, 3, 8)
    logits = head(hidden)
    assert logits.shape == (2, 3, ranges.total_count)


def test_forward_rejects_mismatched_d_model():
    head, _ranges = _head(d_model=8, qwen_vocab_size=10)
    with pytest.raises(ValueError):
        head(torch.randn(1, 2, 5))


def test_constructor_rejects_trainable_qwen_embedding():
    ranges = packed_ranges(4)
    trainable_embedding = torch.randn(4, 6, requires_grad=True)
    frozen_head = torch.zeros(4, 6)
    with pytest.raises(ValueError):
        CompositeDecodeHead(
            d_model=6,
            ranges=ranges,
            qwen_embedding_weight=trainable_embedding,
            qwen_lm_head_weight=frozen_head,
        )


def test_constructor_rejects_trainable_qwen_lm_head():
    ranges = packed_ranges(4)
    frozen_embedding = torch.zeros(4, 6)
    trainable_head = torch.randn(4, 6, requires_grad=True)
    with pytest.raises(ValueError):
        CompositeDecodeHead(
            d_model=6,
            ranges=ranges,
            qwen_embedding_weight=frozen_embedding,
            qwen_lm_head_weight=trainable_head,
        )


def test_constructor_rejects_qwen_lm_head_row_count_mismatch():
    ranges = packed_ranges(4)
    with pytest.raises(ValueError):
        CompositeDecodeHead(
            d_model=6,
            ranges=ranges,
            qwen_embedding_weight=torch.zeros(4, 6),
            qwen_lm_head_weight=torch.zeros(5, 6),  # wrong row count
        )


def test_qwen_weights_are_buffers_not_parameters():
    """They must never become part of `named_parameters()` -- that would
    silently let the optimizer train Qwen's frozen embedding/LM-head
    through this module, duplicating `backbone.language`'s ownership."""
    head, _ranges = _head()
    param_names = {name for name, _ in head.named_parameters()}
    assert "qwen_embedding_weight" not in param_names
    assert "qwen_lm_head_weight" not in param_names


def test_embed_packed_routes_each_sub_range_correctly():
    head, ranges = _head(d_model=8, qwen_vocab_size=10)
    ids = torch.tensor(
        [
            0,  # structural
            ranges.qwen_start + 3,  # qwen
            ranges.byte_control_start,  # byte control (BYTE_BEGIN)
            ranges.byte_value_start + 65,  # byte value 'A'
        ]
    )
    out = head.embed_packed(ids)
    assert out.shape == (4, 8)
    assert torch.equal(out[0], head.structural.embedding.weight[0])
    assert torch.allclose(out[1], head.qwen_embedding_weight[3])
    assert torch.equal(out[2], head.byte_fallback.embedding.weight[0])
    assert torch.equal(out[3], head.byte_fallback.embedding.weight[2 + 65])


def test_embed_packed_rejects_out_of_range_id():
    head, ranges = _head(d_model=8, qwen_vocab_size=10)
    with pytest.raises(ValueError):
        head.embed_packed(torch.tensor([ranges.total_count]))


def test_gradients_reach_every_trainable_parameter_not_the_frozen_qwen_reference():
    """`forward` alone only exercises the output-projection submodules; the
    input-embedding submodules (`structural.embedding`,
    `byte_fallback.embedding`) are only reached through `embed_packed`, so
    the loss must cover both paths for this to be a real completeness
    check, not just of whichever half happens to be wired up."""
    head, ranges = _head(d_model=8, qwen_vocab_size=10)
    hidden = torch.randn(2, 3, 8, requires_grad=True)
    logits = head(hidden)
    embedded = head.embed_packed(
        torch.tensor([0, ranges.byte_control_start, ranges.byte_value_start + 1])
    )
    (logits.sum() + embedded.sum()).backward()
    for name, param in head.named_parameters():
        assert param.grad is not None, f"{name} received no gradient"
    assert head.qwen_embedding_weight.grad is None
    assert head.qwen_lm_head_weight.grad is None


def test_forward_uses_frozen_qwen_lm_head_for_the_qwen_slice():
    """The Qwen slice of the packed logits must be a linear read of the
    frozen `qwen_lm_head_weight`, not a fresh trainable projection (design
    §5.2 / DEC-007 D4: reuse the pretrained LM head)."""
    head, ranges = _head(d_model=6, qwen_vocab_size=5)
    hidden = torch.zeros(1, 1, 6)
    bridged = hidden + head.bridge(hidden)
    expected_qwen = bridged @ head.qwen_lm_head_weight.T
    logits = head(hidden)
    qwen_slice = logits[..., ranges.qwen_start : ranges.byte_control_start]
    assert torch.allclose(qwen_slice, expected_qwen, atol=1e-6)


# --- Qwen LM-head readout: size exception to the dtype-boundary rule -------
#
# 2026-09-04, real GPU run: `bridged.to(qwen_lm_head_weight.dtype)`'s
# PREDECESSOR -- upcasting the frozen weight to `bridged`'s dtype -- OOM'd
# materialising a full fp32 copy of the ~152k-row Qwen vocab (1.45 GiB) on
# every forward call. Fixed by casting the ACTIVATION down to the frozen
# weight's dtype and upcasting the (small) result instead -- standard mixed
# precision, and more faithful to DEC-007 D3 (bf16 is the pinned COMPUTE
# dtype). This is NOT bit-exact with the fp32-matmul path it replaces; the
# test below measures and asserts a bound on the difference rather than
# claiming equivalence.


def test_qwen_readout_casts_the_activation_down_not_the_weight_up():
    """Regression guard for the exact OOM shape (2026-09-04): the readout
    must matmul in the WEIGHT's dtype (cast `bridged` down), never in
    `bridged`'s dtype (cast the weight up to fp32, materialising a full
    same-shape copy of the frozen vocab-sized weight -- the 1.45 GiB OOM).

    A dtype/shape assertion alone cannot tell these two formulas apart --
    both produce fp32 output of the same shape. This test instead calls
    `forward` for real and compares its qwen slice against BOTH formulas
    computed independently, on a fixture sized so bf16 rounding makes them
    numerically distinguishable (verified below, not assumed).

    **Method, not just finding, because this is why the shape below is
    what it is.** The first draft of this test asserted only
    `logits.dtype == bridged.dtype` -- true under either cast direction.
    Running the standard mutation proof (revert `forward` to the OOM'ing
    direction, rerun) is what caught it: the test passed UNCHANGED against
    the reintroduced bug. That is what "a test is inert" looks like from
    the inside -- it does not announce itself, it just keeps passing. The
    mutation proof is the only thing that told the two apart; intending to
    write a real test was not enough, and would not have been enough here
    either without actually running it.
    """
    torch.manual_seed(0)
    d_model, qwen_vocab_size = 16, 64
    ranges = packed_ranges(qwen_vocab_size)
    qwen_embedding = torch.zeros(qwen_vocab_size, d_model, dtype=torch.bfloat16)
    qwen_lm_head = (torch.randn(qwen_vocab_size, d_model) * 0.5).to(torch.bfloat16)
    head = CompositeDecodeHead(
        d_model=d_model,
        ranges=ranges,
        qwen_embedding_weight=qwen_embedding,
        qwen_lm_head_weight=qwen_lm_head,
    )
    hidden = torch.randn(2, 3, d_model)
    bridged = hidden + head.bridge(hidden)

    down_cast = torch.nn.functional.linear(
        bridged.to(torch.bfloat16), qwen_lm_head
    ).to(torch.float32)
    up_cast = torch.nn.functional.linear(bridged, qwen_lm_head.to(torch.float32))
    assert not torch.equal(down_cast, up_cast), (
        "fixture must make the two formulas numerically distinguishable, or this "
        "test cannot tell them apart either"
    )

    logits = head(hidden)
    qwen_slice = logits[..., ranges.qwen_start : ranges.byte_control_start]
    assert torch.equal(qwen_slice, down_cast), "forward did not match the down-cast formula"
    assert not torch.equal(qwen_slice, up_cast), (
        "forward matched the up-cast (weight-materializing) formula -- this is "
        "the exact OOM regression"
    )


def test_qwen_readout_bf16_matmul_gradients_still_reach_trainable_parameters():
    """The bf16-down/fp32-up readout must not break gradient flow into the
    bridge or the structural/byte-fallback sub-heads -- a cast is
    differentiable, but this is the property that actually matters,
    checked directly rather than assumed from "casts are differentiable
    in general"."""
    head, _ranges = _head(d_model=6, qwen_vocab_size=5)
    hidden = torch.randn(2, 3, 6, requires_grad=True)
    logits = head(hidden)
    logits.sum().backward()
    # `forward` alone only exercises the OUTPUT-projection submodules
    # (`structural.output`, `byte_fallback.output`, `bridge`) plus the qwen
    # readout -- the input-embedding tables are only reached through
    # `embed_packed` (see `test_gradients_reach_every_trainable_parameter_
    # not_the_frozen_qwen_reference` above for the combined check).
    for name, param in head.bridge.named_parameters():
        assert param.grad is not None, f"bridge.{name} received no gradient"
        assert bool(torch.isfinite(param.grad).all()), f"bridge.{name} grad is non-finite"
    for name, param in head.structural.output.named_parameters():
        assert param.grad is not None, f"structural.output.{name} received no gradient"
    for name, param in head.byte_fallback.output.named_parameters():
        assert param.grad is not None, f"byte_fallback.output.{name} received no gradient"


def test_qwen_readout_bf16_matmul_characterized_against_fp32_reference():
    """Not bit-exact by construction (2026-09-04 review requirement:
    characterize, don't claim equivalence). Reference: the FULL fp32-matmul
    path this replaced (upcast the frozen weight, matmul in fp32), computed
    by hand from the SAME `bridged` value `forward` itself produces
    (`bridge` is deterministic -- no dropout -- so recomputing it here is
    exact, not approximate). Candidate: `forward`'s actual qwen slice, from
    the real code path, not a second hand-derivation of it.

    **Method, not just finding.** The first draft computed both `reference`
    and `candidate` by hand, independently, and compared them to EACH
    OTHER -- it never called `head.forward()` at all. Running the mutation
    proof on it (revert to the OOM'ing direction, rerun) is what exposed
    this: the test passed unchanged, because it was only ever checking
    that two hand-written formulas agreed with themselves, not that the
    real code matched either one. This version calls `forward` for the
    candidate side specifically because that gap is what the mutation
    proof found, not as a stylistic preference.
    """
    torch.manual_seed(0)
    d_model, qwen_vocab_size = 16, 64
    ranges = packed_ranges(qwen_vocab_size)
    qwen_embedding = torch.zeros(qwen_vocab_size, d_model, dtype=torch.bfloat16)
    qwen_lm_head = (torch.randn(qwen_vocab_size, d_model) * 0.5).to(torch.bfloat16)
    head = CompositeDecodeHead(
        d_model=d_model,
        ranges=ranges,
        qwen_embedding_weight=qwen_embedding,
        qwen_lm_head_weight=qwen_lm_head,
    )
    hidden = torch.randn(4, 5, d_model)  # fp32, matching a fp32 trainable bridge
    bridged = hidden + head.bridge(hidden)

    reference = torch.nn.functional.linear(bridged, qwen_lm_head.to(torch.float32))
    logits = head(hidden)
    candidate = logits[..., ranges.qwen_start : ranges.byte_control_start]

    diff = (reference - candidate).abs().detach()
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    scale = float(reference.detach().abs().mean())
    # Measured on this exact fixture (d_model=16, qwen_vocab_size=64,
    # seed=0): max_abs=0.0368, mean_abs=0.00375, reference scale=1.643 --
    # ~2.2% relative at the max, ~0.23% at the mean, consistent with one
    # bf16 matmul's rounding (~2^-8 relative per accumulated term) rather
    # than a correctness bug.
    # The bound below is deliberately loose (order-of-magnitude, not tuned
    # to this exact run) -- its job is to catch a REGRESSION (e.g. a wrong
    # cast direction reintroducing the fp32-weight-copy path, which would
    # give max_abs == 0.0 here, itself worth noticing) or a gross scale
    # error, not to assert bit-level reproducibility this path explicitly
    # does not have.
    assert 0.0 < max_abs < max(1.0, scale), (
        f"qwen readout bf16/fp32 delta out of expected range: max_abs={max_abs}, "
        f"mean_abs={mean_abs}, reference scale={scale}"
    )


def test_embed_packed_id_equals_embed_packed_at_range_borders():
    head, r = _head(d_model=8, qwen_vocab_size=10)
    cpu = torch.device("cpu")
    for i in (
        0,
        r.qwen_start - 1,
        r.qwen_start,
        r.byte_control_start - 1,
        r.byte_control_start,
        r.total_count - 1,
    ):
        got = head.embed_packed_id(i, device=cpu)
        want = head.embed_packed(torch.tensor([[i]]))
        assert got.dtype == want.dtype and got.shape == want.shape
        assert torch.equal(got, want)


def test_embed_packed_id_out_of_range_raises():
    head, r = _head(d_model=8, qwen_vocab_size=10)
    for bad in (-1, r.total_count):
        with pytest.raises(ValueError):
            head.embed_packed_id(bad, device=torch.device("cpu"))
