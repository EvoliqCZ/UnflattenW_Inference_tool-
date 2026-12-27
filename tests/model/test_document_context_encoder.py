"""M3 blocker close-out: `document_context_encoder` gains a real module.

See `document_context_encoder.py`'s docstring for why the pooling design is
an assumption, not a DEC-007 pin.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.document_context_encoder import DocumentContextEncoder


def test_output_shape_is_batch_context_tokens_d_model():
    encoder = DocumentContextEncoder(d_model=8, context_tokens=4)
    memory = torch.randn(2, 5, 8)
    out = encoder(memory)
    assert out.shape == (2, 4, 8)


def test_rejects_wrong_last_dim():
    encoder = DocumentContextEncoder(d_model=8, context_tokens=4)
    with pytest.raises(ValueError, match="d_model"):
        encoder(torch.randn(2, 5, 6))


def test_rejects_non_positive_context_tokens():
    with pytest.raises(ValueError, match="context_tokens"):
        DocumentContextEncoder(d_model=8, context_tokens=0)


def test_key_padding_mask_hides_padding_positions():
    """A padded, masked-out extra memory position must not change the
    result -- mirrors `visual_memory.py`'s own measured padding-isolation
    property (CLAUDE.md's 0.176-logit-shift incident)."""
    encoder = DocumentContextEncoder(d_model=8, context_tokens=3)
    torch.manual_seed(0)
    alone = torch.randn(1, 4, 8)
    out_alone = encoder(alone)

    padded = torch.cat([alone, torch.randn(1, 2, 8)], dim=1)
    mask = torch.tensor([[False, False, False, False, True, True]])
    out_padded = encoder(padded, key_padding_mask=mask)

    assert torch.allclose(out_alone, out_padded, atol=1e-5)


def test_gradient_flows_to_query_and_projection_parameters():
    encoder = DocumentContextEncoder(d_model=8, context_tokens=4)
    memory = torch.randn(2, 5, 8)
    out = encoder(memory)
    out.pow(2).sum().backward()
    for name, param in encoder.named_parameters():
        assert param.grad is not None, f"{name} got no grad"
        assert bool(torch.isfinite(param.grad).all())


def test_determinism_same_seed_gives_identical_output():
    torch.manual_seed(3)
    encoder_a = DocumentContextEncoder(d_model=8, context_tokens=4)
    torch.manual_seed(9)
    memory_a = torch.randn(2, 5, 8)
    out_a = encoder_a(memory_a)

    torch.manual_seed(3)
    encoder_b = DocumentContextEncoder(d_model=8, context_tokens=4)
    torch.manual_seed(9)
    memory_b = torch.randn(2, 5, 8)
    out_b = encoder_b(memory_b)

    assert torch.equal(out_a, out_b)


def test_output_scale_sets_the_initial_output_rms():
    # 2026-10-06 fresh S4 preflight: the default LayerNorm gain (1.0) put four
    # context tokens at RMS ~0.99 in front of Qwen embeddings at RMS ~0.022; the
    # untrained model then read text WORSE with the image than without it.
    encoder = DocumentContextEncoder(d_model=64, context_tokens=4, output_scale=0.02)
    out = encoder(torch.randn(1, 7, 64))
    assert float(out.pow(2).mean().sqrt()) == pytest.approx(0.02, rel=1e-3)


def test_output_scale_omitted_keeps_the_unit_layernorm_gain():
    encoder = DocumentContextEncoder(d_model=8, context_tokens=4)
    assert torch.equal(encoder.norm.weight, torch.ones(8))


def test_output_scale_must_be_positive():
    with pytest.raises(ValueError, match="output_scale"):
        DocumentContextEncoder(d_model=8, context_tokens=4, output_scale=0.0)
