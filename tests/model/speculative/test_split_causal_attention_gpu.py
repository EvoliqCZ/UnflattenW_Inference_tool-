"""GPU-only tests for `unflatten.model.speculative.split_causal_attention`
(`docs/runs/dspark-rehearsal-2026-09-27.md` §20).

Deliberately synthetic, small tensors -- no real Qwen backbone load. That
keeps VRAM/time footprint tiny (the point of these tests is the attention
math and kernel dispatch, not an end-to-end model), which matters because
the GPU may be shared with a long-running job elsewhere (see the module
docstring's own "no real backbone" framing and the task rehearsal doc). The
real-backbone kernel-name assertion for a full `encode_steps` call lives in
`test_candidate_model_encode_steps.py`'s `@pytest.mark.slow` real-backbone
tests, run separately when the GPU is free.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

pytestmark = pytest.mark.slow

from transformers.integrations.sdpa_attention import repeat_kv  # noqa: E402

from unflatten.model.speculative import split_causal_attention as sca  # noqa: E402

_requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="split-causal flash path is CUDA-only"
)


class _FakeModule(torch.nn.Module):
    def __init__(self, num_key_value_groups: int) -> None:
        super().__init__()
        self.num_key_value_groups = num_key_value_groups


def _reference_split_causal(query, key, value, n_rep, scaling):
    """Ground truth via `torch.nn.functional.scaled_dot_product_attention`
    with an explicit bottom-right-aligned causal mask over the SAME
    prefix+block layout `split_causal_attention_forward` assumes -- built
    independently of that function's own log-sum-exp combination, so this
    is a real numerical cross-check, not a restatement of the code under
    test."""
    if n_rep > 1:
        key = repeat_kv(key, n_rep)
        value = repeat_kv(value, n_rep)
    k = query.shape[2]
    kv_length = key.shape[2]
    prefix_length = kv_length - k
    q_idx = torch.arange(k, device=query.device).view(-1, 1)
    kv_idx = torch.arange(kv_length, device=query.device).view(1, -1)
    # prefix (kv_idx < prefix_length): always visible.
    # block (kv_idx >= prefix_length): visible iff block-relative kv_idx <= q_idx.
    mask = (kv_idx < prefix_length) | ((kv_idx - prefix_length) <= q_idx)
    mask = mask.view(1, 1, k, kv_length)
    out = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, scale=scaling
    )
    return out.transpose(1, 2).contiguous()


@_requires_cuda
@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_split_causal_matches_explicit_mask_reference(k):
    torch.manual_seed(0)
    batch, heads_q, heads_kv, prefix_len, head_dim = 1, 8, 2, 37, 64
    n_rep = heads_q // heads_kv
    scaling = head_dim**-0.5
    device = "cuda"
    dtype = torch.bfloat16
    query = torch.randn(batch, heads_q, k, head_dim, device=device, dtype=dtype)
    key = torch.randn(batch, heads_kv, prefix_len + k, head_dim, device=device, dtype=dtype)
    value = torch.randn(batch, heads_kv, prefix_len + k, head_dim, device=device, dtype=dtype)

    module = _FakeModule(num_key_value_groups=n_rep)
    actual, attn_weights = sca.split_causal_attention_forward(
        module, query, key.clone(), value.clone(), None, 0.0, scaling, None
    )
    expected = _reference_split_causal(query, key.clone(), value.clone(), n_rep, scaling)

    assert attn_weights is None
    assert actual.shape == (batch, k, heads_q, head_dim)
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)


@_requires_cuda
def test_split_causal_dispatches_flash_kernel_not_efficient_attention():
    """Kernel-name assertion (the exact gap §19 identified: a test on the
    ARGUMENT we pass can stay green while the KERNEL never changes). Uses
    `torch.profiler` directly around the split-flash calls this function
    makes -- must see `flash` kernels and must NOT see the memory-efficient
    fallback that `create_causal_mask` forces onto the ordinary SDPA path
    for this exact q_len>1/non-empty-cache shape."""
    torch.manual_seed(0)
    batch, heads, prefix_len, k, head_dim = 1, 4, 512, 8, 64
    scaling = head_dim**-0.5
    device = "cuda"
    dtype = torch.bfloat16
    query = torch.randn(batch, heads, k, head_dim, device=device, dtype=dtype)
    key = torch.randn(batch, heads, prefix_len + k, head_dim, device=device, dtype=dtype)
    value = torch.randn(batch, heads, prefix_len + k, head_dim, device=device, dtype=dtype)
    module = _FakeModule(num_key_value_groups=1)

    # Warm-up (kernel selection/caching effects), then profile a fresh call.
    sca.split_causal_attention_forward(module, query, key, value, None, 0.0, scaling, None)
    torch.cuda.synchronize()

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        sca.split_causal_attention_forward(module, query, key, value, None, 0.0, scaling, None)
        torch.cuda.synchronize()

    kernel_names = {event.key for event in prof.key_averages()}
    joined = " ".join(kernel_names).lower()
    assert "efficient_attention" not in joined, kernel_names
    assert "fmha_cutlass" not in joined, kernel_names
    assert any("flash" in name.lower() for name in kernel_names), kernel_names


@_requires_cuda
def test_split_causal_falls_back_to_full_causal_when_no_prefix():
    """`prefix_length <= 0` (a from-empty prefill under this implementation)
    must equal plain full-sequence causal attention, not merely run without
    error."""
    torch.manual_seed(0)
    batch, heads, k, head_dim = 1, 4, 6, 32
    scaling = head_dim**-0.5
    device = "cuda"
    dtype = torch.bfloat16
    query = torch.randn(batch, heads, k, head_dim, device=device, dtype=dtype)
    key = torch.randn(batch, heads, k, head_dim, device=device, dtype=dtype)
    value = torch.randn(batch, heads, k, head_dim, device=device, dtype=dtype)
    module = _FakeModule(num_key_value_groups=1)

    actual, _ = sca.split_causal_attention_forward(
        module, query, key.clone(), value.clone(), None, 0.0, scaling, None
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        query, key.clone(), value.clone(), is_causal=True, scale=scaling
    ).transpose(1, 2).contiguous()
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)


@_requires_cuda
def test_split_causal_never_repeats_the_cached_kv_heads(monkeypatch):
    """Profile 2026-09-28: `repeat_kv` on the full cache cost ~200 us of copy
    per call, per layer, per verify round. Every flash call must see the
    cache's own (fewer) KV heads, never an n_rep-times materialized copy."""
    device, dtype = "cuda", torch.bfloat16
    batch, heads_q, heads_kv, prefix_len, k, head_dim = 1, 8, 2, 37, 3, 64
    torch.manual_seed(0)
    query = torch.randn(batch, heads_q, k, head_dim, device=device, dtype=dtype)
    key = torch.randn(batch, heads_kv, prefix_len + k, head_dim, device=device, dtype=dtype)
    value = torch.randn_like(key)
    seen = []
    real = torch.ops.aten._scaled_dot_product_flash_attention

    def spy(q, kk, v, *args, **kwargs):
        seen.append(kk.shape[1])
        return real(q, kk, v, *args, **kwargs)

    monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_flash_attention", spy)
    sca.split_causal_attention_forward(
        _FakeModule(num_key_value_groups=heads_q // heads_kv), query, key, value, None,
        scaling=head_dim**-0.5,
    )
    assert seen == [heads_kv, heads_kv]
