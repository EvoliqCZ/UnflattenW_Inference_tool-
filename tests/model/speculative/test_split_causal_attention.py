"""`unflatten.model.speculative.split_causal_attention` -- see
`docs/runs/dspark-rehearsal-2026-09-27.md` §20.

CPU tests here only exercise the parts that do not need a real flash
kernel: registration into HF's interfaces, the always-skip mask function,
and the CPU/non-CUDA fallback branch of the attention forward (which must
delegate to `sdpa_attention_forward` byte-for-byte, since that is the exact
"anything else" case the module's own docstring promises). The CUDA split-
flash numerics and kernel-name assertions live in
`test_split_causal_attention_gpu.py` (`@pytest.mark.slow`)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers.integrations.sdpa_attention import sdpa_attention_forward  # noqa: E402
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS  # noqa: E402
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402

from unflatten.model.speculative import split_causal_attention as sca  # noqa: E402


def test_registered_in_attention_interfaces():
    assert ALL_ATTENTION_FUNCTIONS[sca.ATTN_IMPLEMENTATION_NAME] is (
        sca.split_causal_attention_forward
    )
    assert ALL_MASK_ATTENTION_FUNCTIONS[sca.ATTN_IMPLEMENTATION_NAME] is sca._skip_mask


def test_skip_mask_always_returns_none_regardless_of_arguments():
    assert sca._skip_mask() is None
    assert sca._skip_mask(1, 2, batch_size=4, q_length=8, kv_length=100) is None


class _FakeModule(torch.nn.Module):
    def __init__(self, num_key_value_groups: int = 1) -> None:
        super().__init__()
        self.num_key_value_groups = num_key_value_groups


def _qkv(batch=1, heads=2, k=3, kv=5, head_dim=4, dtype=torch.float32):
    torch.manual_seed(0)
    query = torch.randn(batch, heads, k, head_dim, dtype=dtype)
    key = torch.randn(batch, heads, kv, head_dim, dtype=dtype)
    value = torch.randn(batch, heads, kv, head_dim, dtype=dtype)
    return query, key, value


def test_forward_falls_back_to_sdpa_on_cpu():
    """Non-CUDA is the documented "anything else" fallback -- output must
    match `sdpa_attention_forward` exactly, not merely be plausible."""
    module = _FakeModule()
    query, key, value = _qkv()
    expected = sdpa_attention_forward(module, query, key, value, None, 0.0, None, None)
    actual = sca.split_causal_attention_forward(module, query, key, value, None, 0.0, None, None)
    assert torch.equal(expected[0], actual[0])
    assert expected[1] is actual[1] is None


def test_forward_falls_back_when_attention_mask_is_given():
    """Even shaped for the split path (fp16/bf16-eligible dtype aside, CPU
    already forces fallback), an explicit mask must never be silently
    ignored -- delegate instead of guessing."""
    module = _FakeModule()
    query, key, value = _qkv()
    mask = torch.ones(1, 1, query.shape[2], key.shape[2], dtype=torch.bool)
    expected = sdpa_attention_forward(module, query, key, value, mask, 0.0, None, None)
    actual = sca.split_causal_attention_forward(module, query, key, value, mask, 0.0, None, None)
    assert torch.equal(expected[0], actual[0])


def test_forward_falls_back_for_dropout():
    module = _FakeModule()
    query, key, value = _qkv()
    # dropout>0 must fall back too, even though `sdpa_attention_forward`
    # itself is stochastic here -- the point is only that this function did
    # not attempt the split-flash path, which would raise on CPU tensors if
    # it did (proven by `test_forward_falls_back_to_sdpa_on_cpu`'s identical
    # dropout=0 path never raising).
    actual = sca.split_causal_attention_forward(module, query, key, value, None, 0.5, None, None)
    assert actual[0].shape == (query.shape[0], query.shape[2], query.shape[1], query.shape[3])
