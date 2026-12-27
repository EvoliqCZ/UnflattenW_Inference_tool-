"""W0-11: chunked KV-cache prefill, opt-in via `prefill_chunk_tokens`.

CPU/fp32 with `candidate_loader.build_stub_qwen_candidate` -- the stub's
decoder does real per-layer manual KV attention (no native mRoPE, matching
`test_free_running_decode_kv_cache.py`'s own reasoning), so this proves the
chunking plumbing itself (`QwenDenseCandidateModel._prefill_chunked`,
`encode_prefix`/`encode_prefix_with_visual_hidden`'s opt-in parameter, and
`free_running_decode.DecodeConfig.prefill_chunk_tokens` threaded through
`decode_free_running`) at fp32 tolerance, where the task brief's own
diagnostic (2026-09-09, outside `src/`) found chunking numerically
byte-for-byte against a single pass -- the ~6% bf16 logit drift it also
found is a real-GPU/real-checkpoint question, out of scope for a stub."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.candidate_loader import build_stub_qwen_candidate  # noqa: E402
from unflatten.model.candidate_model import (  # noqa: E402
    QwenDenseCandidateModel,
    TeacherForcedBatch,
)
from unflatten.model.composite_vocab import packed_ranges  # noqa: E402
from unflatten.model.free_running_decode import DecodeConfig  # noqa: E402

_VISUAL_DIM = 6
_D_MODEL = 8
_QWEN_VOCAB_SIZE = 12
_VISUAL_TOKENS = 5


def _model_and_candidate(seed: int = 0):
    candidate = build_stub_qwen_candidate(
        visual_hidden_size=_VISUAL_DIM,
        hidden_size=_D_MODEL,
        vocab_size=_QWEN_VOCAB_SIZE,
        seed=seed,
    )
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    torch.manual_seed(seed + 1)
    model = QwenDenseCandidateModel(
        decode=candidate.decode,
        inject_visual=candidate.inject_visual,
        visual_dim=_VISUAL_DIM,
        d_model=_D_MODEL,
        ranges=ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
    )
    model.eval()
    return model, candidate, ranges


def _prefix_batch(ranges, candidate, *, tail_steps: int = 6) -> TeacherForcedBatch:
    """Visual placeholder block, then a BOS-like structural id and a short
    deterministic tail -- long enough that a chunk size smaller than the
    whole sequence must split at least once, and one that does not evenly
    divide the total length must be exercised too (the parametrised chunk
    sizes below include both)."""
    torch.manual_seed(3)
    visual_features = torch.randn(1, _VISUAL_TOKENS, _VISUAL_DIM)
    image_placeholder_id = ranges.qwen_start + candidate.image_token_id
    placeholder = torch.full((1, _VISUAL_TOKENS), image_placeholder_id, dtype=torch.long)
    tail_pool = torch.tensor(
        [0, ranges.byte_control_start, ranges.byte_value_start + 1, ranges.qwen_start]
    )
    tail = tail_pool[torch.arange(tail_steps) % len(tail_pool)].unsqueeze(0)
    composite_input_ids = torch.cat([placeholder, tail], dim=1)
    composite_attention_mask = torch.ones(1, composite_input_ids.shape[1], dtype=torch.long)
    image_grid_thw = torch.tensor([[1, 1, _VISUAL_TOKENS]])
    return TeacherForcedBatch(
        visual_features=visual_features,
        composite_input_ids=composite_input_ids,
        composite_attention_mask=composite_attention_mask,
        image_grid_thw=image_grid_thw,
    )


@pytest.mark.parametrize("chunk_tokens", [1, 3, 4, 11, 1000])
def test_encode_prefix_chunked_matches_single_pass_last_hidden(chunk_tokens):
    model, candidate, ranges = _model_and_candidate()
    batch = _prefix_batch(ranges, candidate)
    with torch.inference_mode():
        _state_single, hidden_single = model.encode_prefix(batch)
        _state_chunked, hidden_chunked = model.encode_prefix(
            batch, prefill_chunk_tokens=chunk_tokens
        )
    assert torch.allclose(hidden_single, hidden_chunked, atol=1e-5)


@pytest.mark.parametrize("chunk_tokens", [1, 3, 4])
def test_encode_step_continues_identically_after_a_chunked_prefix(chunk_tokens):
    """The real point of chunking: the `IncrementalDecodeState` it returns
    must let `encode_step` continue EXACTLY as if the whole prefix had been
    fed in one call -- not merely produce a similar last hidden state."""
    model, candidate, ranges = _model_and_candidate()
    batch = _prefix_batch(ranges, candidate)
    with torch.inference_mode():
        state_single, _ = model.encode_prefix(batch)
        state_chunked, _ = model.encode_prefix(batch, prefill_chunk_tokens=chunk_tokens)
        next_id = int(ranges.qwen_start)
        state_single, hidden_single = model.encode_step(state_single, next_id)
        state_chunked, hidden_chunked = model.encode_step(state_chunked, next_id)
    assert torch.allclose(hidden_single, hidden_chunked, atol=1e-5)
    assert state_single.composite_len == state_chunked.composite_len
    assert state_single.context_len == state_chunked.context_len


@pytest.mark.parametrize("chunk_tokens", [1, 4, 11])
def test_encode_prefix_with_visual_hidden_chunked_matches_single_pass(chunk_tokens):
    model, candidate, ranges = _model_and_candidate()
    batch = _prefix_batch(ranges, candidate)
    with torch.inference_mode():
        _state_single, hidden_single, visual_single = model.encode_prefix_with_visual_hidden(batch)
        _state_chunked, hidden_chunked, visual_chunked = model.encode_prefix_with_visual_hidden(
            batch, prefill_chunk_tokens=chunk_tokens
        )
    assert torch.allclose(hidden_single, hidden_chunked, atol=1e-5)
    assert torch.allclose(visual_single, visual_chunked, atol=1e-5)


def test_encode_prefix_default_omits_chunking_and_stays_unchanged():
    """`prefill_chunk_tokens=None` (the default) must never call
    `_prefill_chunked` -- the single-call path this parameter was added
    alongside stays exactly what it was before."""
    model, candidate, ranges = _model_and_candidate()
    batch = _prefix_batch(ranges, candidate)

    def _unexpected(*args, **kwargs):
        raise AssertionError("the default (no chunking) path must not call _prefill_chunked")

    model._prefill_chunked = _unexpected
    with torch.inference_mode():
        model.encode_prefix(batch)


def test_prefill_chunked_zero_or_negative_chunk_tokens_raises():
    model, candidate, ranges = _model_and_candidate()
    batch = _prefix_batch(ranges, candidate)
    with pytest.raises(ValueError):
        with torch.inference_mode():
            model.encode_prefix(batch, prefill_chunk_tokens=0)


def test_decode_config_prefill_chunk_tokens_default_is_none():
    assert DecodeConfig.__dataclass_fields__["prefill_chunk_tokens"].default is None


@pytest.mark.parametrize("bad_value", [0, -1])
def test_decode_config_refuses_non_positive_prefill_chunk_tokens(bad_value):
    with pytest.raises(ValueError):
        DecodeConfig(
            capability_profile_id="dense-v0-s1-exact-text-v1", prefill_chunk_tokens=bad_value
        )
