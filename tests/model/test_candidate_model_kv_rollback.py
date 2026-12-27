"""RFC004 §37.4-5 (DEC-047, dormant/opt-in): `IncrementalDecodeState`'s
`snapshot`/`crop`/`rollback_to` KV-cache primitives.

CPU/fp32 with `candidate_loader.build_stub_qwen_candidate`, same rig as
`test_candidate_model_prefill_chunking.py`. The stub's KV cache is a plain
`tuple[tuple[key, value], ...]` that `encode_step` extends functionally
(`torch.cat`, never mutating an existing tensor) -- so this exercises
`_crop_kv_cache`'s tuple-slicing branch specifically (the HF `DynamicCache`
`.crop` branch needs a real backbone and is out of scope for a stub, exactly
like `test_free_running_decode_kv_cache.py`'s own `@pytest.mark.slow` split).

The model-level scenario this proves (§37.1's draft/verify/commit/rollback
loop): draft a short block of tokens via `encode_step`, discover one is
wrong, `rollback_to` a snapshot taken before it was drafted, then continue
with the real token -- the resulting token stream and every committed
hidden state must be bit-identical to a plain decode that never drafted the
rejected token at all."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.candidate_loader import build_stub_qwen_candidate  # noqa: E402
from unflatten.model.candidate_model import (  # noqa: E402
    IncrementalDecodeState,
    KVCacheSnapshot,
    QwenDenseCandidateModel,
    TeacherForcedBatch,
)
from unflatten.model.composite_vocab import packed_ranges  # noqa: E402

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


def test_snapshot_returns_current_composite_len():
    model, candidate, ranges = _model_and_candidate()
    batch = _prefix_batch(ranges, candidate)
    with torch.inference_mode():
        state, _ = model.encode_prefix(batch)
        snapshot = state.snapshot()
    assert snapshot == KVCacheSnapshot(composite_len=state.composite_len)


def test_crop_zero_returns_the_same_state_object():
    model, candidate, ranges = _model_and_candidate()
    batch = _prefix_batch(ranges, candidate)
    with torch.inference_mode():
        state, _ = model.encode_prefix(batch)
        assert state.crop(0) is state


@pytest.mark.parametrize("n_tokens", [-1, -5])
def test_crop_negative_raises(n_tokens):
    model, candidate, ranges = _model_and_candidate()
    batch = _prefix_batch(ranges, candidate)
    with torch.inference_mode():
        state, _ = model.encode_prefix(batch)
        with pytest.raises(ValueError):
            state.crop(n_tokens)


def test_crop_more_than_composite_len_raises():
    model, candidate, ranges = _model_and_candidate()
    batch = _prefix_batch(ranges, candidate)
    with torch.inference_mode():
        state, _ = model.encode_prefix(batch)
        with pytest.raises(ValueError):
            state.crop(state.composite_len + 1)


def test_rollback_to_a_snapshot_ahead_of_the_current_state_raises():
    model, candidate, ranges = _model_and_candidate()
    batch = _prefix_batch(ranges, candidate)
    with torch.inference_mode():
        state, _ = model.encode_prefix(batch)
        future_snapshot = KVCacheSnapshot(composite_len=state.composite_len + 1)
        with pytest.raises(ValueError):
            state.rollback_to(future_snapshot)


def test_crop_shrinks_composite_len_and_cache_length():
    model, candidate, ranges = _model_and_candidate()
    batch = _prefix_batch(ranges, candidate)
    with torch.inference_mode():
        state, _ = model.encode_prefix(batch)
        state, _ = model.encode_step(state, int(ranges.qwen_start))
        state, _ = model.encode_step(state, int(ranges.byte_control_start))
        cropped = state.crop(1)
    assert cropped.composite_len == state.composite_len - 1
    first_layer_key, _first_layer_value = cropped.past_key_values[0]
    assert first_layer_key.shape[2] == state.past_key_values[0][0].shape[2] - 1


def test_encode_step_rollback_matches_never_drafting_the_rejected_token():
    """The model-level draft/verify/commit/rollback scenario (RFC004
    §37.1/§37.4-5): a 3-token speculative block whose first two tokens are
    correct and third is wrong -- rolling back the wrong one and continuing
    with the real token must be bit-identical to a plain decode that only
    ever sees the correct tokens."""
    model, candidate, ranges = _model_and_candidate()
    batch = _prefix_batch(ranges, candidate)
    correct = [
        int(ranges.qwen_start),
        int(ranges.byte_control_start),
        int(ranges.byte_value_start + 1),
    ]
    wrong = int(ranges.qwen_start) + 1

    with torch.inference_mode():
        # Plain decode: only ever see the correct tokens, one at a time.
        plain_state, _ = model.encode_prefix(batch)
        plain_hidden = []
        for token in correct:
            plain_state, hidden = model.encode_step(plain_state, token)
            plain_hidden.append(hidden)

        # Speculative decode: draft [correct[0], correct[1], wrong], find
        # the mismatch at index 2, roll back to right before it was
        # appended, then commit the real token instead.
        spec_state, _ = model.encode_prefix(batch)
        spec_hidden = []
        spec_state, h0 = model.encode_step(spec_state, correct[0])
        spec_hidden.append(h0)
        spec_state, h1 = model.encode_step(spec_state, correct[1])
        spec_hidden.append(h1)
        snapshot_before_draft = spec_state.snapshot()
        spec_state, _rejected_hidden = model.encode_step(spec_state, wrong)
        spec_state = spec_state.rollback_to(snapshot_before_draft)
        spec_state, h2 = model.encode_step(spec_state, correct[2])
        spec_hidden.append(h2)

    assert spec_state.composite_len == plain_state.composite_len
    for plain, spec in zip(plain_hidden, spec_hidden, strict=True):
        assert torch.equal(plain, spec)


def test_incremental_decode_state_exposes_the_new_methods():
    assert hasattr(IncrementalDecodeState, "snapshot")
    assert hasattr(IncrementalDecodeState, "crop")
    assert hasattr(IncrementalDecodeState, "rollback_to")
