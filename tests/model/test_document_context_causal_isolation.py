"""RFC004 §16's fourth prohibition: the Document Context Encoder must not
use future target structure as input.

`DocumentContextEncoder.forward` cannot see targets by construction -- its
only parameters are `memory`/`key_padding_mask` (see
`document_context_encoder.py`'s docstring). What this test proves is the
property that actually matters end to end: the document-context PREFIX
positions of `QwenDenseCandidateModel.encode_hidden`'s merged hidden state
must be invariant to which composite tokens follow them, because a causal
decoder's earlier positions never attend to later ones. If a future change
ever fed target/label information into the document-context prefix (e.g.
by moving it after the composite range, or letting it read
`composite_input_ids`), this test would catch it -- see the mutation below.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.candidate_loader import build_stub_qwen_candidate  # noqa: E402
from unflatten.model.candidate_model import (  # noqa: E402
    QwenDenseCandidateModel,
    TeacherForcedBatch,
)
from unflatten.model.composite_vocab import packed_ranges  # noqa: E402

_VISUAL_DIM, _D_MODEL, _QWEN_VOCAB_SIZE = 6, 8, 12
_VISUAL_TOKENS, _STEPS, _BATCH = 3, 5, 1


def _model_and_ranges(seed: int = 0):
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


def _batch(candidate, ranges, *, tail_fill: int, visual_seed: int) -> TeacherForcedBatch:
    torch.manual_seed(visual_seed)
    visual_features = torch.randn(_BATCH, _VISUAL_TOKENS, _VISUAL_DIM)
    image_placeholder_id = ranges.qwen_start + candidate.image_token_id
    placeholder_block = torch.full(
        (_BATCH, _VISUAL_TOKENS), image_placeholder_id, dtype=torch.long
    )
    tail_len = _STEPS - _VISUAL_TOKENS
    tail = torch.full((_BATCH, tail_len), tail_fill, dtype=torch.long)
    composite_input_ids = torch.cat([placeholder_block, tail], dim=1)
    composite_attention_mask = torch.ones(_BATCH, _STEPS, dtype=torch.long)
    image_grid_thw = torch.tensor([[1, 1, _VISUAL_TOKENS]])
    return TeacherForcedBatch(
        visual_features=visual_features,
        composite_input_ids=composite_input_ids,
        composite_attention_mask=composite_attention_mask,
        image_grid_thw=image_grid_thw,
    )


def test_document_context_prefix_is_invariant_to_composite_tokens_that_follow_it():
    model, candidate, ranges = _model_and_ranges()
    batch_a = _batch(candidate, ranges, tail_fill=0, visual_seed=7)
    batch_b = _batch(candidate, ranges, tail_fill=ranges.byte_control_start, visual_seed=7)

    with torch.no_grad():
        hidden_a, prefix_len = model.encode_hidden(batch_a)
        hidden_b, prefix_len_b = model.encode_hidden(batch_b)

    assert prefix_len == prefix_len_b
    context_a = hidden_a[:, :prefix_len, :]
    context_b = hidden_b[:, :prefix_len, :]
    assert torch.equal(context_a, context_b), (
        "document-context prefix changed when only later composite tokens "
        "(the 'target' tail) changed -- future target structure leaked "
        "backward into the document context"
    )


def test_positive_control_document_context_does_react_to_visual_features():
    """Guards the test above against being vacuously true: the
    document-context slice MUST change when the actual visual input it is
    supposed to summarise changes."""
    model, candidate, ranges = _model_and_ranges()
    batch_a = _batch(candidate, ranges, tail_fill=0, visual_seed=7)
    batch_b = _batch(candidate, ranges, tail_fill=0, visual_seed=99)

    with torch.no_grad():
        hidden_a, prefix_len = model.encode_hidden(batch_a)
        hidden_b, _prefix_len_b = model.encode_hidden(batch_b)

    context_a = hidden_a[:, :prefix_len, :]
    context_b = hidden_b[:, :prefix_len, :]
    assert not torch.equal(context_a, context_b)


def test_context_prefix_starts_at_the_qwen_embedding_scale():
    # The prefix sits in front of native token embeddings; at init it must have
    # their RMS, not LayerNorm's unit RMS (2026-10-06 fresh S4 preflight refusal).
    model, candidate, _ranges = _model_and_ranges()
    weight = candidate.embed_tokens.weight.detach().float()
    expected = float(weight.pow(2).mean().sqrt())
    gain = model.document_context_encoder.norm.weight.detach()
    assert torch.allclose(gain, torch.full_like(gain, expected), rtol=1e-5)
