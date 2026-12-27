"""Merging post-encoder compressor on the REAL Qwen3-VL positional path.

`test_candidate_model_post_encoder_merge.py` runs a real merge on the stub
backbone, whose `inject_visual` returns `position_ids=None` -- so it never saw
what the merge did to mRoPE. Before this fix `_merge_inputs` rebuilt the
compressed block's grid as `(1, 1, M)`; Qwen3-VL's own `get_rope_index`
divides H and W by `spatial_merge_size == 2`, gets `1 // 2 == 0` rows, emits
ZERO vision positions for M tokens and fails its own index assignment
(VC-1 rehearsal 2026-09-28 §1 point 2).

Here the positional half is the real thing: a tiny randomly initialised
`Qwen3VLModel` (`spatial_merge_size = 2`, interleaved mRoPE) supplies
`get_rope_index`, wired through the SAME `make_native_inject_visual` factory
`load_qwen_candidate` uses, and its `Qwen3VLTextModel` is the frozen decoder.
The contract proved: every compressed token takes the mRoPE id of its
ANCHOR (the first original token of its group, read off `retention_map`),
text after the block keeps its uncompressed id, and the rope delta grows by
the number of removed tokens so `encode_step`'s continuation lands exactly
where the uncompressed sequence would.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import Qwen3VLConfig  # noqa: E402
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel  # noqa: E402

from tests.model.test_candidate_model_incremental_variant import (  # noqa: E402
    _batch,
    _full_recompute_hidden_states,
    _kv_hidden_states,
)
from unflatten.model.candidate_architecture_variant import (  # noqa: E402
    CandidateArchitectureVariant,
    PostEncoderCompressorVariant,
)
from unflatten.model.candidate_loader import (  # noqa: E402
    build_stub_qwen_candidate,
    make_native_inject_visual,
)
from unflatten.model.candidate_model import QwenDenseCandidateModel  # noqa: E402
from unflatten.model.composite_vocab import packed_ranges  # noqa: E402
from unflatten.model.visual_compression.adaptive_v0 import (  # noqa: E402
    RISK_CLASSES,
    AdaptiveVisualMemoryPolicy,
)

_VISUAL_DIM = 6
_D_MODEL = 16
_QWEN_VOCAB = 12
_GRID_H, _GRID_W = 2, 4  # merged (post spatial-merge) grid -> 8 visual tokens
_N_VISUAL = _GRID_H * _GRID_W
_RATIO = 2  # contiguous runs of 2 -> 4 groups, anchors 0, 2, 4, 6
_ANCHORS = [0, 2, 4, 6]


def _qwen(image_token_id: int, video_token_id: int) -> Qwen3VLModel:
    config = Qwen3VLConfig(
        text_config=dict(
            hidden_size=_D_MODEL,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=40,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
        ),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            out_hidden_size=_D_MODEL,
            spatial_merge_size=2,
            patch_size=2,
            temporal_patch_size=1,
            deepstack_visual_indexes=[],
        ),
        image_token_id=image_token_id,
        video_token_id=video_token_id,
    )
    torch.manual_seed(3)
    return Qwen3VLModel(config).eval()


def _model(*, merging: bool):
    candidate = build_stub_qwen_candidate(
        visual_hidden_size=_VISUAL_DIM, hidden_size=_D_MODEL, vocab_size=_QWEN_VOCAB, seed=0
    )
    qwen = _qwen(candidate.image_token_id, candidate.video_token_id)
    text = qwen.language_model

    def decode(*, inputs_embeds, attention_mask, position_ids=None, past_key_values=None,
               use_cache=False, output_hidden_states=False):
        return text(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
        )

    variant = None
    if merging:
        policy = AdaptiveVisualMemoryPolicy(
            policy_version="test-merge-positions-v0",
            retention_ratio={cls: (_RATIO if cls == "low" else 1) for cls in RISK_CLASSES},
        )
        variant = CandidateArchitectureVariant(
            post_encoder_compressor=PostEncoderCompressorVariant(
                profile="adaptive_v0", policy=policy
            )
        )
    ranges = packed_ranges(_QWEN_VOCAB)
    torch.manual_seed(1)
    model = QwenDenseCandidateModel(
        decode=decode,
        inject_visual=make_native_inject_visual(
            get_rope_index=qwen.get_rope_index,
            image_token_id=candidate.image_token_id,
            video_token_id=candidate.video_token_id,
        ),
        visual_dim=_VISUAL_DIM,
        d_model=_D_MODEL,
        ranges=ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
        variant=variant,
    ).eval()
    if merging:
        head = model.post_encoder_compressor_module.risk_head
        with torch.no_grad():
            head.proj.weight.zero_()
            head.proj.bias.zero_()
            head.proj.bias[RISK_CLASSES.index("low")] = 10.0
    placeholder = ranges.qwen_start + candidate.image_token_id
    tail = [ranges.qwen_start + i for i in range(4) if i != candidate.image_token_id][:3]
    return model, [placeholder] * _N_VISUAL, tail


def _inputs():
    torch.manual_seed(7)
    visual_features = torch.randn(1, _N_VISUAL, _VISUAL_DIM)
    # pre-merge patch grid; spatial_merge_size 2 -> merged 2 x 4
    image_grid_thw = torch.tensor([[1, _GRID_H * 2, _GRID_W * 2]])
    return visual_features, image_grid_thw


def test_merged_block_takes_anchor_positions_and_shifts_the_rope_delta():
    visual_features, grid = _inputs()
    bypass, placeholders, tail = _model(merging=False)
    merging, _, _ = _model(merging=True)
    batch = _batch(visual_features, grid, placeholders + tail)
    with torch.inference_mode():
        _e, _m, full_pos, full_ctx, full_delta, full_n = bypass._merge_inputs(batch)
        embeds, mask, pos, ctx, delta, n_visual = merging._merge_inputs(batch)
    assert full_n == _N_VISUAL
    assert n_visual == len(_ANCHORS)
    assert pos is not None and pos.shape == (3, 1, embeds.shape[1])
    assert mask.shape == embeds.shape[:2]
    full_composite = full_pos[:, 0, full_ctx:] - full_ctx
    composite = pos[:, 0, ctx:] - ctx
    expected = torch.cat([full_composite[:, _ANCHORS], full_composite[:, _N_VISUAL:]], dim=1)
    assert torch.equal(composite, expected)
    # the merged tokens keep the 2D page geometry: anchors sit in both rows
    assert composite[1, : len(_ANCHORS)].tolist() == [0, 0, 1, 1]
    assert torch.equal(delta, full_delta + (_N_VISUAL - len(_ANCHORS)))


def test_step_continuation_id_matches_the_uncompressed_sequence():
    visual_features, grid = _inputs()
    bypass, placeholders, _tail = _model(merging=False)
    merging, _, _ = _model(merging=True)
    prefix = _batch(visual_features, grid, placeholders)
    with torch.inference_mode():
        full_state, _ = bypass.encode_prefix(prefix)
        state, _ = merging.encode_prefix(prefix)
    assert state.composite_len == len(_ANCHORS)
    assert torch.equal(
        state.rope_deltas + state.composite_len, full_state.rope_deltas + full_state.composite_len
    )


def test_kv_decode_matches_full_recompute_through_a_real_merge():
    visual_features, grid = _inputs()
    model, placeholders, tail = _model(merging=True)
    kv = _kv_hidden_states(model, visual_features, grid, placeholders, tail)
    full = _full_recompute_hidden_states(model, visual_features, grid, placeholders, tail)
    for step, (a, b) in enumerate(zip(kv, full, strict=True)):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5), f"step {step}"
