"""DEC-056: DeepStack injection against the HF Qwen3-VL reference.

A tiny randomly initialised `Qwen3VLForConditionalGeneration` (3 ViT blocks,
all three tapped as DeepStack levels, 4 text layers) is wrapped by the SAME
`candidate_from_hf_model` closures `load_qwen_candidate` uses for the 4B pin.
The reference is HF's own `Qwen3VLModel.forward` from pixels -- scatter,
mRoPE and `_deepstack_process` exactly as Qwen3-VL runs them. Our path:
`vision_forward_with_deepstack` -> `inject_visual` -> `decode(visual_pos_masks,
deepstack_visual_embeds)`. Mutation: dropping any one level must break the
match (a pass-through that silently ignored DeepStack would still "work").

The model-level half checks `QwenDenseCandidateModel(deepstack=True)` places
the residual at the placeholder positions of the MERGED sequence (behind the
document-context prefix, with left padding in a batch), that chunked prefill
adds it identically, and that both mismatches are refused.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import Qwen3VLConfig  # noqa: E402
from transformers.models.qwen3_vl.modeling_qwen3_vl import (  # noqa: E402
    Qwen3VLForConditionalGeneration,
)

from unflatten.model import composite_vocab as cv  # noqa: E402
from unflatten.model.candidate_loader import (  # noqa: E402
    build_stub_qwen_candidate,
    candidate_from_hf_model,
)
from unflatten.model.candidate_model import (  # noqa: E402
    QwenDenseCandidateModel,
    TeacherForcedBatch,
)

IMAGE, VIDEO, V_START, V_END = 36, 35, 34, 33  # the stub convention (vocab-1..-4)
VOCAB = 37
TEXT_HIDDEN = 16
PATCH = 2
GRID = (1, 4, 8)  # pre-merge patch grid; merge 2x2 -> 8 visual tokens
N_VISUAL = GRID[0] * GRID[1] * GRID[2] // 4


def tiny_qwen3_vl(*, seed: int = 3, deepstack_indexes=(0, 1, 2)):
    config = Qwen3VLConfig(
        text_config=dict(
            hidden_size=TEXT_HIDDEN,
            intermediate_size=32,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=VOCAB,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
        ),
        vision_config=dict(
            depth=3,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            out_hidden_size=TEXT_HIDDEN,
            spatial_merge_size=2,
            patch_size=PATCH,
            temporal_patch_size=1,
            deepstack_visual_indexes=list(deepstack_indexes),
        ),
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        vision_start_token_id=V_START,
        vision_end_token_id=V_END,
    )
    torch.manual_seed(seed)
    model = Qwen3VLForConditionalGeneration(config).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _pixels(seed: int = 5, grid=GRID) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(grid[0] * grid[1] * grid[2], 3 * 1 * PATCH * PATCH)


def _input_ids() -> torch.Tensor:
    return torch.tensor([[1, 2, V_START] + [IMAGE] * N_VISUAL + [V_END, 3, 4, 5]])


def _reference_hidden(model, pixel_values, grid_thw, input_ids):
    mm_token_type_ids = (input_ids == IMAGE).long()
    with torch.no_grad():
        return model.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            attention_mask=torch.ones_like(input_ids),
        ).last_hidden_state


def _our_hidden(candidate, pixel_values, grid_thw, input_ids, *, keep_levels=None):
    with torch.no_grad():
        pooled, levels = candidate.vision_forward_with_deepstack(pixel_values, grid_thw=grid_thw)
        injected = candidate.inject_visual(
            inputs_embeds=candidate.embed_tokens(input_ids),
            visual_embeds=pooled,
            native_id_sequence=input_ids,
            image_grid_thw=grid_thw,
            attention_mask=torch.ones_like(input_ids),
        )
        kwargs = {}
        if keep_levels is not False:
            chosen = levels if keep_levels is None else tuple(levels[i] for i in keep_levels)
            kwargs = {
                "visual_pos_masks": input_ids == IMAGE,
                "deepstack_visual_embeds": chosen,
            }
        return candidate.decode(
            inputs_embeds=injected.inputs_embeds,
            attention_mask=torch.ones_like(input_ids),
            position_ids=injected.position_ids,
            **kwargs,
        ).last_hidden_state


@pytest.fixture(scope="module")
def real_tiny():
    model = tiny_qwen3_vl()
    candidate = candidate_from_hf_model(
        model, model_id="tiny/qwen3-vl", dtype=torch.float32, attn_implementation="eager"
    )
    return model, candidate


class TestCandidateAgainstHfReference:
    def test_candidate_exposes_the_tapped_blocks_and_merge(self, real_tiny):
        _model, candidate = real_tiny
        assert candidate.deepstack_visual_indexes == (0, 1, 2)
        assert candidate.spatial_merge_size == 2

    def test_vision_forward_with_deepstack_pooler_equals_vision_forward(self, real_tiny):
        _model, candidate = real_tiny
        grid = torch.tensor([GRID])
        with torch.no_grad():
            pooled, levels = candidate.vision_forward_with_deepstack(_pixels(), grid_thw=grid)
            plain = candidate.vision_forward(_pixels(), grid_thw=grid)
        assert torch.equal(pooled, plain)
        assert len(levels) == 3
        assert all(level.shape == (N_VISUAL, TEXT_HIDDEN) for level in levels)

    def test_deepstack_path_matches_hf_reference_forward(self, real_tiny):
        model, candidate = real_tiny
        grid = torch.tensor([GRID])
        reference = _reference_hidden(model, _pixels(), grid, _input_ids())
        ours = _our_hidden(candidate, _pixels(), grid, _input_ids())
        torch.testing.assert_close(ours, reference, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("dropped", [0, 1, 2])
    def test_dropping_one_deepstack_level_breaks_the_match(self, real_tiny, dropped):
        model, candidate = real_tiny
        grid = torch.tensor([GRID])
        reference = _reference_hidden(model, _pixels(), grid, _input_ids())
        kept = tuple(i for i in range(3) if i != dropped)
        mutant = _our_hidden(candidate, _pixels(), grid, _input_ids(), keep_levels=kept)
        assert not torch.allclose(mutant, reference, rtol=1e-3, atol=1e-3)

    def test_no_deepstack_is_the_v15b_path_and_differs_from_reference(self, real_tiny):
        model, candidate = real_tiny
        grid = torch.tensor([GRID])
        reference = _reference_hidden(model, _pixels(), grid, _input_ids())
        plain = _our_hidden(candidate, _pixels(), grid, _input_ids(), keep_levels=False)
        assert not torch.allclose(plain, reference, rtol=1e-3, atol=1e-3)

    def test_decode_without_deepstack_ignores_nothing_it_was_not_given(self, real_tiny):
        """The pass-through adds nothing when no levels are given: equal to
        calling the text model directly (the v15b call)."""
        model, candidate = real_tiny
        embeds = candidate.embed_tokens(torch.tensor([[1, 2, 3]]))
        mask = torch.ones(1, 3, dtype=torch.long)
        with torch.no_grad():
            ours = candidate.decode(inputs_embeds=embeds, attention_mask=mask).last_hidden_state
            direct = model.model.language_model(
                inputs_embeds=embeds, attention_mask=mask
            ).last_hidden_state
        assert torch.equal(ours, direct)


# ---------------------------------------------------------------------------
# Model level: QwenDenseCandidateModel(deepstack=True)
# ---------------------------------------------------------------------------

_VISUAL_DIM = 8
_D_MODEL = 8
_VOCAB = 12


def _stub_model(*, deepstack: bool, levels: int = 2, seed: int = 1):
    candidate = build_stub_qwen_candidate(
        visual_hidden_size=_VISUAL_DIM,
        hidden_size=_D_MODEL,
        vocab_size=_VOCAB,
        seed=0,
        deepstack_levels=levels,
    )
    torch.manual_seed(seed)
    model = QwenDenseCandidateModel(
        decode=candidate.decode,
        inject_visual=candidate.inject_visual,
        visual_dim=_D_MODEL,
        d_model=_D_MODEL,
        ranges=cv.packed_ranges(_VOCAB),
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
        deepstack=deepstack,
        image_token_id=candidate.image_token_id,
    ).eval()
    return model, candidate


def _batch(candidate, visual_counts, tail=3, *, levels=None, seed=11):
    """Left-padded visual run per row, then `tail` text ids, mirroring
    `s1_train.collate_training_batch`'s layout."""
    ranges = cv.packed_ranges(_VOCAB)
    placeholder = cv.pack(cv.QwenRef(native_id=candidate.image_token_id), ranges)
    pad = cv.pack(cv.StructuralRef(local_id=0), ranges)
    v_max = max(visual_counts)
    batch = len(visual_counts)
    torch.manual_seed(seed)
    features = torch.zeros(batch, v_max, _D_MODEL)
    ids = torch.full((batch, v_max + tail), pad, dtype=torch.long)
    mask = torch.zeros(batch, v_max + tail, dtype=torch.long)
    for row, v in enumerate(visual_counts):
        features[row, :v] = torch.randn(v, _D_MODEL)
        ids[row, v_max - v : v_max] = placeholder
        ids[row, v_max:] = torch.tensor([ranges.qwen_start + i for i in range(tail)])
        mask[row, v_max - v :] = 1
    total = sum(visual_counts)
    deepstack = None
    if levels is not None:
        deepstack = tuple(torch.randn(total, _D_MODEL) for _ in range(levels))
    return TeacherForcedBatch(
        visual_features=features,
        composite_input_ids=ids,
        composite_attention_mask=mask,
        image_grid_thw=torch.tensor([[1, v, 1] for v in visual_counts]),
        visual_valid_lengths=torch.tensor(visual_counts),
        deepstack_visual_embeds=deepstack,
    )


def _slice_rows(batch, row, visual_counts):
    start = sum(visual_counts[:row])
    v = visual_counts[row]
    return TeacherForcedBatch(
        visual_features=batch.visual_features[row : row + 1, :v],
        composite_input_ids=batch.composite_input_ids[row : row + 1, -(v + 3) :],
        composite_attention_mask=batch.composite_attention_mask[row : row + 1, -(v + 3) :],
        image_grid_thw=batch.image_grid_thw[row : row + 1],
        visual_valid_lengths=torch.tensor([v]),
        deepstack_visual_embeds=tuple(
            level[start : start + v] for level in batch.deepstack_visual_embeds
        ),
    )


class TestModelDeepStack:
    def test_default_model_is_unchanged_by_the_new_parameters(self):
        """`deepstack=False` constructs the exact v15b model: same state_dict
        keys and bit-identical weights for the same seed."""
        a, _ = _stub_model(deepstack=False)
        candidate = build_stub_qwen_candidate(
            visual_hidden_size=_VISUAL_DIM, hidden_size=_D_MODEL, vocab_size=_VOCAB, seed=0
        )
        torch.manual_seed(1)
        b = QwenDenseCandidateModel(
            decode=candidate.decode,
            inject_visual=candidate.inject_visual,
            visual_dim=_D_MODEL,
            d_model=_D_MODEL,
            ranges=cv.packed_ranges(_VOCAB),
            qwen_embedding_weight=candidate.embed_tokens.weight,
            qwen_lm_head_weight=candidate.lm_head_weight,
        )
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb)
        assert all(torch.equal(sa[k], sb[k]) for k in sa)

    def test_zero_levels_equal_the_no_deepstack_hidden_state(self):
        with_ds, candidate = _stub_model(deepstack=True)
        without, _ = _stub_model(deepstack=False)
        batch = _batch(candidate, [4], levels=2)
        zero = TeacherForcedBatch(
            **{
                **batch.__dict__,
                "deepstack_visual_embeds": tuple(
                    torch.zeros_like(level) for level in batch.deepstack_visual_embeds
                ),
            }
        )
        plain = TeacherForcedBatch(**{**batch.__dict__, "deepstack_visual_embeds": None})
        with torch.no_grad():
            a, _ = with_ds.encode_hidden(zero)
            b, _ = without.encode_hidden(plain)
        torch.testing.assert_close(a, b)

    def test_level_zero_lands_exactly_on_the_placeholder_positions(self):
        """Capture the first stub layer's output with and without levels:
        the difference must equal level 0 at the merged placeholder rows
        (after the 4 document-context positions) and be zero elsewhere."""
        model, candidate = _stub_model(deepstack=True, levels=1)
        batch = _batch(candidate, [3], levels=1)
        captured = {}

        from unflatten.model import candidate_loader

        original = candidate_loader._StubLanguageModel._forward_deepstack

        def spy(self, **kwargs):
            captured["mask"] = kwargs["visual_pos_masks"].clone()
            captured["levels"] = kwargs["deepstack_visual_embeds"]
            return original(self, **kwargs)

        candidate_loader._StubLanguageModel._forward_deepstack = spy
        try:
            with torch.no_grad():
                model.encode_hidden(batch)
        finally:
            candidate_loader._StubLanguageModel._forward_deepstack = original
        mask = captured["mask"]
        context_len = model.document_context_encoder.context_tokens
        assert mask.shape == (1, context_len + batch.composite_input_ids.shape[1])
        assert not bool(mask[:, :context_len].any())
        expected = torch.zeros_like(mask)
        expected[:, context_len : context_len + 3] = True
        assert torch.equal(mask, expected)
        assert torch.equal(captured["levels"][0], batch.deepstack_visual_embeds[0])

    def test_padded_batch_equals_each_page_alone(self):
        """Row-major row order across a left-padded batch: page 1's levels
        must reach page 1's placeholders, not page 0's."""
        model, candidate = _stub_model(deepstack=True)
        counts = [2, 4]
        batch = _batch(candidate, counts, levels=2)
        with torch.no_grad():
            together, prefix = model.encode_hidden(batch)
            for row in range(2):
                alone, _ = model.encode_hidden(_slice_rows(batch, row, counts))
                v = counts[row]
                torch.testing.assert_close(
                    together[row, -(v + 3) :], alone[0, -(v + 3) :], rtol=1e-5, atol=1e-5
                )

    def test_swapping_pages_levels_is_detected(self):
        """Mutation of the row order: pages 0 and 1 of equal size with their
        levels swapped give a different hidden state."""
        model, candidate = _stub_model(deepstack=True)
        counts = [3, 3]
        batch = _batch(candidate, counts, levels=2)
        swapped = TeacherForcedBatch(
            **{
                **batch.__dict__,
                "deepstack_visual_embeds": tuple(
                    torch.cat([level[3:], level[:3]]) for level in batch.deepstack_visual_embeds
                ),
            }
        )
        with torch.no_grad():
            a, _ = model.encode_hidden(batch)
            b, _ = model.encode_hidden(swapped)
        assert not torch.allclose(a, b)

    def test_chunked_prefill_equals_unchunked_with_deepstack(self):
        model, candidate = _stub_model(deepstack=True)
        batch = _batch(candidate, [5], levels=2)
        with torch.no_grad():
            state_full, last_full = model.encode_prefix(batch)
            state_chunk, last_chunk = model.encode_prefix(batch, prefill_chunk_tokens=3)
        torch.testing.assert_close(last_chunk, last_full, rtol=1e-5, atol=1e-5)
        for (kf, vf), (kc, vc) in zip(
            state_full.past_key_values, state_chunk.past_key_values, strict=True
        ):
            torch.testing.assert_close(kc, kf, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(vc, vf, rtol=1e-5, atol=1e-5)

    def test_kv_prefix_matches_full_recompute_with_deepstack(self):
        model, candidate = _stub_model(deepstack=True)
        batch = _batch(candidate, [4], levels=2)
        with torch.no_grad():
            full, _prefix = model.encode_hidden(batch)
            _state, last = model.encode_prefix(batch)
        torch.testing.assert_close(last, full[:, -1, :], rtol=1e-5, atol=1e-5)

    def test_deepstack_model_refuses_a_batch_without_levels(self):
        model, candidate = _stub_model(deepstack=True)
        with pytest.raises(ValueError, match="never runs without them"):
            model.encode_hidden(_batch(candidate, [3]))

    def test_plain_model_refuses_a_batch_with_levels(self):
        model, candidate = _stub_model(deepstack=False)
        with pytest.raises(ValueError, match="never runs with it"):
            model.encode_hidden(_batch(candidate, [3], levels=2))

    def test_plain_model_with_a_level_router_injects_nothing_natively(self):
        """RFC007 pilot arm "router on, native DeepStack off": the router
        reads the levels as query-side memories, the decoder gets no native
        DeepStack keywords -- and without a router the refusal above stands."""
        model, candidate = _stub_model(deepstack=False)
        batch = _batch(candidate, [3], levels=2)
        object.__setattr__(model, "level_router", None)
        with pytest.raises(ValueError, match="never runs with it"):
            model._deepstack_decode_kwargs(batch, 4)
        model.__dict__["level_router"] = object()
        assert model._deepstack_decode_kwargs(batch, 4) == {}

    def test_wrong_row_count_is_refused(self):
        model, candidate = _stub_model(deepstack=True)
        batch = _batch(candidate, [3], levels=2)
        short = TeacherForcedBatch(
            **{
                **batch.__dict__,
                "deepstack_visual_embeds": tuple(
                    level[:2] for level in batch.deepstack_visual_embeds
                ),
            }
        )
        with pytest.raises(ValueError, match="one row per visual placeholder"):
            model.encode_hidden(short)

    def test_deepstack_needs_image_token_id(self):
        candidate = build_stub_qwen_candidate(
            visual_hidden_size=_VISUAL_DIM, hidden_size=_D_MODEL, vocab_size=_VOCAB
        )
        with pytest.raises(ValueError, match="image_token_id"):
            QwenDenseCandidateModel(
                decode=candidate.decode,
                inject_visual=candidate.inject_visual,
                visual_dim=_D_MODEL,
                d_model=_D_MODEL,
                ranges=cv.packed_ranges(_VOCAB),
                qwen_embedding_weight=candidate.embed_tokens.weight,
                qwen_lm_head_weight=candidate.lm_head_weight,
                deepstack=True,
            )


class TestRealTinyModelLevel:
    def test_real_tiny_model_level_injection_matches_manual_reference(self, real_tiny):
        """On the REAL tiny Qwen3-VL text model: the model-level mask (built
        from composite ids + the context prefix) gives the same decoder output
        as calling HF's text model directly with the hand-built mask over the
        same merged embeddings."""
        _hf, candidate = real_tiny
        ranges = cv.packed_ranges(VOCAB)
        torch.manual_seed(2)
        model = QwenDenseCandidateModel(
            decode=candidate.decode,
            inject_visual=candidate.inject_visual,
            visual_dim=TEXT_HIDDEN,
            d_model=TEXT_HIDDEN,
            ranges=ranges,
            qwen_embedding_weight=candidate.embed_tokens.weight,
            qwen_lm_head_weight=candidate.lm_head_weight,
            deepstack=True,
            image_token_id=IMAGE,
        ).eval()
        grid = torch.tensor([GRID])
        with torch.no_grad():
            pooled, levels = candidate.vision_forward_with_deepstack(_pixels(), grid_thw=grid)
        placeholder = cv.pack(cv.QwenRef(native_id=IMAGE), ranges)
        ids = torch.tensor([[placeholder] * N_VISUAL + [ranges.qwen_start + 1] * 3])
        batch = TeacherForcedBatch(
            visual_features=pooled.unsqueeze(0),
            composite_input_ids=ids,
            composite_attention_mask=torch.ones_like(ids),
            image_grid_thw=grid,
            deepstack_visual_embeds=levels,
        )
        with torch.no_grad():
            merged, mask, position_ids, context_len, _d, _n = model._merge_inputs(batch)
            manual_mask = torch.zeros(merged.shape[:2], dtype=torch.bool)
            manual_mask[:, context_len : context_len + N_VISUAL] = True
            reference = _hf.model.language_model(
                inputs_embeds=merged,
                attention_mask=mask,
                position_ids=position_ids,
                visual_pos_masks=manual_mask,
                deepstack_visual_embeds=list(levels),
            ).last_hidden_state
            ours = candidate.decode(
                inputs_embeds=merged,
                attention_mask=mask,
                position_ids=position_ids,
                **model._deepstack_decode_kwargs(batch, context_len),
            ).last_hidden_state
        torch.testing.assert_close(ours, reference)
