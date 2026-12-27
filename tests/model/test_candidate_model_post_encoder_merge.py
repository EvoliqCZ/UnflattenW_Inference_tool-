"""W6-2 gap fix: a MERGING post-encoder compressor works end to end.

`_apply_post_encoder_compressor` sits inside `_merge_inputs`, after
`VisualMemory` -- but `TeacherForcedBatch.composite_input_ids`'s visual
placeholder block is a fixed run built at batch-construction time, one
placeholder per ORIGINAL visual token (`candidate_model.py`'s own module
docstring, assumption 1; `free_running_decode.py`'s placeholder-block
comment). Every existing test exercising `adaptive_v0` used a
`retention_ratio` of 1 for every class specifically to avoid a REAL merge
(see `test_candidate_model_incremental_variant.py`'s own comment on this),
because before `_reconcile_compressed_placeholders` existed a real merge
tripped `inject_visual`'s placeholder-count invariant
(`candidate_loader.py`) with a `ValueError`.

This module forces a real merge (a fixed, weight-independent risk
classification, so it needs no training) and proves:

- `forward()`, `encode_prefix`/`encode_step`, and `decode_free_running`
  (both KV-cache and full-recompute arms) all run to completion with the
  SHRUNK visual token count;
- the composite range actually attended to has exactly the compressed
  token count, not the original one;
- incremental (KV-cache) decode agrees with full recompute, exactly like
  the ratio-1 case already proved, but now over a real merge;
- `AdaptiveVisualMemoryCompressor.expand_alignment` maps every original
  visual token back to exactly one compressed group (RFC004 §15.2), so the
  Node Visual Aligner's grounding stays recoverable through a real merge.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from tests.model.test_candidate_model_incremental_variant import (  # noqa: E402
    _D_MODEL,
    _QWEN_VOCAB_SIZE,
    _VISUAL_DIM,
    _assert_kv_matches_full_recompute,
    _batch,
    _build_model,
    _candidate,
    _placeholder_and_tail,
    _visual_and_grid,
)
from tests.model.test_free_running_decode_kv_cache import (  # noqa: E402
    CAPABILITY_PROFILE_ID,
    _controller,
    _packed_minimal_document,
    _patch_scripted_head,
    _vocabulary,
)
from unflatten.model.candidate_architecture_variant import (  # noqa: E402
    CandidateArchitectureVariant,
    PostEncoderCompressorVariant,
)
from unflatten.model.composite_vocab import packed_ranges  # noqa: E402
from unflatten.model.free_running_decode import DecodeConfig, decode_free_running  # noqa: E402
from unflatten.model.visual_compression.adaptive_v0 import (  # noqa: E402
    RISK_CLASSES,
    AdaptiveVisualMemoryPolicy,
)

_VISUAL_TOKENS = 6
_MERGE_RATIO = 2
#: 6 tokens, forced into one class, merged in contiguous runs of 2 -> 3 groups.
_EXPECTED_COMPRESSED_TOKENS = _VISUAL_TOKENS // _MERGE_RATIO


def _merging_policy() -> AdaptiveVisualMemoryPolicy:
    return AdaptiveVisualMemoryPolicy(
        policy_version="test-merge-v0",
        retention_ratio={
            "protected": 1,
            "high": 1,
            "medium": 1,
            "low": _MERGE_RATIO,
            "uncertain": 1,
        },
    )


def _force_every_token_low_risk(model) -> None:
    """Make `RiskAssignmentHead` classify every visual token as `"low"`
    deterministically, regardless of input -- zeroing the weight makes the
    logits equal to the bias alone, and a single boosted bias entry makes
    `argmax` always pick it. This is what actually forces the merge branch
    (`_group_contiguous_by_ratio`) instead of the step-0 all-"protected"
    identity path."""
    head = model.post_encoder_compressor_module.risk_head
    with torch.no_grad():
        head.proj.weight.zero_()
        head.proj.bias.zero_()
        head.proj.bias[RISK_CLASSES.index("low")] = 10.0


def _merging_variant() -> CandidateArchitectureVariant:
    return CandidateArchitectureVariant(
        post_encoder_compressor=PostEncoderCompressorVariant(
            profile="adaptive_v0", policy=_merging_policy()
        )
    )


class TestForwardWithARealMerge:
    def test_forward_runs_and_attends_the_compressed_token_count(self):
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        model = _build_model(candidate, ranges, variant=_merging_variant())
        _force_every_token_low_risk(model)
        model.eval()
        visual_features, image_grid_thw = _visual_and_grid(visual_tokens=_VISUAL_TOKENS)
        placeholder_ids, tail_ids = _placeholder_and_tail(candidate, ranges, _VISUAL_TOKENS)
        ids = placeholder_ids + tail_ids
        batch = _batch(visual_features, image_grid_thw, ids)
        with torch.inference_mode():
            merged_embeds, merged_attention_mask, _pos, context_len, _rope, n_visual = (
                model._merge_inputs(batch)
            )
            logits = model(batch)
        assert n_visual == _EXPECTED_COMPRESSED_TOKENS
        # The attended composite range is the compressed placeholder run
        # plus the unchanged tail -- strictly shorter than the caller's own
        # `len(ids)`, which was built for the ORIGINAL (uncompressed) count.
        expected_composite_len = _EXPECTED_COMPRESSED_TOKENS + len(tail_ids)
        assert merged_attention_mask.shape[1] - context_len == expected_composite_len
        assert logits.shape[1] == expected_composite_len
        assert merged_embeds.shape[1] == context_len + expected_composite_len


class TestIncrementalDecodeMatchesFullRecomputeWithARealMerge:
    @pytest.mark.parametrize("perturb", [False, True], ids=["fixed_head", "perturbed_dense"])
    def test_prefix_and_steps_match_full_recompute(self, perturb):
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        model = _build_model(candidate, ranges, variant=_merging_variant())
        _force_every_token_low_risk(model)
        if perturb:
            # Move the OTHER trainable modules away from their init so the
            # equivalence is not a degenerate all-zero check -- never the
            # risk head itself, which must stay pinned to the forced
            # classification above or the merge stops happening.
            torch.manual_seed(99)
            with torch.no_grad():
                for param in model.dense_adapter.parameters():
                    param.add_(torch.randn_like(param) * 0.1)
        visual_features, image_grid_thw = _visual_and_grid(visual_tokens=_VISUAL_TOKENS)
        placeholder_ids, tail_ids = _placeholder_and_tail(candidate, ranges, _VISUAL_TOKENS)
        _assert_kv_matches_full_recompute(
            model, visual_features, image_grid_thw, placeholder_ids, tail_ids
        )


class TestFreeRunningDecodeWithARealMerge:
    def _model(self):
        candidate = _candidate()
        vocabulary = _vocabulary()
        model = _build_model(candidate, vocabulary.ranges, variant=_merging_variant())
        _force_every_token_low_risk(model)
        return model, candidate, vocabulary

    def _run(self, *, use_kv_cache: bool, region_decode: bool = False):
        model, candidate, vocabulary = self._model()
        target_tokens = _packed_minimal_document(vocabulary)
        _patch_scripted_head(model, target_tokens, vocabulary.ranges)
        controller = _controller(vocabulary)
        torch.manual_seed(2)
        visual_features = torch.randn(1, _VISUAL_TOKENS, _VISUAL_DIM)
        # region decode checks the page grid: (h//2)*(w//2) must equal the token count
        grid = [1, 2, _VISUAL_TOKENS * 2] if region_decode else [1, 1, _VISUAL_TOKENS]
        image_grid_thw = torch.tensor([grid])
        return (
            decode_free_running(
                model=model,
                controller=controller,
                vocabulary=vocabulary,
                visual_features=visual_features,
                image_grid_thw=image_grid_thw,
                image_token_id=candidate.image_token_id,
                config=DecodeConfig(
                    capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10,
                    region_decode=region_decode,
                ),
                use_kv_cache=use_kv_cache,
            ),
            target_tokens,
        )

    def test_kv_cache_decode_reaches_grammar_complete(self):
        raw, target_tokens = self._run(use_kv_cache=True)
        assert raw.accepted_tokens == tuple(target_tokens)
        assert raw.terminated is True

    def test_kv_cache_and_full_recompute_agree(self):
        cached, target_tokens = self._run(use_kv_cache=True)
        full, _ = self._run(use_kv_cache=False)
        assert cached.terminated is True
        assert full.terminated is True
        assert cached.accepted_tokens == full.accepted_tokens == tuple(target_tokens)


    def test_region_decode_refuses_a_merged_span_on_both_decode_arms(self):
        """The aligner's retained span must be exactly the page grid; after a
        real merge it is shorter, so region decode must refuse loudly on BOTH
        arms. The full-recompute arm used to slice the ORIGINAL token count
        (`visual_features.shape[1]`) out of a compressed sequence -- running
        past the compressed block into BOS/text positions and passing the grid
        check with the wrong hidden states."""
        with pytest.raises(ValueError, match="does not exactly match decoded grid"):
            self._run(use_kv_cache=True, region_decode=True)
        with pytest.raises(ValueError, match="does not exactly match decoded grid"):
            self._run(use_kv_cache=False, region_decode=True)


class TestExpandAlignmentRecoversEveryOriginalToken:
    def test_every_original_token_maps_to_exactly_one_compressed_group(self):
        from unflatten.model.visual_compression.adaptive_v0 import AdaptiveVisualMemoryCompressor
        from unflatten.model.visual_compression.contracts import VisualMemory

        compressor = AdaptiveVisualMemoryCompressor(d_model=_D_MODEL, policy=_merging_policy())
        with torch.no_grad():
            compressor.risk_head.proj.weight.zero_()
            compressor.risk_head.proj.bias.zero_()
            compressor.risk_head.proj.bias[RISK_CLASSES.index("low")] = 10.0

        torch.manual_seed(3)
        memory = VisualMemory(
            tokens=torch.randn(1, _VISUAL_TOKENS, _D_MODEL),
            key_padding_mask=torch.zeros(1, _VISUAL_TOKENS, dtype=torch.bool),
            page_ordinals=torch.tensor([0]),
        )
        compressed = compressor.compress(memory)
        assert compressed.coarse_memory.tokens.shape[1] == _EXPECTED_COMPRESSED_TOKENS
        alignment = compressor.expand_alignment(compressed.retention_map)
        assert alignment.original_token_count == _VISUAL_TOKENS
        assert len(alignment.compressed_index) == _EXPECTED_COMPRESSED_TOKENS
        recovered = sorted(index for group in alignment.original_indices for index in group)
        assert recovered == list(range(_VISUAL_TOKENS))
