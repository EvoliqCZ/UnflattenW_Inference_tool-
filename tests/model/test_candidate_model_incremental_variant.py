"""W6-2: incremental-decode paths honour `CandidateArchitectureVariant`.

`_apply_expert_adapter`'s own docstring used to say the KV-cache-only
inference decode path (`encode_prefix`, `encode_prefix_with_visual_hidden`,
`encode_step`) was intentionally out of scope for the DEC-047 dormant
switch (no production caller decodes incrementally through a sparse/
reasoning arm yet). This module proves the routing now added:

- the DEFAULT variant is byte-identical to the pre-change formula (a direct
  `self.dense_adapter(hidden)` call on the same `_merge_inputs`/`_decode`
  output) -- a pin captured from the exact pre-change source, not a
  reconstruction;
- a non-default variant (sparse, sparse+reasoning, post-encoder
  adaptive_v0) makes incremental decode (prefix + steps, with and without
  chunked prefill) agree EXACTLY with the full-sequence `encode_hidden`
  reference, at step 0 and after a random perturbation of the new
  modules' own weights (so the equivalence is not trivially zero-init);
- `free_running_decode.decode_free_running` still runs, unchanged, through
  a sparse-variant model.

Every assertion here runs on `candidate_loader.build_stub_qwen_candidate`
(fast, offline, deterministic, CPU-only) -- no gradient runs, matching
DEC-047 condition 5.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from tests.model.reasoning.conftest import FixtureReasoningModule  # noqa: E402
from unflatten.model.candidate_architecture_variant import (  # noqa: E402
    CandidateArchitectureVariant,
    ExpertAdapterVariant,
    PostEncoderCompressorVariant,
    ReasoningVariant,
)
from unflatten.model.candidate_loader import build_stub_qwen_candidate  # noqa: E402
from unflatten.model.candidate_model import (  # noqa: E402
    QwenDenseCandidateModel,
    TeacherForcedBatch,
)
from unflatten.model.composite_vocab import packed_ranges  # noqa: E402
from unflatten.model.reasoning import registry as reasoning_registry  # noqa: E402
from unflatten.model.sparse_expert_adapter.manifest import (  # noqa: E402
    ExpertRole,
    SparseExpertAdapterManifest,
)
from unflatten.model.visual_compression.adaptive_v0 import (  # noqa: E402
    AdaptiveVisualMemoryPolicy,
)

_VISUAL_DIM = 6
_D_MODEL = 8
_QWEN_VOCAB_SIZE = 12
_SEED = 0
_SPEC_ID = "reasoning.fixture_family.v0"


@pytest.fixture(autouse=True)
def _clean_reasoning_registry():
    reasoning_registry._unregister_all_for_tests()
    yield
    reasoning_registry._unregister_all_for_tests()


def _candidate():
    return build_stub_qwen_candidate(
        visual_hidden_size=_VISUAL_DIM,
        hidden_size=_D_MODEL,
        vocab_size=_QWEN_VOCAB_SIZE,
        seed=_SEED,
    )


def _build_model(candidate, ranges, variant=None):
    torch.manual_seed(_SEED + 1)
    return QwenDenseCandidateModel(
        decode=candidate.decode,
        inject_visual=candidate.inject_visual,
        visual_dim=_VISUAL_DIM,
        d_model=_D_MODEL,
        ranges=ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
        variant=variant,
    )


def _sparse_manifest(**overrides) -> SparseExpertAdapterManifest:
    kwargs = dict(
        d_model=_D_MODEL,
        hidden_multiplier=4,
        layers=1,
        dropout=0.0,
        top_k=1,
        alpha_shared=1.0,
        specialist_roles=(ExpertRole("e0", "table_grid"),),
        insertion_point="node_level_bank",
    )
    kwargs.update(overrides)
    return SparseExpertAdapterManifest(**kwargs)


def _visual_and_grid(visual_tokens=4):
    torch.manual_seed(7)
    visual_features = torch.randn(1, visual_tokens, _VISUAL_DIM)
    image_grid_thw = torch.tensor([[1, 1, visual_tokens]])
    return visual_features, image_grid_thw


def _placeholder_and_tail(candidate, ranges, visual_tokens):
    """A fixed visual-placeholder block, then three ordinary (non-placeholder)
    packed qwen ids to extend the sequence one token at a time -- mirrors
    `free_running_decode.py`'s own placeholder-block-then-accepted-tokens
    shape, without needing a full grammar/vocabulary fixture."""
    placeholder_id = ranges.qwen_start + candidate.image_token_id
    placeholder_ids = [placeholder_id] * visual_tokens
    tail_ids = [ranges.qwen_start + i for i in range(3) if i != candidate.image_token_id]
    return placeholder_ids, tail_ids


def _batch(visual_features, image_grid_thw, ids):
    return TeacherForcedBatch(
        visual_features=visual_features,
        composite_input_ids=torch.tensor([ids], dtype=torch.long),
        composite_attention_mask=torch.ones(1, len(ids), dtype=torch.long),
        image_grid_thw=image_grid_thw,
    )


def _kv_hidden_states(
    model, visual_features, image_grid_thw, placeholder_ids, tail_ids, *, prefill_chunk_tokens=None
):
    prefix_batch = _batch(visual_features, image_grid_thw, placeholder_ids)
    kwargs = {} if prefill_chunk_tokens is None else {"prefill_chunk_tokens": prefill_chunk_tokens}
    with torch.inference_mode():
        state, hidden = model.encode_prefix(prefix_batch, **kwargs)
        hidden_states = [hidden]
        for token in tail_ids:
            state, hidden = model.encode_step(state, token)
            hidden_states.append(hidden)
    return hidden_states


def _full_recompute_hidden_states(
    model, visual_features, image_grid_thw, placeholder_ids, tail_ids
):
    hidden_states = []
    with torch.inference_mode():
        for i in range(len(tail_ids) + 1):
            batch = _batch(visual_features, image_grid_thw, placeholder_ids + tail_ids[:i])
            hidden, _prefix_len = model.encode_hidden(batch)
            hidden_states.append(hidden[:, -1, :])
    return hidden_states


def _assert_kv_matches_full_recompute(
    model, visual_features, image_grid_thw, placeholder_ids, tail_ids, **kv_kwargs
):
    """`encode_prefix`/`encode_step`'s manual per-layer cached attention and
    `encode_hidden`'s batched non-cache `_StubLanguageModel` branch are two
    different code paths for the same math -- not bit-identical
    (measured: ~1e-7 max abs diff in float32, matching `test_free_running_
    decode_kv_cache.py::test_decode_anchors_equal_the_training_hidden_
    state`'s own `atol=1e-5` convention for this exact comparison), so this
    checks `allclose`, not `torch.equal`."""
    model.eval()
    kv = _kv_hidden_states(
        model, visual_features, image_grid_thw, placeholder_ids, tail_ids, **kv_kwargs
    )
    full = _full_recompute_hidden_states(
        model, visual_features, image_grid_thw, placeholder_ids, tail_ids
    )
    assert len(kv) == len(full)
    for step, (kv_hidden, full_hidden) in enumerate(zip(kv, full, strict=True)):
        assert torch.allclose(kv_hidden, full_hidden, atol=1e-5, rtol=1e-5), (
            f"step {step} diverged: max abs diff "
            f"{(kv_hidden - full_hidden).abs().max().item()}"
        )


def _perturb(module: torch.nn.Module, *, scale: float = 0.1, seed: int = 99) -> None:
    """Move every parameter of `module` away from its (possibly zero) init,
    so an equivalence proof over it is not trivially checking a no-op."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for param in module.parameters():
            param.add_(torch.randn_like(param) * scale)


class TestDefaultVariantIncrementalDecodePin:
    def test_encode_prefix_and_encode_step_match_the_pre_variant_formula(self):
        """Pinned against the exact pre-change source (the literal lines
        `encode_prefix`/`encode_step` used before this change routed them
        through `_apply_expert_adapter`): `self.dense_adapter(hidden)` on
        the same `_merge_inputs`/`_decode` output, recomputed independently
        here rather than via `_apply_expert_adapter` at all."""
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        model = _build_model(candidate, ranges, variant=None)
        model.eval()
        visual_features, image_grid_thw = _visual_and_grid()
        placeholder_ids, tail_ids = _placeholder_and_tail(
            candidate, ranges, visual_features.shape[1]
        )
        trainable_dtype = model.dense_adapter.layers[0].norm.weight.dtype

        prefix_batch = _batch(visual_features, image_grid_thw, placeholder_ids)
        with torch.inference_mode():
            (
                merged_embeds,
                merged_attention_mask,
                position_ids,
                _context_len,
                _rope_deltas,
                _n_visual,
            ) = model._merge_inputs(prefix_batch)
            decoded = model._decode(
                inputs_embeds=merged_embeds,
                attention_mask=merged_attention_mask,
                position_ids=position_ids,
                use_cache=True,
            )
            expected_prefix_hidden = model.dense_adapter(
                decoded.last_hidden_state[:, -1:, :].to(trainable_dtype)
            )[:, 0, :]
            state, actual_prefix_hidden = model.encode_prefix(prefix_batch)
        assert torch.equal(expected_prefix_hidden, actual_prefix_hidden)

        with torch.inference_mode():
            for token in tail_ids:
                step_embeds = model.composite_head.embed_packed(
                    torch.tensor([[token]], dtype=torch.long)
                )
                step_attention_mask = torch.ones(
                    1, state.context_len + state.composite_len + 1, dtype=torch.long
                )
                step_decoded = model._decode(
                    inputs_embeds=step_embeds,
                    attention_mask=step_attention_mask,
                    position_ids=None,
                    past_key_values=state.past_key_values,
                    use_cache=True,
                )
                expected_step_hidden = model.dense_adapter(
                    step_decoded.last_hidden_state.to(trainable_dtype)
                )[:, 0, :]
                state, actual_step_hidden = model.encode_step(state, token)
                assert torch.equal(expected_step_hidden, actual_step_hidden)


class TestSparseVariantIncrementalDecodeMatchesFullRecompute:
    def _sparse_model(self, candidate, ranges, *, perturb: bool):
        model = _build_model(
            candidate,
            ranges,
            variant=CandidateArchitectureVariant(
                expert_adapter=ExpertAdapterVariant(
                    mode="sparse", sparse_manifest=_sparse_manifest()
                )
            ),
        )
        if perturb:
            _perturb(model.sparse_adapter)
        return model

    @pytest.mark.parametrize("perturb", [False, True], ids=["step0", "perturbed"])
    def test_prefix_and_steps_match_full_recompute(self, perturb):
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        model = self._sparse_model(candidate, ranges, perturb=perturb)
        visual_features, image_grid_thw = _visual_and_grid()
        placeholder_ids, tail_ids = _placeholder_and_tail(
            candidate, ranges, visual_features.shape[1]
        )
        _assert_kv_matches_full_recompute(
            model, visual_features, image_grid_thw, placeholder_ids, tail_ids
        )

    @pytest.mark.parametrize("perturb", [False, True], ids=["step0", "perturbed"])
    def test_chunked_prefill_matches_full_recompute(self, perturb):
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        model = self._sparse_model(candidate, ranges, perturb=perturb)
        visual_features, image_grid_thw = _visual_and_grid(visual_tokens=5)
        placeholder_ids, tail_ids = _placeholder_and_tail(
            candidate, ranges, visual_features.shape[1]
        )
        _assert_kv_matches_full_recompute(
            model,
            visual_features,
            image_grid_thw,
            placeholder_ids,
            tail_ids,
            prefill_chunk_tokens=2,
        )


class TestSparseReasoningVariantIncrementalDecodeMatchesFullRecompute:
    def _reasoning_model(self, candidate, ranges, *, perturb: bool):
        reasoning_registry.register(_SPEC_ID, lambda: FixtureReasoningModule(d_model=_D_MODEL))
        model = _build_model(
            candidate,
            ranges,
            variant=CandidateArchitectureVariant(
                expert_adapter=ExpertAdapterVariant(
                    mode="sparse", sparse_manifest=_sparse_manifest()
                ),
                reasoning=ReasoningVariant(enabled=True, spec_id=_SPEC_ID, attach_point="token"),
            ),
        )
        if perturb:
            _perturb(model.sparse_reasoning_adapter)
        return model

    @pytest.mark.parametrize("perturb", [False, True], ids=["step0", "perturbed"])
    def test_prefix_and_steps_match_full_recompute(self, perturb):
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        model = self._reasoning_model(candidate, ranges, perturb=perturb)
        visual_features, image_grid_thw = _visual_and_grid()
        placeholder_ids, tail_ids = _placeholder_and_tail(
            candidate, ranges, visual_features.shape[1]
        )
        _assert_kv_matches_full_recompute(
            model, visual_features, image_grid_thw, placeholder_ids, tail_ids
        )


class TestPostEncoderCompressorVariantIncrementalDecodeMatchesFullRecompute:
    def _adaptive_model(self, candidate, ranges, *, perturb: bool):
        # Every class retains ratio 1: `_group_contiguous_by_ratio` then
        # starts a new group every token regardless of its risk class, so
        # `coarse_memory` is always token-count- and value-identical to the
        # uncompressed memory (matching `visual_features.shape[1]`, which
        # `composite_input_ids`'s placeholder count is built from) -- this
        # keeps the risk head's own weights genuinely non-zero (a real,
        # perturbed `nn.Linear` forward) without hitting the separate,
        # pre-existing `inject_visual` placeholder-count invariant an actual
        # token merge would trip, which is out of this change's scope.
        policy = AdaptiveVisualMemoryPolicy(
            policy_version="test-v0",
            retention_ratio={cls: 1 for cls in ("protected", "high", "medium", "low", "uncertain")},
        )
        model = _build_model(
            candidate,
            ranges,
            variant=CandidateArchitectureVariant(
                post_encoder_compressor=PostEncoderCompressorVariant(
                    profile="adaptive_v0", policy=policy
                )
            ),
        )
        if perturb:
            _perturb(model.post_encoder_compressor_module)
        return model

    @pytest.mark.parametrize("perturb", [False, True], ids=["step0", "perturbed"])
    def test_prefix_and_steps_match_full_recompute(self, perturb):
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        model = self._adaptive_model(candidate, ranges, perturb=perturb)
        visual_features, image_grid_thw = _visual_and_grid()
        placeholder_ids, tail_ids = _placeholder_and_tail(
            candidate, ranges, visual_features.shape[1]
        )
        _assert_kv_matches_full_recompute(
            model, visual_features, image_grid_thw, placeholder_ids, tail_ids
        )


def test_free_running_decode_runs_unchanged_through_a_sparse_variant_model():
    """`decode_free_running` takes the model object -- it must not care
    whether that model carries a variant. Reuses `test_free_running_decode_
    kv_cache.py`'s vocabulary/controller/scripted-head fixtures rather than
    re-building composite-grammar machinery here."""
    from tests.model.test_free_running_decode_kv_cache import (
        CAPABILITY_PROFILE_ID,
        _controller,
        _packed_minimal_document,
        _patch_scripted_head,
        _vocabulary,
    )
    from unflatten.model.free_running_decode import DecodeConfig, decode_free_running

    vocabulary = _vocabulary()
    target_tokens = _packed_minimal_document(vocabulary)
    candidate = _candidate()
    model = _build_model(
        candidate,
        vocabulary.ranges,
        variant=CandidateArchitectureVariant(
            expert_adapter=ExpertAdapterVariant(
                mode="sparse", sparse_manifest=_sparse_manifest()
            )
        ),
    )
    _patch_scripted_head(model, target_tokens, vocabulary.ranges)
    controller = _controller(vocabulary)
    torch.manual_seed(2)
    visual_features = torch.randn(1, 5, _VISUAL_DIM)
    image_grid_thw = torch.tensor([[1, 2, 10]])
    raw = decode_free_running(
        model=model,
        controller=controller,
        vocabulary=vocabulary,
        visual_features=visual_features,
        image_grid_thw=image_grid_thw,
        image_token_id=candidate.image_token_id,
        config=DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10),
    )
    assert raw.accepted_tokens == tuple(target_tokens)
    assert raw.terminated is True
