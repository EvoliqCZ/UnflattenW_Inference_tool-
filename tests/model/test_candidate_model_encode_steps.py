"""RFC004 §37.1/§37.4 (DEC-047, dormant/opt-in): `QwenDenseCandidateModel.
encode_steps` -- appending several tokens to the KV cache in ONE decoder
call, the mechanism block-verified speculative decode needs to ever be
faster than sequential `encode_step` calls.

CPU/fp32 with `candidate_loader.build_stub_qwen_candidate`, the same rig
`test_candidate_model_kv_rollback.py`/`test_candidate_model_prefill_
chunking.py` use, plus `test_candidate_model_architecture_variant.py`'s
`_build_model` helper for the sparse/reasoning variant case."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from tests.model.reasoning.conftest import FixtureReasoningModule  # noqa: E402
from unflatten.model.candidate_architecture_variant import (  # noqa: E402
    CandidateArchitectureVariant,
    ExpertAdapterVariant,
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

_VISUAL_DIM = 6
_D_MODEL = 8
_QWEN_VOCAB_SIZE = 12
_VISUAL_TOKENS = 5
_SEED = 0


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


def _model(candidate, ranges, variant=None):
    torch.manual_seed(_SEED + 1)
    model = QwenDenseCandidateModel(
        decode=candidate.decode,
        inject_visual=candidate.inject_visual,
        visual_dim=_VISUAL_DIM,
        d_model=_D_MODEL,
        ranges=ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
        variant=variant,
    )
    model.eval()
    return model


def _prefix_batch(ranges, candidate) -> TeacherForcedBatch:
    torch.manual_seed(3)
    visual_features = torch.randn(1, _VISUAL_TOKENS, _VISUAL_DIM)
    image_placeholder_id = ranges.qwen_start + candidate.image_token_id
    placeholder = torch.full((1, _VISUAL_TOKENS), image_placeholder_id, dtype=torch.long)
    bos = torch.tensor([[ranges.byte_control_start]])
    composite_input_ids = torch.cat([placeholder, bos], dim=1)
    composite_attention_mask = torch.ones(1, composite_input_ids.shape[1], dtype=torch.long)
    image_grid_thw = torch.tensor([[1, 1, _VISUAL_TOKENS]])
    return TeacherForcedBatch(
        visual_features=visual_features,
        composite_input_ids=composite_input_ids,
        composite_attention_mask=composite_attention_mask,
        image_grid_thw=image_grid_thw,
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


def test_encode_steps_requires_at_least_one_token():
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    model = _model(candidate, ranges)
    batch = _prefix_batch(ranges, candidate)
    with torch.inference_mode():
        state, _ = model.encode_prefix(batch)
        with pytest.raises(ValueError):
            model.encode_steps(state, [])


def test_encode_steps_passes_no_explicit_attention_mask_for_k_greater_than_one():
    """DSpark rehearsal 2026-09-28, §16 (`docs/runs/dspark-rehearsal-
    2026-09-27.md`): PyTorch's SDPA dispatcher only routes to the fast
    flash-decode kernel when `is_causal=True` AND `attn_mask is None`
    (`transformers/integrations/sdpa_attention.py`). `encode_steps`'s own
    mask is always fully valid (single-page decode, no padding ever), so
    passing an explicit all-ones tensor to `self._decode` for k>1 buys
    nothing but forces the ~10x slower memory-efficient attention kernel
    (measured: `_efficient_attention_forward` 504us/call vs `_flash_
    attention_forward`'s `flash_fwd_splitkv_kernel` 48us/call on the real
    v15b bundle at kv~8.7k). `_apply_expert_adapter` still needs a real
    mask tensor (the dormant sparse+reasoning path's typed `Tensor`
    parameter), so only the `self._decode` call itself should see `None`."""
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    model = _model(candidate, ranges)
    batch = _prefix_batch(ranges, candidate)
    original_decode = model._decode
    captured: list[torch.Tensor | None] = []

    def spy(**kwargs):
        captured.append(kwargs.get("attention_mask"))
        return original_decode(**kwargs)

    model._decode = spy
    with torch.inference_mode():
        state, _ = model.encode_prefix(batch)
        model.encode_steps(state, [ranges.byte_control_start + 1, ranges.byte_control_start + 2])

    assert captured[-1] is None


@pytest.mark.parametrize("block", [(1,), (1, 2), (1, 2, 3)])
def test_encode_steps_matches_successive_encode_step(block):
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    tokens = [ranges.byte_control_start + t for t in block]
    model = _model(candidate, ranges)
    batch = _prefix_batch(ranges, candidate)
    with torch.inference_mode():
        state_seq, _ = model.encode_prefix(batch)
        sequential_hidden = []
        for token in tokens:
            state_seq, hidden = model.encode_step(state_seq, token)
            sequential_hidden.append(hidden)

        state_block, _ = model.encode_prefix(batch)
        batched_hidden, new_state = model.encode_steps(state_block, tokens)

    assert new_state.composite_len == state_seq.composite_len
    assert batched_hidden.shape == (1, len(tokens), _D_MODEL)
    for i, expected in enumerate(sequential_hidden):
        assert torch.allclose(expected, batched_hidden[:, i, :], atol=1e-5)


def test_encode_steps_matches_successive_encode_step_for_sparse_reasoning_variant():
    """Same equivalence, over the sparse expert adapter + reasoning attach
    point (DEC-047 dormant wiring, `CandidateArchitectureVariant`) -- proves
    `encode_steps` reuses `_apply_expert_adapter` exactly like `encode_step`
    for every variant, not only the default dense path."""
    reasoning_registry.register(
        "reasoning.fixture_family.v0", lambda: FixtureReasoningModule(d_model=_D_MODEL)
    )
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    tokens = [ranges.byte_control_start + t for t in (1, 2, 3)]
    variant = CandidateArchitectureVariant(
        expert_adapter=ExpertAdapterVariant(mode="sparse", sparse_manifest=_sparse_manifest()),
        reasoning=ReasoningVariant(
            enabled=True, spec_id="reasoning.fixture_family.v0", attach_point="token"
        ),
    )
    model = _model(candidate, ranges, variant=variant)
    batch = _prefix_batch(ranges, candidate)
    with torch.inference_mode():
        state_seq, _ = model.encode_prefix(batch)
        sequential_hidden = []
        for token in tokens:
            state_seq, hidden = model.encode_step(state_seq, token)
            sequential_hidden.append(hidden)

        state_block, _ = model.encode_prefix(batch)
        batched_hidden, new_state = model.encode_steps(state_block, tokens)

    assert new_state.composite_len == state_seq.composite_len
    for i, expected in enumerate(sequential_hidden):
        assert torch.allclose(expected, batched_hidden[:, i, :], atol=1e-5)


@pytest.mark.slow
def test_encode_steps_matches_sequential_and_full_recompute_on_real_backbone_fp32():
    """DSpark rehearsal 2026-09-28 (`docs/runs/dspark-rehearsal-2026-09-27.md`
    §"Oprava 2"): the real Qwen3-VL backbone showed a 1-17% per-position
    relative-norm gap between sequential `encode_step`, batched
    `encode_steps` and full non-incremental `encode_hidden` -- but ONLY
    under bf16 (both `eager` and `sdpa`). This pins the deciding control:
    under fp32 + `eager` (deterministic, no bf16 rounding), all three paths
    must agree near machine precision, proving the gap is bf16 accumulation
    order compounding over 36 layers, not a causal-mask/RoPE/KV-offset bug
    in `encode_steps`. Real backbone, `attn_implementation="eager"` (same
    reference mode `test_gate_12_reference_mode_eager_confirms_correct_
    padding_is_equivalent` already uses), fp32 so no bf16 kernel-choice
    noise can hide a real logic bug OR fake one that is not there."""
    from unflatten.model.candidate_loader import load_qwen_candidate

    visual_tokens = 4
    candidate = load_qwen_candidate(attn_implementation="eager", dtype=torch.float32)
    ranges = packed_ranges(candidate.vocab_size)
    torch.manual_seed(1)
    model = QwenDenseCandidateModel(
        decode=candidate.decode,
        inject_visual=candidate.inject_visual,
        visual_dim=candidate.visual_hidden_size,
        d_model=candidate.hidden_size,
        ranges=ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
    )
    model.eval()

    torch.manual_seed(2)
    visual_features = torch.randn(1, visual_tokens, candidate.visual_hidden_size)
    placeholder_id = ranges.qwen_start + candidate.image_token_id
    composite_input_ids = torch.full((1, visual_tokens), placeholder_id, dtype=torch.long)
    composite_attention_mask = torch.ones(1, visual_tokens, dtype=torch.long)
    image_grid_thw = torch.tensor([[1, 4, 4]])
    batch = TeacherForcedBatch(
        visual_features=visual_features,
        composite_input_ids=composite_input_ids,
        composite_attention_mask=composite_attention_mask,
        image_grid_thw=image_grid_thw,
    )
    tokens = [ranges.byte_control_start + t for t in (1, 2, 3, 4)]

    with torch.inference_mode():
        state_seq, _ = model.encode_prefix(batch)
        sequential_hidden = []
        for token in tokens:
            state_seq, hidden = model.encode_step(state_seq, token)
            sequential_hidden.append(hidden)
        sequential_hidden = torch.stack(sequential_hidden, dim=1)

        state_block, _ = model.encode_prefix(batch)
        batched_hidden, _ = model.encode_steps(state_block, tokens)

        full_input_ids = torch.cat(
            [composite_input_ids, torch.tensor([tokens], dtype=torch.long)], dim=1
        )
        full_batch = TeacherForcedBatch(
            visual_features=visual_features,
            composite_input_ids=full_input_ids,
            composite_attention_mask=torch.ones_like(full_input_ids),
            image_grid_thw=image_grid_thw,
        )
        full_hidden, _ = model.encode_hidden(full_batch)
        full_block_hidden = full_hidden[:, -len(tokens):, :]

    assert torch.allclose(sequential_hidden, batched_hidden, atol=1e-3, rtol=1e-3)
    assert torch.allclose(sequential_hidden, full_block_hidden, atol=1e-3, rtol=1e-3)
    assert torch.allclose(batched_hidden, full_block_hidden, atol=1e-3, rtol=1e-3)


def test_encode_step_unchanged_when_embedding_via_embed_packed_id():
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    model = _model(candidate, ranges)
    batch = _prefix_batch(ranges, candidate)
    token = ranges.byte_control_start + 1
    head = model.composite_head
    with torch.inference_mode():
        state, _ = model.encode_prefix(batch)
        _, new = model.encode_step(state, token)
        orig = head.embed_packed_id
        head.embed_packed_id = lambda i, *, device: head.embed_packed(
            torch.tensor([[i]], dtype=torch.long, device=device)
        )
        try:
            state2, _ = model.encode_prefix(batch)
            _, ref = model.encode_step(state2, token)
        finally:
            head.embed_packed_id = orig
    assert torch.equal(new, ref)
