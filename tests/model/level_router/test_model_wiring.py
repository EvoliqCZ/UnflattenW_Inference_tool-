"""RFC007 variant B wired into `QwenDenseCandidateModel` behind
`CandidateArchitectureVariant.level_router` (DEC-047 dormant).

Stub candidate only (CPU, offline, deterministic); no gradient runs.
"""

from __future__ import annotations

import dataclasses
import hashlib

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import events_vocab  # noqa: E402
from unflatten.model.candidate_architecture_variant import (  # noqa: E402
    CandidateArchitectureVariant,
    CandidateArchitectureVariantError,
    LevelRouterVariant,
    PostEncoderCompressorVariant,
)
from unflatten.model.candidate_loader import build_stub_qwen_candidate  # noqa: E402
from unflatten.model.candidate_model import (  # noqa: E402
    QwenDenseCandidateModel,
    TeacherForcedBatch,
    parameter_group_ids,
)
from unflatten.model.composite_vocab import (  # noqa: E402
    QwenRef,
    StructuralRef,
    pack,
    packed_ranges,
)
from unflatten.model.level_router.module import (  # noqa: E402
    LEVEL_ROUTER_GROUP_ID,
    LevelRouterInputMissing,
)
from unflatten.model.level_router.policy import LEVEL_ROUTER_POLICY_V0_PROPOSED  # noqa: E402
from unflatten.model.visual_compression.adaptive_v0 import (  # noqa: E402
    AdaptiveVisualMemoryPolicy,
)

_VISUAL_DIM = 6
_D_MODEL = 8
_QWEN_VOCAB_SIZE = 12
_SEED = 0
_VISUAL_TOKENS = 3

_POLICY = dataclasses.replace(
    LEVEL_ROUTER_POLICY_V0_PROPOSED, memory_dim=8, num_heads=2, state_embedding_dim=4
)

#: Captured BEFORE `candidate_model.py` learned about the level router
#: (this commit's parent), via `_off_path_digest()` below: sha256 over the
#: default model's forward logits, `encode_prefix` last hidden state and
#: three `encode_step` hidden states on the stub. A pinned literal, never
#: re-derived from the code under test.
_PRE_ROUTER_OFF_PATH_DIGEST = "a8152cda19e7719f5166ed06c5d0d72bdf0eb2453128fe25343dce25cf191e78"


def _candidate():
    return build_stub_qwen_candidate(
        visual_hidden_size=_VISUAL_DIM,
        hidden_size=_D_MODEL,
        vocab_size=_QWEN_VOCAB_SIZE,
        seed=_SEED,
    )


def _build(candidate, ranges, variant=None):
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


def _router_variant(policy=_POLICY):
    return CandidateArchitectureVariant(
        level_router=LevelRouterVariant(enabled=True, policy=policy)
    )


def _s(ranges, name):
    return pack(StructuralRef(events_vocab.TOKEN_IDS[name]), ranges)


def _tail(ranges):
    """Structural + text tokens after the visual block: document, table,
    cell text, body text -- four different grammar states."""
    return [
        _s(ranges, "DOCUMENT_OPEN"),
        _s(ranges, "TABLE_OPEN"),
        _s(ranges, "ROW_OPEN"),
        _s(ranges, "CELL_OPEN"),
        _s(ranges, "PARAGRAPH_OPEN"),
        _s(ranges, "TEXT_BEGIN"),
        pack(QwenRef(1), ranges),
        _s(ranges, "TEXT_END"),
        _s(ranges, "PARAGRAPH_CLOSE"),
        _s(ranges, "CELL_CLOSE"),
        _s(ranges, "ROW_CLOSE"),
        _s(ranges, "TABLE_CLOSE"),
        _s(ranges, "PARAGRAPH_OPEN"),
        _s(ranges, "TEXT_BEGIN"),
        pack(QwenRef(2), ranges),
    ]


def _batch(candidate, ranges, *, with_levels, levels=3):
    torch.manual_seed(7)
    visual_features = torch.randn(1, _VISUAL_TOKENS, _VISUAL_DIM)
    placeholder = ranges.qwen_start + candidate.image_token_id
    ids = [placeholder] * _VISUAL_TOKENS + _tail(ranges)
    kwargs = {}
    if with_levels:
        kwargs["deepstack_visual_embeds"] = tuple(
            torch.randn(_VISUAL_TOKENS, _VISUAL_DIM) for _ in range(levels)
        )
    return TeacherForcedBatch(
        visual_features=visual_features,
        composite_input_ids=torch.tensor([ids]),
        composite_attention_mask=torch.ones(1, len(ids), dtype=torch.long),
        image_grid_thw=torch.tensor([[1, 1, _VISUAL_TOKENS]]),
        **kwargs,
    )


def _prefix_batch(batch):
    return dataclasses.replace(
        batch,
        composite_input_ids=batch.composite_input_ids[:, :_VISUAL_TOKENS],
        composite_attention_mask=batch.composite_attention_mask[:, :_VISUAL_TOKENS],
    )


def _incremental(model, batch, steps):
    """encode_prefix over the visual block, then one encode_step per tail token."""
    state, last = model.encode_prefix(_prefix_batch(batch))
    hiddens = [last]
    for token in batch.composite_input_ids[0, _VISUAL_TOKENS : _VISUAL_TOKENS + steps].tolist():
        state, hidden = model.encode_step(state, token)
        hiddens.append(hidden)
    return state, torch.cat(hiddens, dim=0)


def _off_path_digest():
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    model = _build(candidate, ranges)
    model.eval()
    batch = _batch(candidate, ranges, with_levels=False)
    digest = hashlib.sha256()
    with torch.no_grad():
        digest.update(model(batch).numpy().tobytes())
        _, hiddens = _incremental(model, batch, steps=3)
        digest.update(hiddens.numpy().tobytes())
    return digest.hexdigest()


def _perturb_router(model, seed=11):
    torch.manual_seed(seed)
    with torch.no_grad():
        for param in model.level_router.parameters():
            param.add_(0.5 * torch.randn_like(param))


# --- off path -------------------------------------------------------------------


def test_default_model_has_no_router_and_no_router_keys():
    candidate = _candidate()
    model = _build(candidate, packed_ranges(_QWEN_VOCAB_SIZE))
    assert model.level_router is None
    assert not any(key.startswith("level_router.") for key in model.state_dict())


# --- step 0 == dense ---------------------------------------------------------------


def _without_levels(batch):
    import dataclasses

    return dataclasses.replace(batch, deepstack_visual_embeds=None)


def test_step0_router_model_equals_dense_model_exactly():
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    dense = _build(candidate, ranges)
    routed = _build(candidate, ranges, _router_variant())
    dense.eval()
    routed.eval()
    batch = _batch(candidate, ranges, with_levels=True)
    # The dense (v15b-shaped) model never takes DeepStack levels (DEC-056
    # point 2 refuses them); the router model reads them as memories.
    plain = _without_levels(batch)
    with torch.no_grad():
        assert torch.equal(dense(plain), routed(batch))
        assert torch.equal(_incremental(dense, plain, 5)[1], _incremental(routed, batch, 5)[1])


def test_router_model_shares_every_dense_weight_and_rng_draw():
    """Built LAST, so every earlier module draws the same RNG stream and a
    dense checkpoint's keys are a strict subset of the routed model's."""
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    dense = _build(candidate, ranges).state_dict()
    routed = _build(candidate, ranges, _router_variant()).state_dict()
    extra = set(routed) - set(dense)
    assert extra and all(key.startswith("level_router.") for key in extra)
    for key, tensor in dense.items():
        assert torch.equal(tensor, routed[key]), key


# --- after training moves the router: full pass == incremental decode ----------------


def test_trained_router_changes_output_and_incremental_matches_full_pass():
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    dense = _build(candidate, ranges)
    routed = _build(candidate, ranges, _router_variant())
    _perturb_router(routed)
    dense.eval()
    routed.eval()
    batch = _batch(candidate, ranges, with_levels=True)
    steps = len(_tail(ranges))
    with torch.no_grad():
        full, prefix_len = routed.encode_hidden(batch)
        _, incremental = _incremental(routed, batch, steps)
        dense_full, _ = dense.encode_hidden(_without_levels(batch))
    # positions: last visual placeholder, then one per tail token
    reference = full[0, prefix_len + _VISUAL_TOKENS - 1 :]
    assert torch.allclose(reference, incremental, atol=1e-5)
    assert not torch.allclose(full, dense_full)


def test_encode_steps_and_prefix_with_visual_hidden_match_encode_hidden():
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    routed = _build(candidate, ranges, _router_variant())
    _perturb_router(routed)
    routed.eval()
    batch = _batch(candidate, ranges, with_levels=True)
    tail = batch.composite_input_ids[0, _VISUAL_TOKENS:].tolist()
    with torch.no_grad():
        full, prefix_len = routed.encode_hidden(batch)
        state, last, visual_hidden = routed.encode_prefix_with_visual_hidden(_prefix_batch(batch))
        block, _ = routed.encode_steps(state, tail[:4])
    assert torch.allclose(last[0], full[0, prefix_len + _VISUAL_TOKENS - 1], atol=1e-5)
    assert torch.allclose(
        visual_hidden[0], full[0, prefix_len : prefix_len + _VISUAL_TOKENS], atol=1e-5
    )
    assert torch.allclose(
        block[0], full[0, prefix_len + _VISUAL_TOKENS : prefix_len + _VISUAL_TOKENS + 4], atol=1e-5
    )


def test_crop_rolls_the_grammar_trace_back_with_the_kv_cache():
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    routed = _build(candidate, ranges, _router_variant())
    _perturb_router(routed)
    routed.eval()
    batch = _batch(candidate, ranges, with_levels=True)
    tail = batch.composite_input_ids[0, _VISUAL_TOKENS:].tolist()
    with torch.no_grad():
        state, _ = routed.encode_prefix(_prefix_batch(batch))
        for token in tail[:3]:
            state, _ = routed.encode_step(state, token)
        snapshot = state.snapshot()
        branch = state
        for token in tail[3:6]:
            branch, _ = routed.encode_step(branch, token)
        rolled = branch.rollback_to(snapshot)
        assert rolled.level_router_trace.length == rolled.composite_len
        _, via_rollback = routed.encode_step(rolled, tail[3])
        # fresh reference: prefix + the same 4 tokens with no detour
        fresh, _ = routed.encode_prefix(_prefix_batch(batch))
        for token in tail[:3]:
            fresh, _ = routed.encode_step(fresh, token)
        _, reference = routed.encode_step(fresh, tail[3])
    assert torch.allclose(via_rollback, reference, atol=1e-5)


def test_grammar_state_actually_reaches_the_router():
    """Mutation guard: the same hidden state under two grammar states must
    give different level weights once the router is off its init."""
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    routed = _build(candidate, ranges, _router_variant())
    _perturb_router(routed)
    router = routed.level_router
    memory = router.build_memory(
        (torch.randn(1, 3, _VISUAL_DIM),) * 4, torch.zeros(1, 3, dtype=torch.bool)
    )
    hidden = torch.randn(1, 1, _D_MODEL).expand(1, 2, -1)
    out = router(hidden, torch.tensor([[1, 9]]), memory)
    assert not torch.allclose(out.level_weights[0, 0], out.level_weights[0, 1])


# --- refusals -----------------------------------------------------------------------


def test_router_model_refuses_a_batch_without_levels():
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    routed = _build(candidate, ranges, _router_variant())
    with pytest.raises(LevelRouterInputMissing, match="deepstack_visual_embeds"):
        routed(_batch(candidate, ranges, with_levels=False))


def test_router_with_merging_post_encoder_compressor_is_refused():
    policy = AdaptiveVisualMemoryPolicy(
        policy_version="test-v0",
        retention_ratio={"protected": 1, "high": 2, "medium": 2, "low": 2, "uncertain": 2},
    )
    with pytest.raises(CandidateArchitectureVariantError, match="post_encoder_compressor"):
        CandidateArchitectureVariant(
            level_router=LevelRouterVariant(enabled=True, policy=_POLICY),
            post_encoder_compressor=PostEncoderCompressorVariant(
                profile="adaptive_v0", policy=policy
            ),
        )


def test_level_router_variant_field_validation():
    with pytest.raises(CandidateArchitectureVariantError, match="policy"):
        LevelRouterVariant(enabled=True)
    with pytest.raises(CandidateArchitectureVariantError, match="policy"):
        LevelRouterVariant(enabled=False, policy=_POLICY)


def test_router_parameters_map_to_their_own_unregistered_group():
    candidate = _candidate()
    routed = _build(candidate, packed_ranges(_QWEN_VOCAB_SIZE), _router_variant())
    groups = parameter_group_ids(routed)
    router_names = [
        name for name, _ in routed.named_parameters() if name.startswith("level_router.")
    ]
    assert router_names
    assert {groups[name] for name in router_names} == {LEVEL_ROUTER_GROUP_ID}
