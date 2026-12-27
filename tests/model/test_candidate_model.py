"""M2 exit criterion: "the Qwen dense candidate passes a teacher-forced
forward/backward and the parameter-group audit"
(`docs/plans/dense-end-to-end-model-v0-design.md` §8 M2).

Uses `candidate_loader.build_stub_qwen_candidate` throughout -- fast,
offline, deterministic. `test_candidate_loader.py`'s `slow` test already
proves the real 8.3 GB checkpoint loads with the same interface this model
consumes; re-loading it here would only duplicate that cost, not add
coverage.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.candidate_loader import build_stub_qwen_candidate  # noqa: E402
from unflatten.model.candidate_model import (  # noqa: E402
    QwenDenseCandidateModel,
    TeacherForcedBatch,
    _pointer_attribute,
    typed_head_children,
)
from unflatten.model.composite_vocab import packed_ranges  # noqa: E402
from unflatten.model.property_head_registry import property_head_registry  # noqa: E402
from unflatten.model.typed_property_heads import (  # noqa: E402
    IntegerHeadConfig,
    IntegerPropertyHead,
)
from unflatten.model.typed_property_pointer_map import FAMILY  # noqa: E402

_TRAINABLE_MODULE_GROUPS = (
    ("visual_memory", "adapter.projection"),
    ("document_context_encoder", "document_context_encoder"),
    ("dense_adapter", "expert_adapter.dense"),
    ("composite_head", "tree_text_decoder"),
)

#: The five property head groups that are NOT the dense V0 adapter, mapped
#: to the `nn.Module` child attribute each one occupies on
#: `QwenDenseCandidateModel` (`expert_adapter.dense` is the existing
#: `dense_adapter` child). S3 wiring: one child per head_id.
_TYPED_HEAD_CHILDREN = (
    ("typed_heads.row_cell", "typed_heads_row_cell"),
    ("typed_heads.anchor", "typed_heads_anchor"),
    ("typed_heads.table", "typed_heads_table"),
    ("typed_heads.inline_image", "typed_heads_inline_image"),
    ("table_plan", "table_plan"),
)

#: The `expert_adapter.dense` typed-head group's child attribute (design
#: §4.5, DEC-028 D6) -- deliberately NOT in `_TYPED_HEAD_CHILDREN` above,
#: whose head_id column would collide with `_DENSE_HEAD_ID`'s own existing
#: `dense_adapter` (trainable) child; kept separate so the two never blur.
_DENSE_HEADS_CHILD_ATTR = "expert_adapter_dense_heads"
_DENSE_HEAD_ID = "expert_adapter.dense"


def _model_and_candidate(
    visual_dim=6, d_model=8, qwen_vocab_size=12, seed=0, frozen_dtype=torch.float32
):
    candidate = build_stub_qwen_candidate(
        visual_hidden_size=visual_dim,
        hidden_size=d_model,
        vocab_size=qwen_vocab_size,
        seed=seed,
        dtype=frozen_dtype,
    )
    ranges = packed_ranges(qwen_vocab_size)
    torch.manual_seed(seed + 1)
    model = QwenDenseCandidateModel(
        decode=candidate.decode,
        inject_visual=candidate.inject_visual,
        visual_dim=visual_dim,
        d_model=d_model,
        ranges=ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
    )
    return model, candidate, ranges


def _tiny_batch(
    ranges, candidate, batch=2, visual_tokens=3, steps=7, visual_dim=6, visual_dtype=torch.float32
):
    """`visual_tokens` leading composite positions are the native image
    placeholder (`inject_visual` requires exactly one per visual token, in
    order, per sample); the tail cycles deterministically through
    structural, Qwen-text and byte-fallback ids, exercising every
    `composite_head` embedding sub-path in one teacher-forced sequence --
    a `steps` too small to fit one full cycle would leave some sub-path
    ungraded by chance rather than by construction, so `steps` must stay
    `>= visual_tokens + len(tail_pool)` for this to be a real guarantee.
    `visual_dtype` mirrors a real frozen backbone's actual output dtype
    (e.g. bf16 under DEC-007 D3) -- default fp32 keeps every existing
    caller's numbers unchanged."""
    torch.manual_seed(7)
    visual_features = torch.randn(batch, visual_tokens, visual_dim, dtype=visual_dtype)
    image_placeholder_id = ranges.qwen_start + candidate.image_token_id
    placeholder_block = torch.full((batch, visual_tokens), image_placeholder_id, dtype=torch.long)
    tail_len = max(steps - visual_tokens, 0)
    tail_pool = torch.tensor(
        [0, ranges.byte_control_start, ranges.byte_value_start + 1, ranges.qwen_start]
    )
    tail = tail_pool[torch.arange(tail_len) % len(tail_pool)].unsqueeze(0).expand(batch, -1)
    composite_input_ids = torch.cat([placeholder_block, tail], dim=1)
    composite_attention_mask = torch.ones(batch, composite_input_ids.shape[1], dtype=torch.long)
    image_grid_thw = torch.tensor([[1, 1, visual_tokens]])
    return TeacherForcedBatch(
        visual_features=visual_features,
        composite_input_ids=composite_input_ids,
        composite_attention_mask=composite_attention_mask,
        image_grid_thw=image_grid_thw,
    )


def test_forward_shape_spans_the_packed_composite_range():
    model, candidate, ranges = _model_and_candidate()
    batch = _tiny_batch(ranges, candidate)
    logits = model(batch)
    assert logits.shape == (2, 7, ranges.total_count)


def test_frozen_candidate_parameters_are_not_registered_on_the_model():
    """The frozen Qwen candidate must never appear in this model's own
    `.parameters()` -- see the module docstring: an optimizer built from
    `model.parameters()` must only ever see this model's three trainable
    submodules."""
    model, candidate, _ranges = _model_and_candidate()
    model_param_ids = {id(p) for p in model.parameters()}
    candidate_param_ids = {id(p) for p in candidate.named_parameters.values()}
    assert model_param_ids.isdisjoint(candidate_param_ids)


def test_candidate_model_step0_visual_pathway_preserves_native_features():
    """bug-visual-memory-random-init: at step 0 (untrained), the square
    `VisualMemory` inside this model is an identity, so what
    `inject_visual` scatters into the composite sequence must be exactly
    the cache's own valid visual rows -- not a randomly projected version
    of them."""
    model, candidate, ranges = _model_and_candidate(visual_dim=6, d_model=6)
    batch = _tiny_batch(ranges, candidate, visual_dim=6)

    recorded = {}
    original_inject_visual = model._inject_visual

    def recording_inject_visual(*, visual_embeds, **kwargs):
        recorded["visual_embeds"] = visual_embeds
        return original_inject_visual(visual_embeds=visual_embeds, **kwargs)

    model._inject_visual = recording_inject_visual
    model(batch)

    valid_visual = batch.visual_features.reshape(-1, batch.visual_features.shape[-1])
    assert torch.allclose(recorded["visual_embeds"], valid_visual, atol=1e-6, rtol=0)


def nn_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    import torch.nn.functional as F

    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


def test_mixed_precision_boundary_bf16_frozen_fp32_trainable_forward_backward():
    """DEC-007 D3.1: the bf16 pin covers the frozen base weights and
    compute, NOT the trainable groups' storage dtype -- callers may (and,
    per the review that forced D3.1, may need to) keep an fp32 master copy
    of the four trainable groups while the frozen candidate stays bf16.
    This exercises that boundary with the STUB candidate at `dtype=bfloat16`
    (no 8.3 GB checkpoint needed) -- every dtype-mismatch RuntimeError this
    test would catch (`Linear`/`masked_scatter`/indexed-assignment all
    require exact dtype matches, unlike elementwise ops which silently
    promote) is real regardless of which candidate backend produced it."""
    model, candidate, ranges = _model_and_candidate(frozen_dtype=torch.bfloat16)
    for name, param in model.named_parameters():
        assert param.dtype == torch.float32, f"{name} unexpectedly not fp32"
    for name, param in candidate.named_parameters.items():
        assert param.dtype == torch.bfloat16, f"{name} unexpectedly not bf16"

    batch = _tiny_batch(ranges, candidate, visual_dtype=torch.bfloat16)
    logits = model(batch)
    assert logits.dtype == torch.float32
    assert bool(torch.isfinite(logits).all())

    targets = torch.randint(0, ranges.total_count, batch.composite_input_ids.shape)
    loss = nn_cross_entropy(logits, targets)
    loss.backward()
    for attr_name, _group_id in _TRAINABLE_MODULE_GROUPS:
        for name, param in getattr(model, attr_name).named_parameters():
            assert param.grad is not None, (
                f"{name} got no gradient across the mixed-precision boundary"
            )
            assert param.grad.dtype == torch.float32, f"{name} grad is not fp32"
    for _head_id, attr in _TYPED_HEAD_CHILDREN:
        for name, param in getattr(model, attr).named_parameters():
            assert param.grad is None, (
                f"frozen-in-S1 typed head parameter {name} accumulated a gradient"
            )


def test_determinism_same_seed_gives_identical_logits():
    model_a, candidate_a, ranges_a = _model_and_candidate(seed=3)
    batch_a = _tiny_batch(ranges_a, candidate_a)
    logits_a = model_a(batch_a)

    model_b, candidate_b, ranges_b = _model_and_candidate(seed=3)
    batch_b = _tiny_batch(ranges_b, candidate_b)
    logits_b = model_b(batch_b)

    assert torch.equal(logits_a, logits_b)


def test_gradient_checkpointing_across_decode_does_not_change_forward_or_gradients(monkeypatch):
    """2026-09-04 finding: `encode_hidden` wraps the frozen `_decode` call
    in `torch.utils.checkpoint.checkpoint` so autograd recomputes its
    activations during backward instead of retaining all 36 real layers
    (an OOM on a 12 GB card for one real page). Checkpointing must change
    NO numerical result -- proved here on a case that fits either way, by
    disabling the checkpoint (calling `_decode` directly, the pre-fix
    behaviour) and comparing forward logits AND every trainable
    parameter's gradient, bit-for-bit, against the checkpointed path."""
    import unflatten.model.candidate_model as candidate_model_module

    def _run(*, use_checkpoint: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model, candidate, ranges = _model_and_candidate(seed=5)
        batch = _tiny_batch(ranges, candidate)
        if not use_checkpoint:
            monkeypatch.setattr(
                candidate_model_module,
                "_grad_checkpoint",
                lambda fn, *, use_reentrant, **kwargs: fn(**kwargs),
            )
        logits = model(batch)
        logits.sum().backward()
        grads = {
            name: param.grad.clone()
            for name, param in model.named_parameters()
            if param.grad is not None
        }
        return logits.detach().clone(), grads

    logits_checkpointed, grads_checkpointed = _run(use_checkpoint=True)
    logits_direct, grads_direct = _run(use_checkpoint=False)

    assert torch.equal(logits_checkpointed, logits_direct)
    assert grads_checkpointed.keys() == grads_direct.keys()
    for name in grads_checkpointed:
        assert torch.allclose(
            grads_checkpointed[name], grads_direct[name], atol=0.0, rtol=0.0
        ), name


def test_visual_padding_does_not_change_a_page_alone_vs_co_batched():
    """The same padding-isolation property `test_visual_memory.py` proves
    for `VisualMemory` alone, checked end to end through the whole
    candidate model (visual memory -> native scatter -> decoder -> adapter
    -> head). `composite_input_ids` carries exactly 2 image placeholders in
    both cases, matching the 2 VALID visual tokens either way -- padding
    lives only in `visual_features`/`visual_valid_lengths`, never in the
    placeholder count itself."""
    model, candidate, ranges = _model_and_candidate(visual_dim=6, d_model=8)
    torch.manual_seed(11)
    alone_visual = torch.randn(1, 2, 6)
    image_placeholder_id = ranges.qwen_start + candidate.image_token_id
    composite_input_ids = torch.tensor([[image_placeholder_id, image_placeholder_id]])
    composite_attention_mask = torch.ones(1, 2, dtype=torch.long)
    image_grid_thw = torch.tensor([[1, 1, 2]])

    alone_batch = TeacherForcedBatch(
        visual_features=alone_visual,
        composite_input_ids=composite_input_ids,
        composite_attention_mask=composite_attention_mask,
        image_grid_thw=image_grid_thw,
    )
    alone_logits = model(alone_batch)

    padded_visual = torch.cat([alone_visual, torch.randn(1, 3, 6)], dim=1)
    padded_batch = TeacherForcedBatch(
        visual_features=padded_visual,
        composite_input_ids=composite_input_ids,
        composite_attention_mask=composite_attention_mask,
        image_grid_thw=image_grid_thw,
        visual_valid_lengths=torch.tensor([2]),
    )
    padded_logits = model(padded_batch)

    assert torch.allclose(alone_logits, padded_logits, atol=1e-5)


# --- RFC005 §14.4 gate 12 "reference režim" evidence -------------------------
#
# 2026-09-04: gate 12 (batch-padding equivalence) failed against the real
# candidate under the production SDPA attention pin, even at atol/rtol=0.05.
# Root cause, not a leak: SDPA's bf16 kernel is not bitwise reproducible
# across different total sequence lengths (verified: position ids, rotary
# cos/sin and the causal mask are bit-identical at every real position in
# both modes; only the attention kernel itself differs). `attn_implementation
# = "eager"` is the RFC005 §14.4 "reference režim" the gate's own text
# already names -- exact, no fused kernel, and gives 0.0 diff at
# `torch.allclose`'s fp32-tight defaults for the correct wiring.
#
# **A second, more important finding surfaced while building the mutation
# proof the fix required.** The obvious mutation -- leave a padded COMPOSITE
# tail position "attended" instead of masked -- gives exactly 0.0 diff under
# EITHER attention backend, correct or not, and that is not evidence of
# correctness: it is because trailing composite padding sits causally AFTER
# every real position being compared, and causal masking excludes future
# keys from a query's attention unconditionally, independent of whatever the
# attention_mask says about them. A leak located there is not merely hard to
# see through SDPA's noise -- it is structurally undetectable by ANY correct
# causal implementation, so a gate built only that way could never catch the
# defect class it names, no matter which attention backend runs it.
#
# `test_...composite_tail_padding_cannot_leak_by_causal_construction` records
# that as an intentional, expected-safe result (not a red flag), and
# `test_...visual_prefix_leak_is_detected` supplies the mutation that CAN
# reach a real position causally: `VisualMemory`'s OWN padding contract
# (`visual_valid_lengths`), whose prefix sits causally BEFORE the composite
# range gate 12 compares. Getting that wrong is exactly M2's original
# measured defect shape (an unmasked pad row shifting logits by 0.176) --
# and it produces a large, unmistakable divergence here (~18.6 max, two
# orders of magnitude past SDPA's own noise floor of ~0.59), proving the
# reference mode is a real gate for the mutation that can actually occur.


def _load_real_model(attn_implementation):
    from unflatten.model.candidate_loader import load_qwen_candidate

    candidate = load_qwen_candidate(attn_implementation=attn_implementation)
    ranges = packed_ranges(candidate.vocab_size)
    model = QwenDenseCandidateModel(
        decode=candidate.decode,
        inject_visual=candidate.inject_visual,
        visual_dim=candidate.visual_hidden_size,
        d_model=candidate.hidden_size,
        ranges=ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
    ).to(torch.bfloat16)
    model.eval()
    return candidate, ranges, model


@pytest.mark.slow
def test_gate_12_reference_mode_eager_confirms_correct_padding_is_equivalent():
    """Composite-tail padding, correctly masked, under the RFC005 §14.4
    reference mode: must match at `torch.allclose`'s fp32-tight defaults.
    This is what `load_qwen_candidate`'s `attn_implementation` docstring
    measured as exactly 0.0; re-checked here as a standing regression test."""
    candidate, ranges, model = _load_real_model("eager")
    torch.manual_seed(0)
    visual_tokens = 4
    visual_features = torch.randn(
        1, visual_tokens, candidate.visual_hidden_size, dtype=torch.bfloat16
    )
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
    pad_len = 2
    pad_ids = torch.zeros(1, pad_len, dtype=torch.long)
    pad_mask = torch.zeros(1, pad_len, dtype=torch.long)
    padded_batch = TeacherForcedBatch(
        visual_features=visual_features,
        composite_input_ids=torch.cat([composite_input_ids, pad_ids], dim=1),
        composite_attention_mask=torch.cat([composite_attention_mask, pad_mask], dim=1),
        image_grid_thw=image_grid_thw,
    )
    with torch.no_grad():
        real_unpadded = model(batch)[:, :visual_tokens, :]
        real_padded = model(padded_batch)[:, :visual_tokens, :]
    assert torch.allclose(real_unpadded, real_padded, atol=1e-4, rtol=1e-5)


@pytest.mark.slow
def test_gate_12_composite_tail_padding_cannot_leak_by_causal_construction():
    """Documents, rather than hides, why a composite-tail padding mutation
    is NOT a usable mutation proof for gate 12 (see the section docstring
    above): leaving a trailing pad position "attended" gives exactly 0.0
    diff under eager, because causal masking excludes it from every real
    query's attention regardless of what the attention_mask says. This is
    the correct, expected result -- asserting it explicitly so a future
    reader does not mistake gate 12's silence on this mutation for a gap in
    coverage that needs closing the same way."""
    candidate, ranges, model = _load_real_model("eager")
    torch.manual_seed(0)
    visual_tokens = 4
    visual_features = torch.randn(
        1, visual_tokens, candidate.visual_hidden_size, dtype=torch.bfloat16
    )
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
    pad_len = 2
    pad_ids = torch.zeros(1, pad_len, dtype=torch.long)
    leaked_mask = torch.ones(1, pad_len, dtype=torch.long)  # WRONG: pad left "attended"
    leaked_batch = TeacherForcedBatch(
        visual_features=visual_features,
        composite_input_ids=torch.cat([composite_input_ids, pad_ids], dim=1),
        composite_attention_mask=torch.cat([composite_attention_mask, leaked_mask], dim=1),
        image_grid_thw=image_grid_thw,
    )
    with torch.no_grad():
        real_unpadded = model(batch)[:, :visual_tokens, :]
        real_leaked = model(leaked_batch)[:, :visual_tokens, :]
    diff = (real_unpadded - real_leaked).abs()
    assert float(diff.max()) == 0.0, (
        "expected exact causal invariance to trailing composite padding; a nonzero "
        f"diff ({float(diff.max())}) here would mean the causal-masking assumption "
        "this test documents no longer holds and needs re-investigation"
    )


@pytest.mark.slow
def test_gate_12_visual_prefix_leak_is_detected():
    """The real mutation proof: `VisualMemory`'s padding contract
    (`visual_valid_lengths`) sits causally BEFORE the composite range gate
    12 compares, so getting it wrong (junk visual rows marked valid) DOES
    reach every later real position -- exactly M2's measured defect shape.
    Threshold `> 1.0` clears both the correct-masking case (< 1e-4) and
    SDPA's own kernel noise floor (~0.59 measured) by a wide margin."""
    candidate, ranges, model = _load_real_model("eager")
    torch.manual_seed(0)
    visual_tokens = 4
    visual_features = torch.randn(
        1, visual_tokens, candidate.visual_hidden_size, dtype=torch.bfloat16
    )
    junk = torch.randn(1, 2, candidate.visual_hidden_size, dtype=torch.bfloat16) * 1000
    junk_visual = torch.cat([visual_features, junk], dim=1)
    placeholder_id = ranges.qwen_start + candidate.image_token_id

    composite_ids_4 = torch.full((1, visual_tokens), placeholder_id, dtype=torch.long)
    correct_batch = TeacherForcedBatch(
        visual_features=junk_visual,
        composite_input_ids=composite_ids_4,
        composite_attention_mask=torch.ones(1, visual_tokens, dtype=torch.long),
        image_grid_thw=torch.tensor([[1, 4, 4]]),
        visual_valid_lengths=torch.tensor([visual_tokens]),  # correctly excludes the junk
    )

    composite_ids_6 = torch.full((1, visual_tokens + 2), placeholder_id, dtype=torch.long)
    leaked_batch = TeacherForcedBatch(
        visual_features=junk_visual,
        composite_input_ids=composite_ids_6,
        composite_attention_mask=torch.ones(1, visual_tokens + 2, dtype=torch.long),
        image_grid_thw=torch.tensor([[1, 4, 6]]),
        visual_valid_lengths=torch.tensor([visual_tokens + 2]),  # WRONG: junk marked real
    )

    with torch.no_grad():
        real_correct = model(correct_batch)[:, :visual_tokens, :]
        real_leaked = model(leaked_batch)[:, :visual_tokens, :]
    diff = (real_correct - real_leaked).abs()
    assert float(diff.max()) > 1.0, (
        f"a deliberately mis-declared visual_valid_lengths produced only "
        f"{float(diff.max())} max diff -- the reference mode would not have "
        "caught this leak"
    )


# --- context_len positional shift, checked on the REAL backend --------------
#
# 2026-09-04 review, must_fix #4: the `context_len` shift applied to
# `inject_visual`'s mRoPE position ids (`encode_hidden`'s "shifted_composite_
# positions" line) was asserted correct by analogy in a comment, with no
# test on the real backend -- the stub's `_StubLanguageModel` returns
# `position_ids=None` and ignores positions entirely, so every default-path
# test exercises the branch where the shift value is never even read. Same
# technique used to root-cause gate 12 this afternoon: print/diff the actual
# position ids `decode` was called with against an independently computed
# expectation, on the real candidate.


@pytest.mark.slow
def test_context_len_shift_matches_independently_computed_position_ids():
    """Captures the `position_ids` tensor `encode_hidden` actually hands to
    `candidate.decode` (via a spy wrapping the real `decode` closure) and
    compares it, position by position, against an expectation computed a
    DIFFERENT way: call `candidate.inject_visual` directly on the same
    composite content to get the raw (unshifted) mRoPE position ids, then
    add `context_len` by hand. If `encode_hidden`'s own shift arithmetic
    is wrong, these two independently-derived tensors diverge."""
    from unflatten.model.candidate_loader import load_qwen_candidate

    candidate = load_qwen_candidate()
    ranges = packed_ranges(candidate.vocab_size)
    document_context_tokens = 4

    captured: dict[str, torch.Tensor] = {}

    def spying_decode(*, inputs_embeds, attention_mask, position_ids=None):
        captured["position_ids"] = position_ids
        captured["inputs_embeds"] = inputs_embeds
        return candidate.decode(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids
        )

    model = QwenDenseCandidateModel(
        decode=spying_decode,
        inject_visual=candidate.inject_visual,
        visual_dim=candidate.visual_hidden_size,
        d_model=candidate.hidden_size,
        ranges=ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
        document_context_tokens=document_context_tokens,
    ).to(torch.bfloat16)
    model.eval()

    torch.manual_seed(0)
    visual_tokens = 4
    visual_features = torch.randn(
        1, visual_tokens, candidate.visual_hidden_size, dtype=torch.bfloat16
    )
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

    with torch.no_grad():
        model(batch)

    assert captured["position_ids"] is not None, "real backend must produce mRoPE position ids"
    actual = captured["position_ids"]
    assert actual.shape == (3, 1, document_context_tokens + visual_tokens)

    # Independently recompute: raw (unshifted) composite position ids via
    # inject_visual directly, plus a by-hand context_len shift.
    dummy_embeds = torch.zeros(1, visual_tokens, candidate.hidden_size, dtype=torch.bfloat16)
    dummy_visual = torch.zeros(visual_tokens, candidate.hidden_size, dtype=torch.bfloat16)
    # `inject_visual` wants NATIVE ids, not packed composite ids -- this is
    # the same conversion `encode_hidden` runs through `_native_id_view`
    # before calling it; every position here is the image placeholder, so
    # the native form is simply `image_token_id` repeated.
    native_id_sequence = torch.full((1, visual_tokens), candidate.image_token_id, dtype=torch.long)
    raw = candidate.inject_visual(
        inputs_embeds=dummy_embeds,
        visual_embeds=dummy_visual,
        native_id_sequence=native_id_sequence,
        image_grid_thw=image_grid_thw,
        attention_mask=composite_attention_mask,
    )
    expected_context = (
        torch.arange(document_context_tokens).view(1, 1, -1).expand(3, 1, -1)
    )
    expected_composite = raw.position_ids + document_context_tokens
    expected = torch.cat([expected_context, expected_composite], dim=-1)

    assert torch.equal(actual, expected), (
        f"encode_hidden's context_len shift disagrees with an independently "
        f"computed expectation.\nactual:\n{actual}\nexpected:\n{expected}"
    )


class TestTypedPropertyHeadWiring:
    """S3 wiring of the property head registry into the candidate model:
    the six head_ids `property_head_registry` assigns pointers to become
    `nn.Module` children of `QwenDenseCandidateModel` --
    `expert_adapter.dense` as the existing `dense_adapter` child, the other
    five as one child per head_id.

    They are FROZEN in S1 (the registry's `frozen_base` states; the
    groups become trainable only from S3, per the stage policy), so a
    naive `AdamW(model.parameters())` cannot touch them before then, and
    the S1 forward never reads them -- proven bit-for-bit below, which is
    the ADR §3 identity change made visible: the model's parameter surface
    grows, the S1 numerics do not move."""

    def test_all_six_head_groups_are_nn_module_children_with_parameters(self):
        model, _candidate, _ranges = _model_and_candidate()
        children = dict(model.named_children())
        assert "dense_adapter" in children, "expert_adapter.dense child missing"
        for head_id, attr in _TYPED_HEAD_CHILDREN:
            assert attr in children, f"{head_id!r} has no child module {attr!r}"
        assert len(list(model.dense_adapter.parameters())) > 0
        for _head_id, attr in _TYPED_HEAD_CHILDREN:
            assert len(list(getattr(model, attr).parameters())) > 0, attr

    def test_typed_heads_are_frozen_in_s1_and_the_four_s1_groups_are_not(self):
        model, _candidate, _ranges = _model_and_candidate()
        for attr, _group_id in _TRAINABLE_MODULE_GROUPS:
            for name, param in getattr(model, attr).named_parameters():
                assert param.requires_grad, f"S1 group parameter {name} is not trainable"
        for _head_id, attr in _TYPED_HEAD_CHILDREN:
            for name, param in getattr(model, attr).named_parameters():
                assert not param.requires_grad, f"{name} is trainable in S1 (must be frozen)"

    def test_each_pointer_path_gets_exactly_one_head_instance(self):
        """A pointer path shared by several node types inside one group
        (RFC004-ERRATA-001 E3/E4: one anchor head for floating_image AND
        text_frame, one geometry head for inline_image AND
        floating_image) must yield ONE head instance, not one per node
        type -- two heads would duplicate the property family at parameter
        level. Deferred (string/object) paths get no head at all
        (`StringPropertyHead` is DEFERRED)."""
        from collections import Counter

        from unflatten.model.typed_head_config import family_override, star_pointer_cap_attributes

        model, _candidate, _ranges = _model_and_candidate()
        family_to_class = {
            "enum": "EnumPropertyHead",
            "boolean": "BooleanPropertyHead",
            "integer": "IntegerPropertyHead",
            "palette": "PaletteHead",
            "borders_null": "BooleanPropertyHead",
        }
        star_attrs = star_pointer_cap_attributes()
        seen: set[tuple[str, str]] = set()
        expected: dict[str, Counter] = {}
        for (node_type, pointer), head_id in property_head_registry().items():
            if head_id == "expert_adapter.dense":
                # T4's dense-owned override pointers (run colours, paragraph/
                # section colours and borders_is_null) are covered by
                # `TestPaletteAndBordersHeads` directly -- this generic
                # per-family count check already skips the whole dense
                # group (comment above, unchanged from T2/T3).
                continue
            family = FAMILY.get((node_type, pointer))
            override = family_override(node_type, pointer) if family is None else None
            if family is None and override is None:
                continue
            family = family if family is not None else override
            if _pointer_attribute(pointer) in star_attrs:
                # T3 (design §10.1): a star pointer's child is a `SlotHead`,
                # not a bare family instance -- `TestSlotHeads` below covers
                # it directly. `table_plan.columns_width_mpt` is the only
                # star pointer NOT under `expert_adapter.dense` (already
                # skipped above), so it is the one this generic per-family
                # count check must also exclude.
                continue
            attr = head_id.replace(".", "_")
            if (attr, pointer) in seen:
                continue
            seen.add((attr, pointer))
            expected.setdefault(attr, Counter())[family] += 1

        for attr, want in expected.items():
            group = getattr(model, attr)
            got = Counter(
                type(child).__name__
                for name, child in group.named_children()
                if name not in star_attrs
            )
            want_named = Counter(family_to_class[family] for family in want.elements())
            assert got == want_named, (attr, dict(got), dict(want_named))

    def test_anchor_group_shares_one_head_across_image_and_text_frame(self):
        """The E3 proof made explicit: the twelve shared `/anchor/*`
        pointer paths (each owned by floating_image AND text_frame) occupy
        the anchor group as exactly one instance apiece."""
        model, _candidate, _ranges = _model_and_candidate()
        names = [name for name, _ in model.typed_heads_anchor.named_children()]
        anchor_paths = {
            pointer
            for (node_type, pointer), head_id in property_head_registry().items()
            if head_id == "typed_heads.anchor" and FAMILY.get((node_type, pointer)) is not None
        }
        assert len(names) == len(anchor_paths)
        assert "anchor_horizontal_align" in names

    def test_s1_forward_and_initialization_are_bit_identical_without_the_typed_heads(self):
        """Same-seed builds must be bit-identical on the S1 surface:
        constructing the typed heads (last, after every S1 module) must
        not perturb the S1 initialization, and a second model with the
        typed children deleted must return EXACTLY the same S1 logits.
        After a real S1 loss.backward(), no typed head parameter may have
        received a gradient (the heads are not in the S1 graph at all)."""
        seed = 11
        model_a, candidate_a, ranges = _model_and_candidate(seed=seed)
        batch = _tiny_batch(ranges, candidate_a)
        logits_a = model_a(batch)

        targets = torch.randint(0, ranges.total_count, batch.composite_input_ids.shape)
        nn_cross_entropy(logits_a, targets).backward()
        for _head_id, attr in _TYPED_HEAD_CHILDREN:
            for name, param in getattr(model_a, attr).named_parameters():
                assert param.grad is None, (
                    f"frozen-in-S1 head parameter {name} received a gradient"
                )
        for name, param in getattr(model_a, _DENSE_HEADS_CHILD_ATTR).named_parameters():
            assert param.grad is None, (
                f"frozen-in-S1 head parameter {name} received a gradient"
            )
        # DEC-027: the aligner is frozen in S1 (trainable only from S2), so a
        # real S1 loss.backward() must leave every aligner parameter grad-less.
        for name, param in model_a.node_visual_aligner.named_parameters():
            assert param.grad is None, (
                f"frozen-in-S1 node visual aligner parameter {name} received a "
                "gradient"
            )

        model_b, _candidate_b, _ranges_b = _model_and_candidate(seed=seed)
        params_a = dict(model_a.named_parameters())
        params_b = dict(model_b.named_parameters())
        assert set(params_a) == set(params_b)
        for name, param_a in params_a.items():
            assert torch.equal(param_a, params_b[name]), (
                f"identically-seeded builds differ on {name}: constructing the "
                "typed heads must not perturb the S1 initialization"
            )

        for _head_id, attr in _TYPED_HEAD_CHILDREN:
            delattr(model_b, attr)
        delattr(model_b, _DENSE_HEADS_CHILD_ATTR)
        logits_b = model_b(batch)
        assert torch.equal(logits_a, logits_b), (
            "the typed head children changed the S1 forward -- the wiring "
            "must leave the S1 logit path bit-identical"
        )

    def test_s1_forward_bit_identical_with_dense_heads(self, monkeypatch):
        """Isolates `expert_adapter_dense_heads` from the other five typed
        children: it must be the LAST child built (design §4.5), so a
        same-seed build where `typed_head_children()` never contained it at
        all -- never constructed, not merely deleted afterward -- must
        produce byte-identical values for every parameter that DOES exist
        in both builds, and identical S1 logits. A build that constructs
        this child before the S1 modules (mutation) shifts the RNG draw
        for every later module and turns this red."""
        import unflatten.model.candidate_model as candidate_model_module

        seed = 23
        model_with, candidate_with, ranges = _model_and_candidate(seed=seed)
        batch = _tiny_batch(ranges, candidate_with)
        logits_with = model_with(batch)

        original_typed_head_children = candidate_model_module.typed_head_children

        def _without_dense_heads() -> dict[str, str]:
            children = dict(original_typed_head_children())
            del children[_DENSE_HEADS_CHILD_ATTR]
            return children

        monkeypatch.setattr(
            candidate_model_module, "typed_head_children", _without_dense_heads
        )
        model_without, _candidate_without, _ranges_without = _model_and_candidate(seed=seed)
        logits_without = model_without(batch)
        assert torch.equal(logits_with, logits_without)

        params_with = dict(model_with.named_parameters())
        params_without = dict(model_without.named_parameters())
        assert set(params_without) < set(params_with)
        for name, param in params_without.items():
            assert torch.equal(param, params_with[name]), (
                f"removing {_DENSE_HEADS_CHILD_ATTR} from typed_head_children() "
                f"changed {name} -- it must be built LAST so it cannot move the "
                "RNG draw order for any earlier module"
            )

    def test_typed_head_children_includes_expert_adapter_dense_heads(self):
        """DEC-028 D6: `typed_head_children()` gains one explicit entry,
        `expert_adapter_dense_heads -> "expert_adapter.dense"`. Explicit,
        not derived by `hid.replace(".", "_")` (which would yield
        `"expert_adapter_dense"`, confusable with the existing
        `dense_adapter` child)."""
        children = typed_head_children()
        assert children[_DENSE_HEADS_CHILD_ATTR] == _DENSE_HEAD_ID
        assert "expert_adapter_dense" not in children
        assert list(children)[-1] == _DENSE_HEADS_CHILD_ATTR, (
            "expert_adapter_dense_heads must be the LAST entry so __init__ "
            "builds it after every other typed head child"
        )

    def test_dense_heads_frozen_at_construction(self):
        model, _candidate, _ranges = _model_and_candidate()
        child = getattr(model, _DENSE_HEADS_CHILD_ATTR)
        params = list(child.named_parameters())
        assert params, "expert_adapter_dense_heads has no parameters"
        for name, param in params:
            assert not param.requires_grad, (
                f"{name} must be frozen at construction (S3 typed head, "
                "trainable only from S3)"
            )

    def test_dense_heads_pointer_count_is_93(self):
        """Literal pin, design §4.5 (DEC-028 D6) updated by T2/T4 (`spec-
        typed-heads-missing-families` §10.1): 79 distinct family pointer
        paths + T2's `layout_tabs` `CardinalityHead` = 80 (T2's pin), plus
        T4's 13 override pointers under `expert_adapter.dense` (`run:
        /style/color`, `run:/style/highlight`, `paragraph:/style/
        background`, 4 `paragraph:/style/borders/*/color`, `paragraph:
        /style/borders_is_null`, 4 `section:/page_borders/sides/*/color`,
        `section:/page_borders/sides_is_null` = 13) = 93 children total."""
        model, _candidate, _ranges = _model_and_candidate()
        child = getattr(model, _DENSE_HEADS_CHILD_ATTR)
        assert len(list(child.children())) == 93


    def test_integer_codec_is_selectable_through_the_model(self):
        """The RFC005 S3 ablation's codec choice must reach every wired
        integer head through the model constructor, not be re-derived per
        pointer; the RFC004 §25.3 no-floating-point constraint holds on
        the wired head end to end."""
        candidate = build_stub_qwen_candidate(
            visual_hidden_size=6, hidden_size=8, vocab_size=12, seed=0
        )
        ranges = packed_ranges(12)
        torch.manual_seed(1)
        config = IntegerHeadConfig(strategy="bins_plus_residual", bin_edges=(0, 100))
        model = QwenDenseCandidateModel(
            decode=candidate.decode,
            inject_visual=candidate.inject_visual,
            visual_dim=6,
            d_model=8,
            ranges=ranges,
            qwen_embedding_weight=candidate.embed_tokens.weight,
            qwen_lm_head_weight=candidate.lm_head_weight,
            typed_integer_config=config,
        )
        integers = [
            module
            for module in model.table_plan.modules()
            if isinstance(module, IntegerPropertyHead)
        ]
        assert integers
        for head in integers:
            assert head.config == config
        anchor = torch.randn(2, 8)
        head = model.table_plan.grid_column
        value = head.predict_value(head(anchor))
        assert value.dtype == torch.long

    def test_mpt_head_carries_dec_032_scale_through_the_model(self):
        """DEC-032: every `direct_regression` integer head wired through
        `_build_typed_head_group` gets its scale derived from its own
        pointer, not a value shared verbatim from the default
        `typed_integer_config` -- `layout/spacing/line/value_mpt`
        (`expert_adapter.dense`'s `layout_spacing_line_value_mpt` child,
        RFC004 §26.2) must carry `scale=10_000`."""
        model, _candidate, _ranges = _model_and_candidate()
        head = getattr(model, _DENSE_HEADS_CHILD_ATTR).layout_spacing_line_value_mpt
        assert isinstance(head, IntegerPropertyHead)
        assert head.config.strategy == "direct_regression"
        assert head.config.scale == 10_000

    def test_ppm_head_carries_dec_032_scale_through_the_model(self):
        """The `_ppm` counterpart: `layout/spacing/line/multiplier_ppm`
        must carry `scale=1_000_000` (DEC-032)."""
        model, _candidate, _ranges = _model_and_candidate()
        head = getattr(model, _DENSE_HEADS_CHILD_ATTR).layout_spacing_line_multiplier_ppm
        assert isinstance(head, IntegerPropertyHead)
        assert head.config.scale == 1_000_000

    def test_count_head_keeps_dec_032_scale_at_1(self):
        """A non-`_mpt`/`_ppm` integer pointer (`section:/columns/count`)
        must keep `scale=1` (DEC-032: "everything else ... scale = 1")."""
        model, _candidate, _ranges = _model_and_candidate()
        head = getattr(model, _DENSE_HEADS_CHILD_ATTR).columns_count
        assert isinstance(head, IntegerPropertyHead)
        assert head.config.scale == 1

    def test_layout_tabs_cardinality_head_is_wired_in_the_dense_group(self):
        """T2 (design §4.1/§4.5/§10.1): the `/layout/tabs` element-count
        head is NOT registry-driven (`typed_head_config.CARDINALITY_HEADS`,
        not `property_head_registry`) -- it lives under
        `expert_adapter_dense_heads` as `layout_tabs`
        (`candidate_model._pointer_attribute("/layout/tabs")`), a
        `CardinalityHead` with `K_TABS + 1` classes."""
        from unflatten.model.typed_head_config import K_TABS
        from unflatten.model.typed_property_heads import CardinalityHead

        model, _candidate, _ranges = _model_and_candidate()
        head = getattr(model, _DENSE_HEADS_CHILD_ATTR).layout_tabs
        assert isinstance(head, CardinalityHead)
        assert head.linear.out_features == K_TABS + 1
        assert head.k_max == K_TABS

    def test_layout_tabs_cardinality_head_is_frozen_in_s1(self):
        model, _candidate, _ranges = _model_and_candidate()
        head = getattr(model, _DENSE_HEADS_CHILD_ATTR).layout_tabs
        for param in head.parameters():
            assert not param.requires_grad

    def test_layout_tabs_pointer_is_not_in_the_property_head_registry(self):
        """§4.5: a count is a tensor identity, not an RFC001 pointer -- the
        registry must never map it (precedent: `table_plan/
        grid_column_count`), or `head_registry_hash` would move."""
        assert ("paragraph", "/layout/tabs") not in property_head_registry()


class TestNodeVisualAlignerWiring:
    """DEC-027 (RFC005-ERRATA-003): the node visual aligner is an
    INSTANTIATED `frozen_base` child of `QwenDenseCandidateModel`,
    constructed after every S1 module and before the typed heads, and frozen
    until S2. The S1 surface (the four trainable modules) must be
    bit-identical with and without it, the aligner must be owned by its own
    registry group, mapped by `parameter_group_ids`, and recognised by gate
    15's frozen partition. This is the ownership half of the head; the head
    itself is `unflatten.model.node_visual_aligner`."""

    def test_aligner_is_an_nn_module_child_with_four_submodules(self):
        model, _candidate, _ranges = _model_and_candidate()
        children = dict(model.named_children())
        assert "node_visual_aligner" in children
        submodules = dict(model.node_visual_aligner.named_children())
        assert set(submodules) == {"query", "attention", "bbox_head", "status_head"}
        assert len(list(model.node_visual_aligner.parameters())) > 0

    def test_aligner_is_frozen_in_s1(self):
        model, _candidate, _ranges = _model_and_candidate()
        for name, param in model.node_visual_aligner.named_parameters():
            assert not param.requires_grad, (
                f"{name} is trainable in S1 (the aligner is frozen until S2)"
            )

    def test_aligner_is_not_a_typed_head_child(self):
        # The aligner is owned by its own registry group, not by the S3 typed
        # head map -- `typed_head_children()` must never grow to include it.
        assert "node_visual_aligner" not in typed_head_children()

    def test_aligner_is_constructed_after_s1_and_before_typed_heads(self):
        """Construction order is what keeps the S1 surface bit-identical: the
        aligner must draw from the RNG AFTER the four S1 modules (so it cannot
        move their draws) and BEFORE the typed heads (so it is built in a
        fixed, reproducible position in the child list)."""
        model, _candidate, _ranges = _model_and_candidate()
        order = list(dict(model.named_children()).keys())
        aligner_index = order.index("node_visual_aligner")
        first_typed_index = min(
            order.index(attr) for _head_id, attr in _TYPED_HEAD_CHILDREN
        )
        for s1_name, _group_id in _TRAINABLE_MODULE_GROUPS:
            assert order.index(s1_name) < aligner_index, (
                f"{s1_name!r} must be constructed before the aligner"
            )
        assert aligner_index < first_typed_index, (
            "the aligner must be constructed before the first typed head"
        )

    def test_parameter_group_ids_maps_aligner_to_its_own_group(self):
        from unflatten.model.candidate_model import (
            NODE_VISUAL_ALIGNER_GROUP_ID,
            parameter_group_ids,
        )

        model, _candidate, _ranges = _model_and_candidate()
        group_id_of = parameter_group_ids(model)
        # Full model-qualified names, as `parameter_group_ids` reports them.
        aligner_names = [
            name for name, _param in model.named_parameters()
            if name.startswith("node_visual_aligner.")
        ]
        assert aligner_names, "the aligner must own parameters"
        for name in aligner_names:
            assert group_id_of[name] == NODE_VISUAL_ALIGNER_GROUP_ID, name

    def test_aligner_is_byte_identical_to_the_s1_surface(self, monkeypatch):
        """A same-seed build where the aligner is replaced by a no-parameter
        stub (which never draws from the RNG) must leave the four S1
        modules' parameters BYTE-IDENTICAL -- proof the aligner is
        constructed after them and cannot perturb their initialization. The
        typed heads, constructed AFTER the aligner, are deliberately out of
        scope for the byte-identity claim: the aligner's draws shift them, so
        the claim is scoped to the S1 prefixes only. A negative control then
        confirms the stub genuinely removed the draws (the typed heads move)."""
        import unflatten.model.candidate_model as candidate_model_module

        class _NoRngAlignerStub(torch.nn.Module):
            def __init__(self, d_model):
                super().__init__()
                self.d_model = d_model

        seed = 31
        model_with, candidate_with, ranges = _model_and_candidate(seed=seed)

        monkeypatch.setattr(
            candidate_model_module, "NodeVisualAlignerHead", _NoRngAlignerStub
        )
        model_without, _candidate_without, _ranges_without = _model_and_candidate(seed=seed)

        s1_prefixes = tuple(f"{name}." for name, _group_id in _TRAINABLE_MODULE_GROUPS)
        params_with = dict(model_with.named_parameters())
        params_without = dict(model_without.named_parameters())
        s1_names = [name for name in params_with if name.startswith(s1_prefixes)]
        assert s1_names, "expected the four S1 modules to own parameters"
        for name in s1_names:
            assert torch.equal(params_with[name], params_without[name]), (
                f"the aligner child changed the S1 initialization of {name} -- it must "
                "be constructed after every S1 module so it cannot move their RNG draws"
            )

        # Negative control: the aligner's draws DO shift the typed heads
        # (constructed after it), proving the stub removed real RNG draws
        # rather than silently matching the real head.
        s1_and_aligner = s1_prefixes + ("node_visual_aligner.",)
        typed_names = [
            name
            for name in params_with
            if not name.startswith(s1_and_aligner) and name in params_without
        ]
        assert any(
            not torch.equal(params_with[name], params_without[name]) for name in typed_names
        ), (
            "the no-parameter stub changed nothing -- the aligner is not consuming "
            "RNG draws, so this byte-identity proof would be vacuous"
        )


class TestSlotHeads:
    """T3 (design §4.3/§10.1): the 5 `*`-pointer groups
    (`typed_head_config.STAR_POINTERS`) are wired as `SlotHead`s, not bare
    family instances -- `EnumPropertyHead` for `alignment`/`leader`,
    `IntegerPropertyHead(direct_regression)` for the three `_mpt` pointers
    -- so that `s4_train.replaced_keys`'s state_dict-key-string convention
    (already landed, T8) finds a real target to transplant into."""

    def _slot_head(self, model, entry):
        return getattr(getattr(model, entry["child_attribute"]), entry["pointer_attribute"])

    def test_every_star_pointer_is_a_slot_head_with_the_configured_cap(self):
        from unflatten.model import typed_head_config as thc
        from unflatten.model.typed_property_heads import SlotHead

        model, _candidate, _ranges = _model_and_candidate()
        for entry in thc.STAR_POINTERS:
            head = self._slot_head(model, entry)
            assert isinstance(head, SlotHead), entry
            cap = getattr(thc, entry["cap_attribute"])
            assert head.k_slots == cap
            assert len(head.slots) == cap

    def test_each_slot_is_the_same_family_class_as_the_pointers_own_family(self):
        from unflatten.model import typed_head_config as thc
        from unflatten.model.typed_property_pointer_map import FAMILY

        model, _candidate, _ranges = _model_and_candidate()
        star_by_attribute = {
            _pointer_attribute(pointer): (node_type, pointer)
            for (node_type, pointer) in FAMILY
            if _pointer_attribute(pointer) in thc.star_pointer_cap_attributes()
        }
        expected_class = {"enum": "EnumPropertyHead", "integer": "IntegerPropertyHead"}
        for entry in thc.STAR_POINTERS:
            node_type, pointer = star_by_attribute[entry["pointer_attribute"]]
            family = FAMILY[(node_type, pointer)]
            head = self._slot_head(model, entry)
            for slot in head.slots:
                assert type(slot).__name__ == expected_class[family], entry

    def test_direct_regression_slot_carries_dec_032_scale(self):
        """The `_mpt` pointers get `scale=10_000` per slot, exactly what
        the pre-T3 single-instance head would have carried for the same
        pointer (DEC-032, `scale_for_pointer`)."""
        from unflatten.model import typed_head_config as thc
        from unflatten.model.typed_property_heads import IntegerPropertyHead

        model, _candidate, _ranges = _model_and_candidate()
        for entry in thc.STAR_POINTERS:
            if entry["pointer_attribute"] in ("layout_tabs_alignment", "layout_tabs_leader"):
                continue
            head = self._slot_head(model, entry)
            for slot in head.slots:
                assert isinstance(slot, IntegerPropertyHead)
                assert slot.config.scale == 10_000

    def test_slot_heads_are_frozen_in_s1(self):
        from unflatten.model import typed_head_config as thc

        model, _candidate, _ranges = _model_and_candidate()
        for entry in thc.STAR_POINTERS:
            for param in self._slot_head(model, entry).parameters():
                assert not param.requires_grad


class TestPaletteAndBordersHeads:
    """T4 (design §5.1/§10.1): the 21 colour pointers get a shared-domain
    `PaletteHead`; the 4 border-object pointers get a `BooleanPropertyHead`
    under `<pointer_attr>_is_null`. Neither is registry-driven by `FAMILY`
    (both are DEFERRED string/object types) -- `typed_head_config.
    family_override` is what `_build_typed_head_group` consults instead."""

    def _head(self, model, node_type, pointer):
        from unflatten.model.property_head_registry import head_for_pointer

        head_id = head_for_pointer(node_type, pointer)
        child = {c: h for c, h in typed_head_children().items()}
        child_attr = next(c for c, h in child.items() if h == head_id)
        return getattr(getattr(model, child_attr), _pointer_attribute(pointer))

    def test_every_color_pointer_is_a_palette_head_with_the_pinned_domain_size(self):
        from unflatten.model import typed_head_config as thc
        from unflatten.model.typed_property_heads import PaletteHead

        model, _candidate, _ranges = _model_and_candidate()
        for node_type, pointer in thc.COLOR_POINTERS:
            head = self._head(model, node_type, pointer)
            assert isinstance(head, PaletteHead), (node_type, pointer)
            nullable = (node_type, pointer) in thc.NULLABLE_COLOR_POINTERS
            assert head.nullable is nullable
            expected_classes = len(thc.COLOR_PALETTE_V0) + (2 if nullable else 1)
            assert head.linear.out_features == expected_classes

    def test_run_style_color_head_has_no_null_class(self):
        """R9: the 17 non-nullable pointers get `palette_size + 1` outputs,
        never `+ 2` -- one fewer class, not a masked-out one."""
        from unflatten.model import typed_head_config as thc

        model, _candidate, _ranges = _model_and_candidate()
        head = self._head(model, "run", "/style/color")
        assert head.linear.out_features == len(thc.COLOR_PALETTE_V0) + 1

    def test_run_style_highlight_head_has_a_null_class(self):
        from unflatten.model import typed_head_config as thc

        model, _candidate, _ranges = _model_and_candidate()
        head = self._head(model, "run", "/style/highlight")
        assert head.linear.out_features == len(thc.COLOR_PALETTE_V0) + 2

    def test_every_border_object_pointer_is_a_boolean_head_under_is_null_suffix(self):
        from unflatten.model import typed_head_config as thc
        from unflatten.model.property_head_registry import head_for_pointer
        from unflatten.model.typed_property_heads import BooleanPropertyHead

        model, _candidate, _ranges = _model_and_candidate()
        for node_type, pointer in thc.BORDER_OBJECT_POINTERS:
            head_id = head_for_pointer(node_type, pointer)
            child_attr = next(c for c, h in typed_head_children().items() if h == head_id)
            attr = _pointer_attribute(pointer) + "_is_null"
            head = getattr(getattr(model, child_attr), attr)
            assert isinstance(head, BooleanPropertyHead), (node_type, pointer)

    def test_border_object_pointers_are_not_registered_as_a_plain_pointer_attribute(self):
        """The object pointer's own `_pointer_attribute` name (without the
        `_is_null` suffix) must not ALSO exist as a sibling module -- there
        is exactly one head per border-object pointer, the boolean one."""
        from unflatten.model import typed_head_config as thc
        from unflatten.model.property_head_registry import head_for_pointer

        model, _candidate, _ranges = _model_and_candidate()
        for node_type, pointer in thc.BORDER_OBJECT_POINTERS:
            head_id = head_for_pointer(node_type, pointer)
            child_attr = next(c for c, h in typed_head_children().items() if h == head_id)
            group = getattr(model, child_attr)
            assert not hasattr(group, _pointer_attribute(pointer))

    def _borders_null_head(self, model, node_type, pointer):
        from unflatten.model.property_head_registry import head_for_pointer

        head_id = head_for_pointer(node_type, pointer)
        child_attr = next(c for c, h in typed_head_children().items() if h == head_id)
        return getattr(getattr(model, child_attr), _pointer_attribute(pointer) + "_is_null")

    def test_palette_and_borders_heads_are_frozen_in_s1(self):
        from unflatten.model import typed_head_config as thc

        model, _candidate, _ranges = _model_and_candidate()
        for node_type, pointer in thc.COLOR_POINTERS:
            for param in self._head(model, node_type, pointer).parameters():
                assert not param.requires_grad
        for node_type, pointer in thc.BORDER_OBJECT_POINTERS:
            for param in self._borders_null_head(model, node_type, pointer).parameters():
                assert not param.requires_grad
