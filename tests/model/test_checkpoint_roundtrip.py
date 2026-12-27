"""M3 item 4 (design §8): checkpoint round-trip and repeated-output test.

`state_dict()` save/load must reproduce the same output for the same input
-- a checkpoint that silently changes what the model computes (e.g. a
buffer excluded from the state dict, or a submodule not registered as a
child) is exactly the kind of "runs, no error, wrong numbers" defect
CLAUDE.md's LibreOffice-profile incident warns about.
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

#: The frozen candidate is fixed across every call regardless of `seed` --
#: `seed` only varies the model's OWN (trainable) initialization. Varying
#: the frozen candidate too would confound the round-trip checks below: the
#: frozen decoder is not part of `state_dict()` (it is not a child module,
#: `candidate_model.py`'s own docstring), so two calls with different
#: frozen candidates could never round-trip to identical output no matter
#: what the trainable state dict says.
_CANDIDATE_SEED = 0


def _model_and_batch(seed: int = 0):
    visual_dim, d_model, qwen_vocab_size = 6, 8, 12
    visual_tokens, steps, batch = 3, 5, 2

    candidate = build_stub_qwen_candidate(
        visual_hidden_size=visual_dim,
        hidden_size=d_model,
        vocab_size=qwen_vocab_size,
        seed=_CANDIDATE_SEED,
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

    torch.manual_seed(seed + 2)
    visual_features = torch.randn(batch, visual_tokens, visual_dim)
    image_placeholder_id = ranges.qwen_start + candidate.image_token_id
    placeholder_block = torch.full((batch, visual_tokens), image_placeholder_id, dtype=torch.long)
    tail_pool = torch.tensor(
        [0, ranges.byte_control_start, ranges.byte_value_start + 1, ranges.qwen_start]
    )
    tail = tail_pool[torch.randint(0, len(tail_pool), (batch, steps - visual_tokens))]
    composite_input_ids = torch.cat([placeholder_block, tail], dim=1)
    composite_attention_mask = torch.ones(batch, steps, dtype=torch.long)
    image_grid_thw = torch.tensor([[1, 1, visual_tokens]])
    fixture = TeacherForcedBatch(
        visual_features=visual_features,
        composite_input_ids=composite_input_ids,
        composite_attention_mask=composite_attention_mask,
        image_grid_thw=image_grid_thw,
    )
    return model, fixture


def test_repeated_forward_same_model_same_input_is_identical():
    model, batch = _model_and_batch()
    model.eval()
    with torch.no_grad():
        logits_a = model(batch)
        logits_b = model(batch)
    assert torch.equal(logits_a, logits_b)


def test_state_dict_round_trip_reproduces_output():
    model, batch = _model_and_batch()
    model.eval()
    with torch.no_grad():
        logits_before = model(batch)

    state = model.state_dict()

    # A freshly (differently-seeded) initialized model must NOT already
    # match, or loading the state dict below would be a no-op test.
    model_b, _ = _model_and_batch(seed=99)
    model_b.eval()
    with torch.no_grad():
        logits_untrained = model_b(batch)
    assert not torch.equal(logits_before, logits_untrained)

    model_b.load_state_dict(state)
    model_b.eval()
    with torch.no_grad():
        logits_after_load = model_b(batch)

    assert torch.equal(logits_before, logits_after_load)


def test_state_dict_round_trip_via_disk(tmp_path):
    """The same property, but through an actual `torch.save`/`torch.load`
    file round-trip rather than an in-memory `state_dict()` copy -- proves
    serialization itself, not just the dict handoff."""
    model, batch = _model_and_batch()
    model.eval()
    with torch.no_grad():
        logits_before = model(batch)

    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(model.state_dict(), checkpoint_path)

    model_b, _ = _model_and_batch(seed=99)
    model_b.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    model_b.eval()
    with torch.no_grad():
        logits_after_load = model_b(batch)

    assert torch.equal(logits_before, logits_after_load)


def test_state_dict_covers_all_four_trainable_submodules():
    """A submodule missing from `state_dict()` would silently NOT round-trip
    -- this guard proves it can fail by checking the mutation directly: drop
    one submodule's keys and confirm the round-trip property breaks."""
    model, batch = _model_and_batch()
    state = model.state_dict()
    prefixes = (
        "visual_memory.",
        "document_context_encoder.",
        "dense_adapter.",
        "composite_head.",
    )
    for prefix in prefixes:
        assert any(key.startswith(prefix) for key in state), f"no state_dict keys under {prefix!r}"

    # Mutation check: dropping document_context_encoder's keys must make the
    # round-trip actually differ from the pre-load output (proves the
    # assertion above is not vacuously true).
    model.eval()
    with torch.no_grad():
        logits_before = model(batch)
    dropped_prefix = "document_context_encoder."
    partial_state = {k: v for k, v in state.items() if not k.startswith(dropped_prefix)}
    model_b, _ = _model_and_batch(seed=99)
    model_b.load_state_dict(partial_state, strict=False)
    model_b.eval()
    with torch.no_grad():
        logits_partial = model_b(batch)
    assert not torch.equal(logits_before, logits_partial)
