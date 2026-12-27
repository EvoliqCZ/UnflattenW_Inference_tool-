"""Contract tests for `candidate_loader` (M2 item 1, DEC-007 D1/D3).

The default suite exercises only `build_stub_qwen_candidate`: no network, no
GPU budget consumed. `load_qwen_candidate` (the real 8.3 GB checkpoint) is
covered by a `slow`-marked test that requires the pinned revision already
cached (DEC-007 D3) and is deselected by default (`pyproject.toml`
`addopts = "-m 'not slow'"`).
"""

from __future__ import annotations

import time

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.candidate_loader import (  # noqa: E402
    QWEN_CANDIDATE_MODEL_ID,
    QWEN_CANDIDATE_REVISION,
    build_stub_qwen_candidate,
    group_id_of_qwen_parameter,
    load_qwen_candidate,
)


def test_stub_candidate_declares_consistent_dimensions():
    candidate = build_stub_qwen_candidate(visual_hidden_size=6, hidden_size=8, vocab_size=20)
    assert candidate.embed_tokens.weight.shape == (20, 8)
    assert candidate.lm_head_weight.shape == (20, 8)
    assert candidate.vocab_size == 20
    assert candidate.hidden_size == 8
    assert candidate.visual_hidden_size == 6


def test_candidate_from_hf_model_keeps_the_given_model_and_stub_has_none():
    """The resident table reader writes into this object (one-package plan P3)."""
    pytest.importorskip("transformers")
    from unflatten.model.candidate_loader import candidate_from_hf_model

    from .test_deepstack_reference import tiny_qwen3_vl

    model = tiny_qwen3_vl()
    candidate = candidate_from_hf_model(
        model, model_id="tiny/qwen3-vl", dtype=torch.float32, attn_implementation="eager"
    )
    assert candidate.hf_model is model
    assert build_stub_qwen_candidate().hf_model is None


def test_stub_candidate_declares_its_attn_implementation_as_stub():
    """The stub's toy decoder has no real attention-kernel choice to
    report -- claiming "eager" or "sdpa" would assert a kernel identity it
    does not have. A caller (e.g. a gate cross-checking a declared mode
    against the actual candidate) must be able to tell a stub apart from
    either real backend."""
    candidate = build_stub_qwen_candidate()
    assert candidate.attn_implementation == "stub"


def test_real_candidate_default_attn_implementation_is_the_dec_007_pin():
    """Doesn't load the real model (that's the `slow` test below) -- just
    pins the default value `load_qwen_candidate`'s signature declares,
    matching DEC-007 D3."""
    import inspect

    default = inspect.signature(load_qwen_candidate).parameters["attn_implementation"].default
    assert default == "sdpa"


def test_stub_candidate_every_parameter_is_frozen():
    candidate = build_stub_qwen_candidate()
    for name, param in candidate.named_parameters.items():
        assert not param.requires_grad, f"{name} must be frozen in a loaded candidate"


def test_stub_vision_forward_projects_to_hidden_size():
    candidate = build_stub_qwen_candidate(visual_hidden_size=6, hidden_size=8)
    pixels = torch.randn(5, 6)
    out = candidate.vision_forward(pixels, grid_thw=torch.tensor([[1, 1, 5]]))
    assert out.shape == (5, 8)


def test_stub_decode_returns_last_hidden_state_matching_input_shape():
    candidate = build_stub_qwen_candidate(hidden_size=8)
    inputs_embeds = torch.randn(2, 4, 8)
    attention_mask = torch.ones(2, 4, dtype=torch.long)
    out = candidate.decode(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
    assert out.last_hidden_state.shape == (2, 4, 8)


def test_stub_decode_respects_attention_mask_padding_is_isolated():
    """A padded position must not change a valid position's hidden state --
    the same property `VisualMemory`'s key-padding mask exists for, checked
    here for the decoder side of the candidate."""
    candidate = build_stub_qwen_candidate(hidden_size=8, seed=3)
    torch.manual_seed(1)
    real = torch.randn(1, 3, 8)
    alone_mask = torch.ones(1, 3, dtype=torch.long)
    alone_out = candidate.decode(inputs_embeds=real, attention_mask=alone_mask).last_hidden_state

    padded = torch.cat([real, torch.randn(1, 2, 8)], dim=1)
    padded_mask = torch.cat(
        [torch.ones(1, 3, dtype=torch.long), torch.zeros(1, 2, dtype=torch.long)], dim=1
    )
    padded_out = candidate.decode(
        inputs_embeds=padded, attention_mask=padded_mask
    ).last_hidden_state
    assert torch.allclose(alone_out, padded_out[:, :3, :], atol=1e-5)


@pytest.mark.parametrize(
    "name,expected_group",
    [
        ("visual.blocks.weight", "backbone.visual"),
        ("visual.merger.weight", "backbone.projector"),
        ("language_model.encoder.layers.0.self_attn.weight", "backbone.language"),
        ("embed_tokens.weight", "backbone.language"),
        ("lm_head.weight", "backbone.language"),
    ],
)
def test_group_id_of_qwen_parameter_matches_registry_groups(name, expected_group):
    assert group_id_of_qwen_parameter(name) == expected_group


def test_pin_is_the_dec_007_d3_revision():
    assert QWEN_CANDIDATE_MODEL_ID == "Qwen/Qwen3-VL-4B-Instruct"
    assert QWEN_CANDIDATE_REVISION == "ebb281ec70b05090aa6165b016eac8ec08e71b17"


@pytest.mark.slow
def test_real_candidate_loads_frozen_and_keeps_the_language_half():
    candidate = load_qwen_candidate()
    assert candidate.attn_implementation == "sdpa"
    assert candidate.hidden_size > 0
    assert candidate.vocab_size > 0
    for name, param in candidate.named_parameters.items():
        assert not param.requires_grad, f"{name} must be frozen"
    # The whole point of this loader over the pre-S0 probe: the language
    # half must still be present and callable, not deleted.
    inputs_embeds = torch.randn(1, 3, candidate.hidden_size, dtype=torch.bfloat16)
    attention_mask = torch.ones(1, 3, dtype=torch.long)
    out = candidate.decode(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
    assert out.last_hidden_state.shape == (1, 3, candidate.hidden_size)


@pytest.mark.slow
def test_real_candidate_device_moves_every_weight_and_speeds_up_vision_forward():
    """Two real bugs, found only by a real end-to-end forward on real
    pixels (candidate_backbone.py's proof): `load_qwen_candidate` never
    moved the model to `device` (a `--device cuda` build failed with a
    CUDA/CPU tensor-type mismatch rather than just running slowly), and
    the vision tower never got the `patch_embed`-as-matmul rewrite
    `probe/features.py` already needed for this exact tower. Both fixed;
    this proves the device actually moved (every parameter reports the
    requested device) and that `vision_forward` runs without the
    `CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH` / ~23s-per-page conv3d path.
    """
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device on this machine")
    candidate = load_qwen_candidate(device="cuda")
    for name, param in candidate.named_parameters.items():
        assert param.device.type == "cuda", f"{name} was not moved to cuda"

    from PIL import Image
    from transformers import AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained(
        QWEN_CANDIDATE_MODEL_ID, revision=QWEN_CANDIDATE_REVISION
    )
    batch = processor(images=Image.new("RGB", (64, 64), color=(10, 20, 30)), return_tensors="pt")
    pixel_values = batch["pixel_values"].to("cuda", torch.bfloat16)
    grid = batch["image_grid_thw"].to("cuda")

    start = time.monotonic()
    image_embeds = candidate.vision_forward(pixel_values, grid_thw=grid)
    elapsed = time.monotonic() - start

    assert bool(torch.isfinite(image_embeds.float()).all())
    # The unoptimized conv3d path measured ~23 s/page (module docstrings,
    # both probe/features.py and candidate_loader.py); a generous 5 s
    # bound catches a regression back to that path without being a flaky
    # tight timing assertion.
    assert elapsed < 5.0, f"vision_forward took {elapsed:.2f}s -- optimize_patch_embed regressed?"


# --- inject_visual: the BackboneAdapter native-injection seam --------------


def test_stub_reserves_distinct_sentinel_token_ids():
    candidate = build_stub_qwen_candidate(vocab_size=10)
    ids = {
        candidate.image_token_id,
        candidate.video_token_id,
        candidate.vision_start_token_id,
        candidate.vision_end_token_id,
    }
    assert len(ids) == 4, "the four sentinel ids must be pairwise distinct"
    assert all(0 <= i < 10 for i in ids), "sentinels must be real vocab entries, not out-of-range"


def test_stub_build_rejects_vocab_too_small_for_sentinels():
    with pytest.raises(ValueError):
        build_stub_qwen_candidate(vocab_size=3)


def test_inject_visual_scatters_visual_embeds_at_placeholder_positions():
    candidate = build_stub_qwen_candidate(hidden_size=8, vocab_size=10, seed=0)
    other_id = 0
    assert other_id != candidate.image_token_id
    native_ids = torch.tensor([[other_id, candidate.image_token_id, candidate.image_token_id]])
    text_embeds = candidate.embed_tokens(native_ids)
    visual_embeds = torch.randn(1, 2, 8)

    injected = candidate.inject_visual(
        inputs_embeds=text_embeds,
        visual_embeds=visual_embeds,
        native_id_sequence=native_ids,
        image_grid_thw=torch.tensor([[1, 1, 2]]),
        attention_mask=torch.ones(1, 3, dtype=torch.long),
    )
    assert torch.equal(injected.inputs_embeds[0, 0], text_embeds[0, 0])  # untouched
    assert torch.equal(injected.inputs_embeds[0, 1], visual_embeds[0, 0])
    assert torch.equal(injected.inputs_embeds[0, 2], visual_embeds[0, 1])


def test_inject_visual_rejects_placeholder_count_mismatch():
    candidate = build_stub_qwen_candidate(hidden_size=8, vocab_size=10)
    native_ids = torch.tensor([[candidate.image_token_id, candidate.image_token_id]])
    text_embeds = candidate.embed_tokens(native_ids)
    with pytest.raises(ValueError):
        candidate.inject_visual(
            inputs_embeds=text_embeds,
            visual_embeds=torch.randn(1, 1, 8),  # only 1, but 2 placeholders
            native_id_sequence=native_ids,
            image_grid_thw=torch.tensor([[1, 1, 1]]),
            attention_mask=torch.ones(1, 2, dtype=torch.long),
        )


def test_inject_visual_result_feeds_decode_end_to_end():
    candidate = build_stub_qwen_candidate(hidden_size=8, vocab_size=10)
    native_ids = torch.tensor([[0, candidate.image_token_id]])
    text_embeds = candidate.embed_tokens(native_ids)
    injected = candidate.inject_visual(
        inputs_embeds=text_embeds,
        visual_embeds=torch.randn(1, 1, 8),
        native_id_sequence=native_ids,
        image_grid_thw=torch.tensor([[1, 1, 1]]),
        attention_mask=torch.ones(1, 2, dtype=torch.long),
    )
    out = candidate.decode(
        inputs_embeds=injected.inputs_embeds,
        attention_mask=torch.ones(1, 2, dtype=torch.long),
        position_ids=injected.position_ids,
    )
    assert out.last_hidden_state.shape == (1, 2, 8)


@pytest.mark.slow
def test_real_candidate_records_a_non_default_attn_implementation():
    """RFC005 §14.4 gate 12's reference mode: `attn_implementation="eager"`
    must be recorded on the returned candidate, not silently dropped, so a
    caller (gate 12) can cross-check what it declared against what it
    actually got rather than debug a confusing numerical failure against
    the wrong model."""
    candidate = load_qwen_candidate(attn_implementation="eager")
    assert candidate.attn_implementation == "eager"


@pytest.mark.slow
def test_real_inject_visual_scatters_and_produces_mrope_position_ids():
    """Proves the real backend does native scatter (`masked_scatter` at
    `image_token_id` positions) AND native positional handling (Qwen's own
    `get_rope_index`, 3-axis mRoPE) -- the two mechanisms the module
    docstring's "Native visual injection" section claims."""
    candidate = load_qwen_candidate()
    vision_tokens = 4
    native_ids = torch.tensor(
        [
            [
                0,
                candidate.vision_start_token_id,
                *([candidate.image_token_id] * vision_tokens),
                candidate.vision_end_token_id,
                0,
            ]
        ]
    )
    with torch.no_grad():
        text_embeds = candidate.embed_tokens(native_ids).to(torch.bfloat16)
    visual_embeds = torch.randn(1, vision_tokens, candidate.hidden_size, dtype=torch.bfloat16)
    attention_mask = torch.ones_like(native_ids)

    injected = candidate.inject_visual(
        inputs_embeds=text_embeds,
        visual_embeds=visual_embeds,
        native_id_sequence=native_ids,
        image_grid_thw=torch.tensor([[1, 4, 4]]),  # merge_size 2 -> (4/2)*(4/2)=4 tokens
        attention_mask=attention_mask,
    )
    # Scatter: exactly the 4 placeholder rows became the visual embeds.
    for i in range(vision_tokens):
        assert torch.equal(injected.inputs_embeds[0, 2 + i], visual_embeds[0, i])
    assert torch.equal(injected.inputs_embeds[0, 0], text_embeds[0, 0])  # untouched

    # Native positional handling: mRoPE position ids are NOT a plain arange
    # over the image region (they encode a 2D grid, not a 1D sequence).
    assert injected.position_ids is not None
    assert injected.position_ids.shape == (3, 1, native_ids.shape[1])
    image_region = injected.position_ids[:, 0, 2 : 2 + vision_tokens]
    sequential = torch.arange(2, 2 + vision_tokens).unsqueeze(0).expand(3, -1)
    assert not torch.equal(image_region, sequential)

    out = candidate.decode(
        inputs_embeds=injected.inputs_embeds,
        attention_mask=attention_mask,
        position_ids=injected.position_ids,
    )
    assert out.last_hidden_state.shape == (1, native_ids.shape[1], candidate.hidden_size)
