"""Pixels-to-candidate-features adapter (`candidate_backbone.py`).

Uses `build_stub_candidate_vision_backbone` throughout -- fast, offline,
deterministic. The real path (`load_candidate_vision_backbone`, network +
~8 GB VRAM) is proved end to end in
`tests/model/test_candidate_cache_e2e.py`'s `slow` tests.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from unflatten.model.candidate_backbone import (  # noqa: E402
    CandidateVisionBackbone,
    build_stub_candidate_vision_backbone,
)


def _image(color=(120, 200, 40)) -> Image.Image:
    return Image.new("RGB", (32, 32), color=color)


def test_extract_returns_backbone_features_with_grid_thw():
    backbone = build_stub_candidate_vision_backbone()
    features = backbone.extract(_image())
    assert features.grid_thw == (1, 2, 2)
    assert features.visual_features.shape == (4, 8)  # rows*cols, hidden_size
    assert features.multiscale_features == ()


def test_extract_is_deterministic_for_the_same_image():
    backbone = build_stub_candidate_vision_backbone(seed=3)
    a = backbone.extract(_image())
    b = backbone.extract(_image())
    assert torch.equal(a.visual_features, b.visual_features)
    assert a.grid_thw == b.grid_thw


def test_extract_reacts_to_the_actual_pixels():
    backbone = build_stub_candidate_vision_backbone(seed=3)
    a = backbone.extract(_image(color=(0, 0, 0)))
    b = backbone.extract(_image(color=(255, 255, 255)))
    assert not torch.equal(a.visual_features, b.visual_features)


def test_model_id_and_tap_are_exposed_for_cache_identity():
    backbone = build_stub_candidate_vision_backbone()
    assert backbone.model_id == "stub/qwen3-vl-tiny"
    assert backbone.tap is None


def test_extract_without_a_processor_raises():
    backbone = build_stub_candidate_vision_backbone()
    backbone = CandidateVisionBackbone(
        candidate=backbone.candidate, processor=None, device="cpu"
    )
    with pytest.raises(ValueError, match="processor"):
        backbone.extract(_image())


# --- language-half offload (2026-09-06) ------------------------------------
# Building a feature cache runs only the vision tower, yet
# `load_candidate_vision_backbone` loads the FULL candidate (DEC-007 D3: same
# weights, same code path as `vision_forward`). On an 11.6 GiB card the idle
# language half (~7 GB) left no room for a 300 DPI page and the build OOMed.
# Moving those parameters off the accelerator changes where unused tensors
# live, not which weights produce the features -- so identity holds.


def _fake_named_parameters(device: str) -> dict[str, torch.nn.Parameter]:
    p = lambda: torch.nn.Parameter(torch.zeros(2, device=device))  # noqa: E731
    return {
        "model.visual.blocks.0.attn.qkv.weight": p(),
        "model.visual.merger.mlp.0.weight": p(),
        "model.language_model.layers.0.mlp.up_proj.weight": p(),
        "lm_head.weight": p(),
        "embed_tokens.weight": p(),
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a second real device")
def test_offload_language_parameters_moves_only_the_language_group():
    from unflatten.model.candidate_backbone import offload_language_parameters

    params = _fake_named_parameters("cuda")
    moved = offload_language_parameters(params, device="cpu")
    on_cpu = {n for n, q in params.items() if q.data.device.type == "cpu"}
    assert on_cpu == {
        "model.language_model.layers.0.mlp.up_proj.weight",
        "lm_head.weight",
        "embed_tokens.weight",
    }
    assert moved == 3
    # vision tower and projector untouched -- they are what produces the features
    assert params["model.visual.blocks.0.attn.qkv.weight"].data.device.type == "cuda"
    assert params["model.visual.merger.mlp.0.weight"].data.device.type == "cuda"


def test_offload_language_parameters_is_idempotent_on_cpu():
    from unflatten.model.candidate_backbone import offload_language_parameters

    params = _fake_named_parameters("cpu")
    assert offload_language_parameters(params, device="cpu") == 0
    assert all(q.data.device.type == "cpu" for q in params.values())
