"""AdaptivePreEncoderCompressor's non-step-0 path actually degrades pixels."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.input_contract import (  # noqa: E402
    CoordinateTransform,
    ModelSafeInput,
    PagePlane,
    PhysicalScale,
    PixelValidityMask,
)
from unflatten.model.visual_compression.pre_encoder import (  # noqa: E402
    AdaptivePreEncoderCompressor,
    apply_region_resolution_plan,
    load_default_pre_encoder_policy,
)
from unflatten.model.visual_compression.region_plan import (  # noqa: E402
    RegionProposal,
    plan_region_resolution,
)
from unflatten.model.visual_compression.scout import RISK_CLASSES, ScoutModel  # noqa: E402


def _checkerboard_msi(size: int = 64) -> ModelSafeInput:
    red, blue = (255, 0, 0), (0, 0, 255)
    row_even = bytes(b for x in range(size) for b in (red if x % 2 == 0 else blue))
    row_odd = bytes(b for x in range(size) for b in (blue if x % 2 == 0 else red))
    pixels = b""
    for y in range(size):
        pixels += row_even if y % 2 == 0 else row_odd
    plane = PagePlane(page_ordinal=0, width_px=size, height_px=size, pixels=pixels)
    return ModelSafeInput(
        planes=(plane,),
        masks=(PixelValidityMask(),),
        transforms=(CoordinateTransform.identity(),),
        scale=PhysicalScale(status="unknown", dpi=None),
        profile="word-core-v0",
        input_mode="single_page",
        locale_hint=None,
    )


def test_reduced_region_changes_pixels_but_not_shape_or_other_fields() -> None:
    policy = load_default_pre_encoder_policy()
    scout = ScoutModel(grid=policy.scout_grid)
    with torch.no_grad():
        low_index = RISK_CLASSES.index("low")
        scout.head.bias[low_index] = 10.0
    compressor = AdaptivePreEncoderCompressor(policy=policy, scout=scout)

    msi = _checkerboard_msi()
    compressed = compressor.compress(msi)

    original_plane = msi.planes[0]
    new_plane = compressed.planes[0]
    assert new_plane.width_px == original_plane.width_px
    assert new_plane.height_px == original_plane.height_px
    assert new_plane.pixels != original_plane.pixels
    assert compressed.masks == msi.masks
    assert compressed.transforms == msi.transforms
    assert compressed.scale == msi.scale
    assert compressed.profile == msi.profile
    assert compressed.input_mode == msi.input_mode


def test_explicit_plan_degrades_background_and_restores_protected_crop() -> None:
    msi = _checkerboard_msi(size=64)
    plane = msi.planes[0]
    plan = plan_region_resolution(
        plane.width_px,
        plane.height_px,
        [RegionProposal(16, 16, 48, 48, "protected")],
        global_downsample=8,
    )

    compressed = apply_region_resolution_plan(plane, plan)

    row_bytes = plane.width_px * 3
    protected_offset = 24 * row_bytes + 24 * 3
    background_offset = 2 * row_bytes + 2 * 3
    assert compressed.pixels[protected_offset : protected_offset + 3] == (
        plane.pixels[protected_offset : protected_offset + 3]
    )
    assert compressed.pixels[background_offset : background_offset + 3] != (
        plane.pixels[background_offset : background_offset + 3]
    )
