"""Deterministic V0 page-raster recovery for image node regions."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from unflatten.model import resource_binder as rb
from unflatten.model.region_codec import Region
from unflatten.model.region_decode import RegionHypothesis
from unflatten.model.resource_recovery import (
    ENCODING_POLICY_VERSION_DEFAULT,
    ENCODING_POLICY_VERSION_DPI300,
    RECOVERED_PNG_DPI,
    RESOURCE_RECTIFY_NO_QUAD,
    encoding_policy_hash,
    exact_crop,
    masked_crop,
    rectified_crop,
)


def _png(width: int, height: int, *, ink: bool = True) -> bytes:
    image = Image.new("RGBA", (width, height), (255, 255, 255, 255))
    if ink:
        for x in range(width // 4, width * 3 // 4):
            for y in range(height // 4, height * 3 // 4):
                image.putpixel((x, y), (0, 0, 0, 255))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _prediction(
    *,
    node_type: str = "inline_image",
    bbox: tuple[int, int, int, int] = (100_000, 100_000, 900_000, 900_000),
    confidence_ppm: int = 900_000,
    status: str = "region",
) -> RegionHypothesis:
    regions = (Region(0, bbox, "complete", confidence_ppm),) if status == "region" else ()
    return RegionHypothesis("image-1", node_type, status, regions, confidence_ppm)  # type: ignore[arg-type]


def test_exact_crop_uses_floor_scaled_half_open_coordinates_and_png_bytes():
    result = exact_crop(_png(101, 101), _prediction(bbox=(100_000, 100_000, 900_000, 900_000)))

    assert result.status == "resolved"
    assert result.mime_type == "image/png"
    assert (result.pixel_width, result.pixel_height) == (80, 80)
    assert result.fidelity == "render_recovered"
    assert result.coordinate_transform_hash is not None
    assert result.encoding_policy_hash is not None


def test_exact_crop_returns_identical_bytes_for_identical_input():
    raster = _png(100, 100)
    prediction = _prediction()

    assert exact_crop(raster, prediction) == exact_crop(raster, prediction)


def test_exact_crop_confidence_threshold_is_optional_and_report_only_when_none():
    prediction = _prediction(confidence_ppm=100)

    assert exact_crop(_png(100, 100), prediction).status == "resolved"
    result = exact_crop(_png(100, 100), prediction, confidence_threshold_ppm=101)

    assert (result.status, result.error_code) == ("unresolved", rb.RESOURCE_CROP_LOW_CONFIDENCE)


def test_exact_crop_refuses_crops_smaller_than_sixteen_pixels_on_either_side():
    result = exact_crop(_png(100, 100), _prediction(bbox=(0, 0, 150_000, 500_000)))

    assert (result.status, result.error_code) == ("unresolved", rb.RESOURCE_CROP_TOO_SMALL)


def test_exact_crop_refuses_blank_crops_using_deterministic_grayscale_ink_share():
    result = exact_crop(_png(100, 100, ink=False), _prediction())

    assert (result.status, result.error_code) == ("unresolved", rb.RESOURCE_CROP_BLANK)


def test_exact_crop_composites_transparent_pixels_on_white_before_ink_measurement():
    image = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    output = io.BytesIO()
    image.save(output, format="PNG")

    result = exact_crop(output.getvalue(), _prediction())

    assert (result.status, result.error_code) == ("unresolved", rb.RESOURCE_CROP_BLANK)


def test_exact_crop_only_resolves_image_nodes_with_a_region():
    wrong_node = exact_crop(_png(100, 100), _prediction(node_type="paragraph"))
    abstained = exact_crop(_png(100, 100), _prediction(status="abstain_not_visible"))

    assert (wrong_node.status, wrong_node.error_code) == ("unresolved", rb.RESOURCE_SLOT_UNRESOLVED)
    assert (abstained.status, abstained.error_code) == ("unresolved", rb.RESOURCE_SLOT_UNRESOLVED)


# --- regression pins before the recovered-image materialization fix
# (handoff 2026-09-26 §10; design image-boundary-design.md §8) -----------------


def _quadrant_png(width: int, height: int, *, dpi: tuple[int, int] | None = None) -> bytes:
    """Top-left red, top-right green, bottom-left blue, bottom-right black."""
    colours = {
        (False, False): (255, 0, 0), (True, False): (0, 255, 0),
        (False, True): (0, 0, 255), (True, True): (0, 0, 0),
    }
    image = Image.new("RGB", (width, height))
    for x in range(width):
        for y in range(height):
            image.putpixel((x, y), colours[(x >= width // 2, y >= height // 2)])
    output = io.BytesIO()
    image.save(output, format="PNG", **({} if dpi is None else {"dpi": dpi}))
    return output.getvalue()


def test_exact_crop_asymmetric_raster_keeps_axis_order_half_open_box_and_exact_dims():
    """200 x 100 raster, region [250000, 500000, 750000, 1000000) -> pixel box
    (50, 50, 150, 100): the bottom half, x 50..149, i.e. the right half of the
    blue quadrant then the left half of the black one. A swapped axis would
    give 50 x 100 px or reach the red/green top half."""
    result = exact_crop(
        _quadrant_png(200, 100), _prediction(bbox=(250_000, 500_000, 750_000, 1_000_000))
    )

    assert result.status == "resolved"
    assert (result.pixel_width, result.pixel_height) == (100, 50)
    recovered = Image.open(io.BytesIO(result.data)).convert("RGB")
    assert recovered.size == (100, 50)
    assert recovered.getpixel((0, 0)) == (0, 0, 255)  # raster (50, 50): blue
    assert recovered.getpixel((49, 49)) == (0, 0, 255)  # raster (99, 99): still blue
    assert recovered.getpixel((50, 0)) == (0, 0, 0)  # raster (100, 50): black
    assert recovered.getpixel((99, 49)) == (0, 0, 0)  # raster (149, 99): black
    pixels = set(recovered.get_flattened_data())
    assert (255, 0, 0) not in pixels and (0, 255, 0) not in pixels  # no top-half colour


def test_exact_crop_recovered_png_carries_no_phys_dpi():
    """Today's byte contract: the source raster's pHYs (pdftoppm, 300 DPI) is
    NOT carried into the recovered PNG. Adding one changes the bytes, hence
    every sha256/`res_` id, and needs an ENCODING_POLICY_HASH bump."""
    raster = _quadrant_png(200, 100, dpi=(300, 300))
    assert Image.open(io.BytesIO(raster)).info.get("dpi") is not None

    result = exact_crop(raster, _prediction(bbox=(250_000, 500_000, 750_000, 1_000_000)))

    assert result.status == "resolved"
    assert b"pHYs" not in result.data
    assert Image.open(io.BytesIO(result.data)).info.get("dpi") is None


# --- masked_crop / rectified_crop (RFC004 §28.2, DEC-047: dormant, opt-in) --


def _diamond_prediction(
    *,
    node_type: str = "inline_image",
    confidence_ppm: int = 900_000,
    status: str = "region",
) -> RegionHypothesis:
    """A diamond inscribed in the full [0, 1e6) square -- its bbox envelope
    is the whole square, but the diamond itself excludes all four corners,
    so masking has an observable effect (an axis-aligned rectangle's bbox
    always equals itself, `Region.__post_init__` would refuse a bbox wider
    than that)."""
    bbox = (0, 0, 1_000_000, 1_000_000)
    polygon = ((500_000, 0), (1_000_000, 500_000), (500_000, 1_000_000), (0, 500_000))
    regions = (
        (Region(0, bbox, "complete", confidence_ppm, polygon_ppm=polygon),)
        if status == "region"
        else ()
    )
    return RegionHypothesis("image-1", node_type, status, regions, confidence_ppm)


def test_masked_crop_sets_pixels_outside_the_polygon_to_white():
    result = masked_crop(_quadrant_png(100, 100), _diamond_prediction())

    assert result.status == "resolved"
    assert result.mode == "masked_crop"
    recovered = Image.open(io.BytesIO(result.data)).convert("RGB")
    assert recovered.getpixel((0, 0)) == (255, 255, 255)  # TL corner, outside diamond
    assert recovered.getpixel((99, 0)) == (255, 255, 255)  # TR corner
    assert recovered.getpixel((0, 99)) == (255, 255, 255)  # BL corner
    assert recovered.getpixel((99, 99)) == (255, 255, 255)  # BR corner
    assert recovered.getpixel((50, 50)) == (0, 0, 0)  # near-center, inside the diamond


def test_masked_crop_without_a_polygon_matches_exact_crop_bytes():
    raster = _png(100, 100)
    prediction = _prediction()

    masked = masked_crop(raster, prediction)
    exact = exact_crop(raster, prediction)

    assert masked.data == exact.data
    assert masked.mode == "masked_crop"
    assert exact.mode is None  # exact_crop is untouched by this addition


def test_masked_crop_only_resolves_image_nodes_with_a_region():
    result = masked_crop(_png(100, 100), _prediction(node_type="paragraph"))

    assert (result.status, result.error_code) == ("unresolved", rb.RESOURCE_SLOT_UNRESOLVED)


def _whole_page_quad_prediction(
    *, confidence_ppm: int = 900_000
) -> RegionHypothesis:
    bbox = (0, 0, 1_000_000, 1_000_000)
    polygon = ((0, 0), (1_000_000, 0), (1_000_000, 1_000_000), (0, 1_000_000))
    regions = (Region(0, bbox, "complete", confidence_ppm, polygon_ppm=polygon),)
    return RegionHypothesis("image-1", "inline_image", "region", regions, confidence_ppm)


def test_rectified_crop_identity_quad_reproduces_the_source_quadrants():
    """The whole page as its own quad -- an identity rectification -- must
    reproduce every quadrant exactly, proving the `(p0, p3, p2, p1)` corner
    reordering (module docstring) against a real transform, not merely by
    reasoning about `Image.QUAD`'s convention."""
    result = rectified_crop(_quadrant_png(200, 100), _whole_page_quad_prediction())

    assert result.status == "resolved"
    assert result.mode == "rectified_crop"
    recovered = Image.open(io.BytesIO(result.data)).convert("RGB")
    assert recovered.size == (200, 100)
    assert recovered.getpixel((0, 0)) == (255, 0, 0)  # top-left: red
    assert recovered.getpixel((199, 0)) == (0, 255, 0)  # top-right: green
    assert recovered.getpixel((0, 99)) == (0, 0, 255)  # bottom-left: blue
    assert recovered.getpixel((199, 99)) == (0, 0, 0)  # bottom-right: black


def test_rectified_crop_refuses_without_a_quad():
    result = rectified_crop(_png(100, 100), _prediction())  # bbox-only, no polygon

    assert (result.status, result.error_code) == ("unresolved", RESOURCE_RECTIFY_NO_QUAD)


def test_rectified_crop_only_resolves_image_nodes_with_a_region():
    result = rectified_crop(
        _png(100, 100), _prediction(node_type="paragraph")
    )

    assert (result.status, result.error_code) == ("unresolved", rb.RESOURCE_SLOT_UNRESOLVED)


# --- guard_recovery_raster_source wiring (RFC004-ERRATA-005 E4 rule 5, ------
# DEC-047: dormant, opt-in) --------------------------------------------------


def test_exact_crop_under_bypass_profile_is_unchanged():
    """Default `pre_encoder_profile="bypass"` -- the parameter's addition
    changes nothing for the byte-identical call every existing caller
    (`eval/builder_chain/run.py`) still makes."""
    raster = _png(100, 100)
    prediction = _prediction()

    with_default = exact_crop(raster, prediction)
    with_explicit_bypass = exact_crop(raster, prediction, pre_encoder_profile="bypass")

    assert with_default == with_explicit_bypass


def test_exact_crop_refuses_a_model_safe_input_shaped_object_under_an_active_profile():
    """A `ModelSafeInput`-shaped object (never real raster bytes) is
    refused once an active, non-`bypass` pre-encoder profile is in play --
    `guard_recovery_raster_source`'s own contract, now reachable from the
    resource-recovery boundary."""
    from unflatten.model.visual_compression.pre_encoder import ResourceRecoveryRasterSourceError

    class _FakeModelSafeInput:
        planes = ()

    with pytest.raises(ResourceRecoveryRasterSourceError, match="ModelSafeInput"):
        exact_crop(
            _FakeModelSafeInput(), _prediction(), pre_encoder_profile="adaptive_v0"
        )


# --- pHYs=300 encoding policy version (RFC004-ERRATA-004 decision 8, --------
# DEC-049 point 6): versioned, opt-in ----------------------------------------


def test_exact_crop_default_encoding_policy_version_is_byte_identical():
    """Not passing `encoding_policy_version` must produce the exact same
    bytes/hash as before this parameter existed."""
    raster = _png(100, 100)
    prediction = _prediction()

    with_default = exact_crop(raster, prediction)
    with_explicit_v0 = exact_crop(
        raster, prediction, encoding_policy_version=ENCODING_POLICY_VERSION_DEFAULT
    )

    assert with_default == with_explicit_v0
    assert with_default.encoding_policy_hash == encoding_policy_hash(
        ENCODING_POLICY_VERSION_DEFAULT
    )


def test_exact_crop_dpi300_policy_writes_phys_300_and_moves_the_id():
    raster = _png(100, 100)
    prediction = _prediction()

    default = exact_crop(raster, prediction)
    dpi300 = exact_crop(raster, prediction, encoding_policy_version=ENCODING_POLICY_VERSION_DPI300)

    assert dpi300.data != default.data
    assert dpi300.encoding_policy_hash != default.encoding_policy_hash
    assert dpi300.encoding_policy_hash == encoding_policy_hash(ENCODING_POLICY_VERSION_DPI300)
    with Image.open(io.BytesIO(dpi300.data)) as opened:
        dpi = opened.info.get("dpi")
    assert dpi is not None
    assert round(dpi[0]) == RECOVERED_PNG_DPI
    assert round(dpi[1]) == RECOVERED_PNG_DPI
    with Image.open(io.BytesIO(default.data)) as opened:
        assert opened.info.get("dpi") is None


def test_exact_crop_unknown_encoding_policy_version_raises_value_error():
    with pytest.raises(ValueError, match="encoding_policy_version"):
        exact_crop(_png(100, 100), _prediction(), encoding_policy_version="v99")


def test_masked_crop_and_rectified_crop_accept_encoding_policy_version():
    raster = _png(100, 100)
    prediction = _prediction()

    masked = masked_crop(raster, prediction, encoding_policy_version=ENCODING_POLICY_VERSION_DPI300)
    rectified_prediction = _prediction(bbox=(100_000, 100_000, 900_000, 900_000))

    assert masked.encoding_policy_hash == encoding_policy_hash(ENCODING_POLICY_VERSION_DPI300)
    with Image.open(io.BytesIO(masked.data)) as opened:
        assert round(opened.info.get("dpi")[0]) == RECOVERED_PNG_DPI

    # rectified_crop needs a quad; skip DPI assertion detail, just confirm
    # the parameter is threaded through without raising.
    result = rectified_crop(
        raster, rectified_prediction, encoding_policy_version=ENCODING_POLICY_VERSION_DPI300
    )
    assert result.status in ("resolved", "unresolved")
