"""Region codec (RFC004 §21 + RFC003 §24.1 geometry contract) — fail-closed."""

from __future__ import annotations

import dataclasses

import pytest

from unflatten.model.region_codec import (
    CONTINUATIONS,
    PPM_MAX,
    Region,
    bbox_envelope,
    canonicalize_polygon,
    comparison_sort_key,
    region_ownership_point,
)


def test_valid_region_roundtrip():
    region = Region(
        page_ordinal=1,
        bbox_ppm=[10, 20, 110, 120],
        continuation="middle",
        confidence_ppm=500_000,
    )
    assert region.bbox_ppm == (10, 20, 110, 120)
    assert region.page_ordinal == 1
    assert region.continuation == "middle"
    assert region.confidence_ppm == 500_000
    assert region.polygon_ppm is None


def test_rejects_zero_area_bbox():
    for bbox in ([0, 0, 10, 0], [0, 0, 0, 10], [10, 0, 10, 10], [10, 10, 0, 0]):
        with pytest.raises(ValueError, match="positive area"):
            Region(page_ordinal=0, bbox_ppm=bbox, continuation="start", confidence_ppm=0)


def test_rejects_out_of_range_ppm():
    with pytest.raises(ValueError, match=r"0\.\.1000000"):
        Region(
            page_ordinal=0,
            bbox_ppm=[-1, 0, 10, 10],
            continuation="start",
            confidence_ppm=0,
        )
    with pytest.raises(ValueError, match=r"0\.\.1000000"):
        Region(
            page_ordinal=0,
            bbox_ppm=[0, 0, PPM_MAX + 1, 10],
            continuation="start",
            confidence_ppm=0,
        )
    with pytest.raises(ValueError, match=r"0\.\.1000000"):
        Region(
            page_ordinal=0,
            bbox_ppm=[0, 0, 10, 10],
            continuation="start",
            confidence_ppm=PPM_MAX + 1,
        )


def test_rejects_bool_as_ppm_value():
    with pytest.raises(ValueError, match="non-negative integer"):
        Region(page_ordinal=True, bbox_ppm=[0, 0, 10, 10], continuation="start", confidence_ppm=0)
    with pytest.raises(ValueError, match="integer ppm"):
        Region(page_ordinal=0, bbox_ppm=[0, 0, 10, 10], continuation="start", confidence_ppm=True)


def test_rejects_unknown_continuation():
    with pytest.raises(ValueError, match="continuation"):
        Region(page_ordinal=0, bbox_ppm=[0, 0, 10, 10], continuation="top", confidence_ppm=0)
    assert CONTINUATIONS == ("start", "middle", "end", "complete")


def test_confidence_range_is_inclusive():
    low = Region(
        page_ordinal=0,
        bbox_ppm=[0, 0, 10, 10],
        continuation="end",
        confidence_ppm=0,
    )
    high = Region(
        page_ordinal=0,
        bbox_ppm=[0, 0, 10, 10],
        continuation="end",
        confidence_ppm=PPM_MAX,
    )
    assert low.confidence_ppm == 0
    assert high.confidence_ppm == PPM_MAX


def test_rejects_negative_page_ordinal():
    with pytest.raises(ValueError, match="page_ordinal"):
        Region(page_ordinal=-1, bbox_ppm=[0, 0, 10, 10], continuation="start", confidence_ppm=0)


def test_polygon_needs_at_least_three_vertices():
    with pytest.raises(ValueError, match="at least 3"):
        canonicalize_polygon([[0, 0], [10, 0]])
    with pytest.raises(ValueError, match="at least 3"):
        canonicalize_polygon([])
    # Three is the minimum and is valid (a triangle).
    assert canonicalize_polygon([[0, 0], [10, 0], [0, 10]]) == (
        (0, 0),
        (10, 0),
        (0, 10),
    )


def test_polygon_rejects_repeated_vertex():
    # Duplicating the closing point is a repeat, not a closing marker.
    with pytest.raises(ValueError, match="repeat"):
        canonicalize_polygon([[0, 0], [10, 0], [0, 10], [0, 0]])
    with pytest.raises(ValueError, match="repeat"):
        canonicalize_polygon([[0, 0], [10, 0], [10, 0], [0, 10]])


def test_polygon_rejects_zero_area():
    # Collinear.
    with pytest.raises(ValueError, match="zero signed area"):
        canonicalize_polygon([[0, 0], [5, 5], [10, 10]])
    # Symmetric bowtie has zero *signed* area — rejected on area, not shape.
    with pytest.raises(ValueError, match="zero signed area"):
        canonicalize_polygon([[0, 0], [2, 2], [0, 2], [2, 0]])


def test_ccw_polygon_is_reversed_to_clockwise():
    cw = canonicalize_polygon([[0, 0], [10, 0], [10, 10], [0, 10]])
    ccw = canonicalize_polygon([[0, 0], [0, 10], [10, 10], [10, 0]])
    assert cw == ccw == ((0, 0), (10, 0), (10, 10), (0, 10))


def test_rotation_to_lexicographically_lowest_yx_start():
    rotated = canonicalize_polygon([[10, 0], [10, 10], [0, 10], [0, 0]])
    assert rotated == ((0, 0), (10, 0), (10, 10), (0, 10))
    # The (y, x) tie-break matters: (10, 0) and (0, 0) both have y = 0, and
    # the lowest (y, x) is (0, 0), not the first vertex of the input.
    assert rotated[0] == (0, 0)


def test_self_intersecting_polygon_rejected():
    # Asymmetric bowtie: nonzero signed area (A2 = 2) but edges 0 and 2
    # cross at (1, 1).
    with pytest.raises(ValueError, match="self-intersecting"):
        canonicalize_polygon([[0, 0], [3, 3], [0, 2], [2, 0]])


def test_bbox_must_be_exact_envelope_of_polygon():
    with pytest.raises(ValueError, match="exact axis-aligned envelope"):
        Region(
            page_ordinal=0,
            bbox_ppm=[0, 0, 10, 11],
            continuation="start",
            confidence_ppm=0,
            polygon_ppm=[[0, 0], [10, 0], [10, 10], [0, 10]],
        )
    ok = Region(
        page_ordinal=0,
        bbox_ppm=(0, 0, 10, 10),
        continuation="start",
        confidence_ppm=0,
        polygon_ppm=[[0, 0], [10, 0], [10, 10], [0, 10]],
    )
    assert ok.polygon_ppm == ((0, 0), (10, 0), (10, 10), (0, 10))
    assert bbox_envelope(ok.polygon_ppm) == (0, 0, 10, 10)


def test_ownership_point_is_floor_of_half_open_center():
    # Single-pixel box: [0, 1) owns pixel 0, not 0.5.
    one = Region(page_ordinal=3, bbox_ppm=[0, 0, 1, 1], continuation="end", confidence_ppm=0)
    assert region_ownership_point(one) == (3, 0, 0)
    wide = Region(
        page_ordinal=2,
        bbox_ppm=[0, 0, 10, 10],
        continuation="start",
        confidence_ppm=0,
    )
    assert region_ownership_point(wide) == (2, 4, 4)
    offset = Region(
        page_ordinal=0,
        bbox_ppm=[10, 20, 110, 120],
        continuation="middle",
        confidence_ppm=0,
    )
    assert region_ownership_point(offset) == (0, 59, 69)


def test_comparison_sort_key_orders_page_top_left_bottom_right():
    a = Region(page_ordinal=1, bbox_ppm=[10, 20, 30, 40], continuation="start", confidence_ppm=0)
    b = Region(page_ordinal=1, bbox_ppm=[10, 20, 30, 40], continuation="end", confidence_ppm=0)
    c = Region(page_ordinal=2, bbox_ppm=[0, 0, 30, 40], continuation="start", confidence_ppm=0)
    assert comparison_sort_key(a) == (1, 20, 10, 40, 30)
    assert comparison_sort_key(a) == comparison_sort_key(b)
    assert comparison_sort_key(a) < comparison_sort_key(c)


def test_collinear_intermediate_vertex_is_preserved():
    canonical = canonicalize_polygon([[0, 0], [5, 0], [10, 0], [10, 10], [0, 10]])
    assert canonical == ((0, 0), (5, 0), (10, 0), (10, 10), (0, 10))


def test_region_is_frozen():
    region = Region(page_ordinal=0, bbox_ppm=[0, 0, 10, 10], continuation="start", confidence_ppm=0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        region.page_ordinal = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        region.confidence_ppm = 1
