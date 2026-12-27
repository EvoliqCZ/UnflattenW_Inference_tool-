"""Region maps: format, protected mask in raster order, keyed JSON cache."""

from __future__ import annotations

import json

import pytest
import torch

from unflatten.model.visual_compression.region_maps import (
    SCHEMA_ID,
    RegionBox,
    RegionMap,
    RegionMapMismatch,
    protected_mask,
    read_region_map,
    region_map_path,
    write_region_map,
)

CK = "c" * 64
CK2 = "d" * 64
RS = "ab" + "1" * 62
RULE = dict(labels=("table", "picture"), min_score=0.5, margin_tokens=0)


def _map(*boxes: RegionBox, w: int = 600, h: int = 400) -> RegionMap:
    return RegionMap(
        raster_sha256=RS,
        layout_checkpoint_sha256=CK,
        width_px=w,
        height_px=h,
        boxes=tuple(boxes),
    )


def _grid(mask: torch.Tensor) -> list[list[int]]:
    return mask.reshape(4, 6).to(torch.int8).tolist()


def _cells(mask: torch.Tensor) -> set[tuple[int, int]]:
    return {(r, c) for r in range(4) for c in range(6) if mask.reshape(4, 6)[r, c]}


def test_protected_mask_box_inside_one_cell_marks_that_cell_only():
    # cells are 100 x 100 px
    m = protected_mask(_map(RegionBox("table", 0.9, (110.0, 210.0, 190.0, 290.0))), (4, 6), **RULE)
    assert m.dtype == torch.bool and m.shape == (24,)
    assert _cells(m) == {(2, 1)}


def test_protected_mask_box_ending_on_cell_edge_does_not_touch_next_cell():
    m = protected_mask(_map(RegionBox("table", 0.9, (100.0, 100.0, 300.0, 200.0))), (4, 6), **RULE)
    assert _cells(m) == {(1, 1), (1, 2)}


def test_protected_mask_margin_one_grows_each_side():
    rule = dict(RULE, margin_tokens=1)
    m = protected_mask(_map(RegionBox("table", 0.9, (210.0, 110.0, 290.0, 190.0))), (4, 6), **rule)
    assert _cells(m) == {(r, c) for r in (0, 1, 2) for c in (1, 2, 3)}


def test_protected_mask_margin_clamps_at_page_edge():
    rule = dict(RULE, margin_tokens=1)
    m = protected_mask(_map(RegionBox("table", 0.9, (0.0, 0.0, 50.0, 50.0))), (4, 6), **rule)
    assert _cells(m) == {(0, 0), (0, 1), (1, 0), (1, 1)}


def test_protected_mask_low_score_and_unselected_label_ignored():
    m = protected_mask(
        _map(
            RegionBox("table", 0.49, (0.0, 0.0, 600.0, 400.0)),
            RegionBox("page_header", 0.99, (0.0, 0.0, 600.0, 400.0)),
        ),
        (4, 6),
        **RULE,
    )
    assert not m.any()


def test_protected_mask_score_equal_to_threshold_is_selected():
    m = protected_mask(_map(RegionBox("picture", 0.5, (0.0, 0.0, 50.0, 50.0))), (4, 6), **RULE)
    assert _cells(m) == {(0, 0)}


def test_protected_mask_no_boxes_all_false():
    m = protected_mask(_map(), (4, 6), **RULE)
    assert m.shape == (24,) and not m.any()


def test_protected_mask_box_larger_than_page_all_true():
    m = protected_mask(_map(RegionBox("table", 0.9, (-50.0, -50.0, 900.0, 900.0))), (4, 6), **RULE)
    assert m.all()


def test_protected_mask_is_row_major_raster_order():
    m = protected_mask(_map(RegionBox("table", 0.9, (410.0, 110.0, 450.0, 150.0))), (4, 6), **RULE)
    assert m.nonzero().flatten().tolist() == [1 * 6 + 4]


def test_protected_mask_rule_arguments_have_no_default():
    with pytest.raises(TypeError):
        protected_mask(_map(), (4, 6))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        protected_mask(_map(), (4, 6), labels=("table",), min_score=0.5)  # type: ignore[call-arg]


def test_cache_path_layout():
    p = region_map_path("/cache", layout_checkpoint_sha256=CK, raster_sha256=RS)
    assert p.parts[-3:] == (CK, "ab", RS + ".json")


def test_cache_round_trip(tmp_path):
    rm = _map(
        RegionBox("table", 0.9, (1.0, 2.0, 3.0, 4.0)),
        RegionBox("picture", 0.7, (5.0, 6.0, 7.0, 8.0)),
    )
    path = write_region_map(tmp_path, rm)
    assert path == region_map_path(tmp_path, layout_checkpoint_sha256=CK, raster_sha256=RS)
    assert json.loads(path.read_text())["schema"] == SCHEMA_ID
    assert read_region_map(tmp_path, layout_checkpoint_sha256=CK, raster_sha256=RS) == rm


def test_cache_missing_file_returns_none(tmp_path):
    assert read_region_map(tmp_path, layout_checkpoint_sha256=CK, raster_sha256=RS) is None


def test_cache_empty_box_list_round_trips_as_a_map_not_none(tmp_path):
    write_region_map(tmp_path, _map())
    got = read_region_map(tmp_path, layout_checkpoint_sha256=CK, raster_sha256=RS)
    assert got is not None and got.boxes == ()


def test_cache_file_stored_under_other_checkpoint_raises(tmp_path):
    path = write_region_map(tmp_path, _map())
    wrong = region_map_path(tmp_path, layout_checkpoint_sha256=CK2, raster_sha256=RS)
    wrong.parent.mkdir(parents=True)
    wrong.write_bytes(path.read_bytes())
    with pytest.raises(RegionMapMismatch):
        read_region_map(tmp_path, layout_checkpoint_sha256=CK2, raster_sha256=RS)


def test_cache_file_with_other_raster_hash_raises(tmp_path):
    path = write_region_map(tmp_path, _map())
    other = "ab" + "2" * 62
    wrong = region_map_path(tmp_path, layout_checkpoint_sha256=CK, raster_sha256=other)
    wrong.write_bytes(path.read_bytes())
    with pytest.raises(RegionMapMismatch):
        read_region_map(tmp_path, layout_checkpoint_sha256=CK, raster_sha256=other)


def test_cache_wrong_schema_or_extra_field_raises(tmp_path):
    path = write_region_map(tmp_path, _map(RegionBox("table", 0.9, (1.0, 2.0, 3.0, 4.0))))
    data = json.loads(path.read_text())
    bad = dict(data, schema="unflatten.vc1-region-map/v0")
    path.write_text(json.dumps(bad))
    with pytest.raises(RegionMapMismatch):
        read_region_map(tmp_path, layout_checkpoint_sha256=CK, raster_sha256=RS)
    bad = json.loads(json.dumps(data))
    bad["boxes"][0]["text"] = "hello"
    path.write_text(json.dumps(bad))
    with pytest.raises(RegionMapMismatch):
        read_region_map(tmp_path, layout_checkpoint_sha256=CK, raster_sha256=RS)


def test_cache_unparseable_file_raises_not_none(tmp_path):
    path = write_region_map(tmp_path, _map())
    path.write_text("{not json")
    with pytest.raises(RegionMapMismatch):
        read_region_map(tmp_path, layout_checkpoint_sha256=CK, raster_sha256=RS)


def test_write_refuses_text_bearing_extra_field(tmp_path):
    box = RegionBox("table", 0.9, (1.0, 2.0, 3.0, 4.0))
    object.__setattr__(box, "text", "secret words")
    with pytest.raises(ValueError, match="text"):
        write_region_map(tmp_path, _map(box))
    assert not list(tmp_path.rglob("*.json"))


def test_write_refuses_to_replace_different_content_but_accepts_identical(tmp_path):
    rm = _map(RegionBox("table", 0.9, (1.0, 2.0, 3.0, 4.0)))
    write_region_map(tmp_path, rm)
    write_region_map(tmp_path, rm)
    other = _map(RegionBox("table", 0.8, (1.0, 2.0, 3.0, 4.0)))
    with pytest.raises(RegionMapMismatch):
        write_region_map(tmp_path, other)
    assert read_region_map(tmp_path, layout_checkpoint_sha256=CK, raster_sha256=RS) == rm


@pytest.mark.parametrize("bbox", [(5.0, 0.0, 4.0, 10.0), (0.0, 5.0, 10.0, 4.0)])
def test_write_refuses_inverted_box(tmp_path, bbox):
    with pytest.raises(ValueError, match="ordered"):
        write_region_map(tmp_path, _map(RegionBox("table", 0.9, bbox)))
    assert not list(tmp_path.rglob("*.json"))


@pytest.mark.parametrize("bbox", [[5.0, 0.0, 4.0, 10.0], [0.0, 5.0, 10.0, 4.0]])
def test_read_inverted_box_raises_mismatch(tmp_path, bbox):
    path = write_region_map(tmp_path, _map(RegionBox("table", 0.9, (1.0, 2.0, 3.0, 4.0))))
    data = json.loads(path.read_text())
    data["boxes"][0]["bbox_px"] = bbox
    path.write_text(json.dumps(data))
    with pytest.raises(RegionMapMismatch):
        read_region_map(tmp_path, layout_checkpoint_sha256=CK, raster_sha256=RS)


@pytest.mark.parametrize("bad", [5, None, "abcd", [1, 2, 3], ["a", 1, 2, 3]])
def test_read_malformed_bbox_type_raises_mismatch_not_typeerror(tmp_path, bad):
    path = write_region_map(tmp_path, _map(RegionBox("table", 0.9, (1.0, 2.0, 3.0, 4.0))))
    data = json.loads(path.read_text())
    data["boxes"][0]["bbox_px"] = bad
    path.write_text(json.dumps(data))
    with pytest.raises(RegionMapMismatch):
        read_region_map(tmp_path, layout_checkpoint_sha256=CK, raster_sha256=RS)
