"""Table crops from the MoE regions and the page raster (synthetic pages only)."""

from __future__ import annotations

import io

import pytest
from PIL import Image, ImageDraw

from unflatten.eval.sealed_pages import (
    NodeStateProjection,
    PageDecodeResult,
    SealedRegion,
    SealedRegionPrediction,
)
from unflatten.layout_expert.plan import plan_tables
from unflatten.table_reader import crop


def blank():
    return Image.new("L", (1000, 1400), 255)


def grid(d, x0, y0, x1, y1, rows, cols):
    for k in range(rows + 1):
        y = y0 + (y1 - y0) * k // rows
        d.line([(x0, y), (x1, y)], fill=0, width=3)
    for k in range(cols + 1):
        x = x0 + (x1 - x0) * k // cols
        d.line([(x, y0), (x, y1)], fill=0, width=3)


def near(a, b, tol=6):
    return all(abs(p - q) <= tol for p, q in zip(a, b))


def png_of(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _region(node_id, node_type, box):
    return SealedRegionPrediction(
        node_id, node_type, "region", (SealedRegion(0, box, "complete", 900_000),), 900_000
    )


def fake_page(*tables):
    """`tables`: (id, box_ppm or None, cell_box_ppm or None). Table `id` holds row `id`r and cell
    `id`c."""
    states, regions, ev = (
        [NodeStateProjection("s", "opened_node", "section", None, open_event_index=0)],
        [],
        1,
    )
    for tid, box, cell_box in tables:
        states += [
            NodeStateProjection(tid, "opened_node", "table", "s", open_event_index=ev),
            NodeStateProjection(tid + "r", "opened_node", "row", tid, open_event_index=ev + 1),
            NodeStateProjection(
                tid + "c", "opened_node", "cell", tid + "r", open_event_index=ev + 2
            ),
        ]
        ev += 3
        if box:
            regions.append(_region(tid, "table", box))
        if cell_box:
            regions.append(_region(tid + "c", "cell", cell_box))
    return PageDecodeResult(
        document_bundle_id="b",
        outcome="terminated",
        node_states=tuple(states),
        region_predictions=tuple(regions),
    )


# --- ported from ops/qwen-tables-20261217/test_ruled_tables.py
# ---------------------------------------------------
def test_detect_framed_grid_returns_its_box():
    im = blank()
    grid(ImageDraw.Draw(im), 100, 100, 600, 300, 3, 2)
    [b] = crop.detect_ruled(im)
    assert near(b, (100, 100, 600, 300))


def test_detect_two_stacked_framed_tables_stay_apart():
    im = blank()
    d = ImageDraw.Draw(im)
    grid(d, 100, 100, 600, 300, 3, 2)
    grid(d, 100, 350, 600, 550, 3, 2)
    assert len(crop.detect_ruled(im)) == 2


def test_detect_rows_only_table_chains_its_lines():
    im = blank()
    d = ImageDraw.Draw(im)
    for y in (500, 540, 580):
        d.line([(100, y), (700, y)], fill=0, width=2)
    [b] = crop.detect_ruled(im)
    assert near(b, (100, 500, 700, 580))


def test_detect_single_underline_and_text_strokes_are_no_table():
    im = blank()
    d = ImageDraw.Draw(im)
    d.line([(100, 900), (500, 900)], fill=0, width=2)
    for x in range(100, 400, 12):
        d.line([(x, 1000), (x, 1030)], fill=0, width=2)
    assert crop.detect_ruled(im) == []


# --- table_crops --------------------------------------------------------------------------------
# -----------------
def test_table_crops_stretches_short_moe_box_to_the_grid():
    im = blank()
    grid(ImageDraw.Draw(im), 100, 100, 600, 500, 4, 3)
    [c] = crop.table_crops(fake_page(("t", (100_000, 71_428, 600_000, 142_857), None)), png_of(im))
    assert c.local_node_id == "t" and c.box_px[3] >= 500 and c.source == "ruled"


def test_table_crops_two_tables_one_page_keep_their_own_boxes():
    im = blank()
    d = ImageDraw.Draw(im)
    grid(d, 100, 100, 600, 300, 3, 2)
    grid(d, 100, 340, 600, 540, 3, 2)
    page = fake_page(
        ("a", (100_000, 71_428, 600_000, 214_285), None),
        ("b", (100_000, 242_857, 600_000, 385_714), None),
    )
    a, b = crop.table_crops(page, png_of(im))
    assert (a.local_node_id, b.local_node_id) == ("a", "b")
    assert a.box_px[3] < 340 and b.box_px[1] > 300  # neither crop reaches into the other table
    assert a.box_px[1] <= 100 and b.box_px[3] >= 540


def test_table_crops_column_edges_from_vertical_lines():
    im = blank()
    grid(ImageDraw.Draw(im), 100, 100, 600, 500, 4, 3)
    [c] = crop.table_crops(fake_page(("t", (100_000, 71_428, 600_000, 357_142), None)), png_of(im))
    assert len(c.column_edges_ppm) == 4
    assert list(c.column_edges_ppm) == sorted(c.column_edges_ppm)
    assert c.column_edges_ppm[0] <= 20_000 and c.column_edges_ppm[-1] >= 980_000


def test_table_crops_no_vertical_lines_gives_no_column_edges():
    im = blank()
    d = ImageDraw.Draw(im)
    for y in (500, 540, 580):
        d.line([(100, y), (700, y)], fill=0, width=2)
    [c] = crop.table_crops(fake_page(("t", (100_000, 357_142, 700_000, 414_285), None)), png_of(im))
    assert c.column_edges_ppm == ()


def test_table_crops_table_without_any_box_is_skipped():
    page = fake_page(("t", None, None), ("u", (100_000, 71_428, 600_000, 142_857), None))
    assert [c.local_node_id for c in crop.table_crops(page, png_of(blank()))] == ["u"]


def test_table_crops_uses_cell_union_when_the_table_has_no_box():
    im = blank()
    page = fake_page(("t", None, (100_000, 71_428, 600_000, 142_857)))
    [c] = crop.table_crops(page, png_of(im))
    assert c.source == "moe" and c.column_edges_ppm == ()
    assert near(c.box_px, (100, 100, 600, 200), tol=10)


# --- table_crops with layout expert boxes (RFC004-ERRATA-016 E2 rule 1) --------------------------
def _two_grids():
    im = blank()
    d = ImageDraw.Draw(im)
    grid(d, 100, 100, 600, 500, 4, 3)
    grid(d, 100, 600, 600, 800, 3, 2)
    return png_of(im)


def test_table_crops_without_expert_tables_is_todays_result():
    page = fake_page(
        ("a", (100_000, 71_428, 600_000, 142_857), None),
        ("b", (100_000, 428_571, 600_000, 500_000), None),
    )
    today = (
        crop.TableCrop("a", (94, 94, 607, 507), "ruled", (12671, 336257, 661793, 987329)),
        crop.TableCrop("b", (94, 594, 607, 807), "ruled", (12671, 500000, 987329)),
    )  # literal taken from the code before expert_tables existed
    assert crop.table_crops(page, _two_grids()) == today
    assert crop.table_crops(page, _two_grids(), None) == today


def test_table_crops_matched_expert_box_replaces_the_moe_box_and_names_its_source():
    im = blank()
    grid(ImageDraw.Draw(im), 100, 100, 600, 500, 4, 3)
    page = fake_page(("d1", (100_000, 71_428, 600_000, 142_857), None))
    [c] = crop.table_crops(page, png_of(im), [(100, 100, 600, 500)])
    assert (c.local_node_id, c.source) == ("d1", "expert")
    assert c.box_px[3] >= 498


def test_table_crops_expert_box_without_a_moe_table_becomes_a_new_crop():
    im = blank()
    grid(ImageDraw.Draw(im), 100, 100, 600, 500, 4, 3)
    crops = crop.table_crops(fake_page(), png_of(im), [(100, 100, 600, 500)])
    assert [(c.local_node_id, c.source) for c in crops] == [("le.t0", "expert_new")]
    assert near(crops[0].box_px, (94, 94, 607, 507))


def test_table_crops_new_crops_come_after_moe_ones_numbered_by_expert_index():
    page = fake_page(("a", (100_000, 71_428, 600_000, 142_857), None))
    expert = [(100, 600, 600, 800), (100, 100, 600, 500)]
    crops = crop.table_crops(page, _two_grids(), expert)
    got = [(c.local_node_id, c.source) for c in crops]
    assert got == [("a", "expert"), ("le.t0", "expert_new")]


def test_table_crops_expert_box_overlapping_a_table_it_does_not_match_gets_no_crop():
    page = fake_page(("a", (100_000, 71_428, 600_000, 357_142), None))
    crops = crop.table_crops(page, png_of(blank()), [(400, 300, 900, 700)])
    assert [(c.local_node_id, c.source) for c in crops] == [("a", "moe")]


def test_table_crops_unmatched_moe_table_keeps_ruled_detection_when_expert_boxes_exist():
    page = fake_page(
        ("a", (100_000, 71_428, 600_000, 142_857), None),
        ("b", (100_000, 428_571, 600_000, 500_000), None),
    )
    crops = crop.table_crops(page, _two_grids(), [(100, 100, 600, 500)])
    assert [(c.local_node_id, c.source) for c in crops] == [("a", "expert"), ("b", "ruled")]


def _tall_grid_png():
    im = blank()
    grid(ImageDraw.Draw(im), 100, 100, 600, 1300, 3, 2)
    return png_of(im)


def test_table_crops_new_expert_box_is_stretched_along_the_borders():
    [c] = crop.table_crops(fake_page(), _tall_grid_png(), [(100, 100, 600, 500)])
    assert (c.local_node_id, c.source) == ("le.t0", "expert_new")
    assert c.box_px[3] >= 1298


def test_table_crops_matched_expert_box_is_stretched_along_the_borders():
    page = fake_page(("a", (100_000, 71_428, 600_000, 357_142), None))
    [c] = crop.table_crops(page, _tall_grid_png(), [(100, 100, 600, 500)])
    assert (c.local_node_id, c.source) == ("a", "expert")
    assert c.box_px[3] >= 1298


# --- table-repair.v0: C1 (lost rows) and C2 (crop runs into the next table) ----------------------
def _ppm(box):
    """A pixel box of the 1000 x 1400 page as ppm that converts back to the same pixels."""
    x0, y0, x1, y1 = box
    return (x0 * 1000, -(-y0 * 10**6 // 1400), x1 * 1000, y1 * 10**6 // 1400)


def rows_page(*tables):
    """`tables`: (id, own box px, [row boxes px]). Row `id`r<i> holds cell, paragraph and run;
    the row's box is the region of one of the three, in turn."""
    states, regions, ev = (
        [NodeStateProjection("s", "opened_node", "section", None, open_event_index=0)],
        [],
        1,
    )
    for tid, own, rows in tables:
        states.append(NodeStateProjection(tid, "opened_node", "table", "s", open_event_index=ev))
        regions.append(_region(tid, "table", _ppm(own)))
        ev += 1
        for i, box in enumerate(rows):
            parent = tid
            chain = []
            kinds = (("r", "row"), ("c", "cell"), ("p", "paragraph"), ("t", "run"))
            for suffix, node_type in kinds:
                node_id = f"{tid}{suffix}{i}"
                states.append(NodeStateProjection(
                    node_id, "opened_node", node_type, parent, open_event_index=ev
                ))
                parent, ev = node_id, ev + 1
                chain.append((node_id, node_type))
            node_id, node_type = chain[1 + i % 3]
            regions.append(_region(node_id, node_type, _ppm(box)))
    return PageDecodeResult(
        document_bundle_id="b",
        outcome="terminated",
        node_states=tuple(states),
        region_predictions=tuple(regions),
    )


def _boxes(crops):
    return {c.local_node_id: (c.box_px, c.source) for c in crops}


# literals: the output of `table_crops` before table-repair.v0 existed
def _one_grid():
    im = blank()
    grid(ImageDraw.Draw(im), 100, 100, 600, 500, 4, 3)
    return png_of(im)


def _close_grids():
    im = blank()
    d = ImageDraw.Draw(im)
    grid(d, 100, 100, 600, 300, 3, 2)
    grid(d, 100, 340, 600, 540, 3, 2)
    return png_of(im)


def _row_lines():
    im = blank()
    d = ImageDraw.Draw(im)
    for y in (500, 540, 580):
        d.line([(100, y), (700, y)], fill=0, width=2)
    return png_of(im)


_THREE = (12671, 336257, 661793, 987329)
_TWO = (12671, 500000, 987329)
_SHORT = (100_000, 71_428, 600_000, 142_857)
_FULL = (100_000, 71_428, 600_000, 357_142)
_LOWER = (100_000, 428_571, 600_000, 500_000)
_BEFORE = {
    "stretched": (
        lambda: fake_page(("t", _SHORT, None)), _one_grid, None,
        [("t", (94, 94, 607, 507), "ruled", _THREE)],
    ),
    "two_tables": (
        lambda: fake_page(
            ("a", (100_000, 71_428, 600_000, 214_285), None),
            ("b", (100_000, 242_857, 600_000, 385_714), None),
        ),
        _close_grids, None,
        [("a", (94, 94, 607, 338), "ruled", _TWO), ("b", (94, 334, 607, 547), "ruled", _TWO)],
    ),
    "column_edges": (
        lambda: fake_page(("t", _FULL, None)), _one_grid, None,
        [("t", (94, 94, 607, 507), "ruled", _THREE)],
    ),
    "no_vertical_lines": (
        lambda: fake_page(("t", (100_000, 357_142, 700_000, 414_285), None)), _row_lines, None,
        [("t", (95, 495, 706, 587), "ruled", ())],
    ),
    "table_without_box": (
        lambda: fake_page(("t", None, None), ("u", _SHORT, None)), lambda: png_of(blank()), None,
        [("u", (95, 94, 605, 205), "moe", ())],
    ),
    "cell_union": (
        lambda: fake_page(("t", None, _SHORT)), lambda: png_of(blank()), None,
        [("t", (95, 94, 605, 205), "moe", ())],
    ),
    "two_grids": (
        lambda: fake_page(("a", _SHORT, None), ("b", _LOWER, None)), _two_grids, None,
        [("a", (94, 94, 607, 507), "ruled", _THREE), ("b", (94, 594, 607, 807), "ruled", _TWO)],
    ),
    "matched_expert": (
        lambda: fake_page(("d1", _SHORT, None)), _one_grid, [(100, 100, 600, 500)],
        [("d1", (94, 94, 607, 507), "expert", _THREE)],
    ),
    "expert_new": (
        fake_page, _one_grid, [(100, 100, 600, 500)],
        [("le.t0", (94, 94, 607, 507), "expert_new", _THREE)],
    ),
    "new_after_moe": (
        lambda: fake_page(("a", _SHORT, None)), _two_grids,
        [(100, 600, 600, 800), (100, 100, 600, 500)],
        [("a", (94, 94, 607, 507), "expert", _THREE),
         ("le.t0", (94, 594, 607, 807), "expert_new", _TWO)],
    ),
    "overlap_no_match": (
        lambda: fake_page(("a", _FULL, None)), lambda: png_of(blank()), [(400, 300, 900, 700)],
        [("a", (95, 94, 605, 505), "moe", ())],
    ),
    "unmatched_ruled": (
        lambda: fake_page(("a", _SHORT, None), ("b", _LOWER, None)), _two_grids,
        [(100, 100, 600, 500)],
        [("a", (94, 94, 607, 507), "expert", _THREE), ("b", (94, 594, 607, 807), "ruled", _TWO)],
    ),
    "tall_new": (
        fake_page, _tall_grid_png, [(100, 100, 600, 500)],
        [("le.t0", (94, 94, 607, 1307), "expert_new", _TWO)],
    ),
    "tall_matched": (
        lambda: fake_page(("a", _FULL, None)), _tall_grid_png, [(100, 100, 600, 500)],
        [("a", (94, 94, 607, 1307), "expert", _TWO)],
    ),
}


@pytest.mark.parametrize("name", sorted(_BEFORE))
def test_table_crops_repair_off_same_as_before(name):
    page, png, expert, before = _BEFORE[name]
    want = tuple(crop.TableCrop(*c) for c in before)
    assert crop.table_crops(page(), png(), expert) == want
    assert crop.table_crops(page(), png(), expert, repair=False) == want


# expert box of the table whose first rows it misses, on a page without ruling lines
_A = (100, 145, 600, 400)
_FIRST_ROWS = [(100, 100, 600, 140), (100, 150, 600, 190), (100, 200, 600, 240)]


def test_table_crops_own_box_covers_first_row_takes_expert_box_and_row():
    # row 0 is near the expert box only after row 1 was taken: the growth repeats
    rows = [(100, 60, 600, 95), *_FIRST_ROWS]
    page, png = rows_page(("a", rows[0], rows)), png_of(blank())
    off = _boxes(crop.table_crops(page, png, [_A]))
    assert [(k, v[1]) for k, v in off.items()] == [("a", "moe"), ("le.t0", "expert_new")]
    on = _boxes(crop.table_crops(page, png, [_A], repair=True))
    assert on == {"a": ((95, 55, 605, 405), "expert")}


def _on_as_off(page, expert):
    """With the flag on every crop is today's."""
    png = png_of(blank())
    off = crop.table_crops(page, png, expert)
    assert crop.table_crops(page, png, expert, repair=True) == off
    return _boxes(off)


def test_table_crops_row_mostly_in_the_lower_expert_box_match_dropped():
    """The row drops both matches: `a` does not hold it, and it lies in `b`'s crop."""
    b = (100, 450, 600, 600)
    b_rows = [(100, 405, 600, 440), (100, 450, 600, 490), (100, 500, 600, 540)]
    wrong = (100, 420, 600, 490)  # of table a, but mostly in b's expert box
    page = rows_page(
        ("a", _FIRST_ROWS[0], [*_FIRST_ROWS, wrong]), ("b", b_rows[0], b_rows)
    )
    assert set(_on_as_off(page, [_A, b])) == {"a", "b", "le.t0", "le.t1"}


def test_table_crops_row_in_an_expert_table_of_its_own_match_dropped():
    b = (100, 420, 600, 600)
    page = rows_page(("a", _FIRST_ROWS[0], [*_FIRST_ROWS, (100, 430, 600, 470)]))
    assert set(_on_as_off(page, [_A, b])) == {"a", "le.t0", "le.t1"}


def test_table_crops_row_mostly_in_a_side_expert_box_match_dropped():
    a, c = (100, 145, 400, 400), (450, 145, 900, 400)
    page = rows_page(
        ("a", (100, 100, 400, 140), [(100, 150, 400, 190), (380, 300, 900, 340)]), ("c", c, [])
    )
    assert _on_as_off(page, [a, c])["a"][1] == "moe"


def test_table_crops_row_box_far_from_expert_box_match_dropped():
    far = (50, 500, 900, 700)  # 100 px below the expert box (limit 42), not higher than it
    page = rows_page(("a", _FIRST_ROWS[0], [*_FIRST_ROWS, far]))
    assert _on_as_off(page, [_A])["a"][1] == "moe"


def test_table_crops_row_box_higher_than_expert_box_match_dropped():
    wrong = (50, 350, 900, 650)  # overlaps the expert box (255 px high) and is 300 px high
    page = rows_page(("a", _FIRST_ROWS[0], [*_FIRST_ROWS, wrong]))
    assert _on_as_off(page, [_A])["a"][1] == "moe"
    as_high = (50, 350, 900, 605)  # exactly as high: taken
    page = rows_page(("a", _FIRST_ROWS[0], [*_FIRST_ROWS, as_high]))
    on = _boxes(crop.table_crops(page, png_of(blank()), [_A], repair=True))
    assert on == {"a": ((45, 95, 905, 610), "expert")}


def test_table_crops_grown_box_stops_at_the_next_expert_table():
    b = (100, 420, 600, 600)
    partly = (100, 380, 600, 450)  # under half of it in b: taken, then cut at b's top
    page = rows_page(("a", _FIRST_ROWS[0], [*_FIRST_ROWS, partly]))
    on = _boxes(crop.table_crops(page, png_of(blank()), [_A, b], repair=True))
    assert on["a"] == ((95, 95, 605, 419), "expert")


@pytest.mark.parametrize(("top", "source"), [(380, "expert"), (381, "moe")])
def test_table_crops_row_half_outside_the_final_crop_match_dropped(top, source):
    """The crop ends at 419: 39 of 77 px of the row in it keep the match, 38 of 76 do not."""
    b = (100, 420, 600, 600)
    page = rows_page(("a", _FIRST_ROWS[0], [*_FIRST_ROWS, (100, top, 600, 457)]))
    on = _boxes(crop.table_crops(page, png_of(blank()), [_A, b], repair=True))
    assert on["a"][1] == source
    assert ("le.t0" in on) == (source == "moe")  # the box the match gives back is read as new


@pytest.mark.parametrize(("top", "source"), [(385, "expert"), (384, "moe")])
def test_table_crops_other_paragraph_mostly_in_the_crop_match_dropped(top, source):
    """The crop ends at 405: a paragraph half in it is left alone, one more px is not."""
    page = rows_page(("a", _FIRST_ROWS[0], _FIRST_ROWS))
    states = (*page.node_states, NodeStateProjection("q", "opened_node", "paragraph", "s", 99))
    regions = (*page.region_predictions, _region("q", "paragraph", _ppm((100, top, 600, top + 40))))
    page = PageDecodeResult(
        document_bundle_id="b", outcome="terminated", node_states=states,
        region_predictions=regions,
    )
    on = _boxes(crop.table_crops(page, png_of(blank()), [_A], repair=True))
    assert on["a"][1] == source


def test_table_crops_list_with_its_only_region_on_itself_match_dropped():
    page = rows_page(("a", _FIRST_ROWS[0], _FIRST_ROWS))
    states = (*page.node_states, NodeStateProjection("l", "opened_node", "list", "s", 99))
    regions = (*page.region_predictions, _region("l", "list", _ppm((100, 300, 600, 340))))
    page = PageDecodeResult(
        document_bundle_id="b", outcome="terminated", node_states=states,
        region_predictions=regions,
    )
    assert _on_as_off(page, [_A])["a"][1] == "moe"


def test_table_crops_match_needs_a_row_mostly_in_the_expert_box():
    """The union of the own box and the row covers the expert box; the row itself lies mostly
    below it."""
    page = rows_page(("a", _FIRST_ROWS[0], [(100, 360, 600, 450)]))
    assert _on_as_off(page, [_A])["a"][1] == "moe"


@pytest.mark.parametrize(
    ("steer", "side"),
    [
        ((100, 600, 600, 640), []),  # far below the expert box
        ((100, 200, 600, 1000), []),  # higher than the expert box
        ((400, 360, 900, 400), [(620, 145, 900, 400)]),  # mostly in another expert box
    ],
    ids=["far", "tall", "other_box"],
)
def test_rematch_by_rows_row_the_growth_would_not_take_does_not_steer_the_match(steer, side):
    """Without the filter table `a` would take the expert box from table `b`, whose rows do
    match it."""
    b_rows = [(100, y, 600, y + 40) for y in (100, 150, 200, 250, 300)]
    tables = [("a", (100, 0, 600, 40)), ("b", b_rows[0])]
    rows = {"a": [(100, 150, 600, 190), steer], "b": b_rows}
    experts = [_A, *side]
    got = crop._rematch_by_rows(
        plan_tables(tables, experts), tables, rows, experts, experts.__getitem__, 1400
    )
    assert got["b"] == 0


def test_table_crops_other_table_with_only_its_own_box_in_the_crop_match_dropped():
    first, beside = (100, 100, 340, 140), (360, 100, 600, 140)  # above the expert box
    page = rows_page(("a", first, [first, *_FIRST_ROWS[1:]]), ("b", beside, []))
    assert _on_as_off(page, [_A])["a"][1] == "moe"
    page = rows_page(("a", first, [first, *_FIRST_ROWS[1:]]))
    assert _boxes(crop.table_crops(page, png_of(blank()), [_A], repair=True))["a"][1] == "expert"


def test_table_crops_matched_table_keeps_todays_expert_box_and_the_new_one_stays():
    b = (100, 420, 600, 600)
    page = rows_page(("a", _A, [*_FIRST_ROWS, (100, 410, 600, 700)]))
    png = png_of(blank())
    off = crop.table_crops(page, png, [_A, b])
    assert [c.local_node_id for c in off] == ["a", "le.t1"]
    assert crop.table_crops(page, png, [_A, b], repair=True) == off


def _touching_grids():
    im = blank()
    d = ImageDraw.Draw(im)
    grid(d, 100, 100, 600, 300, 3, 2)
    grid(d, 100, 303, 600, 500, 3, 2)
    return png_of(im)


@pytest.mark.parametrize("matched", [False, True])
def test_table_crops_touching_expert_tables_stretch_stops_at_neighbour(matched):
    upper, lower = (100, 100, 600, 300), (100, 303, 600, 500)
    page = (
        fake_page(("a", _ppm(upper), None), ("b", _ppm(lower), None)) if matched else fake_page()
    )
    off = crop.table_crops(page, _touching_grids(), [upper, lower])
    assert off[0].box_px[3] >= 500 and off[1].box_px[1] <= 100  # today: one runs into the other
    a, b = crop.table_crops(page, _touching_grids(), [upper, lower], repair=True)
    assert 300 <= a.box_px[3] <= 315 and 290 <= b.box_px[1] <= 303
    assert a.box_px[1] <= 100 and b.box_px[3] >= 500


def test_table_crops_stretch_limit_never_shrinks_the_expert_box():
    upper, lower = (100, 100, 600, 300), (100, 290, 600, 500)  # the two boxes overlap
    a, b = crop.table_crops(fake_page(), _touching_grids(), [upper, lower], repair=True)
    assert 300 <= a.box_px[3] <= 315 and b.box_px[1] <= 290


def test_table_crops_limit_is_checked_against_the_predicted_box_not_the_stretched_one():
    """A rule of the upper table runs down into the lower one: the stretched box of the upper
    table lies mostly below the cut, its predicted box above it."""
    im = blank()
    d = ImageDraw.Draw(im)
    grid(d, 100, 100, 600, 300, 1, 1)
    grid(d, 150, 303, 550, 900, 4, 1)
    d.line([(350, 100), (350, 640)], fill=0, width=3)
    upper, lower = (100, 100, 600, 300), (150, 303, 550, 900)
    page = fake_page(("a", _ppm(upper), None), ("b", _ppm(lower), None))
    png = png_of(im)
    off = crop.table_crops(page, png, [upper, lower])
    a, _ = crop.table_crops(page, png, [upper, lower], repair=True)
    assert off[0].box_px[3] >= 640  # today the crop follows the rule down
    assert a.local_node_id == "a" and a.box_px[3] <= 315


@pytest.mark.parametrize(
    ("lower_top", "bottom"),
    [(300, 305), (296, 305), (320, 320)],
    ids=["touching", "overlapping", "apart"],
)
def test_short_of_neighbours_stops_a_margin_outside_the_box_at_the_least(lower_top, bottom):
    upper, lower = (100, 100, 600, 300), (100, lower_top, 600, 500)
    cut = crop._short_of_neighbours((90, 50, 610, 700), [upper, lower], 0, 5)
    assert cut == (90, 50, 610, bottom)
    upper, lower = (100, 100, 600, 600 - lower_top), (100, 300, 600, 500)  # the mirrored pair
    cut = crop._short_of_neighbours((90, 50, 610, 700), [upper, lower], 1, 5)
    assert cut == (90, 600 - bottom, 610, 700)


def test_table_crops_margin_is_not_given_back_beyond_todays_crop():
    """Today's crop of the middle table is clipped at its neighbours too."""
    experts = [(100, 100, 600, 298), (100, 300, 600, 500), (100, 502, 600, 700)]
    png = png_of(blank())
    off = crop.table_crops(fake_page(), png, experts)
    assert off[1].box_px[1] == 299 and off[1].box_px[3] == 501
    assert crop.table_crops(fake_page(), png, experts, repair=True) == off


def test_table_crops_row_beside_the_lower_table_match_dropped():
    upper, lower = (100, 100, 600, 300), (100, 303, 600, 500)
    rows = [(100, 60, 600, 98), (100, 150, 600, 190), (300, 460, 950, 490)]
    page = rows_page(("a", rows[0], rows))
    on = _boxes(crop.table_crops(page, _touching_grids(), [upper, lower], repair=True))
    assert on["a"][1] != "expert" and set(on) == {"a", "le.t0", "le.t1"}


@pytest.mark.parametrize("expert", [None, []])
def test_table_crops_no_expert_table_repair_changes_nothing(expert):
    page = rows_page(("a", _FIRST_ROWS[0], _FIRST_ROWS))
    png = _one_grid()
    off = crop.table_crops(page, png, expert)
    assert off and crop.table_crops(page, png, expert, repair=True) == off
