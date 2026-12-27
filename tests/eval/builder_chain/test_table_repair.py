"""`table-repair.v0`: the policy record of the three rules, and C1 and C2 followed from the crop to
the tree (`table_crops` -> `merge_input_for_service` -> `trr.apply` -> `lem.apply`): no row is
lost and no text doubled. The single rules are tested beside the code they change:
`table_reader.crop`, `table_reader_replace`, `layout_expert_merge`."""

from __future__ import annotations

import dataclasses
import io
from collections import Counter

import pytest

from tests.eval.builder_chain import test_layout_expert_merge as tl
from tests.table_reader import test_crop as tc
from unflatten.assembly import hypothesis as hy
from unflatten.eval.builder_chain import layout_expert_merge as lem
from unflatten.eval.builder_chain import run
from unflatten.eval.builder_chain import table_reader_replace as trr
from unflatten.eval.builder_chain import table_repair as trp
from unflatten.layout_expert import ExpertBox, ExpertPage
from unflatten.table_reader import TableReading, crop


def test_policy_record_ratified_names_its_constants():
    assert trp.policy_record() == {
        "policy_id": "table-repair.v0",
        "status": "RATIFIED",
        "erratum": "docs/rfc/RFC004-ERRATA-028.md",
        "row_gap_ppm": 30_000,
        "row_other_box_max_share_ppm": 500_000,
        "row_in_box_min_share_ppm": 500_000,
        "other_block_in_crop_max_share_ppm": 500_000,
        "rules": [
            "crop_takes_expert_box_and_rows.v0",
            "crop_stops_at_next_expert_table.v0",
            "tab_in_cell_replaced.v0",
        ],
    }


# --- C1 from the crop to the tree ------------------------------------------------------------
# Synthetic page of 1000 x 1400 px; line `i` is a table row or a paragraph with the words of `i`.


def _line(i, shift=0):
    return (100, 100 + 50 * i + shift, 600, 140 + 50 * i + shift)


def _words_of(i):
    return f"w{i}a w{i}b w{i}c"


def _png(*grids):
    """A blank page with the drawn `grids`: (x0, y0, x1, y1, rows, columns)."""
    page = tc.blank()
    for grid in grids:
        tc.grid(tc.ImageDraw.Draw(page), *grid)
    buf = io.BytesIO()
    page.save(buf, "PNG", dpi=(300, 300))
    return buf.getvalue()


def _paragraph_node(node_id, run_id, line):
    run_node = hy.PageNode(run_id, "run", (), _words_of(line), {})
    return hy.PageNode(node_id, "paragraph", (run_node,), None, {})


def _table_node(table_id, lines):
    """One column; ids as `test_crop.rows_page` names them."""
    rows = []
    for i, line in enumerate(lines):
        cell = hy.PageNode(
            f"{table_id}c{i}", "cell",
            (_paragraph_node(f"{table_id}p{i}", f"{table_id}t{i}", line),), None,
            {"/grid_column": 0, "/col_span": 1, "/row_span": 1},
        )
        rows.append(hy.PageNode(f"{table_id}r{i}", "row", (cell,), None, {}))
    return hy.PageNode(table_id, "table", tuple(rows), None, {"/columns/0/width_mpt": 300_000})


def _hypothesis(*blocks):
    section = dataclasses.replace(tl.PAGE.sections[0], children=blocks)
    return dataclasses.replace(tl.PAGE, sections=(section,))


def _with_block(page, kind, node_id, box):
    """`page` with one more paragraph (`kind` "paragraph" or "list") that has a region."""
    states, chain = list(page.node_states), [("s", None)]
    if kind == "list":
        chain += [(f"{node_id}.list", "list"), (f"{node_id}.item", "list_item")]
    chain += [(node_id, "paragraph"), (f"{node_id}.t", "run")]
    for (parent, _), (child, node_type) in zip(chain, chain[1:]):
        states.append(tc.NodeStateProjection(
            child, "opened_node", node_type, parent, open_event_index=len(states) + 100
        ))
    region = tc._region(node_id, "paragraph", tc._ppm(box))
    return dataclasses.replace(
        page, node_states=tuple(states),
        region_predictions=(*page.region_predictions, region),
    )


def _chain(page, hypothesis, experts, lines, *, repair, png=None):
    """The stub reader reads the lines of `lines` whose centre is in the crop."""
    png = png or _png()
    crops = crop.table_crops(page, png, experts, repair=repair)
    readings = []
    for c in crops:
        read = [
            i for i, box in lines.items()
            if c.box_px[1] <= (box[1] + box[3]) // 2 <= c.box_px[3]
        ]
        html = "".join(f"<tr><td>{_words_of(i)}</td></tr>" for i in read or [99])
        readings.append(
            TableReading(c.local_node_id, c, f"<table>{html}</table>", False, None)
        )
    expert = ExpertPage(
        tuple(ExpertBox("table", 900_000, box) for box in experts), 1000, 1400, None
    )
    merge, rest = run.merge_input_for_service(expert, readings, table_repair=repair)
    ids = {s.local_node_id: s.local_node_id for s in page.node_states}
    boxes = lem.node_boxes(page, ids)
    boxes.update(lem.table_boxes_by_id(hypothesis, boxes))
    replaced, counted = trr.apply(hypothesis, rest, ids, set(), allow_tabs=repair)
    result = lem.apply(replaced, merge, boxes=boxes, raster=png)
    return crops, counted, _tree_words(result.hypothesis)


def _tree_words(hypothesis):
    return Counter(
        word
        for section in hypothesis.sections
        for node in lem._preorder(section)
        if node.node_type == "run"
        for word in (node.text or "").split()
    )


def _as_without_the_flag(page, hypothesis, experts, lines, png=None):
    """With the flag on: the crops and the text of the tree of the flag off."""
    off_crops, _, off_words = _chain(page, hypothesis, experts, lines, repair=False, png=png)
    on_crops, _, on_words = _chain(page, hypothesis, experts, lines, repair=True, png=png)
    assert off_words == _tree_words(hypothesis)  # today: nothing lost, nothing doubled
    assert on_words == off_words
    assert on_crops == off_crops


def test_table_crops_own_box_misses_the_expert_box_table_is_replaced_whole():
    """The case C1 is for: the own box covers the first row only."""
    lines = {i: _line(i) for i in range(5)}
    page = tc.rows_page(("a", lines[0], list(lines.values())))
    hypothesis = _hypothesis(_table_node("a", lines))
    experts = [(100, 145, 600, 345)]
    _, off_counts, _ = _chain(page, hypothesis, experts, lines, repair=False)
    crops, on_counts, words = _chain(page, hypothesis, experts, lines, repair=True)
    assert off_counts["table_reader:refused_text_mismatch"] == 1
    assert [(c.local_node_id, c.source) for c in crops] == [("a", "expert")]
    assert on_counts["table_reader:replaced"] == 1
    assert words == _tree_words(hypothesis)


@pytest.mark.parametrize(
    ("shift_from", "experts"),
    [
        (7, [(100, 145, 600, 445), (100, 505, 600, 655)]),  # rows 7-9 in a second expert box
        (8, [(100, 145, 600, 495)]),  # rows 8-9 more than the row gap below, no box of theirs
    ],
    ids=["second_expert_box", "past_the_row_gap"],
)
def test_table_crops_rows_left_outside_the_grown_crop_every_row_stays(shift_from, experts):
    lines = {i: _line(i, 60 if i >= shift_from else 0) for i in range(10)}
    page = tc.rows_page(("a", lines[0], list(lines.values())))
    _as_without_the_flag(page, _hypothesis(_table_node("a", lines)), experts, lines)


@pytest.mark.parametrize("kind", ["paragraph", "list"])
def test_table_crops_text_outside_the_table_in_the_grown_crop_not_doubled(kind):
    lines = {i: _line(i) for i in range(10)}
    page = tc.rows_page(("a", lines[0], [lines[i] for i in range(9)]))
    page = _with_block(page, kind, "q", lines[9])
    block = _paragraph_node("q", "q.t", 9)
    if kind == "list":
        item = hy.PageNode("q.item", "list_item", (block,), None, {})
        block = hy.PageNode("q.list", "list", (item,), None, {})
    hypothesis = _hypothesis(_table_node("a", range(9)), block)
    _as_without_the_flag(page, hypothesis, [(100, 145, 600, 595)], lines)


def test_table_crops_other_table_in_the_grown_crop_not_doubled():
    """A second table of the model beside row 0: above the expert box, inside the grown crop."""
    lines = {i: _line(i) for i in range(6)}
    lines[0], lines[6] = (100, 100, 340, 140), (360, 100, 600, 140)
    page = tc.rows_page(
        ("a", lines[0], [lines[i] for i in range(6)]), ("b", lines[6], [lines[6]])
    )
    hypothesis = _hypothesis(_table_node("a", range(6)), _table_node("b", [6]))
    crops, _, words = _chain(page, hypothesis, [(100, 145, 600, 395)], lines, repair=True)
    assert [c.source for c in crops if c.local_node_id == "a"] == ["moe"]
    assert words == _tree_words(hypothesis)


@pytest.mark.parametrize(
    "own", [_line(0), (100, 100, 600, 240)], ids=["first_row", "whole_table"]
)
def test_table_crops_wrong_tall_row_over_an_unrelated_table_same_as_off(own):
    """A table the expert missed, one row box half a page high, and an unrelated table only the
    expert found lower on the page."""
    lines = {i: _line(i) for i in range(3)}
    low = {10 + i: (100, 800 + 50 * i, 600, 840 + 50 * i) for i in range(3)}
    page = tc.rows_page(("a", own, [lines[0], lines[1], (100, 200, 900, 1000)]))
    for i, box in low.items():
        page = _with_block(page, "paragraph", f"q{i}", box)
    hypothesis = _hypothesis(
        _table_node("a", lines), *(_paragraph_node(f"q{i}", f"q{i}.t", i) for i in low)
    )
    off_crops, _, off_words = _chain(
        page, hypothesis, [(100, 790, 600, 950)], {**lines, **low}, repair=False
    )
    on_crops, _, on_words = _chain(
        page, hypothesis, [(100, 790, 600, 950)], {**lines, **low}, repair=True
    )
    assert on_crops == off_crops and on_words == off_words


@pytest.mark.parametrize("row_0", [None, _line(1)], ids=["no_region", "region_on_row_1"])
def test_table_crops_row_0_known_only_from_the_own_box_stays(row_0):
    """The own box covers row 0; the row itself has no region, or one that lies on row 1."""
    lines = {i: _line(i) for i in range(5)}
    rows = [row_0 or _line(0), *(lines[i] for i in range(1, 5))]
    page = tc.rows_page(("a", lines[0], rows))
    if row_0 is None:
        page = dataclasses.replace(page, region_predictions=tuple(
            r for r in page.region_predictions if r.local_node_id != "ac0"
        ))
    _as_without_the_flag(page, _hypothesis(_table_node("a", lines)), [(100, 145, 600, 345)], lines)


def test_table_crops_other_tables_row_in_the_grown_crop_not_doubled():
    """Row 0 of table `b` lies beside row 0 of `a`, its row 1 far below: only the row of `b` is
    mostly in the grown crop, not `b` as a whole."""
    lines = {i: _line(i) for i in range(6)}
    lines[0], lines[6], lines[7] = (100, 100, 340, 140), (360, 100, 600, 140), (360, 900, 600, 940)
    page = tc.rows_page(
        ("a", lines[0], [lines[i] for i in range(6)]), ("b", lines[7], [lines[6], lines[7]])
    )
    hypothesis = _hypothesis(_table_node("a", range(6)), _table_node("b", [6, 7]))
    crops, _, words = _chain(page, hypothesis, [(100, 145, 600, 395)], lines, repair=True)
    assert [c.source for c in crops if c.local_node_id == "a"] == ["moe"]
    assert words == _tree_words(hypothesis)


# --- C2 from the crop to the tree ------------------------------------------------------------


def test_table_crops_one_table_split_by_the_expert_keeps_every_row():
    lines = {i: _line(i) for i in range(8)}
    page = tc.rows_page(("a", (100, 100, 600, 490), list(lines.values())))
    png = _png((97, 96, 603, 494, 8, 1))
    experts = [(100, 95, 600, 245), (100, 245, 600, 495)]
    _as_without_the_flag(page, _hypothesis(_table_node("a", lines)), experts, lines, png)


def test_table_crops_one_table_without_row_regions_split_by_the_expert_stays_whole():
    """Three expert boxes: the one the table takes holds under half of its own box."""
    lines = {i: _line(i) for i in range(8)}
    page = tc.fake_page(("a", tc._ppm((100, 100, 600, 490)), None))
    png = _png((97, 96, 603, 494, 8, 1))
    experts = [(100, 95, 600, 245), (100, 245, 600, 395), (100, 395, 600, 495)]
    _as_without_the_flag(page, _hypothesis(_table_node("a", lines)), experts, lines, png)


def test_table_crops_neighbour_expert_box_one_row_too_tall_no_row_is_lost():
    """The upper expert box reaches over row 4, the first row of the lower table: the limit
    would leave the row in the upper crop and take it from the lower one, so neither uses it."""
    lines = {i: _line(i) for i in (0, 1, 2, 4, 5, 6, 7, 8, 9)}
    upper, lower = [lines[i] for i in (0, 1, 2)], [lines[i] for i in range(4, 10)]
    page = tc.rows_page(
        ("a", (100, 100, 600, 240), upper), ("b", (100, 300, 600, 590), lower)
    )
    hypothesis = _hypothesis(_table_node("a", (0, 1, 2)), _table_node("b", range(4, 10)))
    png = _png((97, 296, 603, 594, 6, 1))
    experts = [(100, 95, 600, 342), (100, 346, 600, 595)]
    _as_without_the_flag(page, hypothesis, experts, lines, png)


def _touching_tables(lower_rows, stray=()):
    """Two bordered tables 3 px apart, one model table and one expert box each."""
    lines = {i: (110, 110 + 66 * i, 590, 150 + 66 * i) for i in range(3)}
    lines |= {3 + i: (110, 313 + 66 * i, 590, 353 + 66 * i) for i in range(lower_rows)}
    lower_ids = range(3, 3 + lower_rows)
    upper, lower = [lines[i] for i in range(3)], [lines[i] for i in lower_ids]
    bottom = 303 + 66 * lower_rows
    page = tc.rows_page(
        ("a", (100, 100, 600, 300), [*upper, *stray]), ("b", (100, 303, 600, bottom), lower)
    )
    hypothesis = _hypothesis(_table_node("a", range(3)), _table_node("b", lower_ids))
    png = _png((100, 100, 600, 300, 3, 2), (100, 303, 600, bottom, lower_rows, 2))
    return page, hypothesis, [(100, 100, 600, 300), (100, 303, 600, bottom)], lines, png


def test_table_crops_touching_tables_are_cut_apart_and_both_replaced():
    """The case C2 is for."""
    page, hypothesis, experts, lines, png = _touching_tables(3)
    _, off_counts, _ = _chain(page, hypothesis, experts, lines, repair=False, png=png)
    crops, on_counts, words = _chain(page, hypothesis, experts, lines, repair=True, png=png)
    assert off_counts.get("table_reader:replaced", 0) < 2
    assert on_counts["table_reader:replaced"] == 2
    assert crops[0].box_px[3] <= 315 and crops[1].box_px[1] >= 290
    assert words == _tree_words(hypothesis)


def test_table_crops_touching_tables_a_stray_row_box_keeps_todays_crop_of_its_table():
    """A row box far below the upper table lies in no limited crop: that table is cut as today,
    the lower one still gets the limit."""
    page, hypothesis, experts, lines, png = _touching_tables(3, [(100, 700, 600, 740)])
    off_crops, _, _ = _chain(page, hypothesis, experts, lines, repair=False, png=png)
    crops, _, words = _chain(page, hypothesis, experts, lines, repair=True, png=png)
    assert crops[0] == off_crops[0] and crops[1].box_px[1] >= 290
    assert words == _tree_words(hypothesis)


def test_table_crops_match_swapped_by_a_taller_lower_table_keeps_todays_crops():
    """Both stretched boxes cover both tables, so the upper table takes the lower expert box;
    the limit would cut its own rows away."""
    page, hypothesis, experts, lines, png = _touching_tables(5)
    _as_without_the_flag(page, hypothesis, experts, lines, png)


@pytest.mark.parametrize(
    ("first_of_b", "n", "experts", "grids"),
    [
        (  # rows 0-2 have an expert box of their own, `a` takes the one below it
            8, 13,
            [(100, 95, 600, 245), (100, 245, 600, 495), (100, 496, 600, 750)],
            [(97, 246, 603, 494, 5, 1), (97, 495, 603, 746, 5, 1)],
        ),
        (  # the upper expert box is one row too tall
            9, 14,
            [(100, 95, 600, 595), (100, 597, 600, 795)],
            [(97, 96, 603, 544, 9, 1), (97, 547, 603, 794, 5, 1)],
        ),
    ],
    ids=["rows_lost", "row_doubled"],
)
def test_table_crops_limit_that_does_not_give_the_table_alone_is_not_used(
    first_of_b, n, experts, grids
):
    """Today both tables are refused; a limited crop of `a` would replace it and lose rows of it,
    or hold a row of `b`."""
    lines = {i: _line(i) for i in range(n)}
    a, b = range(first_of_b), range(first_of_b, n)
    page = tc.rows_page(
        ("a", (100, 100, 600, lines[a[-1]][3]), [lines[i] for i in a]),
        ("b", (100, lines[b[0]][1], 600, lines[b[-1]][3]), [lines[i] for i in b]),
    )
    hypothesis = _hypothesis(_table_node("a", a), _table_node("b", b))
    png = _png(*grids)
    off_crops, off_counts, _ = _chain(page, hypothesis, experts, lines, repair=False, png=png)
    crops, _, words = _chain(page, hypothesis, experts, lines, repair=True, png=png)
    assert off_counts == {"table_reader:refused_text_extra": 2}
    assert crops[0] == off_crops[0]  # `a` does not take the limit
    assert words == _tree_words(hypothesis)


# --- C2: the frame of a table just outside its expert box ------------------------------------


def _holds_line(box_px, y):
    """The crop holds the 3 px line drawn at `y`."""
    return box_px[1] <= y - 1 and box_px[3] >= y + 2


@pytest.mark.parametrize("model_tables", [True, False], ids=["model", "expert_only"])
def test_table_crops_frames_outside_touching_expert_boxes_stay_in_the_crop(model_tables):
    """Three tables under each other; each frame lies 3 px outside its expert box, and the
    expert boxes touch."""
    experts = [(100, 100 + 200 * i, 600, 300 + 200 * i) for i in range(3)]
    png = _png(*((100, 97 + 200 * i, 600, 303 + 200 * i, 2, 1) for i in range(3)))
    lines = {
        2 * i + j: (110, y + 200 * i, 590, y + 200 * i + 30)
        for i in range(3)
        for j, y in enumerate((130, 240))
    }
    names = "abc" if model_tables else ""
    page = tc.rows_page(
        *((name, experts[i], [lines[2 * i], lines[2 * i + 1]]) for i, name in enumerate(names))
    )
    hypothesis = _hypothesis(
        *(_table_node(name, (2 * i, 2 * i + 1)) for i, name in enumerate(names))
    )
    off_crops, _, _ = _chain(page, hypothesis, experts, lines, repair=False, png=png)
    crops, counted, words = _chain(page, hypothesis, experts, lines, repair=True, png=png)
    assert len(crops) == 3
    for i, (on, off) in enumerate(zip(crops, off_crops)):
        assert _holds_line(on.box_px, 97 + 200 * i) and _holds_line(on.box_px, 303 + 200 * i)
        assert on.box_px[3] - on.box_px[1] < off.box_px[3] - off.box_px[1]
    if model_tables:
        assert counted["table_reader:replaced"] == 3
        assert words == _tree_words(hypothesis)


def _png_with_lines(grid, *lines):
    page = tc.blank()
    draw = tc.ImageDraw.Draw(page)
    tc.grid(draw, *grid)
    for line in lines:
        draw.line(line, fill=0, width=3)
    buf = io.BytesIO()
    page.save(buf, "PNG", dpi=(300, 300))
    return buf.getvalue()


@pytest.mark.parametrize(
    ("grid", "lines_drawn", "experts", "frame_lines", "rows_at"),
    [
        (  # the lower table has no vertical rules; a rule of the upper one runs into it
            (100, 100, 600, 292, 2, 1),
            [[(100, 297), (600, 297)], [(100, 503), (600, 503)], [(350, 100), (350, 340)]],
            [(100, 100, 600, 292), (100, 300, 600, 500)],
            (1, 297),
            (130, 220, 320, 420),
        ),
        (  # the mirrored page: the margin is lost at the bottom of the upper table
            (100, 308, 600, 500, 2, 1),
            [[(100, 97), (600, 97)], [(100, 303), (600, 303)], [(350, 260), (350, 500)]],
            [(100, 100, 600, 300), (100, 308, 600, 500)],
            (0, 303),
            (130, 220, 330, 430),
        ),
    ],
    ids=["top", "bottom"],
)
def test_table_crops_frame_line_clipped_by_the_cut_neighbour_is_given_back(
    grid, lines_drawn, experts, frame_lines, rows_at
):
    """The neighbour, cut back to the table's expert box, lies wholly beside it, so the framing
    clips against it at that box; today the two overlap and it does not."""
    lines = {i: (110, y, 590, y + 30) for i, y in enumerate(rows_at)}
    page = tc.rows_page(
        ("a", experts[0], [lines[0], lines[1]]), ("b", experts[1], [lines[2], lines[3]])
    )
    hypothesis = _hypothesis(_table_node("a", (0, 1)), _table_node("b", (2, 3)))
    png = _png_with_lines(grid, *lines_drawn)
    crops, counted, words = _chain(page, hypothesis, experts, lines, repair=True, png=png)
    table, y = frame_lines
    assert _holds_line(crops[table].box_px, y)
    assert counted["table_reader:replaced"] == 2
    assert words == _tree_words(hypothesis)


# --- C2: crops of tables only the expert found -------------------------------------------------


def _text_page(n):
    """`n` body paragraphs, one per line, and no table of the model."""
    lines = {i: _line(i) for i in range(n)}
    page = tc.rows_page()
    for i, box in lines.items():
        page = _with_block(page, "paragraph", f"q{i}", box)
    hypothesis = _hypothesis(*(_paragraph_node(f"q{i}", f"q{i}.t", i) for i in lines))
    return page, hypothesis, lines


@pytest.mark.parametrize("order", [1, -1], ids=["top_down", "bottom_up"])
@pytest.mark.parametrize(
    ("n", "experts", "grids"),
    [
        (14, [(100, 95, 600, 318), (100, 320, 600, 795)], [(97, 296, 603, 794, 10, 1)]),
        (
            9,
            [(100, 95, 600, 245), (100, 298, 600, 545)],
            [(97, 96, 603, 294, 4, 1), (97, 297, 603, 544, 5, 1)],
        ),
        (14, [(100, 95, 600, 345), (100, 295, 600, 795)], [(97, 296, 603, 794, 10, 1)]),
    ],
    ids=["upper_box_into_a_row", "lower_grid_under_the_upper", "upper_box_over_a_row"],
)
def test_table_crops_expert_only_limit_that_doubles_a_row_same_as_off(n, experts, grids, order):
    page, hypothesis, lines = _text_page(n)
    _as_without_the_flag(page, hypothesis, experts[::order], lines, _png(*grids))


@pytest.mark.parametrize("order", [1, -1], ids=["top_down", "bottom_up"])
def test_table_crops_expert_only_row_shared_with_a_crop_given_back_same_as_off(order):
    """The two upper limited crops share a row and go back to today's; today's crop of the middle
    one reaches over the lowest table, whose limited crop shared nothing before."""
    page, hypothesis, lines = _text_page(14)
    experts = [(100, 95, 600, 318), (100, 320, 600, 600), (100, 602, 600, 795)]
    png = _png((97, 96, 603, 794, 14, 1))
    off_crops, _, off_words = _chain(
        page, hypothesis, experts[::order], lines, repair=False, png=png
    )
    crops, _, words = _chain(page, hypothesis, experts[::order], lines, repair=True, png=png)
    assert crops == off_crops and words == off_words


def test_table_crops_expert_only_row_shared_with_a_table_given_back_same_as_off():
    """The model table goes back to today's crop, which reaches over the lower table: the limited
    crop of that one shared nothing with the table's limited crop."""
    lines = {i: _line(i) for i in (0, 1)}
    lines |= {i: (100, 210 + 50 * (i - 2), 600, 250 + 50 * (i - 2)) for i in range(2, 9)}
    page = tc.rows_page(("a", (100, 100, 600, 190), [lines[0], lines[1]]))
    for i in range(2, 9):
        page = _with_block(page, "paragraph", f"q{i}", lines[i])
    hypothesis = _hypothesis(
        _table_node("a", (0, 1)), *(_paragraph_node(f"q{i}", f"q{i}.t", i) for i in range(2, 9))
    )
    experts = [(100, 95, 600, 245), (100, 255, 600, 555)]
    _as_without_the_flag(page, hypothesis, experts, lines, _png((97, 206, 603, 554, 7, 2)))


def test_table_crops_expert_only_touching_tables_keep_the_limit():
    """The case C2 is for: the margin of one crop reaches a few px into a row of the other."""
    page, hypothesis, lines = _text_page(14)
    experts = [(100, 95, 600, 298), (100, 298, 600, 795)]
    png = _png((97, 96, 603, 794, 14, 1))
    off_crops, _, _ = _chain(page, hypothesis, experts, lines, repair=False, png=png)
    crops, _, words = _chain(page, hypothesis, experts, lines, repair=True, png=png)
    assert all(on.box_px != off.box_px for on, off in zip(crops, off_crops))
    assert crops[0].box_px[3] <= 305 and crops[1].box_px[1] >= 290
    assert words == _tree_words(hypothesis)


# --- C2: a main-model table the expert missed --------------------------------------------------


def test_table_crops_table_the_expert_missed_keeps_todays_crop():
    """The lower table has two expert boxes; its limited box starts far down, and the crop of the
    upper table, clipped against it, would run over two rows of the lower one."""
    lines = {i: _line(i) for i in range(10)}
    page = tc.rows_page(
        ("a", (100, 100, 600, 290), [lines[i] for i in range(4)]),
        ("b", (100, 300, 600, 590), [lines[i] for i in range(4, 10)]),
    )
    hypothesis = _hypothesis(_table_node("a", range(4)), _table_node("b", range(4, 10)))
    experts = [(100, 295, 600, 395), (100, 395, 600, 595)]
    png = _png((97, 296, 603, 594, 6, 1))
    off_crops, off_counts, _ = _chain(page, hypothesis, experts, lines, repair=False, png=png)
    crops, counted, words = _chain(page, hypothesis, experts, lines, repair=True, png=png)
    assert off_counts["table_reader:replaced"] == counted["table_reader:replaced"] == 2
    assert crops[0] == off_crops[0]
    assert words == _tree_words(hypothesis)


def test_table_crops_repair_extends_each_expert_box_once_per_limit(monkeypatch):
    """The C1 match asks for the same expert box once for every table without one."""
    lines = {i: _line(i) for i in range(12)}
    page = tc.rows_page(
        *(
            (table, lines[first], [lines[first + i] for i in range(3)])
            for table, first in (("a", 0), ("b", 4), ("c", 8))
        )
    )
    experts = [(100, 145, 600, 245), (100, 345, 600, 440), (700, 1000, 900, 1100)]
    extend = crop.extend_by_borders
    extended = Counter()

    def counting(gray, box, *args):
        extended[tuple(box)] += 1
        return extend(gray, box, *args)

    monkeypatch.setattr(crop, "extend_by_borders", counting)
    crop.table_crops(page, _png(), experts, repair=True)
    assert all(extended[box] <= 2 for box in experts), extended  # without and with C2's limit
