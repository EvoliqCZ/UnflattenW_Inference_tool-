"""`builder_chain.table_grid_from_geometry` -- the opt-in chain policy that
derives one table grid from the geometry the model predicts (cell widths and
the ink boxes of the cell text) instead of the per-cell `/col_span` head.

Measured on MoE 98k (16.12.2026): the span head is right for 31 of 426
horizontally merged cells and 1 of 42 vertically merged ones even on a
correct prefix, while the ink edges miss by 0.4 % of the page width. The
solver tests below are the cases that drove the design (page numbers of the
P1 cohort in the comments); the policy tests check what reaches the chain."""

from __future__ import annotations

import hashlib
import random

from tests.eval.builder_chain.test_table_geometry import _page, _values
from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import headless_defaults as hd
from unflatten.eval.builder_chain import table_grid_from_geometry as gg
from unflatten.eval.sealed_pages import PageDecodeResult, SealedRegion, SealedRegionPrediction

# Pinned SHA-256 of to_canonical_json(gg.policy_record()) with POLICY_STATUS
# == "RATIFIED" (RFC004-ERRATA-013, DEC-088). Computed once; never derive it in
# the test. Ratification flips the status and re-pins it.
_POLICY_RECORD_SHA256 = "44e4f1caeb9a0bbdabd5cd0f7474520aff110cb5b6a1405f1f107bead30bf118"


def rows(*widths):
    return [[{"width": w} for w in r] for r in widths]


def boxed(*cells):
    return [[{"width": w, "box": b} for w, b in r] for r in cells]


def page_rows(*rows_):
    return [[{"width": w, "box": b, "down": d} for w, b, d in r] for r in rows_]


def covered(spans, columns):
    for row in spans:
        at = 0
        for start, width in row:
            assert start == at and width >= 1
            at += width
        assert at == len(columns)


# --- solver -------------------------------------------------------------------


def test_solve_header_over_two_columns_gets_its_span_from_the_widths():
    # page 87: header 3 cells, body 5 cells; the span head said 1,1,1
    spans, columns = gg.solve(
        rows((158, 160, 142), (117, 71, 114, 72, 135), (102, 67, 95, 109, 120))
    )
    assert spans[0] == [(0, 2), (2, 2), (4, 1)]
    assert spans[1] == spans[2] == [(k, 1) for k in range(5)]
    covered(spans, columns)


def test_solve_ink_decides_where_the_widths_are_ambiguous():
    # the header line by width (0.50) is nearer to the second body line (0.48), but the ink of
    # the second header cell starts at 0.31, so the line must be left of it
    table = boxed(
        [(50, [0.01, 0.2]), (50, [0.31, 0.6])],
        [(30, [0.01, 0.25]), (18, [0.31, 0.45]), (52, [0.49, 0.9])],
    )
    spans, columns = gg.solve(table)
    assert spans[0] == [(0, 1), (1, 2)]
    covered(spans, columns)


def test_solve_one_noisy_row_does_not_widen_the_other_rows():
    body = [(70, 265, 95)] * 12
    spans, columns = gg.solve(rows(*body, (72, 258, 101), (68, 270, 92)))
    assert len(columns) == 3
    assert all(s == [(0, 1), (1, 1), (2, 1)] for s in spans)


def test_solve_row_with_a_lost_cell_keeps_the_other_cells_in_their_columns():
    spans, columns = gg.solve(rows((100, 100, 100, 100), (100, 100, 100, 100), (100, 200, 100)))
    assert len(columns) == 4
    assert spans[2] == [(0, 1), (1, 2), (3, 1)]


def test_solve_full_width_row_covers_everything():
    spans, columns = gg.solve(rows((400,), (100, 300), (400,)))
    assert spans == [[(0, 2)], [(0, 1), (1, 1)], [(0, 2)]]
    assert [round(c, 2) for c in columns] == [0.25, 0.75]


def test_solve_rows_with_truly_different_lines_make_extra_columns():
    spans, columns = gg.solve(rows((20, 80), (50, 50)))
    assert len(columns) == 3
    assert spans == [[(0, 1), (1, 2)], [(0, 2), (2, 1)]]


def test_solve_missing_width_falls_back_to_equal_parts():
    spans, columns = gg.solve(rows((100, 100, 100), (None, 100, 100)))
    assert len(columns) == 3 and spans[1] == [(0, 1), (1, 1), (2, 1)]


def test_solve_every_row_is_covered_exactly_once():
    table = rows(
        (10, 20, 70), (30, 70), (10, 90), (15, 15, 30, 40), (100,), (33, 33, 34), (5, 5, 90)
    )
    spans, columns = gg.solve(table)
    covered(spans, columns)
    assert min(columns) > 0 and abs(sum(columns) - 1) < 0.02


def test_solve_random_tables_always_give_a_valid_grid():
    rng = random.Random(7)
    for _ in range(400):
        table = []
        for _ in range(rng.randint(1, 9)):
            row = []
            for _ in range(rng.randint(1, 7)):
                x = rng.random()
                row.append(
                    {
                        "width": rng.choice([None, 1, 20, 35, 80]),
                        "box": rng.choice([None, [x, min(1.0, x + rng.random() / 3)]]),
                    }
                )
            table.append(row)
        spans, columns = gg.solve(table)
        covered(spans, columns)
        assert min(columns) > 0


def test_page_place_finds_a_shifted_table():
    cells = [[{"width": 30, "box": [0.215, 0.30]}, {"width": 70, "box": [0.425, 0.80]}]] * 3
    left, right = gg.page_place(cells, 0.7, 0.19)
    assert 0.185 <= left <= 0.215 and 0.86 <= right <= 0.95


def test_solve_jittered_single_line_stays_one_line():
    # page 204: one line at 19 %, the widths say anything from 14 % to 27 %, the ink allows one line
    lines = (14, 27, 24, 20, 22, 24, 20, 17, 16, 21, 26, 24, 22, 18)
    table = [
        [
            {"width": w, "box": [0.06, 0.16] if not r else None},
            {"width": 100 - w, "box": [0.25, 0.7]},
        ]
        for r, w in enumerate(lines)
    ]
    spans, columns = gg.solve(table)
    assert len(columns) == 2 and all(s == [(0, 1), (1, 1)] for s in spans)


def test_solve_two_lines_stay_apart_when_many_rows_say_so():
    spans, columns = gg.solve(rows(*[(30, 70)] * 6, *[(42, 58)] * 6))
    assert len(columns) == 3
    assert spans[0] == [(0, 1), (1, 2)] and spans[-1] == [(0, 2), (2, 1)]


def test_solve_many_noisy_rows_do_not_add_columns():
    # page 392: 46 rows of three cells, the lines jitter by several per cent in every row
    rng = random.Random(3)
    table = []
    for _ in range(46):
        a, b = 35 + rng.gauss(0, 3.5), 69 + rng.gauss(0, 3)
        table.append(
            [
                {"width": a, "box": [0.02, 0.15]},
                {"width": b - a, "box": [0.43, 0.6]},
                {"width": 100 - b, "box": [0.77, 0.95]},
            ]
        )
    spans, columns = gg.solve(table)
    assert len(columns) == 3 and all(s == [(0, 1), (1, 1), (2, 1)] for s in spans)


def test_solve_one_signature_row_in_a_long_table_keeps_its_own_line():
    spans, columns = gg.solve(rows(*[(15, 65, 20)] * 12, (50, 50)))
    assert len(columns) == 4
    assert spans[-1] == [(0, 2), (2, 2)] and spans[0] == [(0, 1), (1, 2), (3, 1)]


# --- table_grid: guards and widths ---------------------------------------------


def test_table_grid_keeps_a_vertical_merge_the_model_predicted():
    # page 279: logo over two rows, the second row starts at the second column
    table = page_rows(
        [(28, None, 2), (52, [0.30, 0.80], 1), (20, [0.90, 0.97], 1)],
        [(52, [0.34, 0.74], 1), (20, [0.91, 0.98], 1)],
    )
    grid, reason = gg.table_grid(table, page_width=100, guess=0.0)
    assert reason is None
    assert grid["spans"] == [[(0, 1), (1, 1), (2, 1)], [(1, 1), (2, 1)]]
    assert grid["down"] == [[2, 1, 1], [1, 1]]


def test_table_grid_refuses_a_row_whose_text_jumps_back():
    # page 87: two rows joined into one, the second cell starts left of the end of the first
    table = page_rows(
        [(60, [0.0, 0.55], 1), (40, [0.6, 0.9], 1)],
        [(60, [0.0, 0.55], 1), (20, [0.0, 0.1], 1), (20, [0.2, 0.3], 1)],
    )
    assert gg.table_grid(table, page_width=100, guess=0.0) == (None, "refused_overlapping_text")


def test_table_grid_refuses_a_decoder_loop_row():
    grid = gg.table_grid(page_rows([(1, None, 1)] * 200), page_width=100, guess=0.0)
    assert grid == (None, "refused_too_many_cells")


def test_table_grid_refuses_a_table_without_any_width():
    assert gg.table_grid(page_rows([(None, None, 1)] * 2), page_width=100, guess=0.0) == (
        None,
        "refused_no_widths",
    )


def test_table_grid_widths_are_absolute_and_cover_the_ink():
    table = page_rows(*[[(30, [0.1, 0.3], 1), (40, [0.42, 0.8], 1)]] * 4)
    grid, _ = gg.table_grid(table, page_width=100, guess=0.1)
    assert len(grid["widths"]) == 2 and 68 <= sum(grid["widths"]) <= 80


def test_table_grid_never_squeezes_text_into_a_narrower_column():
    # page 455: "1,054" got a column of one digit
    table = page_rows(*[[(40, [0.02, 0.3], 1), (1, [0.41, 0.46], 1), (59, [0.47, 0.9], 1)]] * 3)
    grid, _ = gg.table_grid(table, page_width=1000, guess=0.0)
    assert grid["widths"][1] >= 40 and grid["widths"][0] >= 224 and grid["widths"][2] >= 344


def test_table_grid_almost_full_width_table_gets_the_text_width():
    table = page_rows(*[[(400, None, 1), (330, None, 1)]] * 4)
    assert sum(gg.table_grid(table, page_width=1000, guess=0.1, text_width=800)[0]["widths"]) == 800
    assert (
        sum(gg.table_grid(table, page_width=1000, guess=0.1, text_width=1000)[0]["widths"]) == 730
    )


# --- policy record --------------------------------------------------------------


def test_policy_status_is_ratified():
    assert gg.POLICY_STATUS == "RATIFIED"
    assert gg.policy_record()["status"] == "RATIFIED"


def test_policy_record_names_erratum_and_constants():
    record = gg.policy_record()
    assert record["policy_id"] == "table-grid-from-geometry.v0"
    assert record["erratum"] == "docs/rfc/RFC004-ERRATA-013.md"
    assert record["constants_ppm"]["noise"] == 36_000 and record["constants_ppm"]["ink"] == 8_000
    assert record["max_cells_per_row"] == 118


def test_policy_record_canonical_json_sha256_is_pinned():
    payload = to_canonical_json(gg.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


# --- policy on a decoded page ------------------------------------------------------

# Page 87's first table: header 3 cells over a 5-cell body; the span head said 1 everywhere.
HEADER_BODY = (
    (158_000, 160_000, 142_000),
    (117_000, 71_000, 114_000, 72_000, 135_000),
    (102_000, 67_000, 95_000, 109_000, 120_000),
)


def _with_regions(page, boxes):
    """`page` plus one region per cell: boxes {cell id: (x0, x1) as page shares}."""
    regions = tuple(
        SealedRegionPrediction(
            local_node_id=cell,
            node_type="cell",
            alignment_status="region",
            regions=(
                SealedRegion(
                    0, (round(x0 * 1e6), 100_000, round(x1 * 1e6), 120_000), "complete", 900_000
                ),
            ),
            confidence_ppm=900_000,
        )
        for cell, (x0, x1) in boxes.items()
    )
    return PageDecodeResult(
        document_bundle_id=page.document_bundle_id,
        outcome=page.outcome,
        node_states=page.node_states,
        typed_predictions=page.typed_predictions,
        region_predictions=regions,
    )


def test_apply_takes_the_spans_from_the_geometry_not_from_the_span_head():
    page = _page(cells=HEADER_BODY, columns=(None,) * 5)
    edited, counts = gg.apply(page)
    v = _values(edited)
    assert [v[(f"tc0_{j}", "/col_span")] for j in range(3)] == [2, 2, 1]
    assert all(v[(f"tc{r}_{j}", "/col_span")] == 1 for r in (1, 2) for j in range(5))
    assert counts["table_grid_from_geometry:tables_regridded"] == 1
    assert counts["table_grid_from_geometry:col_span_changed"] == 2


def test_apply_writes_one_set_of_widths_to_columns_and_cells():
    page = _page(cells=HEADER_BODY, columns=(None,) * 5)
    v = _values(gg.apply(page)[0])
    columns = [v[("t", f"/columns/{i}/width_mpt")] for i in range(5)]
    assert v[("tc0_0", "/layout/width_mpt")] == columns[0] + columns[1]
    assert v[("tc0_2", "/layout/width_mpt")] == columns[4]
    assert [v[("tc1_" + str(j), "/layout/width_mpt")] for j in range(5)] == columns


def test_apply_then_headless_defaults_places_every_cell_in_one_grid():
    page = _page(cells=HEADER_BODY, columns=(None,) * 5)
    derived = _values(hd.apply(gg.apply(page)[0])[0])
    assert [derived[(f"tc0_{j}", "/grid_column")] for j in range(3)] == [0, 2, 4]
    assert [derived[(f"tc1_{j}", "/grid_column")] for j in range(5)] == [0, 1, 2, 3, 4]


def test_apply_reads_the_cell_text_boxes():
    # widths alone put the header line at 0.50 next to the body's 0.48; the ink says 0.31
    page = _page(
        cells=((50_000, 50_000), (30_000, 18_000, 52_000)),
        columns=(None,) * 3,
        section=(100_000, 0, 0),
    )
    boxes = {
        "tc0_0": (0.01, 0.2),
        "tc0_1": (0.31, 0.6),
        "tc1_0": (0.01, 0.25),
        "tc1_1": (0.31, 0.45),
        "tc1_2": (0.49, 0.9),
    }
    v = _values(gg.apply(_with_regions(page, boxes))[0])
    assert [v[("tc0_0", "/col_span")], v[("tc0_1", "/col_span")]] == [1, 2]


def test_apply_leaves_a_refused_table_as_it_was_and_counts_why():
    page = _page(cells=((None, None), (None, None)), columns=(None,) * 2)
    edited, counts = gg.apply(page)
    assert edited.typed_predictions == page.typed_predictions
    assert dict(counts) == {"table_grid_from_geometry:refused_no_widths": 1}


def test_apply_without_a_section_width_still_uses_the_widths():
    page = _page(cells=HEADER_BODY, columns=(None,) * 5, section=None)
    v = _values(gg.apply(page)[0])
    assert [v[(f"tc0_{j}", "/col_span")] for j in range(3)] == [2, 2, 1]


def test_apply_on_a_page_without_node_states_changes_nothing():
    page = PageDecodeResult(document_bundle_id="b", outcome="decode_failed")
    assert gg.apply(page) == (page, {})
