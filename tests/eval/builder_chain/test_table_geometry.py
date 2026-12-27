"""`builder_chain.table_geometry` -- the opt-in chain policy that makes a
table's three predicted width surfaces (preferred width, column grid, cell
widths) agree, counts every edit, and never touches the grid topology.

Numbers: T1 is the v15b gold reported table (target bundle `n48`); T2 is the
sealed model prediction for the same table (`n36`, step 27 915) -- both from
`docs/runs/v15b-layout-diagnostic-handoff-2026-09-26.md` §5."""

from __future__ import annotations

import hashlib
from typing import Any

import pytest

from unflatten.ast.canonical_json import to_canonical_json
from unflatten.ast.canonicalizer import canonicalize
from unflatten.ast.schema_validator import validate_schema
from unflatten.ast.semantic_validator import validate_semantics
from unflatten.eval.builder_chain import table_geometry as tg
from unflatten.eval.sealed_pages import NodeStateProjection, PageDecodeResult

# Pinned SHA-256 of to_canonical_json(tg.policy_record()) for the default
# column_source with POLICY_STATUS == "RATIFIED" (owner 2026-09-26, RFC004-ERRATA-004)
# and, since 2026-09-26 decision 7, the "slot_overflow": "cap_and_count" field and the
# "columns_capped_to_slots.v0" rule. Computed once; never derive it in the test.
_POLICY_RECORD_SHA256 = "03002b58abdd1e5de4573865e728c5b47b9aba53bd6f57b4463459d947170b23"

# --- the two measured tables ------------------------------------------------
GOLD_SECTION = (595_350, 70_900, 70_900)  # page width, left margin, right margin
GOLD_GRID = (220_600, 50_000, 189_100)

REPORTED_SECTION = (586_991, 62_256, 62_000)
REPORTED_GRID = (200_730, 227_682, 125_461)
REPORTED_TBLW = 134_025
REPORTED_INDENT = 1_352
REPORTED_CELL_TWIPS = ((3275, 1079, 3133), (3468, 1029, 3698), (3428, 1110, 3338),
                    (3282, 1128, 3590), (3537, 1318, 3717))
REPORTED_CELLS = tuple(tuple(w * 50 for w in row) for row in REPORTED_CELL_TWIPS)
# 461 383 available (+11 520) = 472 903; factor 0.853 811; round-half-up per
# column already sums to the target, no remainder lands on the widest column.
REPORTED_SCALED = (171_386, 194_397, 107_120)
# per-column median of the five cell rows, in mpt (3428 / 1110 / 3590 twips)
REPORTED_CELL_MEDIAN = (171_400, 55_500, 179_500)


def _state(node_id, node_type, parent=None, event=1):
    return NodeStateProjection(node_id, "opened_node", node_type, parent, open_event_index=event)


def _pred(node_id, node_type, pointer, value):
    return {"head_id": "h", "local_node_id": node_id, "node_type": node_type,
            "pointer": pointer, "value": value}


def _values(page):
    return {(p["local_node_id"], p["pointer"]): p["value"] for p in page.typed_predictions}


def _counts(counts):
    return {k: v for k, v in counts.items() if v}


def _page(*, mode="absolute", tblw=0, ppm=None, autofit=False, indent=0, columns=GOLD_GRID,
          cells=((0, 0, 0),) * 5, section=GOLD_SECTION, table="t", parent="s",
          extra_states=(), extra_preds=(), event=1):
    """One section `s` holding table `table` with rows `<table>r<i>` and span-1
    cells `<table>c<i>_<j>`; `cells` is a tuple of rows of cell widths (mpt);
    a row entry may also be `(grid_column, col_span, row_span, width)`."""
    states = [_state("s", "section", None, event), _state(table, "table", parent, event + 1)]
    preds = []
    if section is not None:
        page_w, left, right = section
        preds += [_pred("s", "section", "/page/width_mpt", page_w),
                  _pred("s", "section", "/margins/left_mpt", left),
                  _pred("s", "section", "/margins/right_mpt", right)]
    if mode is not None:
        preds.append(_pred(table, "table", "/layout/width/mode", mode))
    if tblw is not None and mode == "absolute":
        preds.append(_pred(table, "table", "/layout/width/value_mpt", tblw))
    if ppm is not None:
        preds.append(_pred(table, "table", "/layout/width/value_ppm", ppm))
    if autofit is not None:
        preds.append(_pred(table, "table", "/layout/autofit", autofit))
    preds.append(_pred(table, "table", "/layout/indent_mpt", indent))
    for i, width in enumerate(columns):
        if width is not None:
            preds.append(_pred(table, "table", f"/columns/{i}/width_mpt", width))
    ev = event + 2
    for r, row in enumerate(cells):
        row_id = f"{table}r{r}"
        states.append(_state(row_id, "row", table, ev))
        ev += 1
        for j, spec in enumerate(row):
            cell_id = f"{table}c{r}_{j}"
            states.append(_state(cell_id, "cell", row_id, ev))
            ev += 1
            grid_column, col_span, row_span, width = spec if isinstance(spec, tuple) else (
                j, 1, 1, spec)
            preds += [_pred(cell_id, "cell", "/grid_column", grid_column),
                      _pred(cell_id, "cell", "/col_span", col_span),
                      _pred(cell_id, "cell", "/row_span", row_span)]
            if width is not None:
                preds.append(_pred(cell_id, "cell", "/layout/width_mpt", width))
    return PageDecodeResult(document_bundle_id="b", outcome="terminated",
                            node_states=tuple(states) + tuple(extra_states),
                            typed_predictions=tuple(preds) + tuple(extra_preds))


def _columns(v, table="t"):
    out = []
    i = 0
    while (table, f"/columns/{i}/width_mpt") in v:
        out.append(v[(table, f"/columns/{i}/width_mpt")])
        i += 1
    return tuple(out)


def _cell_widths(v, table="t"):
    return {k[0]: value for k, value in v.items()
            if k[1] == "/layout/width_mpt" and k[0].startswith(f"{table}c")}


# --- canonical AST shape (shared with the render test) ------------------------

def _paragraph(pid: str, text: str) -> dict[str, Any]:
    return {
        "id": pid, "type": "paragraph",
        "semantic": {"role": "body", "heading_level": None, "outline_level": None},
        "layout": {
            "alignment": "left", "direction": "ltr",
            "indent": {"left_mpt": 0, "right_mpt": 0, "first_line_mpt": 0, "hanging_mpt": 0},
            "spacing": {"before_mpt": 0, "after_mpt": 0, "line": {"mode": "single"}},
            "pagination": {"keep_with_next": False, "keep_lines": False,
                           "page_break_before": False, "widow_control": True},
            "tabs": [],
        },
        "style": {"background": None, "borders": None},
        "children": [{
            "id": pid + "r", "type": "run", "text": text, "language": "en-US",
            "style": {"font_family": "Arial", "font_size_mpt": 11_000, "bold": False,
                      "italic": False, "underline": "none", "strike": False,
                      "color": "#000000", "highlight": None, "superscript": False,
                      "subscript": False, "character_spacing_mpt": 0, "small_caps": False,
                      "all_caps": False},
        }],
    }


def _borders() -> dict[str, Any]:
    side = {"style": "single", "width_mpt": 500, "color": "#000000"}
    return {"top": dict(side), "right": dict(side), "bottom": dict(side), "left": dict(side)}


def table_ast(*, section, width, autofit, indent, columns, cells) -> dict[str, Any]:
    """A minimal `word-core-v0` document with one bordered table: `width` is
    the table's `layout.width` object, `cells` a tuple of rows of span-1 cell
    widths (mpt). Every cell holds one one-word paragraph."""
    page_w, left, right = section
    rows = []
    for r, row in enumerate(cells):
        row_cells = []
        for j, width_mpt in enumerate(row):
            row_cells.append({
                "id": f"c{r}_{j}", "type": "cell", "grid_column": j, "col_span": 1,
                "row_span": 1,
                "layout": {"width_mpt": width_mpt,
                           "padding": {"top_mpt": 0, "right_mpt": 0, "bottom_mpt": 0,
                                       "left_mpt": 0},
                           "vertical_alignment": "top", "text_direction": "horizontal"},
                "style": {"background": None, "borders": _borders()},
                "children": [_paragraph(f"p{r}_{j}", "x")],
            })
        rows.append({"id": f"row{r}", "type": "row",
                     "layout": {"height": {"mode": "auto", "value_mpt": 0},
                                "repeat_header": False, "cant_split": False},
                     "cells": row_cells})
    return {
        "ast_version": "0.1.0", "profile": "word-core-v0", "document_id": "doc",
        "metadata": {"language": "en-US", "title": None, "subject": None},
        "resources": [],
        "sections": [{
            "id": "s1", "type": "section", "break_type": "next_page",
            "page": {"width_mpt": page_w, "height_mpt": 841_890, "orientation": "portrait"},
            "margins": {"top_mpt": 72_000, "right_mpt": right, "bottom_mpt": 72_000,
                        "left_mpt": left, "gutter_mpt": 0},
            "columns": {"count": 1, "equal_width": True, "gap_mpt": 18_000, "widths_mpt": []},
            "children": [{
                "id": "t1", "type": "table",
                "layout": {"alignment": "left", "indent_mpt": indent, "width": width,
                           "autofit": autofit},
                "columns": [{"width_mpt": w} for w in columns],
                "style": {"background": None, "borders": _borders()},
                "rows": rows,
            }],
        }],
        "extensions": {},
    }


def ast_from_page(page, section, table="t"):
    v = _values(page)
    mode = v[(table, "/layout/width/mode")]
    width = {"mode": mode}
    if mode == "absolute":
        width["value_mpt"] = v[(table, "/layout/width/value_mpt")]
    elif mode == "percent":
        width["value_ppm"] = v[(table, "/layout/width/value_ppm")]
    cells = {}
    for (node, pointer), value in v.items():
        if pointer == "/layout/width_mpt" and node.startswith(f"{table}c"):
            r, j = node[len(table) + 1:].split("_")
            cells.setdefault(int(r), {})[int(j)] = value
    rows = tuple(tuple(cells[r][j] for j in sorted(cells[r])) for r in sorted(cells))
    return table_ast(section=section, width=width, autofit=v[(table, "/layout/autofit")],
                     indent=v[(table, "/layout/indent_mpt")], columns=_columns(v, table),
                     cells=rows)


# --- policy record -----------------------------------------------------------

def test_policy_status_is_ratified():
    assert tg.POLICY_STATUS == "RATIFIED"
    assert tg.policy_record()["status"] == "RATIFIED"


def test_policy_record_canonical_json_sha256_is_pinned():
    payload = to_canonical_json(tg.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


def test_policy_record_carries_the_column_source_and_every_rule():
    record = tg.policy_record()
    assert record["policy_id"] == "table-geometry.v0"
    assert record["erratum"] == "docs/rfc/RFC004-ERRATA-004.md"
    assert record["column_source"] == "cell_median"
    assert record["overflow_tolerance_mpt"] == 11_520
    assert record["max_column_slots"] == 118
    assert record["slot_overflow"] == "cap_and_count"
    assert record["rules"] == list(tg.RULES) and len(record["rules"]) == 7
    assert tg.policy_record("cell_median")["column_source"] == "cell_median"
    assert tg.policy_record("grid") != record


def test_max_column_slots_is_the_table_plan_head_slot_count():
    from unflatten.model.typed_head_config import K_TABLE_COLUMNS

    assert tg.MAX_COLUMN_SLOTS == K_TABLE_COLUMNS == 118


def test_apply_refuses_an_unknown_column_source():
    with pytest.raises(ValueError, match="column_source"):
        tg.apply(_page(), column_source="mean")


# --- T1 gold shape -----------------------------------------------------------

def test_gold_shape_zero_preferred_width_becomes_the_grid_sum_and_nothing_else_moves():
    page = _page(mode="absolute", tblw=0, autofit=False, columns=GOLD_GRID,
                 cells=((0, 0, 0),) * 5, section=GOLD_SECTION)
    edited, counts = tg.apply(page, column_source="grid")
    v = _values(edited)
    assert v[("t", "/layout/width/value_mpt")] == 459_700
    assert _columns(v) == GOLD_GRID
    assert set(_cell_widths(v).values()) == set(GOLD_GRID)
    assert all(v[(f"tc{r}_{j}", "/layout/width_mpt")] == GOLD_GRID[j]
               for r in range(5) for j in range(3))
    assert v[("t", "/layout/autofit")] is False
    assert _counts(counts) == {"table_geometry:tblw_zero_to_grid": 1,
                               "table_geometry:cell_width_from_grid": 15}
    doc = ast_from_page(edited, GOLD_SECTION)
    assert validate_schema(doc) == []
    assert validate_semantics(doc) == []
    canonicalize(doc)


def test_gold_shape_as_an_ast_is_accepted_before_the_policy_too():
    """A known zero (Word 'no preferred width') is not a missing label: the
    validators accept it, so no naive 'cell must equal grid' invariant is
    hiding in the AST layer."""
    doc = table_ast(section=GOLD_SECTION, width={"mode": "absolute", "value_mpt": 0},
                    autofit=False, indent=0, columns=GOLD_GRID, cells=((0, 0, 0),) * 5)
    assert validate_schema(doc) == []
    assert validate_semantics(doc) == []


# --- T2 reported contradiction ---------------------------------------------------

def reported_page():
    return _page(mode="absolute", tblw=REPORTED_TBLW, autofit=True, indent=REPORTED_INDENT,
                 columns=REPORTED_GRID, cells=REPORTED_CELLS, section=REPORTED_SECTION)


def test_reported_contradiction_is_scaled_to_available_and_made_coherent():
    edited, counts = tg.apply(reported_page(), column_source="grid")
    v = _values(edited)
    assert _columns(v) == REPORTED_SCALED
    assert sum(REPORTED_SCALED) == 472_903
    assert v[("t", "/layout/width/value_mpt")] == 472_903
    assert v[("t", "/layout/width/mode")] == "absolute"
    assert all(v[(f"tc{r}_{j}", "/layout/width_mpt")] == REPORTED_SCALED[j]
               for r in range(5) for j in range(3))
    assert v[("t", "/layout/autofit")] is False
    assert v[("t", "/layout/indent_mpt")] == REPORTED_INDENT
    assert _counts(counts) == {
        "table_geometry:grid_scaled_to_available": 1,
        "table_geometry:max_overflow_ppm": 1_171_219,
        "table_geometry:column_width_changed": 3,
        "table_geometry:tblw_from_grid": 1,
        "table_geometry:cell_width_from_grid": 15,
        "table_geometry:autofit_forced_fixed": 1,
    }
    doc = ast_from_page(edited, REPORTED_SECTION)
    assert validate_schema(doc) == []
    assert validate_semantics(doc) == []


def test_reported_cell_median_source_takes_each_column_from_its_cells_without_scaling():
    edited, counts = tg.apply(reported_page(), column_source="cell_median")
    v = _values(edited)
    assert _columns(v) == REPORTED_CELL_MEDIAN
    assert v[("t", "/layout/width/value_mpt")] == 406_400
    assert all(v[(f"tc{r}_{j}", "/layout/width_mpt")] == REPORTED_CELL_MEDIAN[j]
               for r in range(5) for j in range(3))
    assert v[("t", "/layout/autofit")] is False
    # the three cells that already sat at their column's median are unchanged
    assert _counts(counts) == {
        "table_geometry:column_width_changed": 3,
        "table_geometry:tblw_from_grid": 1,
        "table_geometry:cell_width_from_grid": 12,
        "table_geometry:autofit_forced_fixed": 1,
    }


def test_scaling_never_widens_a_small_table():
    page = _page(columns=(100_000,), cells=((60_000,),) * 2)
    edited, counts = tg.apply(page, column_source="grid")
    assert _columns(_values(edited)) == (100_000,)
    assert "table_geometry:grid_scaled_to_available" not in _counts(counts)
    assert "table_geometry:max_overflow_ppm" not in _counts(counts)


def test_scaling_rounds_so_the_sum_is_exactly_the_target_and_records_the_worst_overflow_as_a_max():
    # three equal columns over the target: round-half-up leaves a remainder
    # that lands on the (first) widest column
    section = (300_000, 0, 0)  # available 300 000, target 311 520
    page = _page(columns=(200_000, 200_001, 200_000), cells=((0, 0, 0),), section=section)
    edited, counts = tg.apply(page, column_source="grid")
    cols = _columns(_values(edited))
    assert sum(cols) == 311_520
    assert max(cols) == cols[1]
    assert counts["table_geometry:max_overflow_ppm"] == 1_926_043  # 600 001 / 311 520


# --- T3 missing / nonpositive columns -----------------------------------------

def test_nonpositive_column_takes_the_median_of_its_span_one_cells():
    page = _page(columns=(100_000, 0, 100_000),
                 cells=((0, 40_000, 0), (0, 60_000, 0), (0, 50_000, 0)))
    edited, counts = tg.apply(page, column_source="grid")
    v = _values(edited)
    assert _columns(v) == (100_000, 50_000, 100_000)
    assert counts["table_geometry:column_from_cells"] == 1
    assert counts["table_geometry:column_equal_share"] == 0


def test_missing_column_without_cell_samples_takes_an_equal_share_of_the_free_width():
    # available 453 550, known 200 000 -> two unknown columns share 253 550
    page = _page(columns=(100_000, None, 100_000, 0),
                 cells=((0, 0, 0, 0),))
    edited, counts = tg.apply(page, column_source="grid")
    v = _values(edited)
    assert _columns(v) == (100_000, 126_775, 100_000, 126_775)
    assert counts["table_geometry:column_equal_share"] == 2
    assert v[("t", "/layout/width/value_mpt")] == 453_550


def test_equal_share_has_a_floor_of_fifty_mpt_when_nothing_is_free():
    page = _page(columns=(300_000, 0, 300_000), cells=((0, 0, 0),))
    edited, counts = tg.apply(page, column_source="grid")
    cols = _columns(_values(edited))
    assert counts["table_geometry:column_equal_share"] == 1
    # the 50 mpt column then survives the overflow scaling (min 1 mpt)
    assert cols[1] >= 1 and sum(cols) == 453_550 + tg.OVERFLOW_TOLERANCE_MPT


def test_column_beyond_the_head_slots_is_capped_onto_the_last_slot():
    """RFC004-ERRATA-004 decision 7 (2026-09-26): a cell whose span alone
    would need a slot the column head does not have is capped instead of
    leaving the whole table unresolved -- step-80000's
    `TYPED_HEAD_REQUIRED_ABSTAINED|/columns/118.../127` (10 of 561 shown)."""
    page = _page(columns=(100_000, 100_000),
                 cells=(((0, 1, 1, 0), (1, tg.MAX_COLUMN_SLOTS, 1, 0)),))  # ncols 119
    edited, counts = tg.apply(page, column_source="grid")
    v = _values(edited)
    assert len(_columns(v)) == tg.MAX_COLUMN_SLOTS
    assert v[("tc0_1", "/grid_column")] == 1
    assert v[("tc0_1", "/col_span")] == tg.MAX_COLUMN_SLOTS - 1
    assert counts["table_geometry:columns_capped"] == 1
    assert counts["table_geometry:columns_capped_slots_dropped"] == 1
    assert "table_geometry:column_unresolved" not in _counts(counts)


def test_column_beyond_the_head_slots_counts_the_cap_not_every_cell_touched():
    """The 665-cell row (bundle_9a04bc…) reported 585 `column_from_cells`
    although nothing was written to it; the cap must not reintroduce that --
    exactly one `columns_capped` per table regardless of how many cells it
    clamps."""
    page = _page(columns=(100_000,),
                 cells=(((0, 1, 1, 0), (1, 1, 1, 40_000), (2, tg.MAX_COLUMN_SLOTS - 1, 1, 0)),))
    edited, counts = tg.apply(page, column_source="grid")
    v = _values(edited)
    assert len(_columns(v)) == tg.MAX_COLUMN_SLOTS
    assert v[("tc0_2", "/grid_column")] == 2
    assert v[("tc0_2", "/col_span")] == tg.MAX_COLUMN_SLOTS - 2
    assert counts["table_geometry:columns_capped"] == 1
    assert counts["table_geometry:columns_capped_slots_dropped"] == 1


def test_missing_section_geometry_skips_overflow_but_still_makes_the_table_coherent():
    page = _page(section=None, columns=REPORTED_GRID, cells=REPORTED_CELLS, tblw=REPORTED_TBLW,
                 autofit=True)
    edited, counts = tg.apply(page, column_source="grid")
    v = _values(edited)
    assert _columns(v) == REPORTED_GRID  # no scaling without a page width
    assert v[("t", "/layout/width/value_mpt")] == sum(REPORTED_GRID)
    assert counts["table_geometry:section_geometry_missing"] == 1
    assert counts["table_geometry:grid_scaled_to_available"] == 0
    assert counts["table_geometry:cell_width_from_grid"] == 15


def test_missing_section_geometry_and_an_unknown_column_is_unresolved():
    page = _page(section=None, columns=(100_000, 0), cells=((0, 0),))
    edited, counts = tg.apply(page, column_source="grid")
    assert edited == page
    assert _counts(counts) == {"table_geometry:section_geometry_missing": 1,
                               "table_geometry:column_unresolved": 1}


# --- T4 invariants -----------------------------------------------------------

@pytest.mark.parametrize("column_source", tg.COLUMN_SOURCES)
def test_policy_is_idempotent(column_source):
    once, _ = tg.apply(reported_page(), column_source=column_source)
    twice, counts = tg.apply(once, column_source=column_source)
    assert twice == once
    assert sum(counts.values()) == 0


def test_page_without_node_states_is_untouched():
    page = PageDecodeResult(document_bundle_id="b", outcome="max_steps_exceeded")
    assert tg.apply(page, column_source="grid") == (page, {})


def test_table_without_cells_is_untouched_and_counted():
    page = _page(cells=((),), tblw=REPORTED_TBLW)
    edited, counts = tg.apply(page, column_source="grid")
    assert edited == page
    assert _counts(counts) == {"table_geometry:table_without_cells": 1}


def test_coherent_table_the_policy_did_not_edit_keeps_autofit_true():
    page = _page(tblw=sum(GOLD_GRID), autofit=True, columns=GOLD_GRID,
                 cells=(GOLD_GRID,) * 2)
    edited, counts = tg.apply(page, column_source="grid")
    assert edited == page
    assert _counts(counts) == {}
    assert _values(edited)[("t", "/layout/autofit")] is True


def test_nested_table_inside_a_cell_is_measured_by_its_own_cells():
    inner_states = (_state("u", "table", "tc0_0", 50), _state("ur0", "row", "u", 51),
                    _state("uc0_0", "cell", "ur0", 52), _state("uc0_1", "cell", "ur0", 53))
    inner_preds = (
        _pred("u", "table", "/layout/width/mode", "absolute"),
        _pred("u", "table", "/layout/width/value_mpt", 0),
        _pred("u", "table", "/layout/autofit", True),
        _pred("u", "table", "/layout/indent_mpt", 0),
        _pred("u", "table", "/columns/0/width_mpt", 30_000),
        _pred("u", "table", "/columns/1/width_mpt", 40_000),
        _pred("uc0_0", "cell", "/grid_column", 0), _pred("uc0_0", "cell", "/col_span", 1),
        _pred("uc0_0", "cell", "/row_span", 1), _pred("uc0_0", "cell", "/layout/width_mpt", 1),
        _pred("uc0_1", "cell", "/grid_column", 1), _pred("uc0_1", "cell", "/col_span", 1),
        _pred("uc0_1", "cell", "/row_span", 1), _pred("uc0_1", "cell", "/layout/width_mpt", 1),
    )
    page = _page(columns=(200_000,), cells=((0,),), extra_states=inner_states,
                 extra_preds=inner_preds)
    edited, counts = tg.apply(page, column_source="grid")
    v = _values(edited)
    assert _columns(v, "t") == (200_000,) and v[("t", "/layout/width/value_mpt")] == 200_000
    assert v[("tc0_0", "/layout/width_mpt")] == 200_000
    assert _columns(v, "u") == (30_000, 40_000) and v[("u", "/layout/width/value_mpt")] == 70_000
    assert v[("uc0_0", "/layout/width_mpt")] == 30_000
    assert v[("uc0_1", "/layout/width_mpt")] == 40_000
    assert v[("u", "/layout/autofit")] is False
    assert counts["table_geometry:tblw_zero_to_grid"] == 2
    assert counts["table_geometry:cell_width_from_grid"] == 3


def test_percent_mode_keeps_its_share_and_rescales_the_grid_to_it():
    # 50 % of 453 550 = 226 775; grid sum 200 000 is scaled UP to the share
    page = _page(mode="percent", tblw=None, ppm=500_000, columns=(100_000, 100_000),
                 cells=((0, 0),))
    edited, counts = tg.apply(page, column_source="grid")
    v = _values(edited)
    cols = _columns(v)
    assert sum(cols) == 226_775 and cols == (113_387, 113_388)
    assert v[("t", "/layout/width/value_ppm")] == 500_000
    assert v[("t", "/layout/width/mode")] == "percent"
    assert ("t", "/layout/width/value_mpt") not in v
    assert counts["table_geometry:grid_scaled_to_percent"] == 1
    assert counts["table_geometry:grid_scaled_to_available"] == 0
    assert v[("tc0_0", "/layout/width_mpt")] == 113_387


def test_auto_mode_leaves_the_preferred_width_alone_but_fixes_the_cells():
    page = _page(mode="auto", tblw=None, columns=GOLD_GRID, cells=((1, 1, 1),))
    edited, counts = tg.apply(page, column_source="grid")
    v = _values(edited)
    assert ("t", "/layout/width/value_mpt") not in v
    assert v[("t", "/layout/width/mode")] == "auto"
    assert counts["table_geometry:cell_width_from_grid"] == 3
    assert counts["table_geometry:tblw_from_grid"] == 0
    assert counts["table_geometry:tblw_zero_to_grid"] == 0
    assert v[("t", "/layout/autofit")] is False


def test_missing_width_mode_is_counted_and_the_preferred_width_is_not_touched():
    page = _page(mode=None, columns=GOLD_GRID, cells=((1, 1, 1),))
    edited, counts = tg.apply(page, column_source="grid")
    v = _values(edited)
    assert ("t", "/layout/width/value_mpt") not in v
    assert counts["table_geometry:width_mode_missing"] == 1
    assert counts["table_geometry:cell_width_from_grid"] == 3


def test_spans_are_never_changed_and_a_spanning_cell_sums_its_columns():
    page = _page(columns=GOLD_GRID, cells=(((0, 2, 1, 0), (2, 1, 1, 0)), (0, 0, 0)))
    edited, counts = tg.apply(page, column_source="grid")
    v = _values(edited)
    assert v[("tc0_0", "/layout/width_mpt")] == 270_600
    assert v[("tc0_1", "/layout/width_mpt")] == 189_100
    assert (v[("tc0_0", "/grid_column")], v[("tc0_0", "/col_span")]) == (0, 2)
    assert _counts(counts) == {"table_geometry:tblw_zero_to_grid": 1,
                               "table_geometry:cell_width_from_grid": 5}


def test_added_predictions_carry_the_policy_head_id():
    page = _page(columns=GOLD_GRID, cells=((None, None, None),), tblw=None)
    edited, _ = tg.apply(page, column_source="grid")
    added = [p for p in edited.typed_predictions if p["head_id"] == tg.HEAD_ID]
    assert {p["pointer"] for p in added} == {"/layout/width_mpt", "/layout/width/value_mpt"}
    assert len(added) == 4


def test_tables_are_processed_in_open_event_order():
    """Two sibling tables: counts and values do not depend on the tuple order
    of `node_states`."""
    first = _page(table="a", columns=(100_000,), cells=((0,),), tblw=REPORTED_TBLW, event=1)
    second = _page(table="b", columns=(50_000,), cells=((0,),), tblw=REPORTED_TBLW, event=100)
    states = tuple(s for s in second.node_states if s.node_type != "section")
    preds = tuple(p for p in second.typed_predictions if p["node_type"] != "section")
    page = PageDecodeResult(document_bundle_id="b", outcome="terminated",
                            node_states=states + first.node_states,
                            typed_predictions=preds + first.typed_predictions)
    edited, counts = tg.apply(page, column_source="grid")
    v = _values(edited)
    assert v[("a", "/layout/width/value_mpt")] == 100_000
    assert v[("b", "/layout/width/value_mpt")] == 50_000
    assert counts["table_geometry:tblw_from_grid"] == 2


# --- provably failable guards (review 2026-09-26) ------------------------------

def _two_table_page(first, second, *, later_first=False):
    """`first` (table `a`, early events) and `second` (table `b`, late events)
    merged under `first`'s section; `later_first` lists `second`'s states and
    predictions BEFORE `first`'s."""
    states = tuple(s for s in second.node_states if s.node_type != "section")
    preds = tuple(p for p in second.typed_predictions if p["node_type"] != "section")
    if later_first:
        states, preds = states + first.node_states, preds + first.typed_predictions
    else:
        states, preds = first.node_states + states, first.typed_predictions + preds
    return PageDecodeResult(document_bundle_id="b", outcome="terminated",
                            node_states=states, typed_predictions=preds)


def test_apply_two_overflowing_tables_max_overflow_ppm_is_the_larger_ratio():
    """`max_overflow_ppm` is the WORST overflow on the page, not the last one
    seen: the later table (event 100) overflows less than the earlier one."""
    # target 453 550 + 11 520 = 465 070: 1 000 000 / 465 070 = 2.150 214 and
    # 600 000 / 465 070 = 1.290 128
    first = _page(table="a", columns=(500_000, 500_000), cells=((0, 0),), event=1)
    second = _page(table="b", columns=(300_000, 300_000), cells=((0, 0),), event=100)
    edited, counts = tg.apply(_two_table_page(first, second), column_source="grid")
    v = _values(edited)
    assert sum(_columns(v, "a")) == sum(_columns(v, "b")) == 465_070
    assert counts["table_geometry:grid_scaled_to_available"] == 2
    assert counts["table_geometry:max_overflow_ppm"] == 2_150_214


def test_apply_equal_share_floor_is_fifty_mpt_when_the_free_width_is_smaller():
    """The known column leaves 30 mpt free: the unknown column takes the 50 mpt
    floor, not a 30 mpt share, and the 20 mpt excess sits inside the overflow
    tolerance, so the floor is visible without any rescale."""
    page = _page(columns=(453_520, 0), cells=((0, 0),))  # available 453 550
    edited, counts = tg.apply(page, column_source="grid")
    v = _values(edited)
    assert _columns(v) == (453_520, 50)
    assert v[("tc0_1", "/layout/width_mpt")] == 50
    assert v[("t", "/layout/width/value_mpt")] == 453_570
    assert counts["table_geometry:column_equal_share"] == 1
    assert "table_geometry:grid_scaled_to_available" not in _counts(counts)
    assert "table_geometry:max_overflow_ppm" not in _counts(counts)
    assert validate_schema(ast_from_page(edited, GOLD_SECTION)) == []


def test_rescale_keeps_every_column_at_least_one_mpt():
    # 1 x 1 000 / 1 000 001 rounds to 0: the floor keeps the column at 1 mpt
    # and the widest column absorbs the remainder so the sum is exact
    scaled = tg._rescale([1, 1_000_000], 1_000)
    assert scaled[0] == 1
    assert scaled == [1, 999] and sum(scaled) == 1_000


def test_rescale_target_below_the_column_count_raises_value_error():
    with pytest.raises(ValueError, match="cannot give 3 columns 1 mpt each"):
        tg._rescale([1, 2, 3], 2)


def test_apply_percent_share_below_one_mpt_per_column_keeps_the_grid_and_counts_degenerate():
    """1 ppm of 453 550 mpt rounds to a 0 mpt share: nothing is rescaled (the
    model's own grid stays), the cells still follow the grid, the document
    validates; a normal share still rescales."""
    page = _page(mode="percent", tblw=None, ppm=1, columns=(100_000,) * 3, cells=((0, 0, 0),))
    edited, counts = tg.apply(page, column_source="grid")
    v = _values(edited)
    assert _columns(v) == (100_000, 100_000, 100_000)
    assert all(v[(f"tc0_{j}", "/layout/width_mpt")] == 100_000 for j in range(3))
    assert _counts(counts) == {"table_geometry:percent_share_degenerate": 1,
                               "table_geometry:cell_width_from_grid": 3}
    assert validate_schema(ast_from_page(edited, GOLD_SECTION)) == []

    normal = _page(mode="percent", tblw=None, ppm=500_000, columns=(100_000,) * 3,
                   cells=((0, 0, 0),))
    _, normal_counts = tg.apply(normal, column_source="grid")
    assert normal_counts["table_geometry:grid_scaled_to_percent"] == 1
    assert normal_counts["table_geometry:percent_share_degenerate"] == 0


def test_apply_appends_missing_preferred_widths_in_open_event_order_not_tuple_order():
    """Both tables lack `/layout/width/value_mpt`; the later table (event 100)
    is listed FIRST in `node_states`, yet its appended prediction comes second."""
    first = _page(table="a", columns=(100_000,), cells=((0,),), tblw=None, event=1)
    second = _page(table="b", columns=(50_000,), cells=((0,),), tblw=None, event=100)
    page = _two_table_page(first, second, later_first=True)
    assert [s.local_node_id for s in page.node_states if s.node_type == "table"] == ["b", "a"]
    edited, counts = tg.apply(page, column_source="grid")
    added = [(p["local_node_id"], p["pointer"], p["value"])
             for p in edited.typed_predictions if p["head_id"] == tg.HEAD_ID]
    assert added == [("a", "/layout/width/value_mpt", 100_000),
                     ("b", "/layout/width/value_mpt", 50_000)]
    assert counts["table_geometry:tblw_missing_to_grid"] == 2


@pytest.mark.parametrize(("tblw", "key"), [
    (None, "tblw_missing_to_grid"), (0, "tblw_zero_to_grid"), (REPORTED_TBLW, "tblw_from_grid"),
])
def test_apply_preferred_width_count_key_names_the_predicted_state(tblw, key):
    _, counts = tg.apply(
        _page(columns=GOLD_GRID, cells=((0, 0, 0),), tblw=tblw), column_source="grid"
    )
    tblw_counts = {k: n for k, n in _counts(counts).items()
                   if k.startswith("table_geometry:tblw_")}
    assert tblw_counts == {"table_geometry:" + key: 1}
