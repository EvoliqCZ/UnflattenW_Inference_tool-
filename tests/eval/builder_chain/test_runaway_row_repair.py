"""`builder_chain.runaway_row_repair` -- the opt-in chain policy that drops
a runaway row's trailing EMPTY cells back to the table's modal cell count,
splicing the removed cells' own token span out of `accepted_tokens` and
keeping every other node's event indices consistent.

The real failure (`table_geometry.v0`'s own docstring, measured on a real page): a
footer table with one row of ~130 mostly-empty cells exceeds
`MAX_COLUMN_SLOTS` (118), gets clamped, and the clamped grid fails
semantic validation (overlap or a gap, depending on the exact shape).
`test_runaway_row_reproduces_and_fixes_the_real_overlap_failure` below
reproduces a minimal instance of it end to end (via `table_geometry.apply`)
before and after this policy."""

from __future__ import annotations

import dataclasses
import hashlib

from tests.eval.builder_chain.test_table_geometry import GOLD_GRID, GOLD_SECTION, ast_from_page
from unflatten.ast.canonical_json import to_canonical_json
from unflatten.ast.semantic_validator import validate_semantics
from unflatten.eval.builder_chain import runaway_row_repair as rr
from unflatten.eval.builder_chain import table_geometry as tg
from unflatten.eval.sealed_pages import NodeStateProjection, PageDecodeResult

# Pinned SHA-256 of to_canonical_json(rr.policy_record()) with POLICY_STATUS
# == "RATIFIED" (owner 2026-09-27, RFC004-ERRATA-008 draft). Computed once;
# never derive it in the test. Ratification flips the status and re-pins it.
_POLICY_RECORD_SHA256 = "362baef37b1ee1a8ff7ad0cac7885a6aebabdb15add529d3a99dd31804f89a65"


def _counts(counts):
    return {k: v for k, v in counts.items() if v}


def _pred(node_id, node_type, pointer, value):
    return {"head_id": "h", "local_node_id": node_id, "node_type": node_type,
            "pointer": pointer, "value": value}


# --- policy record -----------------------------------------------------------


def test_policy_status_is_ratified():
    assert rr.POLICY_STATUS == "RATIFIED"
    assert rr.policy_record()["status"] == "RATIFIED"


def test_policy_record_canonical_json_sha256_is_pinned():
    payload = to_canonical_json(rr.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


def test_policy_record_names_erratum_and_thresholds():
    record = rr.policy_record()
    assert record["policy_id"] == "runaway-row-repair.v0"
    assert record["erratum"] == "docs/rfc/RFC004-ERRATA-008.md"
    assert record["min_factor"] == 2
    assert record["min_offset"] == 4
    assert record["rules"] == list(rr.RULES)


# --- a hand-built token stream: row0 (2 cells) + row1 (8 cells, 2 real, 6 empty) ---
#
# pos:  0 open s | 1 open t | 2 open r0
#       3-4  c0_0 (empty)   | 5-6  c0_1 (empty) | 7 close r0
#       8 open r1
#       9-11 c1_0 (run at 10) | 12-14 c1_1 (run at 13)
#       15-16 c1_2 (empty) | 17-18 c1_3 | 19-20 c1_4 | 21-22 c1_5
#       23-24 c1_6 | 25-26 c1_7 | 27 close r1 | 28 close t | 29 close s


def _state(node_id, node_type, parent, *, open_=None, close=None, leaf=None):
    slot_kind = "leaf" if leaf is not None else "opened_node"
    return NodeStateProjection(node_id, slot_kind, node_type, parent, open_event_index=open_,
                                leaf_event_index=leaf, close_event_index=close)


def _runaway_page(*, extra_preds=()):
    states = (
        _state("s", "section", None, open_=0, close=29),
        _state("t", "table", "s", open_=1, close=28),
        _state("r0", "row", "t", open_=2, close=7),
        _state("c0_0", "cell", "r0", open_=3, close=4),
        _state("c0_1", "cell", "r0", open_=5, close=6),
        _state("r1", "row", "t", open_=8, close=27),
        _state("c1_0", "cell", "r1", open_=9, close=11),
        _state("run1_0", "run", "c1_0", leaf=10),
        _state("c1_1", "cell", "r1", open_=12, close=14),
        _state("run1_1", "run", "c1_1", leaf=13),
        _state("c1_2", "cell", "r1", open_=15, close=16),
        _state("c1_3", "cell", "r1", open_=17, close=18),
        _state("c1_4", "cell", "r1", open_=19, close=20),
        _state("c1_5", "cell", "r1", open_=21, close=22),
        _state("c1_6", "cell", "r1", open_=23, close=24),
        _state("c1_7", "cell", "r1", open_=25, close=26),
    )
    return PageDecodeResult(
        document_bundle_id="doc", outcome="terminated", accepted_tokens=tuple(range(30)),
        node_states=states, typed_predictions=(
            _pred("c1_0", "cell", "/grid_column", 0),
            _pred("c1_3", "cell", "/grid_column", 3),
            *extra_preds,
        ),
    )


def test_trailing_empty_cells_removed_tokens_and_indices_stay_consistent():
    page = _runaway_page()
    edited, counts = rr.apply(page)
    assert _counts(counts) == {
        "runaway_row_repair:rows_repaired": 1,
        "runaway_row_repair:cells_removed": 6,
    }
    kept = {s.local_node_id: s for s in edited.node_states}
    assert set(kept) == {"s", "t", "r0", "c0_0", "c0_1", "r1", "c1_0", "run1_0", "c1_1", "run1_1"}
    # 12 tokens removed (6 cells x 2 tokens each); everything before pos 15
    # is unshifted, everything from pos 27 on shifts down by 12.
    assert edited.accepted_tokens == tuple([*range(15), 27, 28, 29])
    assert (kept["s"].open_event_index, kept["s"].close_event_index) == (0, 17)
    assert (kept["t"].open_event_index, kept["t"].close_event_index) == (1, 16)
    assert (kept["r1"].open_event_index, kept["r1"].close_event_index) == (8, 15)
    assert (kept["c1_0"].open_event_index, kept["c1_0"].close_event_index) == (9, 11)
    assert kept["run1_0"].leaf_event_index == 10
    # r0 sits entirely before the removed span: unshifted.
    assert (kept["r0"].open_event_index, kept["r0"].close_event_index) == (2, 7)


def test_predictions_and_regions_of_removed_cells_are_dropped():
    edited, _counts = rr.apply(_runaway_page())
    by_node = {p["local_node_id"] for p in edited.typed_predictions}
    assert "c1_3" not in by_node  # removed cell's own prediction is gone
    assert "c1_0" in by_node  # kept cell's prediction survives


def test_idempotent_second_apply_changes_nothing():
    once, _ = rr.apply(_runaway_page())
    twice, second_counts = rr.apply(once)
    assert twice == once
    assert _counts(second_counts) == {}


def test_nonempty_extra_cell_refuses_the_whole_row():
    page = _runaway_page()
    # c1_5 (one of the extra, trailing cells) gets a run child of its own:
    # no longer empty, so the whole row is left alone.
    haunted = dataclasses.replace(
        page, node_states=(*page.node_states, _state("run_c1_5", "run", "c1_5", leaf=100))
    )
    edited, counts = rr.apply(haunted)
    assert edited is haunted
    assert _counts(counts) == {"runaway_row_repair:refused_nonempty": 1}


def test_single_row_table_is_refused_no_modal():
    states = (
        _state("s", "section", None, open_=0, close=9),
        _state("t", "table", "s", open_=1, close=8),
        _state("r0", "row", "t", open_=2, close=7),
        *(_state(f"c{i}", "cell", "r0", open_=3 + i, close=3 + i) for i in range(5)),
    )
    page = PageDecodeResult(document_bundle_id="doc", outcome="terminated",
                             accepted_tokens=tuple(range(10)), node_states=states)
    edited, counts = rr.apply(page)
    assert edited is page
    assert _counts(counts) == {"runaway_row_repair:refused_no_modal": 1}


def test_no_node_states_or_tokens_is_a_noop():
    page = PageDecodeResult(document_bundle_id="doc", outcome="max_steps_exceeded")
    edited, counts = rr.apply(page)
    assert edited is page
    assert _counts(counts) == {}


# --- the real failure: >118 cells in one row overlaps under table-geometry ---


def _wide_row_page(row1_count: int) -> PageDecodeResult:
    """`row0` has `len(GOLD_GRID)` real cells; `row1` has `row1_count`
    structurally childless cells (this fixture never gives a cell a
    paragraph/run child, so every cell here counts as EMPTY -- exactly the
    "mostly-empty" shape the policy targets)."""
    modal = len(GOLD_GRID)
    states = [
        NodeStateProjection("s", "opened_node", "section", None, open_event_index=0),
        NodeStateProjection("t", "opened_node", "table", "s", open_event_index=1),
        NodeStateProjection("r0", "opened_node", "row", "t", open_event_index=2),
    ]
    preds = [
        _pred("s", "section", "/page/width_mpt", GOLD_SECTION[0]),
        _pred("s", "section", "/margins/left_mpt", GOLD_SECTION[1]),
        _pred("s", "section", "/margins/right_mpt", GOLD_SECTION[2]),
        _pred("t", "table", "/layout/width/mode", "absolute"),
        _pred("t", "table", "/layout/width/value_mpt", 0),
        _pred("t", "table", "/layout/autofit", False),
        _pred("t", "table", "/layout/indent_mpt", 0),
    ]
    for i, width in enumerate(GOLD_GRID):
        preds.append(_pred("t", "table", f"/columns/{i}/width_mpt", width))
    event = 3
    for j in range(modal):
        cell = f"tc0_{j}"
        states.append(NodeStateProjection(cell, "opened_node", "cell", "r0",
                                           open_event_index=event))
        preds += [_pred(cell, "cell", "/grid_column", j), _pred(cell, "cell", "/col_span", 1),
                  _pred(cell, "cell", "/row_span", 1),
                  _pred(cell, "cell", "/layout/width_mpt", GOLD_GRID[j])]
        event += 1
    states.append(NodeStateProjection("r1", "opened_node", "row", "t", open_event_index=event))
    event += 1
    for j in range(row1_count):
        cell = f"tc1_{j}"
        states.append(NodeStateProjection(cell, "opened_node", "cell", "r1",
                                           open_event_index=event))
        preds += [_pred(cell, "cell", "/grid_column", j), _pred(cell, "cell", "/col_span", 1),
                  _pred(cell, "cell", "/row_span", 1)]
        event += 1
    return PageDecodeResult(document_bundle_id="doc", outcome="terminated",
                             accepted_tokens=tuple(range(event)), node_states=tuple(states),
                             typed_predictions=tuple(preds))


def test_runaway_row_reproduces_and_fixes_the_real_overlap_failure():
    page = _wide_row_page(130)

    # BEFORE: table-geometry alone caps 130 cells to 118 slots; several
    # cells collapse onto the same slot and the grid the clamp leaves
    # behind fails semantic validation (a real `word-core-v0` build of this
    # page would refuse strict for this table).
    before, before_geo_counts = tg.apply(page)
    before_ast = ast_from_page(before, GOLD_SECTION)
    before_codes = {issue.code for issue in validate_semantics(before_ast)}
    assert before_geo_counts["table_geometry:columns_capped"] == 1
    assert before_codes  # fails strict; the exact TABLE_GRID_* code is incidental

    # AFTER: runaway-row-repair drops row1 back to the modal 3 cells first.
    repaired, repair_counts = rr.apply(page)
    assert _counts(repair_counts) == {
        "runaway_row_repair:rows_repaired": 1,
        "runaway_row_repair:cells_removed": 130 - len(GOLD_GRID),
    }
    after, after_geo_counts = tg.apply(repaired)
    assert "columns_capped" not in {k.split(":")[1] for k in _counts(after_geo_counts)}
    after_ast = ast_from_page(after, GOLD_SECTION)
    assert validate_semantics(after_ast) == []
