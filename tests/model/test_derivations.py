"""RFC004 §27.2 derivation registry (design §2.3, DEC-037 bod 1, DEC-039;
P1 of `spec-ast-builder-t5-promotion`). Pure-function tests over synthetic
dicts -- wiring into `ast_builder._build_raw` is plan P3, not this module.
"""

from __future__ import annotations

from unflatten.model.derivations import (
    DERIVATIONS,
    DerivationContext,
    derivation_registry_hash,
)

_PINNED_IDS = (
    "note_ref.marker_text.endnote_lower_roman_order.v0",
    "note_ref.marker_text.footnote_decimal_order.v0",
    "section.columns.widths_mpt.length.v0",
    "table.columns.from_grid.v0",
    "floating.z_order.page_order.v0",
)


def _by_id(derivation_id: str):
    for record in DERIVATIONS:
        if record.derivation_id == derivation_id:
            return record
    raise KeyError(derivation_id)


def _ctx(
    node: dict,
    *,
    assembled_id: str | None = "a1",
    page_ordinal: int | None = None,
    page_floating_preorder: tuple[str, ...] = (),
    note_kind_and_order: dict | None = None,
) -> DerivationContext:
    return DerivationContext(
        node=node,
        assembled_id=assembled_id,
        page_ordinal=page_ordinal,
        page_floating_preorder=page_floating_preorder,
        note_kind_and_order=note_kind_and_order or {},
    )


def test_derivations_ids_are_the_pinned_five() -> None:
    """R2: `image.alt_text.null.v0` is blocked on the unratified §33.6
    erratum (DEC-037 bod 1) and must never appear here."""
    assert {r.derivation_id for r in DERIVATIONS} == set(_PINNED_IDS)
    assert len(DERIVATIONS) == 5


def test_derivation_registry_hash_pins_its_literal() -> None:
    """R13: a `version` bump on any record must change this literal --
    that is how the registry hash proves it saw the bump."""
    assert (
        derivation_registry_hash()
        == "sha256:7cf79d8dc0a004a0901f032a447398264d043688d414340e649038a3af86c89b"
    )


# ---------------------------------------------------------------------------
# section.columns.widths_mpt.length.v0
# ---------------------------------------------------------------------------


def test_section_widths_equal_width_true_derives_zero_and_returns_discarded_inputs() -> None:
    node = {"columns": {"count": 2, "equal_width": True, "widths_mpt": {"0": 5000, "1": 6000}}}
    ctx = _ctx(node)
    record = _by_id("section.columns.widths_mpt.length.v0")
    assert record.precondition(ctx)
    assert record.fn(ctx) == 0
    # fn only returns a length -- it never reads or clears the indexed
    # inputs, so they remain exactly where they were for the caller to
    # report as discarded rather than silently dropped.
    assert node["columns"]["widths_mpt"] == {"0": 5000, "1": 6000}


def test_section_widths_equal_width_false_derives_the_column_count() -> None:
    node = {"columns": {"count": 3, "equal_width": False}}
    ctx = _ctx(node)
    record = _by_id("section.columns.widths_mpt.length.v0")
    assert record.precondition(ctx)
    assert record.fn(ctx) == 3


def test_section_widths_precondition_false_without_count_or_equal_width() -> None:
    record = _by_id("section.columns.widths_mpt.length.v0")
    assert not record.precondition(_ctx({"columns": {"equal_width": True}}))
    assert not record.precondition(_ctx({"columns": {"count": 2}}))
    assert not record.precondition(_ctx({"columns": {}}))


# ---------------------------------------------------------------------------
# table.columns.from_grid.v0
# ---------------------------------------------------------------------------


def _table(cells_by_row: list[list[dict]]) -> dict:
    return {
        "rows": [{"cells": cells} for cells in cells_by_row],
    }


def test_table_columns_count_is_max_grid_column_plus_col_span() -> None:
    node = _table(
        [
            [
                {"grid_column": 0, "col_span": 2},
                {"grid_column": 2, "col_span": 1},
            ]
        ]
    )
    ctx = _ctx(node)
    record = _by_id("table.columns.from_grid.v0")
    assert record.precondition(ctx)
    assert record.fn(ctx) == 3


def test_table_columns_ignores_cells_of_a_nested_table() -> None:
    inner_table = _table([[{"grid_column": 0, "col_span": 9}]])
    outer_cell = {"grid_column": 0, "col_span": 1, "children": [{"type": "table", **inner_table}]}
    node = _table([[outer_cell]])
    ctx = _ctx(node)
    record = _by_id("table.columns.from_grid.v0")
    assert record.precondition(ctx)
    assert record.fn(ctx) == 1


def test_table_columns_precondition_false_when_a_cell_lacks_col_span() -> None:
    node = _table([[{"grid_column": 0}]])
    ctx = _ctx(node)
    record = _by_id("table.columns.from_grid.v0")
    assert not record.precondition(ctx)


def test_table_columns_precondition_false_with_no_cells() -> None:
    node = _table([])
    ctx = _ctx(node)
    record = _by_id("table.columns.from_grid.v0")
    assert not record.precondition(ctx)


# ---------------------------------------------------------------------------
# floating.z_order.page_order.v0
# ---------------------------------------------------------------------------


def test_z_order_zero_based_preorder_among_floating_objects_of_one_page() -> None:
    node = {"id": "b7", "type": "text_frame"}
    ctx = _ctx(node, page_ordinal=0, page_floating_preorder=("b3", "b7", "b9"))
    record = _by_id("floating.z_order.page_order.v0")
    assert record.precondition(ctx)
    assert record.fn(ctx) == 1

    first = _ctx(
        {"id": "b3", "type": "floating_image"},
        page_ordinal=0,
        page_floating_preorder=("b3", "b7", "b9"),
    )
    assert record.fn(first) == 0


def test_z_order_precondition_false_without_a_source_piece() -> None:
    node = {"id": "b7", "type": "text_frame"}
    ctx = _ctx(node, page_ordinal=None, page_floating_preorder=("b7",))
    record = _by_id("floating.z_order.page_order.v0")
    assert not record.precondition(ctx)


# ---------------------------------------------------------------------------
# note_ref.marker_text.{footnote_decimal,endnote_lower_roman}_order.v0
# ---------------------------------------------------------------------------


def test_marker_text_footnote_ref_is_one_based_decimal_among_footnote_refs() -> None:
    node = {"id": "nr1", "type": "note_ref", "note_id": "fn1"}
    ctx = _ctx(node, note_kind_and_order={"fn1": ("footnote", 1), "en1": ("endnote", 1)})
    record = _by_id("note_ref.marker_text.footnote_decimal_order.v0")
    assert record.precondition(ctx)
    assert record.fn(ctx) == "1"

    third = _ctx(
        {"id": "nr2", "type": "note_ref", "note_id": "fn3"},
        note_kind_and_order={"fn3": ("footnote", 3)},
    )
    assert record.fn(third) == "3"


def test_marker_text_endnote_ref_is_one_based_lower_roman_among_endnote_refs() -> None:
    node = {"id": "nr1", "type": "note_ref", "note_id": "en1"}
    ctx = _ctx(node, note_kind_and_order={"fn1": ("footnote", 1), "en1": ("endnote", 1)})
    record = _by_id("note_ref.marker_text.endnote_lower_roman_order.v0")
    assert record.precondition(ctx)
    assert record.fn(ctx) == "i"

    fourth = _ctx(
        {"id": "nr2", "type": "note_ref", "note_id": "en4"},
        note_kind_and_order={"en4": ("endnote", 4)},
    )
    assert record.fn(fourth) == "iv"


def test_marker_text_precondition_false_when_note_id_is_unbound() -> None:
    node = {"id": "nr1", "type": "note_ref"}
    ctx = _ctx(node, note_kind_and_order={})
    footnote = _by_id("note_ref.marker_text.footnote_decimal_order.v0")
    endnote = _by_id("note_ref.marker_text.endnote_lower_roman_order.v0")
    assert not footnote.precondition(ctx)
    assert not endnote.precondition(ctx)


def test_marker_text_footnote_precondition_false_for_an_endnote_target() -> None:
    node = {"id": "nr1", "type": "note_ref", "note_id": "en1"}
    ctx = _ctx(node, note_kind_and_order={"en1": ("endnote", 1)})
    footnote = _by_id("note_ref.marker_text.footnote_decimal_order.v0")
    assert not footnote.precondition(ctx)
