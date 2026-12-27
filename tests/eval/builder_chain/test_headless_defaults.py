"""`builder_chain.headless_defaults` -- the opt-in chain policy edits only
what it names, never over a model value, and counts every edit."""

from __future__ import annotations

import hashlib

from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import headless_defaults as hd
from unflatten.eval.sealed_pages import NodeStateProjection, PageDecodeResult

# Pinned SHA-256 of to_canonical_json(hd.policy_record()) with POLICY_STATUS
# == "RATIFIED" (DEC-044, RFC004-ERRATA-003 RATIFIED 2026-09-25). Computed
# once; never derive it in the test.
_POLICY_RECORD_SHA256 = "a5899f9e556eafa7b7730b0309193087e6eb47e42918b2854d5681cc8ebd849c"


def test_policy_status_is_ratified():
    assert hd.policy_record()["status"] == "RATIFIED"


def test_policy_record_canonical_json_sha256_is_pinned():
    payload = to_canonical_json(hd.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


def _state(node_id, node_type, parent=None, event=1):
    return NodeStateProjection(node_id, "opened_node", node_type, parent, open_event_index=event)


def _pred(node_id, node_type, pointer, value):
    return {"head_id": "h", "local_node_id": node_id, "node_type": node_type,
            "pointer": pointer, "value": value}


def _values(page):
    out = {}
    for p in page.typed_predictions:
        out[(p["local_node_id"], p["pointer"])] = p["value"]
    return out


def test_defaults_fill_only_absent_headless_pointers():
    page = PageDecodeResult(
        document_bundle_id="b", outcome="terminated",
        node_states=(_state("s", "section"), _state("r1", "run", "s", 2),
                     _state("r2", "run", "s", 3), _state("l1", "list", "s", 4),
                     _state("i1", "inline_image", "s", 5)),
        typed_predictions=(_pred("r2", "run", "/style/font_family", "Arial"),
                           _pred("l1", "list", "/list_kind", "ordered")),
    )
    edited, counts = hd.apply(page)
    v = _values(edited)
    assert v[("r1", "/style/font_family")] == "Calibri"
    assert v[("r2", "/style/font_family")] == "Arial"  # the model's own value stays
    assert v[("r1", "/language")] is None and v[("r2", "/language")] is None
    assert v[("l1", "/marker/suffix")] == "."
    assert v[("i1", "/alt_text")] is None
    assert counts["default:run:/style/font_family"] == 1
    assert counts["default:run:/language"] == 2
    assert counts["default:inline_image:/alt_text"] == 1


def test_defaults_do_not_fabricate_missing_head_predicted_properties():
    page = PageDecodeResult(
        document_bundle_id="b", outcome="terminated",
        node_states=tuple(_state(kind, kind) for kind in (
            "run", "paragraph", "list", "inline_image", "floating_image",
            "table", "row", "cell", "header", "footer", "footnote", "endnote",
        )),
    )

    edited, counts = hd.apply(page)

    assert _values(edited) == {
        ("run", "/style/font_family"): "Calibri",
        ("run", "/language"): None,
        ("list", "/marker/suffix"): None,
        ("inline_image", "/alt_text"): None,
        ("floating_image", "/alt_text"): None,
    }
    assert sum(counts.values()) == 5


def test_defaults_preserve_explicit_null_and_false_predictions():
    page = PageDecodeResult(
        document_bundle_id="b", outcome="terminated",
        node_states=(_state("r", "run"), _state("t", "table")),
        typed_predictions=(
            _pred("r", "run", "/language", None),
            _pred("r", "run", "/style/bold", False),
            _pred("t", "table", "/style/borders", None),
        ),
    )

    edited, counts = hd.apply(page)

    assert _values(edited) == {
        ("r", "/language"): None,
        ("r", "/style/bold"): False,
        ("t", "/style/borders"): None,
        ("r", "/style/font_family"): "Calibri",
    }
    assert counts == {"default:run:/style/font_family": 1}


def test_projection_normalises_values_decoded_before_the_typed_decode_fixes():
    page = PageDecodeResult(
        document_bundle_id="b", outcome="terminated",
        node_states=(_state("s", "section"), _state("p", "paragraph", "s", 2),
                     _state("l", "list", "s", 3)),
        typed_predictions=(
            _pred("p", "paragraph", "/style/background", "null"),
            _pred("p", "paragraph", "/layout/spacing/before_mpt", -762),
            _pred("p", "paragraph", "/layout/indent/left_mpt", -971),  # may be negative
            _pred("p", "paragraph", "/layout/indent/first_line_mpt", 21_170),
            _pred("p", "paragraph", "/layout/indent/hanging_mpt", 52_220),
            _pred("s", "section", "/line_numbering/count_by", 3),
            _pred("l", "list", "/marker/format", "custom_text"),
        ),
    )
    edited, counts = hd.apply(page)
    v = _values(edited)
    assert v[("p", "/style/background")] is None
    assert v[("p", "/layout/spacing/before_mpt")] == 0
    assert v[("p", "/layout/indent/left_mpt")] == -971
    assert (v[("p", "/layout/indent/first_line_mpt")],
            v[("p", "/layout/indent/hanging_mpt")]) == (0, 31_050)
    assert ("s", "/line_numbering/count_by") not in v
    assert v[("l", "/marker/format")] == "bullet"
    assert counts["projection:null_colour"] == 1
    assert counts["projection:integer_clamp"] == 1
    assert counts["projection:first_line_net"] == 1
    assert counts["projection:optional_object_dropped"] == 1
    assert counts["marker:custom_text_to_bullet"] == 1


def _table(cells, rows):
    states = [_state("t", "table", None, 1)]
    event = 2
    for row, row_cells in rows.items():
        states.append(_state(row, "row", "t", event))
        event += 1
        for cell in row_cells:
            states.append(_state(cell, "cell", row, event))
            event += 1
    preds = []
    for cell, (grid_column, col_span, row_span) in cells.items():
        preds += [_pred(cell, "cell", "/grid_column", grid_column),
                  _pred(cell, "cell", "/col_span", col_span),
                  _pred(cell, "cell", "/row_span", row_span)]
    return PageDecodeResult(document_bundle_id="b", outcome="terminated",
                            node_states=tuple(states), typed_predictions=tuple(preds))


def _grid(page):
    v = _values(page)
    cells = {k[0] for k in v if k[1] == "/grid_column"}
    return {c: (v[(c, "/grid_column")], v[(c, "/col_span")], v[(c, "/row_span")]) for c in cells}


def test_table_grid_is_derived_and_counted():
    page = _table({"a": (3, 1, 2), "b": (0, 2, 1), "c": (5, 1, 1), "d": (1, 1, 1)},
                  {"r1": ["a", "b"], "r2": ["c", "d"]})
    edited, counts = hd.apply(page)
    # a@0 spans two rows; b@1-2; row 2 starts after a's column: c@1, d@2
    assert _grid(edited) == {"a": (0, 1, 2), "b": (1, 2, 1), "c": (1, 1, 1), "d": (2, 1, 1)}
    assert counts["table_grid:grid_column_derived"] == 4


def test_table_grid_widens_a_short_row_and_shortens_an_overlapping_span():
    page = _table({"a": (0, 1, 1), "b": (1, 1, 2), "c": (2, 1, 1), "d": (0, 2, 1)},
                  {"r1": ["a", "b", "c"], "r2": ["d"]})
    edited, counts = hd.apply(page)
    grid = _grid(edited)
    assert grid["b"] == (1, 1, 1)  # its row_span would overlap d's two columns in row 2
    assert grid["d"] == (0, 3, 1)  # widened to the table width
    assert counts["table_grid:row_span_changed"] == 1
    assert counts["table_grid:short_row_widened"] == 1


def test_policy_is_idempotent():
    page = _table({"a": (3, 1, 2), "b": (0, 2, 1), "c": (5, 1, 1), "d": (1, 1, 1)},
                  {"r1": ["a", "b"], "r2": ["c", "d"]})
    once, _ = hd.apply(page)
    twice, counts = hd.apply(once)
    assert twice == once
    assert sum(counts.values()) == 0


def test_page_without_node_states_is_untouched():
    page = PageDecodeResult(document_bundle_id="b", outcome="max_steps_exceeded")
    assert hd.apply(page) == (page, {})
