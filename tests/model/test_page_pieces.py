"""Tests for `unflatten.model.page_pieces` (DEC-033 §4/§10)."""

from __future__ import annotations

import pytest

from unflatten.model.page_pieces import piece_kind, piece_kinds_for_page

# doc > section > [header(n2) > paragraph(n3) > run(n4)], body paragraph(n5) > run(n6)
STRUCTURAL = {
    "events": [
        {"index": 0, "op": "open", "node_id": "doc", "node_type": "document"},
        {"index": 1, "op": "open", "node_id": "n1", "node_type": "section"},
        {"index": 2, "op": "open", "node_id": "n2", "node_type": "header"},
        {"index": 3, "op": "open", "node_id": "n3", "node_type": "paragraph"},
        {"index": 4, "op": "open", "node_id": "n4", "node_type": "run"},
        {"index": 5, "op": "text", "node_id": "n4", "text_span_id": "txt_5"},
        {"index": 6, "op": "close", "node_id": "n4", "open_index": 4},
        {"index": 7, "op": "close", "node_id": "n3", "open_index": 3},
        {"index": 8, "op": "close", "node_id": "n2", "open_index": 2},
        {"index": 9, "op": "open", "node_id": "n5", "node_type": "paragraph"},
        {"index": 10, "op": "open", "node_id": "n6", "node_type": "run"},
        {"index": 11, "op": "text", "node_id": "n6", "text_span_id": "txt_11"},
        {"index": 12, "op": "close", "node_id": "n6", "open_index": 10},
        {"index": 13, "op": "close", "node_id": "n5", "open_index": 9},
        {"index": 14, "op": "close", "node_id": "n1", "open_index": 1},
        {"index": 15, "op": "close", "node_id": "doc", "open_index": 0},
    ],
    "node_order": ["doc", "n1", "n2", "n3", "n4", "n5", "n6"],
    "node_types": ["document", "section", "header", "paragraph", "run", "paragraph", "run"],
    # parent_index[i] = the parent's OPEN event index, -1 for the document root.
    "parent_index": [-1, 0, 1, 2, 3, 1, 9],
}


def _slice(node_id: str, node_type: str, continuation: str) -> dict:
    return {"node_id": node_id, "node_type": node_type, "continuation": continuation}


def test_header_node_itself_is_always_whole_even_when_continuation_reads_middle():
    fragment = {"slices": [_slice("n2", "header", "middle")]}
    assert piece_kind(fragment, "n2", STRUCTURAL) == "whole"


def test_a_node_under_a_header_is_always_whole_even_when_continuation_reads_middle():
    """A repeated header's paragraph reads `continuation == "middle"` on
    any page that is neither the section's first nor last -- DEC-033
    still calls this `"whole"`: it is a complete placement of the header,
    not a piece of a node split across pages."""
    fragment = {"slices": [_slice("n3", "paragraph", "middle")]}
    assert piece_kind(fragment, "n3", STRUCTURAL) == "whole"


@pytest.mark.parametrize(
    "continuation, expected",
    [("complete", "whole"), ("start", "first"), ("middle", "middle"), ("end", "last")],
)
def test_a_body_node_reads_its_own_continuation(continuation, expected):
    fragment = {"slices": [_slice("n5", "paragraph", continuation)]}
    assert piece_kind(fragment, "n5", STRUCTURAL) == expected


def test_a_run_under_a_split_body_paragraph_also_reads_its_own_continuation():
    fragment = {"slices": [_slice("n6", "run", "end")]}
    assert piece_kind(fragment, "n6", STRUCTURAL) == "last"


def test_a_node_absent_from_the_fragment_raises():
    fragment = {"slices": [_slice("n5", "paragraph", "complete")]}
    with pytest.raises(KeyError):
        piece_kind(fragment, "n6", STRUCTURAL)


def test_piece_kinds_for_page_matches_piece_kind_for_every_slice():
    fragment = {
        "slices": [
            _slice("n2", "header", "middle"),
            _slice("n3", "paragraph", "middle"),
            _slice("n5", "paragraph", "start"),
            _slice("n6", "run", "end"),
        ]
    }
    kinds = piece_kinds_for_page(fragment, STRUCTURAL)
    assert kinds == {
        node_id: piece_kind(fragment, node_id, STRUCTURAL)
        for node_id in ("n2", "n3", "n5", "n6")
    }


# doc > section(n1) > table(tbl1) > row(r1)
_TABLE_STRUCTURAL = {
    "events": [
        {"index": 0, "op": "open", "node_id": "doc", "node_type": "document"},
        {"index": 1, "op": "open", "node_id": "n1", "node_type": "section"},
        {"index": 2, "op": "open", "node_id": "tbl1", "node_type": "table"},
        {"index": 3, "op": "open", "node_id": "r1", "node_type": "row"},
        {"index": 4, "op": "close", "node_id": "r1", "open_index": 3},
        {"index": 5, "op": "close", "node_id": "tbl1", "open_index": 2},
        {"index": 6, "op": "close", "node_id": "n1", "open_index": 1},
        {"index": 7, "op": "close", "node_id": "doc", "open_index": 0},
    ],
    "node_order": ["doc", "n1", "tbl1", "r1"],
    "node_types": ["document", "section", "table", "row"],
    "parent_index": [-1, 0, 1, 2],
}


def test_piece_kinds_for_page_a_row_follows_its_table_not_its_own_slice():
    """The row's OWN `continuation` reads `"complete"` -- a row is never
    itself split across pages -- but its table's is `"middle"`, and
    DEC-033's `repeat_header` rule (T7) is about the table."""
    fragment = {
        "slices": [
            _slice("tbl1", "table", "middle"),
            _slice("r1", "row", "complete"),
        ]
    }
    kinds = piece_kinds_for_page(fragment, _TABLE_STRUCTURAL)
    assert kinds["tbl1"] == "middle"
    assert kinds["r1"] == "middle"
    # Direct `piece_kind` on the row alone would disagree -- that mismatch
    # is exactly why `piece_kinds_for_page` overrides it.
    assert piece_kind(fragment, "r1", _TABLE_STRUCTURAL) == "whole"
