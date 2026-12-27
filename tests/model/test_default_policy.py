"""T7a Default Policy (design §2.5, plan P0): the RFC001 §43 mandatory
defaults, closed over every required leaf pointer a strict build can leave
unresolved. Not consulted by `build_strict` (R1) -- `review_candidate.py`
(P4) is the only consumer, and this table is the whole of what it may
impute."""

from __future__ import annotations

import pytest

from unflatten.model import ast_required as ar
from unflatten.model import default_policy as dp
from unflatten.model.typed_property_pointer_map import node_types

#: RFC001 §43 (`docs/rfc/RFC001-canonical-document-ast-v0.1-1.md:1823-1848`),
#: 14 table rows, expanded to their pointer(s). `(node_type, pointer):
#: (value, source)`.
_S43_ROWS = {
    ("paragraph", "/layout/alignment"): "left",
    ("paragraph", "/layout/direction"): "ltr",
    ("paragraph", "/layout/indent/left_mpt"): 0,
    ("paragraph", "/layout/indent/right_mpt"): 0,
    ("paragraph", "/layout/indent/first_line_mpt"): 0,
    ("paragraph", "/layout/indent/hanging_mpt"): 0,
    ("paragraph", "/layout/spacing/before_mpt"): 0,
    ("paragraph", "/layout/spacing/after_mpt"): 0,
    ("paragraph", "/layout/spacing/line/mode"): "single",
    ("paragraph", "/layout/pagination/keep_with_next"): False,
    ("paragraph", "/layout/pagination/keep_lines"): False,
    ("paragraph", "/layout/pagination/widow_control"): True,
    ("run", "/style/bold"): False,
    ("run", "/style/italic"): False,
    ("run", "/style/strike"): False,
    ("run", "/style/underline"): "none",
    ("run", "/style/color"): "#000000",
    ("run", "/style/character_spacing_mpt"): 0,
    ("cell", "/layout/vertical_alignment"): "top",
    ("table", "/layout/alignment"): "left",
    ("row", "/layout/height/mode"): "auto",
}

_S43_SOURCE = "RFC001 §43 v0.1-1"


def test_lookup_rfc001_s43_row_pins_the_literal_default():
    for (node_type, pointer), value in _S43_ROWS.items():
        record = dp.lookup(node_type, pointer)
        assert record.default_defined is True
        assert record.default_value == value
        assert record.default_source == _S43_SOURCE
        assert record.must_predict is True
        assert record.may_impute is True


def test_lookup_font_family_and_font_size_are_not_default_defined():
    for pointer in ("/style/font_family", "/style/font_size_mpt"):
        record = dp.lookup("run", pointer)
        assert record.default_defined is False
        assert record.default_value is None
        assert record.default_source is None
        assert record.may_impute is False
        assert record.must_predict is True


def test_lookup_page_break_before_and_row_height_value_are_not_imputable():
    """Q8: neither pointer has a §43 row, so both stay `default_defined =
    False` until an errata ratifies a value (design §6 Q8)."""
    page_break = dp.lookup("paragraph", "/layout/pagination/page_break_before")
    row_height_value = dp.lookup("row", "/layout/height/value_mpt")
    for record in (page_break, row_height_value):
        assert record.default_defined is False
        assert record.default_value is None
        assert record.may_impute is False


def test_default_policy_covers_every_required_leaf_pointer_exactly():
    expected = {
        (node_type, pointer)
        for node_type in node_types()
        for pointer in ar.required_leaf_pointers(node_type) - dp._BUILDER_POINTERS
    } | dp._EXTRA_CONTAINER_POINTERS
    got = {(record.node_type, record.pointer) for record in dp.DEFAULT_POLICY}
    assert got == expected


def test_lookup_builder_pointer_raises_key_error():
    """R8: `/resource_ref` and `/note_id` have no policy record and are
    never imputable -- the policy for them is `KeyError`, not a permissive
    default."""
    with pytest.raises(KeyError):
        dp.lookup("inline_image", "/resource_ref")
    with pytest.raises(KeyError):
        dp.lookup("note_ref", "/note_id")


def test_lookup_indexed_pointer_normalizes_to_the_star_record():
    indexed = dp.lookup("paragraph", "/layout/tabs/0/leader")
    starred = dp.lookup("paragraph", "/layout/tabs/*/leader")
    assert indexed == starred
    assert indexed.default_defined is False

    indexed_deep = dp.lookup("table", "/columns/3/width_mpt")
    starred_deep = dp.lookup("table", "/columns/*/width_mpt")
    assert indexed_deep == starred_deep


def test_default_policy_may_impute_iff_default_defined_and_must_predict_always():
    for record in dp.DEFAULT_POLICY:
        assert record.may_impute == record.default_defined
        assert record.must_predict is True


def test_default_policy_hash_pins_its_literal():
    assert dp.default_policy_hash() == (
        "sha256:ce94b952dd6e1ee67cae6cd84a64f268caf2498eed82598d97403b3186d9c4c5"
    )
