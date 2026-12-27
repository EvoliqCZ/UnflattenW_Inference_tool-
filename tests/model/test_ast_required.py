"""T0 of the AST Builder design (docs/plans/spec-ast-builder-design.md §10):
the required RFC001 leaf properties per node type, and how many of them the
typed-head registry covers. Literal counts measured 2026-09-22 -- a schema or
registry change that opens a new gap fails here instead of silently."""

from __future__ import annotations

from unflatten.model import ast_required as ar
from unflatten.model.property_head_registry import (
    _HEAD_ASSIGNMENTS,
    EXCLUDED_PROPERTY_POINTERS,
)

#: design §10 rev 3, measured 2026-09-22: node type -> (required, head, excluded).
#: Totals 132 / 123 / 6; the builder supplies /resource_ref (x2) and note_ref /note_id.
_MEASURED = {
    "section": (13, 13, 0),  # widths_mpt: elements by head, length derived (DEC-037)
    "paragraph": (23, 23, 0),
    "run": (14, 14, 0),
    "table": (9, 9, 0),
    "row": (4, 4, 0),
    "cell": (12, 12, 0),
    "list": (6, 6, 0),
    "inline_image": (9, 7, 1),
    "floating_image": (22, 19, 2),
    "text_frame": (13, 12, 1),
    "header": (1, 1, 0),
    "footer": (1, 1, 0),
    "field": (1, 1, 0),
    "hyperlink": (2, 1, 1),
    "note_ref": (2, 0, 1),
}


def _covered(node_type: str, pointers: frozenset[str], table) -> int:
    return sum(ar.registry_pointer_matches(node_type, p, table) for p in pointers)


def test_required_leaf_pointers_counts_match_the_measurement():
    got = {}
    for node_type in _MEASURED:
        required = ar.required_leaf_pointers(node_type)
        got[node_type] = (
            len(required),
            _covered(node_type, required, _HEAD_ASSIGNMENTS),
            _covered(node_type, required, EXCLUDED_PROPERTY_POINTERS),
        )
    assert got == _MEASURED


def test_required_leaf_pointers_of_floating_image_include_union_arms_and_z_order():
    required = ar.required_leaf_pointers("floating_image")
    assert "/anchor/z_order" in required
    assert "/anchor/horizontal/mode" in required
    assert "/resource_ref" in required
    assert "/id" not in required and "/type" not in required


def test_indexed_registry_pointer_matches_its_array_field():
    assert ar.registry_pointer_matches("section", "/columns/widths_mpt", _HEAD_ASSIGNMENTS)


def test_unknown_node_type_refuses():
    import pytest

    with pytest.raises(KeyError):
        ar.required_leaf_pointers("not_a_node")


def test_nullable_object_without_required_members_is_itself_the_leaf():
    assert "/style/borders" in ar.required_leaf_pointers("paragraph")


def test_array_of_objects_is_addressed_elementwise():
    required = ar.required_leaf_pointers("paragraph")
    assert "/layout/tabs/*/position_mpt" in required
    assert "/layout/tabs" not in required


# ---------------------------------------------------------------------------
# integer_bounds through oneOf/anyOf union arms (2026-09-26)
#
# The sealed v15b cohort (step 27 915) carried a table with
# /layout/width/value_mpt = -3415 that failed the schema: integer_bounds walked
# only "properties"/"items", so a leaf inside a union arm resolved to
# (None, None) and typed_projection.clamp_integer never clamped it. Bounds are
# combined across arms as the LOOSEST (a value legal in any arm is never
# clamped away); an integer `const` c is the bounds (c, c).
# ---------------------------------------------------------------------------


def test_integer_bounds_table_width_value_mpt_is_loosest_of_absolute_and_auto_arms():
    # absolute: length_mpt_nonneg (0, None); auto: const 0 -> (0, 0); loosest (0, None)
    assert ar.integer_bounds("table", "/layout/width/value_mpt") == (0, None)


def test_integer_bounds_table_width_value_ppm_comes_from_the_percent_arm():
    assert ar.integer_bounds("table", "/layout/width/value_ppm") == (0, 1_000_000)


def test_integer_bounds_line_spacing_value_mpt_from_exact_and_at_least_arms():
    assert ar.integer_bounds("paragraph", "/layout/spacing/line/value_mpt") == (0, None)


def test_integer_bounds_line_spacing_multiplier_ppm_is_unbounded_in_the_schema():
    # `multiple` arm: $ref ratio_ppm, a bare integer with no minimum/maximum.
    assert ar.integer_bounds("paragraph", "/layout/spacing/line/multiplier_ppm") == (None, None)


def test_integer_bounds_anchor_offset_leaves_are_signed_and_unbounded():
    # `offset` arms: $ref length_mpt (signed, no bounds) on both anchored node types.
    for node_type in ("floating_image", "text_frame"):
        for axis in ("horizontal", "vertical"):
            assert ar.integer_bounds(node_type, f"/anchor/{axis}/offset_mpt") == (None, None)


def test_integer_bounds_string_mode_const_is_not_an_integer_bound():
    assert ar.integer_bounds("table", "/layout/width/mode") == (None, None)


def test_integer_bounds_plain_leaves_unchanged():
    assert ar.integer_bounds("table", "/columns/3/width_mpt") == (0, None)
    assert ar.integer_bounds("table", "/columns/*/width_mpt") == (0, None)
    assert ar.integer_bounds("cell", "/layout/width_mpt") == (0, None)
    assert ar.integer_bounds("paragraph", "/layout/spacing/before_mpt") == (0, None)
    assert ar.integer_bounds("floating_image", "/anchor/z_order") == (0, None)


def test_integer_bounds_unresolved_pointer_returns_none_pair():
    assert ar.integer_bounds("table", "/nope") == (None, None)
    assert ar.integer_bounds("table", "/layout/width/nope") == (None, None)  # in no arm
    assert ar.integer_bounds("not_a_node", "/layout") == (None, None)


#: INVENTORY, measured 2026-09-26 after the union fix: every union leaf reachable
#: from union_containers() x union_arm_leaves() whose bounds are no longer
#: (None, None). All 26 union leaves were (None, None) before the fix. A schema
#: or walker change that moves any bound fails here instead of silently.
_UNION_LEAF_BOUNDS = {
    ("paragraph", "/layout/spacing/line/value_mpt"): (0, None),
    ("table", "/layout/width/value_mpt"): (0, None),
    ("table", "/layout/width/value_ppm"): (0, 1_000_000),
}


def test_integer_bounds_union_leaf_inventory_matches_the_measurement():
    from unflatten.model.typed_property_pointer_map import union_containers

    leaves = {
        (node_type, leaf)
        for node_type, container in union_containers()
        for arm_leaves in ar.union_arm_leaves(node_type, container).values()
        for leaf in arm_leaves
    }
    assert len(leaves) == 26
    bounded = {
        key: ar.integer_bounds(*key)
        for key in sorted(leaves)
        if ar.integer_bounds(*key) != (None, None)
    }
    assert bounded == _UNION_LEAF_BOUNDS


def test_clamp_integer_projects_negative_table_width_into_the_absolute_arm_minimum():
    """The sealed v15b table n36-class defect: value_mpt -3415 must clamp to 0."""
    from unflatten.model import typed_projection as tp

    assert tp.clamp_integer("table", "/layout/width/value_mpt", -3415) == 0
    assert tp.clamp_integer("table", "/layout/width/value_ppm", 1_500_000) == 1_000_000


# ---------------------------------------------------------------------------
# The LOOSEST rule across union arms (review 2026-09-26): every real union
# leaf has minimum 0 in all of its arms, so `min(lows)` was never observed to
# differ from `max(lows)`. A synthetic schema makes the arms disagree.
# ---------------------------------------------------------------------------


def _synthetic_integer_bounds(monkeypatch, b_arm_bounds: dict) -> tuple[int | None, int | None]:
    """`integer_bounds("synthetic", "/u/v")` under a two-arm union whose arm
    `a` is [5, 10] and arm `b` is [0, ...] (`b_arm_bounds` adds its maximum);
    the `integer_bounds` cache is cleared before and after."""
    defs = {"synthetic": {"properties": {"u": {"oneOf": [
        {"properties": {"mode": {"const": "a"},
                        "v": {"type": "integer", "minimum": 5, "maximum": 10}},
         "required": ["mode", "v"]},
        {"properties": {"mode": {"const": "b"},
                        "v": {"type": "integer", "minimum": 0, **b_arm_bounds}},
         "required": ["mode", "v"]},
    ]}}}}
    ar.integer_bounds.cache_clear()
    monkeypatch.setattr(ar, "_defs", lambda: defs)
    try:
        return ar.integer_bounds("synthetic", "/u/v")
    finally:
        ar.integer_bounds.cache_clear()


def test_integer_bounds_union_arms_take_the_smallest_minimum_and_largest_maximum(monkeypatch):
    # arm a [5, 10], arm b [0, open): the lower bound is b's 0, the upper is open
    assert _synthetic_integer_bounds(monkeypatch, {}) == (0, None)
    # arm b [0, 20]: both arms bounded above, the upper bound is the LARGER 20
    assert _synthetic_integer_bounds(monkeypatch, {"maximum": 20}) == (0, 20)
