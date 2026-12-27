"""Task 0 — pointer census as an executable fact (plan table row 0).

Pure verification against EXISTING production code
(`unflatten.model.property_head_registry`, `unflatten.model.property_pointers`).
No new production module: this test is the executable record of the
measured slice-1 pointer census (design §1.1) — if a measured number ever
drifts from what is asserted here, that is the signal to stop the whole
slice, not to edit the assertion to match.
"""

from __future__ import annotations

from collections import Counter

import pytest

from unflatten.model import property_pointers as properties
from unflatten.model import property_head_registry as phr


def _paragraph_dense_pointers() -> list[str]:
    projection = phr.registry_projection()
    return [
        entry["node_property_pointer"]
        for entry in projection["mapped"]
        if entry["node_type"] == "paragraph" and entry["head_id"] == "expert_adapter.dense"
    ]


def test_registry_projection_maps_exactly_35_paragraph_pointers_to_expert_adapter_dense():
    pointers = _paragraph_dense_pointers()
    assert len(pointers) == 35
    # Exact enumeration, not just a count, so a future registry edit that
    # keeps the count at 35 by coincidence (add one, drop another) is still
    # caught.
    assert len(set(pointers)) == 35


def test_every_paragraph_dense_pointer_resolves_to_a_value_type_with_measured_counts():
    pointers = _paragraph_dense_pointers()
    paragraph_registry = properties.pointer_registry()["paragraph"]

    value_types: dict[str, str] = {}
    for pointer in pointers:
        normalized = properties.normalize_pointer(pointer)
        assert normalized in paragraph_registry, (
            f"{pointer!r} (normalized {normalized!r}) does not resolve in "
            "dataset/targets/properties.py::pointer_registry()"
        )
        value_types[pointer] = paragraph_registry[normalized]

    counts = Counter(value_types.values())
    # Measured 2026-09-06 against the current schema: 15 integer, 10 enum,
    # 5 string (background + the four border colors), 4 boolean, 1 object
    # (the nullable `/style/borders` container itself). This is NOT the
    # "boolean/enum/integer/color" split the task prompt assumed — colors
    # resolve to value_type "string" (hex literal), not a dedicated "color"
    # value_type, and `/style/borders` itself is a nullable object
    # container, not a leaf scalar. Measured, not adjusted to match.
    assert counts == Counter(
        {"integer": 15, "enum": 10, "string": 5, "boolean": 4, "object": 1}
    )
    assert sum(counts.values()) == 35


def test_head_for_pointer_raises_for_a_pointer_neither_mapped_nor_excluded():
    with pytest.raises(phr.PropertyHeadRegistryError):
        phr.head_for_pointer("paragraph", "/does_not_exist_anywhere")


@pytest.mark.parametrize("key", sorted(phr.EXCLUDED_PROPERTY_POINTERS))
def test_excluded_property_pointers_are_excluded_not_mapped(key: tuple[str, str]):
    node_type, pointer = key
    assert key not in phr.property_head_registry()
    with pytest.raises(phr.PropertyHeadRegistryError):
        phr.head_for_pointer(node_type, pointer)


def test_excluded_property_pointers_has_exactly_seven_entries():
    assert len(phr.EXCLUDED_PROPERTY_POINTERS) == 7
