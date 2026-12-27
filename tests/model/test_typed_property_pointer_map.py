"""`typed_property_pointer_map` — the 183-pointer typed-property surface,
its schema-derived enum domains, and the two derived structure surfaces
(repeated containers, union containers).

Everything here is pinned by **literal `(node_type, pointer)` membership,
never by a count.** A count does not carry its own definition: "23" does
not say which root set produced it, which is exactly how two careful
derivations of that number disagreed before the predicate was written
down. A membership pin surfaces a definitional disagreement as a *named
container appearing or vanishing*, and it survives a substitution that
keeps the count.
"""

from __future__ import annotations

import pytest

from unflatten.model import property_head_registry as phr
from unflatten.model import typed_property_pointer_map as tpm

# ---------------------------------------------------------------------------
# The pins. Every literal below was measured against the schema and the
# registry on 2026-09-09; a disagreement is a finding, not a number to
# adjust.
# ---------------------------------------------------------------------------

#: RFC004 §26.9 / DEC-020 — the 8 typed-property unions (clause (i) AND
#: clause (ii)), with their arm domains in schema order.
UNION_CONTAINERS = {
    ("floating_image", "/anchor/horizontal"): ("align", "offset"),
    ("floating_image", "/anchor/vertical"): ("align", "offset"),
    ("floating_image", "/anchor/wrap"): ("none", "top_and_bottom", "square"),
    ("paragraph", "/layout/spacing/line"): ("single", "multiple", "exact", "at_least"),
    ("table", "/layout/width"): ("absolute", "percent", "auto"),
    ("text_frame", "/anchor/horizontal"): ("align", "offset"),
    ("text_frame", "/anchor/vertical"): ("align", "offset"),
    ("text_frame", "/anchor/wrap"): ("none", "top_and_bottom", "square"),
}

#: Clause (i) alone — every `oneOf` whose arms all carry a `const`-valued
#: property, at the predicate root set. The 15 beyond `UNION_CONTAINERS`
#: are node-polymorphism child dispatch with zero typed leaves; clause
#: (ii) is what removes them.
CLAUSE_I_CONTAINERS = frozenset(UNION_CONTAINERS) | {
    ("cell", "/children/*"),
    ("endnote", "/children/*"),
    ("footer", "/children/*"),
    ("footnote", "/children/*"),
    ("header", "/children/*"),
    ("hyperlink", "/children/*"),
    ("list", "/items/*/children/*"),
    ("list_item", "/children/*"),
    ("paragraph", "/children/*"),
    ("row", "/cells/*/children/*"),
    ("section", "/children/*"),
    ("section", "/footers/*/children/*"),
    ("section", "/headers/*/children/*"),
    ("table", "/rows/*/cells/*/children/*"),
    ("text_frame", "/children/*"),
}

#: The only repeated (array-valued) containers in the assigned registry.
REPEATED_CONTAINERS = frozenset(
    {
        ("paragraph", "/layout/tabs"),
        ("section", "/columns/widths_mpt"),
        ("table", "/columns"),
    }
)

#: The self-applying root predicate's answer: a `$defs` entry whose
#: `properties.type` carries a `const`. `anchor` fails it — it is a shared
#: property contract, not a node (RFC004-ERRATA-001 E3), which is why one
#: head serves it on two node types.
NODE_TYPES = frozenset(
    {
        "cell",
        "column_break",
        "endnote",
        "field",
        "floating_image",
        "footer",
        "footnote",
        "header",
        "hyperlink",
        "inline_image",
        "line_break",
        "list",
        "list_item",
        "note_ref",
        "page_break",
        "paragraph",
        "row",
        "run",
        "section",
        "tab",
        "table",
        "text_frame",
    }
)

_REMEDY = (
    "If a node type was added or removed deliberately, update the T12c pin "
    "and the T12b clause-(i) set in the same commit. If it was not, the "
    "schema moved without a decision -- investigate."
)


def _registry_derived_root_set() -> frozenset[str]:
    """A second, structurally different root set: the node types the
    *registry* assigns a head to (14), derived from `_HEAD_ASSIGNMENTS`
    rather than from the schema's own `type` discriminant."""
    return frozenset(
        entry["node_type"] for entry in phr.registry_projection()["mapped"]
    )


# ---------------------------------------------------------------------------
# T12
# ---------------------------------------------------------------------------


class TestPointerMapCoverage:
    def test_pointer_map_covers_every_assigned_pointer(self):
        """183 assigned pointers, partitioned into 155 familied and 28
        deferred, and set-identical with the registry -- so a pointer
        cannot be dropped by being classified into neither."""
        assigned = {
            (entry["node_type"], entry["node_property_pointer"])
            for entry in phr.registry_projection()["mapped"]
        }
        familied = set(tpm.FAMILY)
        deferred = set(tpm.DEFERRED)
        assert familied | deferred == assigned
        assert familied & deferred == set()
        assert len(assigned) == 183
        assert len(familied) == 155
        assert len(deferred) == 28

    def test_families_partition_by_value_type(self):
        """79 integer / 57 enum / 19 boolean familied; 24 string / 4 object
        deferred. Colour is RFC004 §25's own three-way design and an object
        is not a head's target at all, so both are recorded as deferred
        rather than silently dropped."""
        counts = {
            family: sum(1 for value in tpm.FAMILY.values() if value == family)
            for family in ("integer", "enum", "boolean")
        }
        assert counts == {"integer": 79, "enum": 57, "boolean": 19}
        deferred_counts = {
            value_type: sum(1 for v in tpm.DEFERRED.values() if v == value_type)
            for value_type in ("string", "object")
        }
        assert deferred_counts == {"string": 24, "object": 4}

    def test_repeated_containers_are_pinned_by_membership(self):
        """Literal membership, never `len() == 3`: a substitution that
        swaps one container for another keeps the count and must still
        fail."""
        assert tpm.repeated_containers() == REPEATED_CONTAINERS, _REMEDY

    def test_union_containers_are_pinned_by_membership_with_their_arms(self):
        assert dict(tpm.union_containers()) == UNION_CONTAINERS, _REMEDY

    def test_union_surfaces_are_memoized(self):
        """R1: `union_containers` and `union_candidate_containers` were the
        only derived surfaces not memoized, yet `_union_arms` calls
        `union_containers()` once per node. A memoized hit returns the
        identical object; a recompute would not."""
        first = tpm.union_containers()
        assert first is tpm.union_containers()
        first = tpm.union_candidate_containers()
        assert first is tpm.union_candidate_containers()

    def test_head_for_target_delegates_to_the_registry(self):
        for node_type, pointer in tpm.FAMILY:
            assert tpm.head_for_target(node_type, pointer) == phr.head_for_pointer(
                node_type, pointer
            )

    def test_head_for_target_unknown_pointer_refuses(self):
        with pytest.raises(phr.PropertyHeadRegistryError):
            tpm.head_for_target("paragraph", "/layout/invented")


# ---------------------------------------------------------------------------
# T12b -- the attribution mechanism
# ---------------------------------------------------------------------------


class TestClauseMembershipIsPinned:
    def test_clause_i_and_clause_ii_membership_are_pinned(self):
        """Both clauses pinned as *sets*, so the two causes of movement
        fail differently and attribution is mechanical rather than a matter
        of reading the commit:

        - clause-(i) membership changed  => the **schema** moved;
        - clause-(i) stable while the 8 moved => the **registry** moved.

        Clause (ii) makes a schema surface depend on `_HEAD_ASSIGNMENTS`,
        which is a real cost (a union set that moves when the registry
        moves) and the reason this separation is tested rather than
        assumed."""
        clause_i = frozenset(tpm.union_candidate_containers())
        assert clause_i == CLAUSE_I_CONTAINERS, (
            "clause-(i) membership changed. " + _REMEDY
        )
        clause_ii = frozenset(tpm.union_containers())
        assert clause_ii == frozenset(UNION_CONTAINERS), (
            "clause-(ii) membership changed while clause-(i) is pinned above; "
            "if clause-(i) is green this is a REGISTRY cause "
            "(`_HEAD_ASSIGNMENTS` gained or lost a leaf under a union), not a "
            "schema one. " + _REMEDY
        )
        assert len(clause_i - clause_ii) == 15

    def test_the_eight_unions_are_identical_under_a_second_root_set(self):
        """The 8 are invariant across root sets, not merely equal in count.

        The second root set is *structurally different*: it is derived from
        the registry's assigned node types (14), not from the schema's
        `type` discriminant (22). Clause (i) differs there -- 20 rather
        than 23 -- and the 8 do not."""
        alternate = frozenset(
            tpm.union_containers(node_types=_registry_derived_root_set())
        )
        assert alternate == frozenset(UNION_CONTAINERS), _REMEDY
        assert len(tpm.union_candidate_containers(
            node_types=_registry_derived_root_set()
        )) == 20

    def test_union_leaves_are_twenty_six_with_twenty_on_the_anchor_head(self):
        """The surface clause (ii) is measuring: 26 assigned leaves under
        the 8 unions, 20 of them `typed_heads.anchor` -- the second-largest
        head, and the whole of it."""
        assigned = set(tpm.FAMILY) | set(tpm.DEFERRED)
        under_union = [
            (node_type, pointer)
            for (node_type, pointer) in assigned
            for container_type, container in UNION_CONTAINERS
            if node_type == container_type and pointer.startswith(container + "/")
        ]
        assert len(under_union) == 26
        anchor = [
            key for key in under_union if tpm.head_for_target(*key) == "typed_heads.anchor"
        ]
        assert len(anchor) == 20


# ---------------------------------------------------------------------------
# T12c -- the root predicate
# ---------------------------------------------------------------------------


class TestNodeTypePredicate:
    def test_node_type_predicate_excludes_anchor(self):
        """`$defs/anchor` is a shared property contract, not a node
        (RFC004-ERRATA-001 E3) -- which is precisely why *one* head serves
        it on two node types. Rooting the walk there instead gives 26/8/18
        rather than 23/8/15, and that difference is the whole of the
        disagreement between two earlier derivations of this number."""
        node_types = frozenset(tpm.node_types())
        assert node_types == NODE_TYPES, (
            "the node-type predicate's answer changed. " + _REMEDY
        )
        assert "anchor" not in node_types
        assert len(node_types) == 22


# ---------------------------------------------------------------------------
# Enum domains -- schema-derived, never data-derived
# ---------------------------------------------------------------------------


class TestEnumDomain:
    def test_enum_domain_is_defined_for_every_enum_pointer(self):
        for (node_type, pointer), family in tpm.FAMILY.items():
            if family != "enum":
                continue
            assert tpm.enum_domain(node_type, pointer), (node_type, pointer)

    def test_enum_domain_unions_every_oneof_branch(self):
        """The bug this replaces: a domain built from the first batch's
        observed values froze `num_classes` at whatever that batch held.
        `line/mode` has one `const` per branch, and the real domain is the
        union of all four."""
        assert set(tpm.enum_domain("paragraph", "/layout/spacing/line/mode")) == {
            "single",
            "multiple",
            "exact",
            "at_least",
        }

    def test_enum_domain_unknown_pointer_refuses(self):
        with pytest.raises(tpm.UnknownEnumPointerError):
            tpm.enum_domain("paragraph", "/layout/invented")

    def test_enum_domain_is_not_defined_for_a_non_enum_pointer(self):
        with pytest.raises(tpm.UnknownEnumPointerError):
            tpm.enum_domain("paragraph", "/layout/indent/left_mpt")

    def test_enum_domain_never_carries_the_real_palette_for_a_color_pointer(self):
        """T4 (design §5.1/§10.1 T4): the design's own prediction was that
        `enum_domain` would RAISE for a colour pointer; MEASURED instead
        (a real, pre-existing quirk this task does not fix): `color`'s
        `oneOf` has one branch with a `const` (`"auto"`) and one bare
        `pattern` branch, so `_collect_values` silently registers the
        pointer with domain `("auto",)` -- NOT the 733-hex palette, and
        NOT a raise. `PaletteHead`'s encoding therefore MUST go through
        `typed_head_config.palette_domain`, never this function -- pinned
        here as the concrete landmine that makes that requirement real,
        not a hypothetical one."""
        assert tpm.enum_domain("run", "/style/color") == ("auto",)
