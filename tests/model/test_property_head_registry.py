"""RFC004 §24.2 / RFC005 §9.1 item 8 Property Head Registry: completeness,
single-ownership and cross-agreement proofs against the trainable-group
registry (S0 model_admission artefact).

`docs/plans/dense-v0-ratification-packet.md` R4-9 already fixed, at tensor
granularity, that `table/columns/*/width_mpt` and the cell span fields are
owned by `table_plan`, never by `typed_heads.table` / `typed_heads.row_cell`.
The most valuable proof here is that this registry's pointer -> head mapping
reproduces exactly that split, so a property can never be predicted twice or
never (task instruction: "an unmapped pointer must fail loudly").
"""

from __future__ import annotations

import pytest

from unflatten.model.property_pointers import pointer_registry
from unflatten.model.hashing import domain_hash
from unflatten.model.property_head_registry import (
    EXCLUDED_PROPERTY_POINTERS,
    PROPERTY_HEAD_REGISTRY_HASH,
    excluded_pointer_reason,
    head_for_pointer,
    is_known_head_id,
    property_head_registry,
    registry_projection,
)


def _all_pointer_registry_pairs() -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for node_type, pointers in pointer_registry().items():
        for pointer in pointers:
            pairs.add((node_type, pointer))
    return pairs


class TestCompleteness:
    def test_every_pointer_registry_pair_is_mapped_or_excluded(self):
        mapped = set(property_head_registry())
        excluded = set(EXCLUDED_PROPERTY_POINTERS)
        assert _all_pointer_registry_pairs() == mapped | excluded

    def test_mapped_and_excluded_are_disjoint(self):
        mapped = set(property_head_registry())
        excluded = set(EXCLUDED_PROPERTY_POINTERS)
        assert mapped.isdisjoint(excluded)

    def test_every_pointer_maps_to_exactly_one_head(self):
        registry = property_head_registry()
        assert len(registry) == len(set(registry))  # dict keys already unique

    def test_paragraph_and_run_are_fully_mapped_no_exclusions(self):
        # RFC004 §26.2/§26.3 cover every paragraph/run pointer with no gaps.
        registry = property_head_registry()
        for node_type in ("paragraph", "run"):
            assert all(nt != node_type for nt, _p in EXCLUDED_PROPERTY_POINTERS)
            mapped_pointers = {p for nt, p in registry if nt == node_type}
            all_pointers = set(pointer_registry()[node_type])
            assert mapped_pointers == all_pointers

    def test_unmapped_unexcluded_pointer_raises(self):
        with pytest.raises(KeyError):
            head_for_pointer("paragraph", "/nonexistent/pointer")

    def test_excluded_pointer_reason_is_present_for_every_exclusion(self):
        for node_type, pointer in EXCLUDED_PROPERTY_POINTERS:
            reason = excluded_pointer_reason(node_type, pointer)
            assert isinstance(reason, str) and reason


class TestWordVisualV1Exclusions:
    """The SEVEN pointers that stay without a head after RFC004-ERRATA-001.

    Before that erratum 65 pointers were excluded, because RFC004 §26 was
    written against `word-core-v0` while the dataset had already moved to
    `word-visual-v1.1` — the dataset overtook the model contract. The owner
    ratified 59 new heads on 2026-09-04 and, in the same decision, took one
    mapping AWAY. What is left is not a backlog; each of the seven has a
    reason that will not expire.
    """

    #: (node_type, pointer) -> why it can never be learned from the render.
    EXPECTED_EXCLUSIONS = {
        ("list", "/marker/text"),
        ("hyperlink", "/target/uri"),
        ("note_ref", "/marker_text"),
        ("inline_image", "/alt_text"),
        ("floating_image", "/alt_text"),
        ("floating_image", "/anchor/z_order"),
        ("text_frame", "/anchor/z_order"),
    }

    def test_exclusions_are_exactly_the_seven_ratified_ones(self):
        assert set(EXCLUDED_PROPERTY_POINTERS) == self.EXPECTED_EXCLUSIONS

    @pytest.mark.parametrize("node_type", ["inline_image", "floating_image"])
    def test_alt_text_has_no_head_on_either_image_type(self, node_type):
        """ERRATA-001 E7.3. Alt text never reaches the rendered page, so it
        is unlearnable from pixels; a head would teach confident invention.

        For `inline_image` this REMOVED a mapping that had shipped — the
        assertion guards against it being restored by a well-meaning edit
        that reads §26.6's prose without the erratum.
        """
        registry = property_head_registry()
        assert (node_type, "/alt_text") not in registry
        assert (node_type, "/alt_text") in EXCLUDED_PROPERTY_POINTERS

    @pytest.mark.parametrize("node_type", ["floating_image", "text_frame"])
    def test_z_order_has_no_head(self, node_type):
        """ERRATA-001 E7.1: unobservable unless the objects overlap, and
        ordinal stacking belongs to the Tree Decoder."""
        registry = property_head_registry()
        assert (node_type, "/anchor/z_order") not in registry
        assert (node_type, "/anchor/z_order") in EXCLUDED_PROPERTY_POINTERS

    @pytest.mark.parametrize(
        "node_type", ["header", "footer", "field", "hyperlink", "text_frame", "floating_image"]
    )
    def test_word_visual_node_type_is_no_longer_entirely_excluded(self, node_type):
        """The inverse of the pre-erratum pin: these node types now DO carry
        heads. Kept as a test rather than deleted, because a regression that
        silently re-excluded them would otherwise look like a passing suite.
        """
        registry = property_head_registry()
        assert any(nt == node_type for nt, _p in registry), node_type

    def test_list_marker_text_excluded_but_rest_of_list_mapped(self):
        registry = property_head_registry()
        assert ("list", "/marker/text") in EXCLUDED_PROPERTY_POINTERS
        assert ("list", "/marker/text") not in registry
        mapped = {p for nt, p in registry if nt == "list"}
        assert mapped == set(pointer_registry()["list"]) - {"/marker/text"}

    def test_section_word_visual_v1_fields_now_have_heads(self):
        """ERRATA-001 E2: the 24 page properties join §26.1 on the SAME dense
        tensor identity — a new trainable group would have bought nothing."""
        registry = property_head_registry()
        for pointer in (
            "/vertical_alignment",
            "/page_numbering/format",
            "/page_numbering/start",
            "/margins/header_mpt",
            "/margins/footer_mpt",
            "/page_borders/sides/top/width_mpt",
        ):
            assert registry[("section", pointer)] == "expert_adapter.dense"

    def test_anchor_is_one_shared_head_across_both_node_types(self):
        """ERRATA-001 E3: `$defs/anchor` is ONE ratified contract, so it gets
        one head. Two heads would duplicate it at parameter level."""
        registry = property_head_registry()
        owners = {
            head
            for (nt, p), head in registry.items()
            if p.startswith("/anchor/") and nt in ("floating_image", "text_frame")
        }
        assert owners == {"typed_heads.anchor"}

    def test_floating_image_geometry_shares_the_inline_image_identity(self):
        """ERRATA-001 E4: the same property family must not be trainable or
        frozen depending on whether the image floats."""
        registry = property_head_registry()
        for pointer in ("/size/width_mpt", "/crop/left_ppm", "/rotation_mdeg"):
            assert registry[("floating_image", pointer)] == "typed_heads.inline_image"
            assert registry[("inline_image", pointer)] == "typed_heads.inline_image"


class TestCrossCheckAgainstTrainableGroupRegistry:
    """The one proof the task calls out as most valuable."""


    def test_table_columns_width_owned_by_table_plan_not_typed_heads_table(self):
        registry = property_head_registry()
        assert registry[("table", "/columns/*/width_mpt")] == "table_plan"
        assert all(
            head != "typed_heads.table"
            for (nt, p), head in registry.items()
            if nt == "table" and p == "/columns/*/width_mpt"
        )

    def test_cell_span_fields_owned_by_table_plan_not_typed_heads_row_cell(self):
        registry = property_head_registry()
        for pointer in ("/grid_column", "/col_span", "/row_span"):
            assert registry[("cell", pointer)] == "table_plan"

    def test_non_span_cell_fields_owned_by_typed_heads_row_cell(self):
        registry = property_head_registry()
        for nt, pointer in registry:
            if nt != "cell" or pointer in ("/grid_column", "/col_span", "/row_span"):
                continue
            assert registry[(nt, pointer)] == "typed_heads.row_cell"

    def test_row_fields_owned_by_typed_heads_row_cell(self):
        registry = property_head_registry()
        for nt, pointer in registry:
            if nt == "row":
                assert registry[(nt, pointer)] == "typed_heads.row_cell"

    def test_inline_image_fields_owned_by_typed_heads_inline_image(self):
        registry = property_head_registry()
        for nt, pointer in registry:
            if nt == "inline_image":
                assert registry[(nt, pointer)] == "typed_heads.inline_image"


class TestKnownHeadIds:
    def test_is_known_head_id_true_for_every_head_used(self):
        for head in property_head_registry().values():
            assert is_known_head_id(head)

    def test_is_known_head_id_false_for_unknown(self):
        assert is_known_head_id("typed_heads.paragraph") is False
        assert is_known_head_id("not_a_head") is False


class TestHash:
    def test_hash_matches_recomputation(self):
        assert PROPERTY_HEAD_REGISTRY_HASH == domain_hash(
            "rfc004.property-head-registry.v0", registry_projection()
        )

    def test_hash_is_deterministic_across_calls(self):
        assert registry_projection() == registry_projection()

    def test_registry_returns_fresh_copy(self):
        r1 = property_head_registry()
        r1[("paragraph", "/semantic/role")] = "mutated"
        r2 = property_head_registry()
        assert r2[("paragraph", "/semantic/role")] != "mutated"
