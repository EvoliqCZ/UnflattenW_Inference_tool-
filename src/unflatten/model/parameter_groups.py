from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainableGroup:
    """One row of the closed parameter-group registry."""

    group_id: str
    kind: str  # "trainable_primary_s1" | "frozen_base" | "not_applicable" | "lora"
    parent_group_id: str | None
    s1_allowed_states: frozenset[str]
    owned_tensor_identities: tuple[str, ...]


def _group(
    group_id: str,
    kind: str,
    s1_allowed_states: frozenset[str],
    owned_tensor_identities: tuple[str, ...] = (),
    parent_group_id: str | None = None,
) -> TrainableGroup:
    return TrainableGroup(
        group_id=group_id,
        kind=kind,
        parent_group_id=parent_group_id,
        s1_allowed_states=frozenset(s1_allowed_states),
        owned_tensor_identities=owned_tensor_identities,
    )


#: The closed registry itself, keyed by exact group ID. Ordering here is the
#: canonical enumeration order used by :func:`registry_projection`.
_REGISTRY: dict[str, TrainableGroup] = {
    g.group_id: g
    for g in (
        # --- R5-3 primary S1 trainable groups (exactly four) -------------
        _group(
            "adapter.projection",
            "trainable_primary_s1",
            frozenset({"trainable"}),
            ("adapter.projection/base_weights",),
        ),
        _group(
            "document_context_encoder",
            "trainable_primary_s1",
            frozenset({"trainable"}),
            ("document_context_encoder/base_weights",),
        ),
        _group(
            "tree_text_decoder",
            "trainable_primary_s1",
            frozenset({"trainable"}),
            (
                "tree_text_decoder/structural_additions",
                "tree_text_decoder/text_additions",
                "tree_text_decoder/base_weights",
            ),
        ),
        _group(
            "expert_adapter.dense",
            "trainable_primary_s1",
            frozenset({"trainable"}),
            ("expert_adapter.dense/base_weights",),
        ),
        # --- frozen-in-S1 base groups that own real dense V0 tensors -----
        _group(
            "backbone.visual",
            "frozen_base",
            frozenset({"frozen"}),
            ("backbone.visual/base_weights",),
        ),
        _group(
            "backbone.language",
            "frozen_base",
            frozenset({"frozen"}),
            ("backbone.language/base_weights",),
        ),
        _group(
            "backbone.projector",
            "frozen_base",
            frozenset({"frozen"}),
            ("backbone.projector/base_weights",),
        ),
        _group(
            # RFC004-ERRATA-001 E4: floating_image geometry SHARES this
            # tensor identity — the same property family must not be
            # trainable or frozen depending on whether the image floats.
            # E7.3 removed `alt_text` from this group's ownership: alt text
            # never reaches the rendered page, so no head owns it.
            "typed_heads.inline_image",
            "frozen_base",
            frozenset({"frozen", "not_applicable"}),
            (
                "inline_image/size",
                "inline_image/crop",
                "inline_image/rotation_mdeg",
                "floating_image/size",
                "floating_image/crop",
                "floating_image/rotation_mdeg",
            ),
        ),
        _group(
            # RFC004-ERRATA-001 E3: ONE anchor head for floating_image and
            # text_frame together. `$defs/anchor` is a single ratified
            # contract; two heads would duplicate it at parameter level,
            # which RFC001-ERRATA-004 E1 already rejected once. `z_order`
            # is deliberately NOT owned here (E7.1) — it is unobservable
            # when floating objects do not overlap.
            "typed_heads.anchor",
            "frozen_base",
            frozenset({"frozen", "not_applicable"}),
            (
                "anchor/placement",
                "anchor/wrap",
                "anchor/overlap_and_depth",
            ),
        ),
        _group(
            "typed_heads.table",
            "frozen_base",
            frozenset({"frozen", "not_applicable"}),
            ("table/layout_style_except_column_widths",),
        ),
        _group(
            "typed_heads.row_cell",
            "frozen_base",
            frozenset({"frozen", "not_applicable"}),
            (
                "row/layout",
                "cell/layout_style_except_grid_span",
            ),
        ),
        _group(
            "table_plan",
            "frozen_base",
            frozenset({"frozen", "diagnostic_only"}),
            (
                "table_plan/grid_column_count",
                "table_plan/row_refs",
                "table/columns/*/width_mpt",
                "cell/grid_column",
                "cell/col_span",
                "cell/row_span",
                "table_plan/boundary_claims",
            ),
        ),
        _group(
            "resource_recovery",
            "frozen_base",
            frozenset({"frozen", "not_applicable"}),
            (
                "resource_recovery/crop_bytes",
                "resource_recovery/raster_bytes",
                "resource_recovery/mime_validation",
                "resource_recovery/dimensions_validation",
                "resource_recovery/slot_resolution",
            ),
        ),
        _group(
            # DEC-027: the S2 region/visual aligner. A real, instantiated
            # child of the candidate model (unlike the not_applicable
            # groups below), frozen until S2, so it is a frozen_base group
            # owning its four submodule tensor identities.
            "node_visual_aligner",
            "frozen_base",
            frozenset({"frozen", "not_applicable"}),
            (
                "node_visual_aligner/query",
                "node_visual_aligner/attention",
                "node_visual_aligner/bbox_head",
                "node_visual_aligner/status_head",
            ),
        ),
        # --- groups RFC004 names but dense V0 never instantiates ---------
        _group(
            "visual_compressor",
            "not_applicable",
            frozenset({"not_applicable"}),
        ),
        _group(
            "speculators",
            "not_applicable",
            frozenset({"not_applicable"}),
        ),
        _group(
            "confidence_heads",
            "not_applicable",
            frozenset({"not_applicable"}),
        ),
        # --- the four closed LoRA delta groups ----------------------------
        _group(
            "lora.backbone.visual",
            "lora",
            frozenset({"not_applicable"}),
            ("lora.backbone.visual/delta",),
            parent_group_id="backbone.visual",
        ),
        _group(
            "lora.backbone.language",
            "lora",
            frozenset({"not_applicable"}),
            ("lora.backbone.language/delta",),
            parent_group_id="backbone.language",
        ),
        _group(
            "lora.backbone.projector",
            "lora",
            frozenset({"not_applicable"}),
            ("lora.backbone.projector/delta",),
            parent_group_id="backbone.projector",
        ),
        _group(
            "lora.tree_text_decoder",
            "lora",
            frozenset({"not_applicable"}),
            ("lora.tree_text_decoder/delta",),
            parent_group_id="tree_text_decoder",
        ),
    )
}


def is_known_group_id(group_id: str) -> bool:
    """True iff `group_id` is an exact member of the closed registry."""
    return group_id in _REGISTRY
