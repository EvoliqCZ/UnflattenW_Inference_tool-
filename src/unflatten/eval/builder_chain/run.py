"""The gold and model arm row-producing chain (design §2.6, plan P7):
`assemble -> build_strict -> promote -> build_review_candidate`, one
`ChainRow` per fixture (gold) or per artefact page (model).

U21: `PageStreamInvalid`/`AssemblyInvariantViolation` raised while parsing
or assembling one page are named page outcomes -- caught HERE, at the
single point they can occur, and turned into `ChainRow.page_outcome`, so a
malformed page never aborts the whole run. Any other exception propagates
unmodified: it is not a "this page failed" shape, it is a bug."""

from __future__ import annotations

import copy
import functools
import logging
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

from unflatten.assembly import hypothesis as hy
from unflatten.assembly import policy as pol
from unflatten.assembly import stories as st
from unflatten.assembly.assemble import (
    AssembledDocumentHypothesis,
    AssemblyInvariantViolation,
    assemble,
)
from unflatten.assembly.hypothesis import PageStreamInvalid
from unflatten.ast.canonicalizer import canonicalize
from unflatten.eval.builder_chain import autolink as al
from unflatten.eval.builder_chain import gold, story_pictures
from unflatten.eval.builder_chain import headless_defaults as hd
from unflatten.eval.builder_chain import image_region_snap as irs
from unflatten.eval.builder_chain import language_detect as ld
from unflatten.eval.builder_chain import layout_expert_merge as lem
from unflatten.eval.builder_chain import leader_fill as lf
from unflatten.eval.builder_chain import leader_fill_v1 as lf1
from unflatten.eval.builder_chain import oversized_story_to_body as osb
from unflatten.eval.builder_chain import page_geometry_from_raster as pg
from unflatten.eval.builder_chain import page_number_fields as pnf
from unflatten.eval.builder_chain import recovered_image_materialization as rim
from unflatten.eval.builder_chain import run_typography_snap as rts
from unflatten.eval.builder_chain import runaway_row_repair as rr
from unflatten.eval.builder_chain import sealed_adapter as sa
from unflatten.eval.builder_chain import section_geometry_snap as sgs
from unflatten.eval.builder_chain import story_blocks as sb
from unflatten.eval.builder_chain import story_dedup as sd
from unflatten.eval.builder_chain import story_from_repetition as sfr
from unflatten.eval.builder_chain import story_loss as sl
from unflatten.eval.builder_chain import tab_stops_from_regions as tsr
from unflatten.eval.builder_chain import table_geometry as tg
from unflatten.eval.builder_chain import table_grid_from_geometry as tgg
from unflatten.eval.builder_chain import table_reader_replace as trr
from unflatten.eval.builder_chain import table_repair as trp
from unflatten.eval.builder_chain.raster_source import PinnedRasterSource
from unflatten.eval import sealed_pages as sealed
from unflatten.layout_expert import CROPS_FAILED_ID, ExpertPage
from unflatten.model import ast_builder as ab
from unflatten.model import promotion
from unflatten.model import review_candidate as rc
from unflatten.model.resource_binder import RecoveredResource
from unflatten.model.resource_recovery import exact_crop
from unflatten.table_reader import TableReading

LOGGER = logging.getLogger(__name__)

#: Model-arm base profile (design §2.6 deviation, P7): the sealed artefact
#: carries no per-page `profile`/`ast_version`. The base profile is used
#: whenever the page emitted only `word-core-v0` node types; a page that
#: emitted a story, a floating image, a field or a nested table is built
#: under `word-visual-v1`, one with a text frame under `word-visual-v1.1`
#: (`model_profile_for`). 26.9.: the earlier fixed pin refused every such
#: page as `V1_FEATURE_IN_V0_PROFILE` -- 9 pages at step 27 915 and 27 at
#: step 80 000, once the model had learnt to emit headers and footers.
MODEL_PROFILE = "word-core-v0"
MODEL_AST_VERSION = "0.1.0"
_VISUAL_PROFILE = "word-visual-v1"
_TEXT_FRAME_PROFILE = "word-visual-v1.1"
#: Mirrors `semantic_validator._V1_NODE_TYPES` (pinned equal by a test):
#: notes and note refs are v1 features too, so a page with a footnote is a
#: `word-visual-v1` page.
_V1_NODE_TYPES = frozenset({
    "header", "footer", "footnote", "endnote", "floating_image", "note_ref", "hyperlink", "field",
})
#: Mirrors `resource_recovery._IMAGE_NODE_TYPES` (pinned equal by a test): the
#: only region predictions the multi-page path recovers resources for.
_IMAGE_NODE_TYPES = frozenset({"inline_image", "floating_image"})


def model_profile_for(page: sealed.PageDecodeResult) -> str:
    """The smallest profile that admits every node type the page emitted."""
    states = page.node_states or ()
    types = {state.node_type for state in states}
    if "text_frame" in types:
        return _TEXT_FRAME_PROFILE
    if types & _V1_NODE_TYPES:
        return _VISUAL_PROFILE
    parent = {state.local_node_id: state.parent_local_node_id for state in states}
    kind = {state.local_node_id: state.node_type for state in states}
    for state in states:
        if state.node_type != "table":
            continue
        ancestor = parent.get(state.local_node_id)
        while ancestor is not None:
            if kind.get(ancestor) == "cell":
                return _VISUAL_PROFILE  # a nested table is a v1 feature
            ancestor = parent.get(ancestor)
    return MODEL_PROFILE


@dataclass(frozen=True, slots=True)
class ChainRow:
    item_id: str
    page_outcome: str
    envelope: promotion.PromotionEnvelope | None
    review: rc.ReviewCandidateResult | None
    #: `headless_defaults` edits on this page, by kind; `None` when the
    #: opt-in policy was not applied (never an empty dict standing for "off").
    policy_counts: dict[str, int] | None = None
    #: `table-geometry.v0` edits (RFC004-ERRATA-004, RATIFIED 26.9.), same contract:
    #: its own field so the two audits never mix; `None` when off.
    geometry_counts: dict[str, int] | None = None
    #: `recovered-image-materialization.v0` edits (RFC004-ERRATA-004,
    #: RATIFIED 26.9.); `None` when off.
    recovered_image_counts: dict[str, int] | None = None
    #: The profile the model page was built under (`model_profile_for`);
    #: `None` for gold rows (their fixture carries its own profile).
    profile: str | None = None
    #: `story-kind-dedup.v0` edits (RFC004-ERRATA-004 E5, RATIFIED 26.9.); `None` when off.
    story_dedup_counts: dict[str, int] | None = None
    #: `page-geometry-from-raster.v0` edits (PROPOSED, RFC004-ERRATA-008); `None` when off.
    page_geometry_counts: dict[str, int] | None = None
    #: `runaway-row-repair.v0` edits (PROPOSED, RFC004-ERRATA-008); `None` when off.
    runaway_row_repair_counts: dict[str, int] | None = None
    #: `language-detect.v0` edits (PROPOSED, RFC004-ERRATA-007); `None` when off.
    language_detect_counts: dict[str, int] | None = None
    #: `page-number-fields.v0` edits (RFC004-ERRATA-009, PROPOSED); `None` when off.
    page_number_fields_counts: dict[str, int] | None = None
    #: `autolink.v0` edits (RFC004-ERRATA-009, PROPOSED); `None` when off.
    autolink_counts: dict[str, int] | None = None
    #: `leader-fill.v0` edits (RFC004-ERRATA-010, RATIFIED); `None` when off.
    leader_fill_counts: dict[str, int] | None = None
    #: `image-region-snap.v0` outcomes (PROPOSED, RFC004-ERRATA-011 draft); `None` when off.
    image_region_snap_counts: dict[str, int] | None = None
    #: `run-typography-snap.v0` outcomes (PROPOSED, RFC004-ERRATA-011 E2); `None` when off.
    run_typography_snap_counts: dict[str, int] | None = None
    #: `tab-stops-from-regions.v0` outcomes (PROPOSED, RFC004-ERRATA-011 E3); `None` when off.
    tab_stops_counts: dict[str, int] | None = None
    #: `leader-fill.v1` outcomes (PROPOSED, RFC004-ERRATA-011 E4; alternative to v0);
    #: `None` when off.
    leader_fill_v1_counts: dict[str, int] | None = None
    #: `table-grid-from-geometry.v0` edits (RFC004-ERRATA-013, DEC-088); `None` when off.
    table_grid_geometry_counts: dict[str, int] | None = None
    #: `table-reader-replace.v0` outcomes (RATIFIED, DEC-093); `None` when off.
    table_reader_counts: dict[str, int] | None = None
    #: DEC-044 Dodatok D §1 (B1): per-INPUT-page outcome for a multi-page
    #: `process_model_pages` row, in page order; `None` for a single-page
    #: `ChainRow` (`page_outcome` alone already says everything there is).
    page_outcomes: tuple[str, ...] | None = None
    #: DEC-044 Dodatok D §1 (B1): `assemble()`'s own seam decisions,
    #: summarized as `{"joins_accepted": int, "joins_refused": int,
    #: "refusal_codes": {rule: count}}`; `None` for a single-page row (a
    #: standalone page has no seam) or when assembly itself failed.
    assembler_summary: dict[str, Any] | None = None
    #: `section-geometry-snap.v0` outcomes plus its fallback counters (RFC004-ERRATA-014,
    #: DEC-089, RATIFIED); `None` when off.
    section_geometry_snap_counts: dict[str, int] | None = None
    #: `layout-expert-merge.v0` outcomes (RFC004-ERRATA-016, DEC-094 addendum A) plus
    #: `layout_expert:regions_dropped` and `layout_expert:table_crop_from_expert`; `None` when
    #: off, `{}` when on and nothing happened (a failed expert says `layout_expert:expert_error`).
    layout_expert_counts: dict[str, int] | None = None
    #: `oversized-story-to-body.v0` outcomes (PROPOSED, RFC004-ERRATA-021) plus its fallback
    #: counter; `None` when off.
    oversized_story_counts: dict[str, int] | None = None
    #: `story-from-repetition.v0` outcomes (PROPOSED, RFC004-ERRATA-021) plus its fallback
    #: counter; `None` when off.
    story_repetition_counts: dict[str, int] | None = None
    #: `table_repair.policy_record()` when a `MergeInput` with `table_repair` was passed
    #: (`table-repair.v0`, PROPOSED, RFC004-ERRATA-028); else `None`.
    table_repair_policy: dict[str, Any] | None = None


def _render_request(render_dir: Path | None, item_id: str) -> promotion.RenderRequest | None:
    """Opt-in rendering (design §2.1): without a directory the renderer axis
    stays `not_run|not_requested`, which a renderer-ready metric must never
    read as a measurement."""
    if render_dir is None:
        return None
    name = item_id.replace("/", "__")
    return promotion.RenderRequest(output_path=Path(render_dir) / f"{name}.docx")


def process_gold_fixture(relative: str, *, render_dir: Path | None = None) -> ChainRow:
    canonical = gold.load(relative)
    page = gold.gold_page(canonical)
    document = assemble([page], pol.POLICY_B0, profile=canonical["profile"])
    kwargs: dict[str, Any] = {
        "profile": canonical["profile"],
        "ast_version": canonical["ast_version"],
        "document_id": canonical["document_id"],
    }
    result = ab.build_strict(document, **kwargs)
    envelope = promotion.promote(result, render=_render_request(render_dir, relative))
    review = rc.build_review_candidate(document, **kwargs)
    return ChainRow(item_id=relative, page_outcome="parsed", envelope=envelope, review=review)


def run_gold_arm(
    fixtures: Sequence[str] = gold.GOLD_FIXTURES, *, render_dir: Path | None = None
) -> list[ChainRow]:
    return [process_gold_fixture(relative, render_dir=render_dir) for relative in fixtures]


class _ExpertImageOwnerError(ValueError):
    """A picture `layout-expert-merge.v0` inserted has no owner in the assembled document: a bug of
    the policy (or of the assembler), found only after assembly. The expert is then dropped and
    the page is built again as if no expert boxes were given (counted `merge_error`)."""


MERGE_ERROR = lem.COUNT_PREFIX + "merge_error"


def _apply_expert(
    hypothesis: hy.PageHypothesis, merge: lem.MergeInput, *, boxes: Mapping[str, lem.BboxPpm],
    raster: bytes | None,
) -> lem.MergeResult:
    """`lem.apply`, except that an exception from the merge leaves the page exactly as if no
    expert boxes were given (RFC004-ERRATA-016 E2 rule 4: the MoE output is unchanged): the same
    hypothesis, no edits, and the event counted as `layout_expert:merge_error`."""
    try:
        return lem.apply(hypothesis, merge, boxes=boxes, raster=raster)
    except Exception as exc:  # noqa: BLE001 -- the policy is off by default and may fail on any
        # page in ways nobody listed (tree, crop and image code all raise their own types); one
        # page's bug must not cost the document, and the event is counted and logged, not swallowed
        LOGGER.warning("layout-expert-merge.v0 failed on a page: %s", type(exc).__name__)
        return lem.MergeResult(hypothesis, Counter({MERGE_ERROR: 1}), frozenset(), {}, {})


def _story_source(
    page: sealed.PageDecodeResult,
    hypothesis: hy.PageHypothesis,
    final_page: sealed.PageDecodeResult,
    parser_ids: Mapping[str, str] | None,
    *,
    vocabulary: Any,
    added_boxes: Mapping[str, lem.BboxPpm],
    raster: sb.PageRaster | None,
) -> sb.PageSource | None:
    """What the header/footer rules read besides the tree; `None` (logged) when it cannot be
    built. `page` and `hypothesis` are the page before `table-reader-replace.v0` and the expert,
    `final_page` is after their region edits and drops. A table keeps the box its old rows gave
    it; `added_boxes` are the expert's new pictures and tables, which have no region.
    `parser_ids=None`: nothing but the rules needs them, so they are made here."""
    try:
        if parser_ids is None:
            parser_ids = sa.parser_local_ids_by_model_id(page, vocabulary=vocabulary)
        tables = lem.table_boxes_by_id(hypothesis, lem.node_boxes(page, parser_ids))
        return sb.PageSource(
            {**lem.node_boxes(final_page, parser_ids), **tables, **added_boxes},
            sb.run_token_counts(final_page, parser_ids, vocabulary),
            raster,
        )
    except Exception as exc:  # noqa: BLE001 -- the rules are off by default; what they read
        # must not cost the document, and the event is counted and logged, not swallowed
        LOGGER.warning("header/footer rules could not read a page: %s", type(exc).__name__)
        return None


def _apply_story_rule(
    rule: Any,
    hypotheses: Sequence[hy.PageHypothesis],
    sources: Sequence[sb.PageSource | None] | None,
    *,
    tokenizer: Any,
) -> tuple[Sequence[hy.PageHypothesis], dict[str, int]]:
    """`rule.apply` (`oversized_story_to_body` or `story_from_repetition`), except that an
    exception, or `sources=None` (a page could not be read), leaves the pages as they were and
    is counted `<prefix>rule_error`."""
    error = {rule.COUNT_PREFIX + "rule_error": 1}
    if sources is None:
        return hypotheses, error
    try:
        out, counted = rule.apply(hypotheses, sources, tokenizer=tokenizer)
    except Exception as exc:  # noqa: BLE001 -- the rules are off by default; a bug in one must
        # not cost the document, and the event is counted and logged, not swallowed
        LOGGER.warning("%s failed on a document: %s", rule.POLICY_ID, type(exc).__name__)
        return hypotheses, error
    return out, dict(sorted(counted.items()))


def _story_node_ids(hypothesis: hy.PageHypothesis) -> set[str]:
    """The parser ids of the header and footer nodes of `hypothesis`."""
    return {c.local_id for s in hypothesis.sections for c in s.children if c.node_type in sb.SIDES}


def _rules_that_moved(
    oversized_counts: Mapping[str, int] | None, repetition_counts: Mapping[str, int] | None
) -> set[str]:
    """The policy ids of the header/footer rules whose counts say they moved a block."""
    return {
        rule.POLICY_ID
        for rule, counts in ((osb, oversized_counts), (sfr, repetition_counts))
        if any(
            (counts or {}).get(f"{rule.COUNT_PREFIX}{outcome}_{side}")
            for outcome in ("moved", "story_created", "story_extended")
            for side in sb.SIDES
        )
    }


def _with_story_fallback(
    counts: dict[str, int] | None, rule: Any, name: str, moved: set[str]
) -> dict[str, int] | None:
    """`counts` plus the fallback counter `name` of `rule`, if it is one of `moved`."""
    if rule.POLICY_ID not in moved:
        return counts
    return _merge_counts(counts or {}, {rule.COUNT_PREFIX + name: 1})


def _process_model_page(
    page: sealed.PageDecodeResult,
    *,
    vocabulary: Any,
    tokenizer: Any,
    raster_source: PinnedRasterSource | None = None,
    render_dir: Path | None = None,
    headless_defaults: bool = False,
    table_geometry: bool = False,
    table_geometry_column_source: str = tg.DEFAULT_COLUMN_SOURCE,
    recovered_image_materialization: bool = False,
    story_dedup: bool = False,
    language_detect: bool = False,
    page_number_fields: bool = False,
    autolink: bool = False,
    page_geometry_from_raster: bool = False,
    runaway_row_repair: bool = False,
    leader_fill: bool = False,
    image_region_snap: bool = False,
    run_typography_snap: bool = False,
    tab_stops_from_regions: bool = False,
    leader_fill_v1: bool = False,
    table_grid_from_geometry: bool = False,
    table_readings: Sequence[TableReading] | None = None,
    layout_expert: lem.MergeInput | None = None,
    oversized_story_to_body: bool = False,
) -> ChainRow:
    """`layout_expert` (`layout-expert-merge.v0`, RFC004-ERRATA-016): `None` is off, nothing
    changes. A `MergeInput` runs on the parsed page hypothesis right after
    `table-reader-replace.v0` and before assembly: the nodes it removes lose their region
    predictions BEFORE `_recover_resources` (else an ownerless region fails the page), a MoE image's
    region takes the expert's box (after `image-region-snap.v0`), and the pixels of a new picture
    are recovered with the page's own. `tables_assigned` is counted here from `table_readings`
    (crop source "expert"), never trusted from the caller. `layout_expert.table_repair`
    (`table-repair.v0`, PROPOSED) is the only switch of those rules in this chain: it also lets
    `table-reader-replace.v0` take tabs (on a page where the expert ran and found a table), and
    the row carries the policy record.

    `table_readings` (`table-reader-replace.v0`, RATIFIED, DEC-093): `None` is off; a
    sequence is on and its readings replace the matching predicted tables on the parsed page
    hypothesis, right after `language_detect` and before assembly.

    `table_grid_from_geometry` (RFC004-ERRATA-013, DEC-088) runs FIRST:
    it rewrites every table's spans and widths from the predicted geometry,
    and `headless_defaults` (which it requires) then derives each cell's
    `/grid_column` from those spans.

    `headless_defaults`: apply the opt-in `headless_defaults` policy to the
    page's typed predictions first (RATIFIED, RFC004-ERRATA-003) and carry its
    counts on the row. `runaway_row_repair` (PROPOSED, RFC004-ERRATA-008)
    runs next so a runaway row's excess empty cells never reach the column
    head. `page_geometry_from_raster` (PROPOSED, RFC004-ERRATA-008) runs
    next, so a corrected section page size feeds `table_geometry`'s
    `available` width. `table_geometry` (RFC004-ERRATA-004 E2, RATIFIED) runs
    last of the pre-assembly (pre-parse) policies and needs the grid
    `headless_defaults` derived, so it is refused without it.
    `language_detect` (PROPOSED, RFC004-ERRATA-007) runs on the parsed page
    hypothesis, after `headless_defaults` set every run's `/language` to
    `null` and before assembly, and is refused without it for the same
    one-chain-order reason as `story_dedup`. `page_number_fields`/`autolink`
    (RFC004-ERRATA-009, PROPOSED) run on the assembled document, after
    `story_dedup` and before `recovered_image_materialization`, followed by
    `leader_fill` (RFC004-ERRATA-010, RATIFIED); both take
    the page's resolved `profile` and refuse (counted) on `word-core-v0`,
    since `field`/`hyperlink` are v1+ node types. `recovered_image_
    materialization` (E1, RATIFIED) runs after resource recovery, on the
    assembled document, so it sees the recovered pixels and their
    provenance; every policy counts its own edits in its own row field.

    `oversized_story_to_body` (`oversized-story-to-body.v0`, RFC004-ERRATA-021, PROPOSED, off by
    default) moves an oversized header or footer of the parsed hypothesis back into the body,
    after the layout expert and before assembly. `story-from-repetition.v0` needs several pages
    and is not part of this chain."""
    if table_geometry and not headless_defaults:
        raise ValueError(
            "table-geometry.v0 requires headless_defaults: it consumes the grid "
            "headless-defaults.v0 derives"
        )
    if story_dedup and not headless_defaults:
        raise ValueError(
            "story-kind-dedup.v0 requires headless_defaults: policies run in one chain order"
        )
    if language_detect and not headless_defaults:
        raise ValueError(
            "language-detect.v0 requires headless_defaults: policies run in one chain order"
        )
    if runaway_row_repair and not headless_defaults:
        raise ValueError(
            "runaway-row-repair.v0 requires headless_defaults: one chain order"
        )
    if leader_fill and leader_fill_v1:
        raise ValueError(
            "leader-fill.v1 is an alternative to leader-fill.v0: never both in one chain"
        )
    if table_grid_from_geometry and not headless_defaults:
        raise ValueError(
            "table-grid-from-geometry.v0 requires headless_defaults: it derives the grid "
            "columns from the spans this policy writes"
        )
    # `{}` from the start when on: a page without tables says "on, nothing to
    # regrid", never "off".
    table_grid_geometry_counts: dict[str, int] | None = (
        {} if table_grid_from_geometry else None
    )
    table_reader_counts: dict[str, int] | None = {} if table_readings is not None else None
    layout_expert_counts: dict[str, int] | None = {} if layout_expert is not None else None
    repair = layout_expert is not None and layout_expert.table_repair
    table_repair_policy = trp.policy_record() if repair else None
    merged: lem.MergeResult | None = None
    oversized_story_counts: dict[str, int] | None = {} if oversized_story_to_body else None
    policy_counts: dict[str, int] | None = None
    geometry_counts: dict[str, int] | None = None
    page_geometry_counts: dict[str, int] | None = None
    runaway_row_repair_counts: dict[str, int] | None = None
    # `{}` from the start when the policy is on: a page that never reaches
    # recovery still says "on, nothing to edit", never "off".
    recovered_image_counts: dict[str, int] | None = {} if recovered_image_materialization else None
    # `{}` from the start when on: a page that never reaches assembly says
    # "on, nothing merged", never "off" (same contract as recovered images).
    story_dedup_counts: dict[str, int] | None = {} if story_dedup else None
    # `{}` from the start when on: a page that never reaches a parsed
    # hypothesis says "on, nothing detected", never "off".
    language_detect_counts: dict[str, int] | None = {} if language_detect else None
    page_number_fields_counts: dict[str, int] | None = {} if page_number_fields else None
    autolink_counts: dict[str, int] | None = {} if autolink else None
    leader_fill_counts: dict[str, int] | None = {} if leader_fill else None
    # `{}` from the start when on: a page without image predictions says "on,
    # nothing to snap", never "off" (same contract as recovered images).
    image_region_snap_counts: dict[str, int] | None = {} if image_region_snap else None
    run_typography_snap_counts: dict[str, int] | None = {} if run_typography_snap else None
    tab_stops_counts: dict[str, int] | None = {} if tab_stops_from_regions else None
    leader_fill_v1_counts: dict[str, int] | None = {} if leader_fill_v1 else None
    # Read once, reused by `page_geometry_from_raster` below and by
    # `recovered_image_materialization` after assembly.
    raster = raster_source.read(page.document_bundle_id, 0) if raster_source is not None else None
    if table_grid_from_geometry:
        page, counted = tgg.apply(page)
        table_grid_geometry_counts = dict(sorted(counted.items()))
    if headless_defaults:
        page, counted = hd.apply(page)
        policy_counts = dict(sorted(counted.items()))
    if run_typography_snap:
        # RFC004-ERRATA-011 E2 (PROPOSED): run font size to the gold grid / one
        # size per paragraph, sub-point character spacing to zero.
        page, counted = rts.apply(page)
        run_typography_snap_counts = dict(sorted(counted.items()))
    if runaway_row_repair:
        page, counted = rr.apply(page)
        runaway_row_repair_counts = dict(sorted(counted.items()))
    if page_geometry_from_raster:
        page, counted = pg.apply(page, raster=raster)
        page_geometry_counts = dict(sorted(counted.items()))
    if image_region_snap:
        # RFC004-ERRATA-011 draft (PROPOSED): tighten the predicted image regions
        # onto the raster's ink before `_recover_resources` cuts the crop.
        page, counted = irs.apply(page, raster=raster)
        image_region_snap_counts = dict(sorted(counted.items()))
    if tab_stops_from_regions:
        # RFC004-ERRATA-011 E3 (PROPOSED): a TAB paragraph's stops from the regions of
        # the runs that follow its TAB groups; reads the (possibly corrected) section
        # geometry, so it runs after `page-geometry-from-raster`.
        page, counted = tsr.apply(page)
        tab_stops_counts = dict(sorted(counted.items()))
    if table_geometry:
        page, counted = tg.apply(page, column_source=table_geometry_column_source)
        geometry_counts = dict(sorted(counted.items()))
    profile = model_profile_for(page)
    if page.outcome != "terminated":
        return ChainRow(
            item_id=page.document_bundle_id, page_outcome=page.outcome, envelope=None,
            review=None, policy_counts=policy_counts, geometry_counts=geometry_counts,
            recovered_image_counts=recovered_image_counts, profile=profile,
            story_dedup_counts=story_dedup_counts, page_geometry_counts=page_geometry_counts,
            runaway_row_repair_counts=runaway_row_repair_counts,
            language_detect_counts=language_detect_counts,
            page_number_fields_counts=page_number_fields_counts, autolink_counts=autolink_counts,
            leader_fill_counts=leader_fill_counts,
            image_region_snap_counts=image_region_snap_counts,
            run_typography_snap_counts=run_typography_snap_counts,
            tab_stops_counts=tab_stops_counts,
            leader_fill_v1_counts=leader_fill_v1_counts,
            table_grid_geometry_counts=table_grid_geometry_counts,
            table_reader_counts=table_reader_counts,
            layout_expert_counts=layout_expert_counts,
            oversized_story_counts=oversized_story_counts,
            table_repair_policy=table_repair_policy,
        )
    try:
        hypothesis = sa.page_hypothesis(page, vocabulary=vocabulary, tokenizer=tokenizer)
        parser_ids = sa.parser_local_ids_by_model_id(page, vocabulary=vocabulary)
        if language_detect:
            hypothesis, counted = ld.apply(hypothesis)
            language_detect_counts = dict(sorted(counted.items()))
        # the page and tree the header/footer rule reads table boxes from
        parsed_page, parsed_hypothesis = page, hypothesis
        if layout_expert is not None:
            # taken BEFORE the reader swaps a table's rows and the drop below removes their
            # regions: the boxes the merge sees, and the table boxes it must still see
            expert_boxes = lem.node_boxes(page, parser_ids)
            expert_boxes.update(lem.table_boxes_by_id(hypothesis, expert_boxes))
        if table_readings is not None:
            removed: set[str] = set()
            hypothesis, counted = trr.apply(
                hypothesis, table_readings, parser_ids, removed,
                allow_tabs=_tabs_allowed(layout_expert),
            )
            page, dropped = _drop_removed_regions(page, parser_ids, removed)
            if dropped:
                counted[trr.COUNT_PREFIX + "regions_dropped"] = dropped
            table_reader_counts = dict(sorted(counted.items()))
        if layout_expert is not None:
            assigned = _tables_from_expert(table_readings or ())
            merged = _apply_expert(
                hypothesis,
                replace(layout_expert, tables_assigned=assigned),
                boxes=expert_boxes,
                raster=raster,
            )
            hypothesis = merged.hypothesis
            # after `image-region-snap.v0` (it ran on the page above) and before recovery
            page = _apply_region_edits(page, parser_ids, merged.region_edits)
            page, dropped = _drop_removed_regions(page, parser_ids, set(merged.removed))
            counted = dict(merged.counts)
            if dropped:
                counted[lem.COUNT_PREFIX + "regions_dropped"] = dropped
            if assigned:
                counted[lem.COUNT_PREFIX + "table_crop_from_expert"] = assigned
            layout_expert_counts = dict(sorted(counted.items()))
            profile = _profile_with_stories(profile, layout_expert_counts)
        if oversized_story_to_body:
            added = {} if merged is None else {**merged.new_image_boxes, **merged.new_table_boxes}
            source = _story_source(
                parsed_page, parsed_hypothesis, page, parser_ids, vocabulary=vocabulary,
                added_boxes=added, raster=sb.PageRaster(raster) if raster else None,
            )
            before = _story_node_ids(hypothesis)
            (hypothesis,), oversized_story_counts = _apply_story_rule(
                osb, [hypothesis], None if source is None else [source], tokenizer=tokenizer
            )
            # an emptied header/footer node is gone, so its region has no owner to bind to;
            # only those: any other node the rule lost must still fail in `_recover_resources`
            emptied = before - _story_node_ids(hypothesis)
            page, dropped = _drop_removed_regions(page, parser_ids, emptied)
            if dropped:
                oversized_story_counts = dict(sorted(_merge_counts(
                    oversized_story_counts, {osb.COUNT_PREFIX + "regions_dropped": dropped}
                ).items()))
        document = assemble([hypothesis], pol.POLICY_B0, profile=profile)
    except (PageStreamInvalid, AssemblyInvariantViolation) as exc:
        return ChainRow(
            item_id=page.document_bundle_id,
            page_outcome=type(exc).__name__,
            envelope=None,
            review=None,
            policy_counts=policy_counts,
            geometry_counts=geometry_counts,
            recovered_image_counts=recovered_image_counts,
            profile=profile,
            story_dedup_counts=story_dedup_counts,
            page_geometry_counts=page_geometry_counts,
            runaway_row_repair_counts=runaway_row_repair_counts,
            language_detect_counts=language_detect_counts,
            page_number_fields_counts=page_number_fields_counts, autolink_counts=autolink_counts,
            leader_fill_counts=leader_fill_counts,
            image_region_snap_counts=image_region_snap_counts,
            run_typography_snap_counts=run_typography_snap_counts,
            tab_stops_counts=tab_stops_counts,
            leader_fill_v1_counts=leader_fill_v1_counts,
            table_grid_geometry_counts=table_grid_geometry_counts,
            table_reader_counts=table_reader_counts,
            layout_expert_counts=layout_expert_counts,
            oversized_story_counts=oversized_story_counts,
            table_repair_policy=table_repair_policy,
        )
    kwargs: dict[str, Any] = {
        "profile": profile,
        "ast_version": MODEL_AST_VERSION,
        "document_id": page.document_bundle_id,
    }
    recovered = _recover_resources(page, document, raster, parser_ids)
    if merged is not None:
        recovered.update(_own_policy_images(document, merged.new_images, ordinal=0))
    if story_dedup:
        # post-assembly: the assembler lifts every same-type story of a page
        # into ONE derived story whose kind it writes onto each root, so the
        # duplicates are merged into the first root (RFC004-ERRATA-004 E5)
        document, counted = sd.apply(document)
        story_dedup_counts = dict(sorted(counted.items()))
    if page_number_fields:
        document, counted = pnf.apply(document, profile=profile)
        page_number_fields_counts = dict(sorted(counted.items()))
    if autolink:
        document, counted = al.apply(document, profile=profile)
        autolink_counts = dict(sorted(counted.items()))
    if leader_fill:
        document, counted = lf.apply(document)
        leader_fill_counts = dict(sorted(counted.items()))
    if leader_fill_v1:
        # RFC004-ERRATA-011 E4 (PROPOSED): v0's place in the chain, never with v0.
        document, counted = lf1.apply(document)
        leader_fill_v1_counts = dict(sorted(counted.items()))
    if recovered_image_materialization:
        raster_dpi = rim.read_raster_dpi(raster) if raster is not None else None
        document, counted = rim.apply(document, recovered, raster_dpi=raster_dpi)
        recovered_image_counts = dict(sorted(counted.items()))
    result = ab.build_strict(document, recovered=recovered, **kwargs)
    envelope = promotion.promote(
        result, render=_render_request(render_dir, page.document_bundle_id)
    )
    review = rc.build_review_candidate(document, recovered=recovered, **kwargs)
    return ChainRow(
        item_id=page.document_bundle_id, page_outcome="terminated", envelope=envelope,
        review=review, policy_counts=policy_counts, geometry_counts=geometry_counts,
        recovered_image_counts=recovered_image_counts, profile=profile,
        story_dedup_counts=story_dedup_counts, page_geometry_counts=page_geometry_counts,
        runaway_row_repair_counts=runaway_row_repair_counts,
        language_detect_counts=language_detect_counts,
        page_number_fields_counts=page_number_fields_counts, autolink_counts=autolink_counts,
            leader_fill_counts=leader_fill_counts,
            image_region_snap_counts=image_region_snap_counts,
            run_typography_snap_counts=run_typography_snap_counts,
            tab_stops_counts=tab_stops_counts,
            leader_fill_v1_counts=leader_fill_v1_counts,
            table_grid_geometry_counts=table_grid_geometry_counts,
            table_reader_counts=table_reader_counts,
            layout_expert_counts=layout_expert_counts,
            oversized_story_counts=oversized_story_counts,
            table_repair_policy=table_repair_policy,
    )


@functools.wraps(_process_model_page)
def process_model_page(page: sealed.PageDecodeResult, **chain: Any) -> ChainRow:
    """The single-page chain (see `_process_model_page` for every flag). If
    `oversized-story-to-body.v0` moved a block and the page is not strictly built, it is built once
    more without the rule: that row is returned with the first pass's counts plus
    `fallback_assembly_invariant` or `fallback_strict_failed`. So a page is built at most twice
    (four times if the expert is dropped in both passes).

    With the rule on, a `ValueError` of that pass also gives the row built without it, counted
    `oversized_story:rule_error`; one raised without the rule goes out."""
    without_rule = {**chain, "oversized_story_to_body": False}
    try:
        row = _process_model_page_rescued(page, chain)
    except ValueError as exc:
        if not chain.get("oversized_story_to_body"):
            raise
        LOGGER.warning("a page failed with header/footer rules on: %s", type(exc).__name__)
        row = None
    if row is None:  # outside the handler: an error of this pass goes out as without the rule
        plain = _process_model_page_rescued(page, without_rule)
        return replace(plain, oversized_story_counts={osb.COUNT_PREFIX + "rule_error": 1})
    counts = row.oversized_story_counts
    moved = _rules_that_moved(counts, None)
    built = row.envelope is not None and row.envelope.axes.ast_status == "strict_valid"
    if not moved or built:
        return row
    name = (
        sb.FALLBACK_ASSEMBLY_INVARIANT
        if row.page_outcome == AssemblyInvariantViolation.__name__
        else sb.FALLBACK_STRICT_FAILED
    )
    plain = _process_model_page_rescued(page, without_rule)
    return replace(plain, oversized_story_counts=_with_story_fallback(counts, osb, name, moved))


def _process_model_page_rescued(
    page: sealed.PageDecodeResult, chain: Mapping[str, Any]
) -> ChainRow:
    """`_process_model_page` with one rescue on top: if the
    pictures `layout-expert-merge.v0` inserted turn out to have no owner after assembly, the page is
    built once more without the expert, as if no expert boxes were given, and its
    `layout_expert_counts` say `layout_expert:merge_error` (RFC004-ERRATA-016 E2 rule 4)."""
    try:
        return _process_model_page(page, **chain)
    except _ExpertImageOwnerError as exc:
        LOGGER.warning("layout-expert-merge.v0 failed on a page: %s", type(exc).__name__)
    without = {**chain, "layout_expert": None}
    counts = {MERGE_ERROR: 1}
    assigned = _tables_from_expert(chain.get("table_readings") or ())
    if assigned:
        counts[lem.COUNT_PREFIX + "table_crop_from_expert"] = assigned
    row = _process_model_page(page, **without)
    merge = chain.get("layout_expert")
    return replace(
        row,
        layout_expert_counts=dict(sorted(counts.items())),
        table_repair_policy=trp.policy_record() if merge and merge.table_repair else None,
    )


def run_model_arm(
    artefact: sealed.SealedCohortArtefact,
    *,
    vocabulary: Any,
    tokenizer: Any,
    raster_source: PinnedRasterSource | None = None,
    render_dir: Path | None = None,
    headless_defaults: bool = False,
    table_geometry: bool = False,
    table_geometry_column_source: str = tg.DEFAULT_COLUMN_SOURCE,
    recovered_image_materialization: bool = False,
    story_dedup: bool = False,
    language_detect: bool = False,
    page_number_fields: bool = False,
    autolink: bool = False,
    page_geometry_from_raster: bool = False,
    runaway_row_repair: bool = False,
    leader_fill: bool = False,
    image_region_snap: bool = False,
    run_typography_snap: bool = False,
    tab_stops_from_regions: bool = False,
    leader_fill_v1: bool = False,
    table_grid_from_geometry: bool = False,
    table_reader: Any = None,
) -> list[ChainRow]:
    """`table_reader` (`table-reader-replace.v0`, RATIFIED, DEC-093): a `TableReader`;
    `None` is off. Each page is read once with its own raster and the readings go to
    `process_model_page`."""
    if raster_source is not None:
        try:
            expected_release_root_hash = artefact.eval_cache_identity["dataset_release_root_hash"]
        except KeyError as exc:
            raise ValueError(
                "sealed artefact has no decoded input dataset_release_root_hash"
            ) from exc
        raster_source.require_decoded_input_provenance(expected_release_root_hash)
    return [
        process_model_page(
            page,
            vocabulary=vocabulary,
            tokenizer=tokenizer,
            raster_source=raster_source,
            render_dir=render_dir,
            headless_defaults=headless_defaults,
            table_geometry=table_geometry,
            table_geometry_column_source=table_geometry_column_source,
            recovered_image_materialization=recovered_image_materialization,
            story_dedup=story_dedup,
            language_detect=language_detect,
            page_number_fields=page_number_fields,
            autolink=autolink,
            page_geometry_from_raster=page_geometry_from_raster,
            runaway_row_repair=runaway_row_repair,
            leader_fill=leader_fill,
            image_region_snap=image_region_snap,
            run_typography_snap=run_typography_snap,
            tab_stops_from_regions=tab_stops_from_regions,
            leader_fill_v1=leader_fill_v1,
            table_grid_from_geometry=table_grid_from_geometry,
            table_readings=(
                table_reader.read_page(
                    page,
                    raster_source.read(page.document_bundle_id, 0)
                    if raster_source is not None else None,
                )
                if table_reader is not None else None
            ),
        )
        for page in artefact.pages
    ]


#: `word-core-v0` < `word-visual-v1` < `word-visual-v1.1` (`model_profile_for`'s
#: own three outputs): the profile a multi-page document builds under is the
#: WIDEST any one of its pages needs, never a per-page pin.
_PROFILE_RANK = {MODEL_PROFILE: 0, _VISUAL_PROFILE: 1, _TEXT_FRAME_PROFILE: 2}

#: DEC-044 Dodatok D §1 (B1): a minimal, known-valid `word-core-v0` page (P0
#: corpus `valid/minimal_paragraph.json`, inlined so a failed/unreadable page
#: never depends on a filesystem read in the service's hot path) -- the
#: template a failed page's placeholder paragraph is built from, its one run
#: text replaced by the page's own error/outcome code.
_PLACEHOLDER_CANONICAL: dict[str, Any] = {
    "ast_version": "0.1.0",
    "profile": "word-core-v0",
    "document_id": "placeholder",
    "metadata": {"language": "en-US", "title": None, "subject": None},
    "resources": [],
    "sections": [
        {
            "id": "s1",
            "type": "section",
            "break_type": "next_page",
            "page": {"width_mpt": 595276, "height_mpt": 841890, "orientation": "portrait"},
            "margins": {
                "top_mpt": 72000, "right_mpt": 72000, "bottom_mpt": 72000,
                "left_mpt": 72000, "gutter_mpt": 0,
            },
            "columns": {"count": 1, "equal_width": True, "gap_mpt": 18000, "widths_mpt": []},
            "children": [
                {
                    "id": "p1",
                    "type": "paragraph",
                    "semantic": {"role": "body", "heading_level": None, "outline_level": None},
                    "layout": {
                        "alignment": "left", "direction": "ltr",
                        "indent": {
                            "left_mpt": 0, "right_mpt": 0,
                            "first_line_mpt": 0, "hanging_mpt": 0,
                        },
                        "spacing": {
                            "before_mpt": 0, "after_mpt": 0, "line": {"mode": "single"},
                        },
                        "pagination": {
                            "keep_with_next": False, "keep_lines": False,
                            "page_break_before": False, "widow_control": True,
                        },
                        "tabs": [],
                    },
                    "style": {"background": None, "borders": None},
                    "children": [
                        {
                            "id": "r1",
                            "type": "run",
                            "text": "placeholder",
                            "language": "en-US",
                            "style": {
                                "font_family": "Arial", "font_size_mpt": 11000,
                                "bold": False, "italic": False, "underline": "none",
                                "strike": False, "color": "#000000", "highlight": None,
                                "superscript": False, "subscript": False,
                                "character_spacing_mpt": 0, "small_caps": False,
                                "all_caps": False,
                            },
                        }
                    ],
                }
            ],
        }
    ],
    "extensions": {},
}


def _placeholder_hypothesis(ordinal: int, error_code: str) -> hy.PageHypothesis:
    """A one-paragraph page carrying `error_code` as its only run's text
    (design B1: 'failed page -> placeholder paragraph with its error code,
    never drop other pages')."""
    canonical = copy.deepcopy(_PLACEHOLDER_CANONICAL)
    canonical["sections"][0]["children"][0]["children"][0]["text"] = error_code
    canonical["document_id"] = f"placeholder-{ordinal}"
    return gold.gold_page(canonicalize(canonical), ordinal=ordinal)


def process_model_pages(
    pages: Sequence[sealed.PageDecodeResult],
    *,
    vocabulary: Any,
    tokenizer: Any,
    document_id: str,
    render_dir: Path | None = None,
    headless_defaults: bool = True,
    table_geometry: bool = True,
    table_geometry_column_source: str = tg.DEFAULT_COLUMN_SOURCE,
    story_dedup: bool = True,
    leader_fill: bool = False,
    run_typography_snap: bool = False,
    tab_stops_from_regions: bool = False,
    leader_fill_v1: bool = False,
    table_grid_from_geometry: bool = False,
    rasters: Sequence[bytes | None] | None = None,
    image_region_snap: bool = False,
    recovered_image_materialization: bool = False,
    section_geometry_snap: bool = False,
    table_readings: Sequence[Sequence[TableReading] | None] | None = None,
    layout_expert: Sequence[lem.MergeInput | None] | None = None,
    oversized_story_to_body: bool = False,
    story_from_repetition: bool = False,
) -> ChainRow:
    """DEC-044 Dodatok D §1 (B1): the multi-page counterpart of
    `process_model_page` -- the SAME pre-assembly chain policies applied to
    EACH page independently, then ONE `assemble()` call across every page's
    hypothesis, then ONE strict AST build and ONE render, so a joined seam
    produces ONE Word section and a refused seam produces two (the
    renderer's own page-break-on-new-section behaviour).

    A page whose decode never reached a parsed hypothesis (`page.outcome !=
    'terminated'`, or a `PageStreamInvalid` while parsing it) is replaced by
    `_placeholder_hypothesis` instead of raising -- 'never drop a page'.
    `page_outcomes` on the returned row carries each INPUT page's own
    outcome, in order, for status reporting.

    `rasters[k]` is page `k`'s pinned PNG (`None` for a page without one;
    `rasters=None` means no page has one and nothing is recovered). With it,
    `image_region_snap` (RFC004-ERRATA-011) runs per page between
    `run_typography_snap` and `tab_stops_from_regions`, and the image
    predictions of every parsed page are recovered against THEIR page's
    ordinal (`_recover_resources(..., ordinal=k)`); only image predictions,
    because a node joined across a seam (section, table, list) owns the
    sources of both pages and would collide. `recovered_image_materialization`
    (RFC004-ERRATA-004 E1) then materializes them from ONE raster DPI: the
    first used raster's, if every used raster verifies, else none (counted
    once as `raster_dpi_unverified`). With it on, a `ValueError` from one
    page's recovery is counted (`recovered_image:page_recovery_refused`),
    logged with the page ordinal and the message, and the other pages go on;
    with it off the error propagates. Errors from the parser-id map and from
    the assembler's source-owner invariant are never isolated. Both count
    fields are `None` when their policy is off, `{}`-based when on.

    `section_geometry_snap` (RFC004-ERRATA-014, RATIFIED by DEC-089, still opt-in
    here) runs once over the prepared pages, after the per-page policies. If it
    edited at least one seam and that build raises `AssemblyInvariantViolation`
    or is not `built`, the fallback counter is added and the pages are built
    ONCE more WITHOUT the snap; the row carries the LAST attempt, and render
    runs once. A page recovery refused under `recovered_image_materialization`
    is logged on every build attempt (so twice on a fallback), and the row's
    recovered-image counts are the last attempt's.

    `layout_expert[k]` (`layout-expert-merge.v0`, RFC004-ERRATA-016/-018): page `k`'s
    `MergeInput`, or `None` for a page without the expert or without a raster; `layout_expert=None`
    is off and changes nothing. It runs per page, as in `process_model_page`, with the page's own
    parser ids and raster, and a new picture is recovered under the page's ordinal.
    `MergeInput.table_repair` (`table-repair.v0`) works on its own page only; the row carries the
    policy record when any page's flag is on.
    A build that created a header or footer (`layout_expert:story_created_*`) and then raised
    `AssemblyInvariantViolation` or is not `built` is rebuilt ONCE with `story_classes=()` on every
    page and counted `layout_expert:story_fallback` (RFC004-ERRATA-018, owner-approved OPEN 6 a).
    That result is what the `section_geometry_snap` rescue above then judges, so a document is
    built at most three times, and the last attempt's counts keep both rescue counters. An inserted
    picture without an owner after assembly drops the expert from every page and builds again
    (`layout_expert:merge_error`, one more build; so does an exception inside the merge of a page,
    which costs no build and leaves that page as if no expert boxes were given).

    `oversized_story_to_body` and `story_from_repetition` (RFC004-ERRATA-021, PROPOSED, off by
    default; the second needs the first) run over all parsed pages at once, inside every build,
    after the pages are parsed (and `layout-expert-merge.v0` ran) and before `assemble`: first
    the oversized stories go back into the body, then the repeated edge blocks go into headers
    and footers. A rule that raises, or a page the rules cannot read, leaves the pages as they
    were (`<prefix>rule_error`).

    The rules must not cost the document anything. If either moved a block in any build, and the
    last build raised `AssemblyInvariantViolation` or is not `built`, or the story rescue or the
    snap rescue fired, everything above (both rescues included) runs once more with both rules
    off. A first result that built stays if the second needed the same rescues, or if the second
    did not build: a result that built is never replaced by one that did not. Otherwise the
    second is the row, built or not, with the two count fields of the first and, on each rule
    that moved, `fallback_assembly_invariant`, `fallback_strict_failed` or
    `fallback_other_rescue`.

    A build that succeeds can still cost content: the assembler shows one page's header for
    headers that differ only in digits and pixels, and Word draws a `first` or `even` page with
    the header and the footer of that kind, so a move can hide another page's text, number or
    logo. So a result with moves that is kept above is measured (`story_loss.unshown`): per
    page, the content (text, fields and every other leaf) and pictures of its own headers and
    footers that Word does not show on it, and how many fewer pictures it shows. If there are
    any, the run without the rules (the one above, if it already ran) is measured the same way,
    and if it built and a page misses something with the rules that it shows without them, it is
    the row, counted `fallback_content_lost` like the other fallbacks. A guard that raises counts
    as a loss. Loss that happens without the rules too stays as it is.

    So a document is built at most six times (eight if the expert is dropped in both runs). With
    a rule on, a `ValueError` of that first run also gives the run without the rules, counted
    `rule_error` on each rule that was on; one raised without the rules
    goes out.
    """
    if not pages:
        raise ValueError("process_model_pages requires at least one page")
    if rasters is not None and len(rasters) != len(pages):
        raise ValueError(
            f"rasters must align with pages: got {len(rasters)} rasters for {len(pages)} pages"
        )
    if table_readings is not None and len(table_readings) != len(pages):
        raise ValueError(
            f"table_readings must align with pages: got {len(table_readings)} readings "
            f"for {len(pages)} pages"
        )
    if layout_expert is not None and len(layout_expert) != len(pages):
        raise ValueError(
            f"layout_expert must align with pages: got {len(layout_expert)} inputs "
            f"for {len(pages)} pages"
        )
    if leader_fill and leader_fill_v1:
        raise ValueError(
            "leader-fill.v1 is an alternative to leader-fill.v0: never both in one chain"
        )
    if table_grid_from_geometry and not headless_defaults:
        raise ValueError(
            "table-grid-from-geometry.v0 requires headless_defaults: it derives the grid "
            "columns from the spans this policy writes"
        )
    if story_from_repetition and not oversized_story_to_body:
        raise ValueError(
            "story-from-repetition.v0 requires oversized_story_to_body: policies run in one "
            "chain order"
        )
    # RFC004-ERRATA-013 (DEC-088): needs no raster, so each page gets it, first.
    table_grid_geometry_counts: dict[str, int] | None = (
        {} if table_grid_from_geometry else None
    )
    policy_counts: dict[str, int] | None = {} if headless_defaults else None
    geometry_counts: dict[str, int] | None = {} if table_geometry else None
    # RFC004-ERRATA-011 E1-E3 (DEC-077): the same per-page, pre-assembly policies as
    # `process_model_page`, in the same order (after headless-defaults, before
    # table-geometry); E1 reads the page's raster.
    run_typography_snap_counts: dict[str, int] | None = {} if run_typography_snap else None
    tab_stops_counts: dict[str, int] | None = {} if tab_stops_from_regions else None
    image_region_snap_counts: dict[str, int] | None = {} if image_region_snap else None
    prepared: list[sealed.PageDecodeResult] = []
    profile = MODEL_PROFILE
    for ordinal, page in enumerate(pages):
        if table_grid_from_geometry:
            page, counted = tgg.apply(page)
            table_grid_geometry_counts = _merge_counts(table_grid_geometry_counts, counted)
        if headless_defaults:
            page, counted = hd.apply(page)
            policy_counts = _merge_counts(policy_counts, counted)
        if run_typography_snap:
            page, counted = rts.apply(page)
            run_typography_snap_counts = _merge_counts(run_typography_snap_counts, counted)
        if image_region_snap:
            page, counted = irs.apply(page, raster=(rasters[ordinal] or None) if rasters else None)
            image_region_snap_counts = _merge_counts(image_region_snap_counts, counted)
        if tab_stops_from_regions:
            page, counted = tsr.apply(page)
            tab_stops_counts = _merge_counts(tab_stops_counts, counted)
        if table_geometry:
            page, counted = tg.apply(page, column_source=table_geometry_column_source)
            geometry_counts = _merge_counts(geometry_counts, counted)
        page_profile = model_profile_for(page)
        if _PROFILE_RANK[page_profile] > _PROFILE_RANK[profile]:
            profile = page_profile
        prepared.append(page)
    build_kwargs: dict[str, Any] = {
        "vocabulary": vocabulary, "tokenizer": tokenizer, "profile": profile,
        "document_id": document_id, "story_dedup": story_dedup, "leader_fill": leader_fill,
        "leader_fill_v1": leader_fill_v1,
        "recovered_image_materialization": recovered_image_materialization,
        "table_readings": table_readings,
    }

    def run_once(story_flags: Mapping[str, Any]) -> _Pass:
        """The whole build with its own rescues."""
        # Rescue 1 (story moves) is part of every build; rescue 2 (DEC-089) judges its result.
        # Once the story moves are rescued away they stay away, so three builds are the most.
        stories = _StoryRescue(layout_expert)

        def build(build_pages: Sequence[sealed.PageDecodeResult]) -> _BuildAttempt:
            return stories.build(build_pages, rasters, {**build_kwargs, **story_flags})

        snap_counts: dict[str, int] | None = None
        fallback = None
        if section_geometry_snap:
            snapped, snap_counter = sgs.apply(prepared)
            attempt = build(snapped)
            fallback = _snap_fallback(snap_counter, attempt)
            if fallback is not None:
                snap_counter[sgs.COUNT_PREFIX + fallback] += 1
                attempt = build(prepared)
            snap_counts = dict(sorted(snap_counter.items()))
        else:
            attempt = build(prepared)
        rescues = frozenset(
            name
            for name, fired in (("story", stories.rescued), ("snap", fallback is not None))
            if fired
        )
        return _Pass(attempt, snap_counts, rescues, tuple(stories.attempts))

    story_flags: dict[str, Any] = {}
    if oversized_story_to_body:  # the second rule never runs without the first
        story_flags = {
            "oversized_story_to_body": True,
            "story_from_repetition": story_from_repetition,
            # one per page for every build, so each is decoded at most once
            "page_rasters": [
                sb.PageRaster(png) if png else None for png in rasters or [None] * len(pages)
            ],
        }
    try:
        first = run_once(story_flags)
    except ValueError as exc:
        if not story_flags:
            raise
        LOGGER.warning("a document failed with header/footer rules on: %s", type(exc).__name__)
        first = None
    crashed = first is None
    if first is None:  # outside the handler: an error of this pass goes out as without the rules
        first = run_once({})
    attempt, section_geometry_snap_counts = first.attempt, first.snap_counts
    oversized_story_counts = attempt.oversized_story_counts
    story_repetition_counts = attempt.story_repetition_counts
    if crashed:
        oversized_story_counts = {osb.COUNT_PREFIX + "rule_error": 1}
        if story_from_repetition:
            story_repetition_counts = {sfr.COUNT_PREFIX + "rule_error": 1}
    moved: set[str] = set()
    if oversized_story_to_body:
        for built in first.builds:
            moved |= _rules_that_moved(
                built.oversized_story_counts, built.story_repetition_counts
            )
    violated = attempt.violation is not None
    failed = not _built(attempt)
    plain: _Pass | None = None  # the run without the rules, made at most once
    name = None
    if moved and (failed or first.rescues):
        plain = run_once({})
        if violated:
            name = sb.FALLBACK_ASSEMBLY_INVARIANT
        elif failed:
            name = sb.FALLBACK_STRICT_FAILED
        elif plain.rescues != first.rescues:
            name = sb.FALLBACK_OTHER_RESCUE
    if moved and name is None and not failed:
        sources = attempt.story_sources
        missing = _unshown_content(attempt, sources)
        if missing is None or missing:
            if plain is None:
                plain = run_once({})
            if missing is None or _loses_more(missing, plain.attempt, sources):
                name = sb.FALLBACK_CONTENT_LOST
    if name is not None and not failed and not _built(plain.attempt):
        name = None  # a result that built is never replaced by one that did not
    if name is not None:
        assert plain is not None  # every name comes with the run it names
        oversized_story_counts = _with_story_fallback(oversized_story_counts, osb, name, moved)
        story_repetition_counts = _with_story_fallback(story_repetition_counts, sfr, name, moved)
        attempt, section_geometry_snap_counts = plain.attempt, plain.snap_counts
    common: dict[str, Any] = {
        "policy_counts": policy_counts,
        "geometry_counts": geometry_counts,
        "run_typography_snap_counts": run_typography_snap_counts,
        "tab_stops_counts": tab_stops_counts,
        "table_grid_geometry_counts": table_grid_geometry_counts,
        "image_region_snap_counts": image_region_snap_counts,
        "section_geometry_snap_counts": section_geometry_snap_counts,
        "recovered_image_counts": attempt.recovered_image_counts,
        "table_reader_counts": attempt.table_reader_counts,
        "layout_expert_counts": attempt.layout_expert_counts,
        "oversized_story_counts": oversized_story_counts,
        "story_repetition_counts": story_repetition_counts,
        "table_repair_policy": trp.policy_record()
        if any(m is not None and m.table_repair for m in layout_expert or ())
        else None,
        "profile": attempt.profile,
        "page_outcomes": attempt.page_outcomes,
    }
    if attempt.violation is not None:
        return ChainRow(
            item_id=document_id, page_outcome=type(attempt.violation).__name__,
            envelope=None, review=None, **common,
        )
    envelope = promotion.promote(attempt.result, render=_render_request(render_dir, document_id))
    return ChainRow(
        item_id=document_id, page_outcome="terminated", envelope=envelope, review=None,
        story_dedup_counts=attempt.story_dedup_counts,
        leader_fill_counts=attempt.leader_fill_counts,
        leader_fill_v1_counts=attempt.leader_fill_v1_counts,
        assembler_summary=attempt.assembler_summary, **common,
    )


#: what reading an assembled document, its story sets and the pages' boxes can raise
_GUARD_ERRORS = (LookupError, TypeError, ValueError, AttributeError, ArithmeticError,
                 OSError, RecursionError, StopIteration)


def _built(attempt: _BuildAttempt) -> bool:
    return (
        attempt.violation is None
        and attempt.result is not None
        and attempt.result.status == "built"
    )


def _unshown_content(
    attempt: _BuildAttempt, sources: Sequence[sb.PageSource | None] | None
) -> dict[int, sl.Unshown] | None:
    """`story_loss.unshown` of a build's document; `None` (logged) when it cannot be computed.
    `sources=None`: the rules could not read a page and left this build as it was."""
    if sources is None or attempt.document is None:
        return {}
    try:
        return sl.unshown(attempt.document, sources)
    except _GUARD_ERRORS as exc:
        LOGGER.warning("header/footer loss guard failed on a document: %s", type(exc).__name__)
        return None


def _loses_more(
    missing: dict[int, sl.Unshown],
    without: _BuildAttempt,
    sources: Sequence[sb.PageSource | None] | None,
) -> bool:
    """Whether a page misses something in `missing` (the rules' build) that the build without the
    rules shows; a guard that fails counts as a loss."""
    other = _unshown_content(without, sources)
    return other is None or sl.loses_more(missing, other)


def _snap_fallback(counter: Mapping[str, int], attempt: _BuildAttempt) -> str | None:
    """Which fallback counter a snapped build earns: only when the snap edited
    a seam AND that build raised or did not strictly build."""
    if not counter.get(sgs.COUNT_PREFIX + "applied"):
        return None
    if attempt.violation is not None:
        return sgs.FALLBACK_ASSEMBLY_INVARIANT
    if attempt.result is None or attempt.result.status != "built":
        return sgs.FALLBACK_STRICT_FAILED
    return None


@dataclass(frozen=True, slots=True)
class _BuildAttempt:
    """One parse -> assemble -> recover -> post-assembly policies -> strict
    build over the prepared pages (`process_model_pages` steps 3-6)."""

    page_outcomes: tuple[str, ...]
    violation: AssemblyInvariantViolation | None
    result: ab.BuildResult | None
    assembler_summary: dict[str, Any] | None
    story_dedup_counts: dict[str, int] | None
    leader_fill_counts: dict[str, int] | None
    leader_fill_v1_counts: dict[str, int] | None
    #: `{}` when materialization is on but never reached; `None` when off.
    recovered_image_counts: dict[str, int] | None
    #: `table-reader-replace.v0` outcomes over every parsed page; `None` when off.
    table_reader_counts: dict[str, int] | None
    #: `layout-expert-merge.v0` counts over every parsed page; `None` when off.
    layout_expert_counts: dict[str, int] | None = None
    #: what this build was assembled under (a story the merge made lifts it to `word-visual-v1`).
    profile: str = MODEL_PROFILE
    #: the header/footer rules' counts; `None` when the rule is off.
    oversized_story_counts: dict[str, int] | None = None
    story_repetition_counts: dict[str, int] | None = None
    #: what the loss guard of those rules reads: the assembled document that was built (`None`
    #: when the assembler raised) and what the rules read of each page.
    document: AssembledDocumentHypothesis | None = None
    story_sources: list[sb.PageSource | None] | None = None


class _Pass(NamedTuple):
    """One run of the multi-page build with its rescues."""

    attempt: _BuildAttempt  # the one the run ends with
    snap_counts: dict[str, int] | None
    rescues: frozenset[str]  # "story", "snap": the rescues that fired
    builds: tuple[_BuildAttempt, ...]  # every build the story rescue made or passed on


class _StoryRescue:
    """Rescue 1 of the multi-page chain (RFC004-ERRATA-018, owner-approved OPEN 6 a): a build
    that created a header or footer and then raised or is not `built` is built once more with
    `story_classes=()` on every page. From then on every build of this document keeps them off
    (so rescue 2, DEC-089, adds at most one build: three in all) and carries
    `layout_expert:story_fallback` in its counts."""

    def __init__(self, inputs: Sequence[lem.MergeInput | None] | None) -> None:
        self._inputs = inputs
        self._rescued = False
        self._expert_dropped = False
        self.attempts: list[_BuildAttempt] = []

    @property
    def rescued(self) -> bool:
        return self._rescued

    def _attempt(
        self,
        pages: Sequence[sealed.PageDecodeResult],
        rasters: Sequence[bytes | None] | None,
        build_kwargs: Mapping[str, Any],
    ) -> _BuildAttempt:
        """One build. A picture the merge inserted that has no owner after assembly (a bug found
        only there) drops the expert from every page and builds once more, as if no expert boxes
        were given; it is counted `layout_expert:merge_error` once for the document."""
        try:
            return _build_pages(pages, rasters, layout_expert=self._inputs, **build_kwargs)
        except _ExpertImageOwnerError as exc:
            LOGGER.warning("layout-expert-merge.v0 failed on a document: %s", type(exc).__name__)
            assert self._inputs is not None  # a merge inserted the image, so the expert was on
            self._inputs = [None] * len(self._inputs)
            self._expert_dropped = True
            return _build_pages(pages, rasters, layout_expert=self._inputs, **build_kwargs)

    def build(
        self,
        pages: Sequence[sealed.PageDecodeResult],
        rasters: Sequence[bytes | None] | None,
        build_kwargs: Mapping[str, Any],
    ) -> _BuildAttempt:
        attempt = self._attempt(pages, rasters, build_kwargs)
        self.attempts.append(attempt)
        if not self._rescued and _story_rescue_needed(attempt):
            assert self._inputs is not None  # a story was created, so the expert was on
            self._rescued = True
            self._inputs = [m if m is None else replace(m, story_classes=()) for m in self._inputs]
            attempt = self._attempt(pages, rasters, build_kwargs)
            self.attempts.append(attempt)
        extra: dict[str, int] = {}
        if self._rescued:
            extra[_STORY_FALLBACK] = 1
        if self._expert_dropped:
            extra[MERGE_ERROR] = 1
        if extra:
            counts = _merge_counts(attempt.layout_expert_counts or {}, extra)
            attempt = replace(attempt, layout_expert_counts=counts)
        return attempt


_STORY_FALLBACK = lem.COUNT_PREFIX + "story_fallback"


def _made_story(counts: Mapping[str, int] | None, prefix: str = lem.COUNT_PREFIX) -> bool:
    return any(
        count and key.startswith(prefix + "story_created_")
        for key, count in (counts or {}).items()
    )


def _profile_with_stories(
    profile: str, counts: Mapping[str, int] | None, prefix: str = lem.COUNT_PREFIX
) -> str:
    """A header or footer is a `word-visual-v1` feature: the profile was read from what the model
    emitted, so a story a policy made (`<prefix>story_created_*`) lifts it (else the strict
    build refuses it)."""
    if _made_story(counts, prefix) and _PROFILE_RANK[profile] < _PROFILE_RANK[_VISUAL_PROFILE]:
        return _VISUAL_PROFILE
    return profile


def _story_rescue_needed(attempt: _BuildAttempt) -> bool:
    """A build that made a story and did not come out `built`."""
    failed = attempt.violation is not None or (
        attempt.result is None or attempt.result.status != "built"
    )
    return failed and _made_story(attempt.layout_expert_counts)


class _Parsed(NamedTuple):
    hypotheses: list[hy.PageHypothesis]
    outcomes: list[str]
    parsed: list[bool]
    table_reader_counts: dict[str, int] | None
    #: the pages without the region predictions of the nodes the policies removed (and with the
    #: image regions `layout-expert-merge.v0` replaced)
    pages: list[sealed.PageDecodeResult]
    layout_expert_counts: dict[str, int] | None
    #: page ordinal -> (parser id of a picture `layout-expert-merge.v0` inserted -> its pixels)
    new_images: dict[int, dict[str, RecoveredResource]]
    #: per page, what the header/footer rules read; `None` for a page that did not parse, and
    #: for every page when both rules are off. The whole list is `None` when a parsed page could
    #: not be read: the rules then leave the document alone.
    story_sources: list[sb.PageSource | None] | None


def _parse_pages(
    prepared: Sequence[sealed.PageDecodeResult],
    rasters: Sequence[bytes | None] | None,
    *,
    vocabulary: Any,
    tokenizer: Any,
    table_readings: Sequence[Sequence[TableReading] | None] | None = None,
    layout_expert: Sequence[lem.MergeInput | None] | None = None,
    oversized_story_to_body: bool = False,
    story_from_repetition: bool = False,
    page_rasters: Sequence[sb.PageRaster | None] | None = None,
) -> _Parsed:
    """Hypotheses (a placeholder for every page that did not parse), each
    input page's outcome, which pages really parsed, the summed
    `table-reader-replace.v0` counts (`None` when `table_readings` is `None`), the
    pages themselves, without the region predictions of the nodes that policy removed, the
    summed `layout-expert-merge.v0` counts (`None` when `layout_expert` is `None`) and the
    pictures it inserted per page.
    Each page is read with its own readings, its own parser-id map and its own raster; the merge
    runs as in `process_model_page` (boxes before the reader, region edits and removed regions
    before recovery). With a header/footer rule on, `story_sources` holds what the rules read of
    each page (`_story_source`, with `page_rasters[k]` as page `k`'s raster)."""
    pages = list(prepared)
    reader_counts: dict[str, int] | None = {} if table_readings is not None else None
    expert_counts: dict[str, int] | None = {} if layout_expert is not None else None
    new_images: dict[int, dict[str, RecoveredResource]] = {}
    hypotheses: list[hy.PageHypothesis] = []
    outcomes: list[str] = []
    parsed: list[bool] = []
    story_sources: list[sb.PageSource | None] = []
    stories = oversized_story_to_body or story_from_repetition
    unread = False
    for ordinal, page in enumerate(prepared):
        if page.outcome != "terminated":
            outcomes.append(page.outcome)
            hypotheses.append(_placeholder_hypothesis(ordinal, page.outcome))
            parsed.append(False)
            story_sources.append(None)
            continue
        try:
            hypothesis = sa.page_hypothesis(
                page,
                vocabulary=vocabulary,
                tokenizer=tokenizer,
                page_input=hy.PageInput(
                    page_ordinal=ordinal,
                    width_px=sa.PAGE_INPUT.width_px,
                    height_px=sa.PAGE_INPUT.height_px,
                ),
            )
            readings = table_readings[ordinal] if table_readings is not None else None
            merge = layout_expert[ordinal] if layout_expert is not None else None
            parser_ids = None
            if readings or merge is not None:
                parser_ids = sa.parser_local_ids_by_model_id(page, vocabulary=vocabulary)
            parsed_hypothesis = hypothesis  # before the reader and the expert change it
            added_boxes: Mapping[str, lem.BboxPpm] = {}
            if merge is not None:
                # taken BEFORE the reader swaps a table's rows and the drop removes their regions
                expert_boxes = lem.node_boxes(page, parser_ids)
                expert_boxes.update(lem.table_boxes_by_id(hypothesis, expert_boxes))
            if readings:
                removed: set[str] = set()
                hypothesis, counted = trr.apply(
                    hypothesis, readings, parser_ids, removed,
                    allow_tabs=_tabs_allowed(merge),
                )
                pages[ordinal], dropped = _drop_removed_regions(page, parser_ids, removed)
                if dropped:
                    counted[trr.COUNT_PREFIX + "regions_dropped"] = dropped
                reader_counts = _merge_counts(reader_counts, counted)
            if merge is not None:
                assigned = _tables_from_expert(readings or ())
                raster = (rasters[ordinal] or None) if rasters else None
                merged = _apply_expert(
                    hypothesis, replace(merge, tables_assigned=assigned),
                    boxes=expert_boxes, raster=raster,
                )
                hypothesis = merged.hypothesis
                added_boxes = {**merged.new_image_boxes, **merged.new_table_boxes}
                counted = dict(merged.counts)
                current = _apply_region_edits(pages[ordinal], parser_ids, merged.region_edits)
                pages[ordinal], dropped = _drop_removed_regions(
                    current, parser_ids, set(merged.removed)
                )
                if dropped:
                    counted[lem.COUNT_PREFIX + "regions_dropped"] = dropped
                if assigned:
                    counted[lem.COUNT_PREFIX + "table_crop_from_expert"] = assigned
                expert_counts = _merge_counts(expert_counts, counted)
                if merged.new_images:
                    new_images[ordinal] = dict(merged.new_images)
            source = None
            if stories:
                source = _story_source(
                    page, parsed_hypothesis, pages[ordinal], parser_ids, vocabulary=vocabulary,
                    added_boxes=added_boxes,
                    raster=page_rasters[ordinal] if page_rasters else None,
                )
                unread = unread or source is None
            hypotheses.append(hypothesis)
            outcomes.append("terminated")
            parsed.append(True)
            story_sources.append(source)
        except PageStreamInvalid as exc:
            outcomes.append(type(exc).__name__)
            hypotheses.append(_placeholder_hypothesis(ordinal, type(exc).__name__))
            parsed.append(False)
            story_sources.append(None)
    return _Parsed(
        hypotheses, outcomes, parsed, reader_counts, pages, expert_counts, new_images,
        None if unread else story_sources,
    )


def _build_pages(
    prepared: Sequence[sealed.PageDecodeResult],
    rasters: Sequence[bytes | None] | None,
    *,
    vocabulary: Any,
    tokenizer: Any,
    profile: str,
    document_id: str,
    story_dedup: bool,
    leader_fill: bool,
    leader_fill_v1: bool,
    recovered_image_materialization: bool,
    table_readings: Sequence[Sequence[TableReading] | None] | None = None,
    layout_expert: Sequence[lem.MergeInput | None] | None = None,
    oversized_story_to_body: bool = False,
    story_from_repetition: bool = False,
    page_rasters: Sequence[sb.PageRaster | None] | None = None,
) -> _BuildAttempt:
    (hypotheses, outcomes, parsed, table_reader_counts, prepared, layout_expert_counts,
     new_images, story_sources) = _parse_pages(
        prepared, rasters, vocabulary=vocabulary, tokenizer=tokenizer,
        table_readings=table_readings, layout_expert=layout_expert,
        oversized_story_to_body=oversized_story_to_body,
        story_from_repetition=story_from_repetition,
        page_rasters=page_rasters,
    )
    profile = _profile_with_stories(profile, layout_expert_counts)
    oversized_story_counts: dict[str, int] | None = None
    if oversized_story_to_body:
        hypotheses, oversized_story_counts = _apply_story_rule(
            osb, hypotheses, story_sources, tokenizer=tokenizer
        )
    story_repetition_counts: dict[str, int] | None = None
    if story_from_repetition:
        hypotheses, story_repetition_counts = _apply_story_rule(
            sfr, hypotheses, story_sources, tokenizer=tokenizer
        )
        profile = _profile_with_stories(profile, story_repetition_counts, sfr.COUNT_PREFIX)
    recovered_image_counts: dict[str, int] | None = {} if recovered_image_materialization else None
    try:
        document = assemble(hypotheses, pol.POLICY_B0, profile=profile)
    except AssemblyInvariantViolation as exc:
        return _BuildAttempt(
            tuple(outcomes), exc, None, None, None, None, None, recovered_image_counts,
            table_reader_counts, layout_expert_counts, profile,
            oversized_story_counts, story_repetition_counts,
        )
    assembler_summary = _assembler_summary(document.seam_decisions)
    recovered, refused, used_rasters = _recover_image_pages(
        prepared, parsed, rasters, document, vocabulary=vocabulary,
        isolate=recovered_image_materialization, new_images=new_images,
    )
    story_dedup_counts: dict[str, int] | None = None
    if story_dedup:
        document, counted = sd.apply(document)
        story_dedup_counts = dict(sorted(counted.items()))
    leader_fill_counts: dict[str, int] | None = None
    if leader_fill:
        document, counted = lf.apply(document)
        leader_fill_counts = dict(sorted(counted.items()))
    leader_fill_v1_counts: dict[str, int] | None = None
    if leader_fill_v1:
        document, counted = lf1.apply(document)
        leader_fill_v1_counts = dict(sorted(counted.items()))
    document, kept_story_sets = _refresh_story_resources(document, recovered)
    if recovered_image_materialization:
        document, counted = rim.apply(
            document, recovered, raster_dpi=_shared_raster_dpi(used_rasters)
        )
        if refused:
            counted[rim.COUNT_PREFIX + "page_recovery_refused"] += refused
        if kept_story_sets:
            counted[rim.COUNT_PREFIX + "story_set_not_refreshed"] += kept_story_sets
        recovered_image_counts = dict(sorted(counted.items()))
    result = ab.build_strict(
        document, recovered=recovered, profile=profile, ast_version=MODEL_AST_VERSION,
        document_id=document_id,
    )
    return _BuildAttempt(
        tuple(outcomes), None, result, assembler_summary, story_dedup_counts,
        leader_fill_counts, leader_fill_v1_counts, recovered_image_counts,
        table_reader_counts, layout_expert_counts, profile,
        oversized_story_counts, story_repetition_counts, document, story_sources,
    )


def _picture_ids(node: Any) -> Iterator[str]:
    if node.node_type in _IMAGE_NODE_TYPES:
        yield node.assembled_id
    for child in node.children:
        yield from _picture_ids(child)


def _refresh_story_resources(
    document: Any, recovered: Mapping[str, RecoveredResource]
) -> tuple[Any, int]:
    """Derive repeating stories from the pictures that will actually be bound, and the number of
    story sets where the assembler's own set stays.

    Different logos must not compare equal just because their predicted
    geometry matches. Unresolved slots remain distinct so deduplication
    cannot hide a missing image on a later page. Where that leaves no
    header/footer pattern Word can show, the build would fail, so the
    assembler's set stays. Runs before `recovered-image-materialization.v0`:
    extents taken from crops differ by a pixel between equal pictures.
    """
    pictures = {slot for story in document.stories for slot in _picture_ids(story.node)}
    if not pictures:
        return document, 0
    derived = st.derive_story_sets(
        document.sections, document.stories,
        resource_keys=story_pictures.picture_keys(recovered, pictures),
    )
    own = {(s.section_id, s.story_type): s for s in document.story_sets}
    story_sets, kept = [], 0
    for story_set in derived:
        before = own.get((story_set.section_id, story_set.story_type))
        if story_set.pattern == "unresolved" and before and before.pattern != "unresolved":
            story_set, kept = before, kept + 1
        story_sets.append(story_set)
    refreshed = replace(
        document, story_sets=_complete_story_kinds(story_sets, document.story_sets)
    )
    if sl.drawn_sides(document) - sl.drawn_sides(refreshed):
        changed = sum(s != own.get((s.section_id, s.story_type)) for s in refreshed.story_sets)
        return document, changed
    return refreshed, kept


#: the order `assembly.stories` derives the kinds of a set in
_STORY_KIND_ORDER = {"default": 0, "first": 1, "even": 2}


def _complete_story_kinds(
    story_sets: Sequence[st.StorySet], own: Sequence[st.StorySet]
) -> tuple[st.StorySet, ...]:
    """A `first` story turns on `w:titlePg` for the header AND the footer of its section, an
    `even` one `w:evenAndOddHeaders` for every side of the document, and a side without that kind
    is then blank there. Where the refresh brought the kind in, each such side gets it with what
    it showed on that page until now. What the assembler's own sets hold stays as it is."""

    def with_kind(sets: Sequence[st.StorySet], kind: str) -> set[str]:
        return {s.section_id for s in sets if any(story.kind == kind for story in s.stories)}

    first = with_kind(story_sets, "first") - with_kind(own, "first")
    even = bool(with_kind(story_sets, "even")) and not with_kind(own, "even")
    has_first = with_kind(story_sets, "first")
    out = []
    for story_set in story_sets:
        kinds = {story.kind for story in story_set.stories}
        pages: dict[str, int] = {}
        if story_set.section_id in first and "first" not in kinds:
            pages["first"] = story_set.pages[0]
        if even and "even" not in kinds:
            # physical pages count from 1; a section without an even page passes its default on
            pages["even"] = next(
                (
                    page for page in story_set.pages
                    if page % 2 == 1
                    and not (page == story_set.pages[0] and story_set.section_id in has_first)
                ),
                None,
            )
        added = []
        for kind, page in pages.items():
            shown = (
                next((s for s in story_set.stories if s.kind == "default"), None)
                if page is None else st.resolve_page(story_set, page)
            )
            if shown is not None:
                added.append(replace(shown, kind=kind))
        stories = sorted(
            (*story_set.stories, *added), key=lambda story: _STORY_KIND_ORDER[story.kind]
        )
        out.append(replace(story_set, stories=tuple(stories)))
    return tuple(out)


def _recover_image_pages(
    prepared: Sequence[sealed.PageDecodeResult],
    parsed: Sequence[bool],
    rasters: Sequence[bytes | None] | None,
    document: Any,
    *,
    vocabulary: Any,
    isolate: bool,
    new_images: Mapping[int, Mapping[str, RecoveredResource]] | None = None,
) -> tuple[dict[str, RecoveredResource], int, list[bytes]]:
    """Image-only resource recovery per parsed page with a raster; returns
    the merged resources, the refused-page count and the rasters used.
    `new_images[k]` are the pictures `layout-expert-merge.v0` inserted on page `k` (parser id ->
    pixels cut from that page's raster); they are keyed by the assembled owner of that page's
    parser id, and their page's raster counts as used."""
    recovered: dict[str, RecoveredResource] = {}
    used: list[bytes] = []
    refused = 0
    if not rasters:
        return recovered, refused, used
    new_images = new_images or {}
    candidates: list[tuple[int, sealed.PageDecodeResult, bytes]] = []
    for ordinal, page in enumerate(prepared):
        images = tuple(p for p in page.region_predictions if p.node_type in _IMAGE_NODE_TYPES)
        if parsed[ordinal] and rasters[ordinal] and (images or ordinal in new_images):
            candidates.append((ordinal, replace(page, region_predictions=images), rasters[ordinal]))
    if not candidates:
        return recovered, refused, used
    # An owner conflict is a broken assembler invariant, not a property of one
    # page: raise it here, outside the per-page isolation.
    _assembled_source_owners(document)
    for ordinal, image_page, raster in candidates:
        parser_ids = sa.parser_local_ids_by_model_id(prepared[ordinal], vocabulary=vocabulary)
        used.append(raster)
        try:
            found = _recover_resources(image_page, document, raster, parser_ids, ordinal=ordinal)
        except ValueError as exc:
            if not isolate:
                raise
            refused += 1
            LOGGER.warning("resource recovery refused on page %d: %s", ordinal, exc)
            continue
        found.update(_own_policy_images(document, new_images.get(ordinal, {}), ordinal=ordinal))
        clash = recovered.keys() & found.keys()
        if clash:
            raise ValueError(f"multiple pages recover assembled nodes {sorted(clash)!r}")
        recovered.update(found)
    return recovered, refused, used


def _shared_raster_dpi(used: Sequence[bytes]) -> float | None:
    """One DPI for the document: the first used raster's, if every used
    raster verifies as the pinned 300 DPI, else `None` (refused whole)."""
    dpis = [rim.read_raster_dpi(raster) for raster in used]
    if dpis and all(rim.verify_raster_dpi(dpi) for dpi in dpis):
        return dpis[0]
    return None


def _assembler_summary(seam_decisions: Sequence[Any]) -> dict[str, Any]:
    """DEC-044 Dodatok D §1 (B1): `joins_accepted`/`joins_refused` count
    every rule decision at every seam (a seam may see several rule attempts
    at different node levels); `refusal_codes` tallies refused decisions by
    their rule name (`SEC`, `PARA`, `TABLE`, ... -- `assemble.py`'s own
    `_RULE_BY_TYPE`), the closest thing this module has to a stable code for
    'why did these two pages not join'."""
    refusal_codes: dict[str, int] = {}
    accepted = refused = 0
    for decision in seam_decisions:
        if decision.joined:
            accepted += 1
        else:
            refused += 1
            refusal_codes[decision.rule] = refusal_codes.get(decision.rule, 0) + 1
    return {
        "joins_accepted": accepted,
        "joins_refused": refused,
        "refusal_codes": dict(sorted(refusal_codes.items())),
    }


def _drop_removed_regions(
    page: sealed.PageDecodeResult, parser_ids: Mapping[str, str], removed: set[str]
) -> tuple[sealed.PageDecodeResult, int]:
    """`page` without the region predictions whose parser node `table-reader-replace.v0` removed
    (the old rows, cells, paragraphs and runs of a replaced table), and how many went. Nothing
    else is dropped: any other region without an owner still raises in `_recover_resources`."""
    if not removed:
        return page, 0
    kept = tuple(
        p for p in page.region_predictions if parser_ids.get(p.local_node_id) not in removed
    )
    dropped = len(page.region_predictions) - len(kept)
    return (replace(page, region_predictions=kept) if dropped else page), dropped


def _tabs_allowed(merge: lem.MergeInput | None) -> bool:
    """`table-repair.v0` R1: only with the flag on, on a page where the expert ran and found a
    table."""
    return (
        merge is not None
        and merge.table_repair
        and merge.expert.error is None
        and bool(merge.expert.of("table"))
    )


def _tables_from_expert(readings: Sequence[TableReading]) -> int:
    """How many readings were cut from a box of the layout expert (`MergeInput.tables_assigned`)."""
    return sum(1 for r in readings if r.crop is not None and r.crop.source == "expert")


def merge_input_for_service(
    expert: ExpertPage,
    readings: Sequence[TableReading],
    *,
    story_classes_override: tuple[str, ...] | None = None,
    table_repair: bool = False,
) -> tuple[lem.MergeInput, tuple[TableReading, ...]]:
    """`(MergeInput, the readings for table_readings)` from one `TableReader.read_page` result run
    with the expert's boxes: the new tables (crop source `expert_new`, ids `le.t<k>`) go to the
    merge, every other reading stays for `table-reader-replace.v0`. The header and footer classes
    are what the story guard says (`lem.service_story_classes()`: none until RFC004-ERRATA-018
    is RATIFIED); only a measurement names them with `story_classes_override`. `table_repair`
    (`table-repair.v0`) goes into the `MergeInput`; the readings must have been cut with it."""
    new = tuple(r for r in readings if r.crop is not None and r.crop.source == "expert_new")
    crops_failed = any(r.local_node_id == CROPS_FAILED_ID for r in readings)
    rest = tuple(r for r in readings if r not in new and r.local_node_id != CROPS_FAILED_ID)
    classes = (
        lem.service_story_classes() if story_classes_override is None else story_classes_override
    )
    merge = lem.MergeInput(
        expert, new, _tables_from_expert(rest), classes, crops_failed, table_repair
    )
    return merge, rest


def _apply_region_edits(
    page: sealed.PageDecodeResult,
    parser_ids: Mapping[str, str],
    edits: Mapping[str, lem.BboxPpm],
) -> sealed.PageDecodeResult:
    """`page` whose region predictions of the nodes in `edits` (parser id -> ppm box) cut the new
    box instead: their first region keeps its page, continuation and confidence."""
    if not edits:
        return page
    predictions = list(page.region_predictions)
    for i, prediction in enumerate(predictions):
        box = edits.get(parser_ids.get(prediction.local_node_id, ""))
        if box is None or not prediction.regions:
            continue
        region = replace(prediction.regions[0], bbox_ppm=box)
        predictions[i] = replace(prediction, regions=(region,))
    return replace(page, region_predictions=tuple(predictions))


def _own_policy_images(
    document: Any, new_images: Mapping[str, RecoveredResource], *, ordinal: int
) -> dict[str, RecoveredResource]:
    """The pixels a policy cut for nodes it inserted (parser id -> resource), keyed by the
    assembled node that owns that parser id, `slot` set to it. A node nobody owns is a bug."""
    owners = _assembled_source_owners(document)
    found: dict[str, RecoveredResource] = {}
    for parser_id, resource in new_images.items():
        owner = owners.get((ordinal, parser_id))
        if owner is None:
            raise _ExpertImageOwnerError(f"new image {parser_id!r} has no assembled source owner")
        found[owner[0]] = replace(resource, slot=owner[0])
    return found


def _merge_counts(total: dict[str, int], counted: Mapping[str, int]) -> dict[str, int]:
    merged = dict(total)
    for key, value in counted.items():
        merged[key] = merged.get(key, 0) + value
    return dict(sorted(merged.items()))


def _recover_resources(
    page: sealed.PageDecodeResult,
    document: Any,
    raster: bytes | None,
    parser_ids: dict[str, str],
    *,
    ordinal: int = 0,
) -> dict[str, RecoveredResource]:
    """Join sealed image regions to assembled owners, never list positions.

    Model node ids and parser node ids are separate namespaces.  The sealed
    node's structural anchor identifies the parser node, whose `(page, id)`
    source ownership identifies the assembled image node. `raster` is the
    page's pinned PNG (read once by the caller, who also hands it to the
    recovered-image policy); `None` means no raster source at all.
    `ordinal` is the page ordinal of the parser ids' source keys (default 0).
    """
    if raster is None:
        return {}
    source_to_assembled = _assembled_source_owners(document)
    states = {state.local_node_id: state for state in page.node_states or ()}
    predictions: dict[str, RecoveredResource] = {}
    for prediction in page.region_predictions:
        if not isinstance(prediction, sealed.SealedRegionPrediction):
            raise ValueError("builder requires sealed, validated region predictions")
        state = states.get(prediction.local_node_id)
        if state is None or state.node_type != prediction.node_type:
            raise ValueError(
                f"region prediction has no matching sealed node {prediction.local_node_id!r}"
            )
        parser_id = parser_ids.get(prediction.local_node_id)
        if parser_id is None:
            raise ValueError(f"region prediction {prediction.local_node_id!r} has no parser source")
        owner = source_to_assembled.get((ordinal, parser_id))
        if owner is None:
            raise ValueError(
                f"region prediction {prediction.local_node_id!r} has no assembled source owner"
            )
        if owner[1] != prediction.node_type:
            raise ValueError(
                f"region prediction {prediction.local_node_id!r} has a foreign source owner"
            )
        assembled_id = owner[0]
        if assembled_id in predictions:
            raise ValueError(f"multiple region predictions own assembled node {assembled_id!r}")
        predictions[assembled_id] = replace(exact_crop(raster, prediction), slot=assembled_id)
    return predictions


def _assembled_source_owners(document: Any) -> dict[tuple[int, str], tuple[str, str]]:
    owners: dict[tuple[int, str], tuple[str, str]] = {}

    def walk(node: Any) -> None:
        for source in node.sources:
            if source in owners:
                raise ValueError(f"source {source!r} has multiple assembled owners")
            owners[source] = (node.assembled_id, node.node_type)
        for child in node.children:
            walk(child)

    for root in (*document.sections, *document.notes, *(story.node for story in document.stories)):
        walk(root)
    return owners
