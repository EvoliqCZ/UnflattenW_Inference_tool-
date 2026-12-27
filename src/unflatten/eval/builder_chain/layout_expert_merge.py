"""Opt-in chain policy `layout-expert-merge.v0` (RFC004-ERRATA-016 E1/E2, DEC-094 addendum A).

The layout expert (`unflatten.layout_expert`, fine-tuned `docling-layout-heron`) is accepted by the
owner's exception, not by passing its gate (verdict FAIL). Off by default; it runs on the tree of a
page after `sa.page_hypothesis` and after `table-reader-replace.v0`, BEFORE `assemble`. Only the
tree is touched, never OOXML.

Rule 1 (the expert's box replaces the MoE box of a table) has no code here: `table_reader.crop`
cuts the expert's box and the unchanged `table-reader-replace.v0` does the replacing.

Rule 3 (this module): a table box of the expert without a MoE table (`expert_new` crop, read by the
table reader) replaces the MoE paragraphs that lie in its crop.

1. the box of a paragraph is the union of the boxes of its own region and of its descendants
   (`boxes`: parser id -> ppm box, see `node_boxes`); a paragraph without a box is never inside;
2. `inside` = the paragraphs that are direct children of ONE section and have more than
   `PARAGRAPH_INSIDE_SHARE` of their area in the crop;
3. refusal `foreign_content`: another block of a section (list, table, text frame, story, ...) or a
   note holds more than that share in the crop, or `inside` spans more than one section;
4. refusal `text_extra`: `inside` is empty but the reader returned text (an imprecise paragraph
   region would double the text; `table-reader-replace.v0` skips this check for a MoE table, which
   always holds the text it replaces);
5. refusal `no_width`: the raster has no verified 300 DPI (the crop's size in mpt needs it);
6. a helper table `le.t<k>` of one row and one cell is built: its only cell holds the paragraphs of
   `inside` (or one paragraph without runs, typed like the nearest body paragraph, when `inside`
   is empty; a page without a paragraph is `no_style`). Width = crop width in mpt, indent = left
   edge of the crop minus the section's left margin, at least 0. `typed` of table, row and cell is
   the first other table's of the page tree, else `NEW_TABLE_DEFAULTS`;
7. it takes the place of the first paragraph of `inside` (empty `inside`: before the first body
   block whose box starts below the top of the crop, else at the end of the body); the rest of
   `inside` leaves the body; the public `table-reader-replace.v0` `apply` then swaps the helper's
   grid and text for the reader's, so every refusal of ERRATA-015 holds here too;
8. its `replaced` is `layout_expert:table_new_inserted`; any refusal discards the candidate: the
   tree stays the same object and `layout_expert:table_new_refused_<reason>` is counted.

Rule 2 (pictures), on the tree after rule 3 and only with a verified 300 DPI raster
(`layout_expert:picture_no_verified_raster` once per page when the expert found a picture and the
rule could not run):

1. a MoE image is an `inline_image` / `floating_image` with a box in `boxes`; it is paired with
   the expert's `picture` boxes by the highest IoU first, each box at most once, only from
   `PICTURE_PAIR_MIN_IOU`;
2. IoU >= `PICTURE_SAME_IOU`: `picture_agrees`, nothing changes; below it the expert's box goes to
   `region_edits[parser id]` (`picture_region_replaced`), but only when `exact_crop` over that box
   resolves (else the MoE box stays, `picture_refused_crop`);
3. a MoE image without an expert box is `picture_moe_only` and stays; an expert box without a
   pair is refused `picture_refused_in_table` (its centre lies in a table of the tree; for a table
   rule 3 just inserted, the crop of its reading), `picture_refused_crop` (`exact_crop` does not
   resolve: the node would be `RESOURCE_SLOT_UNRESOLVED` and the page would have no Word) or
   `picture_refused_no_style` (the section has no body paragraph) or `picture_refused_same_image`
   (IoU >= `PICTURE_PAIR_MIN_IOU` with any MoE image or any picture already inserted on the page:
   by the pairing rule that is the same image, not a second one); otherwise `le.i<k>` (k = index
   among the expert's pictures) becomes an `inline_image` in its own paragraph `le.i<k>.p`, put
   before the first body block whose box starts below the top edge of the picture (else at the
   end of the body, before the stories that close the section), typed like the nearest
   preceding body paragraph (else the next one) without its
   `page_break_before`; its pixels are `new_images["le.i<k>"]`;
4. never `floating_image` (13 anchor values the expert does not give) and never
   `image-region-snap.v0` on the expert's boxes.

Rule 6 (header and footer, RFC004-ERRATA-018 E1, PROPOSED), on the tree after rules 3 and 2, for
the classes named in `MergeInput.story_classes` only (`()` = off; the service passes
`service_story_classes()`, which is `()` until `STORY_RULE_STATUS` is "RATIFIED"). It only FILLS:
the expert is worse than MoE on headers, so a story MoE has is never changed. Per class, header
first (`page_header` -> node `header`, first section) then footer (`page_footer` -> `footer`, last
section), each on the tree the other left:

1. no expert box of the class: nothing happens and nothing is counted;
2. the tree already has a node of that type in any section: `story_kept_moe_<type>`, nothing else;
3. an expert box that does not lie entirely in the band (header: bottom edge <=
   `STORY_BAND_SHARE` of the page, footer: top edge >= 1 - `STORY_BAND_SHARE`; a box with nothing
   left after clamping to the page is outside too) is `story_refused_outside_band_<type>`, once
   per box; the other boxes still count;
4. the candidates are body paragraphs (direct children of the section that are not stories) with
   more than `PARAGRAPH_INSIDE_SHARE` of their area in one remaining box. Only the longest
   unbroken START of the body (header) or END of the body (footer) made of candidates moves: the
   first block that is not a candidate ends the run, so no paragraph from the middle ever moves;
5. no candidate at the edge: `story_refused_no_paragraph_<type>`; a run that would take every body
   block of the section: `story_refused_whole_body_<type>` (the second class sees the tree the
   first one left, so header and footer together never empty the body);
6. otherwise the run becomes the children of `le.header` / `le.footer` (`typed` = `/kind`
   "default", no text), put in canonical order (headers, footers, body): a header first, a
   footer after the leading stories. The nodes keep their ids, so `removed` is unchanged. Counts
   `story_created_<type>` and `story_paragraphs_moved_<type>`. No raster is needed.

A failed expert (`ExpertPage.error`) changes nothing and is counted once as
`layout_expert:expert_error`, so it can never pass for "the expert found nothing".
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from unflatten.assembly import hypothesis as hy
from unflatten.eval.builder_chain import recovered_image_materialization as rim
from unflatten.eval.builder_chain import table_reader_replace as trr
from unflatten.eval import sealed_pages as sealed
from unflatten.layout_expert import (
    BASE_REPO,
    BASE_REVISION,
    CLASS_IDS,
    DEDUP_IOU,
    EXPECTED_WEIGHTS_SHA256,
    INPUT_SIZE,
    MIX_MANIFEST_SHA256,
    SCORE_THRESHOLD,
    ExpertPage,
    plan,
)
from unflatten.model.region_codec import Region
from unflatten.model.region_decode import RegionHypothesis
from unflatten.model.resource_binder import RecoveredResource
from unflatten.model.resource_recovery import exact_crop
from unflatten.table_reader import TableReading
from unflatten.table_reader.html_grid import grid_text, parse_html

POLICY_ID = "layout-expert-merge.v0"
POLICY_STATUS = "RATIFIED"  # E2 of RFC004-ERRATA-016
ERRATUM = "docs/rfc/RFC004-ERRATA-016.md"
STORY_RULE_STATUS = "RATIFIED"  # rule 6, RFC004-ERRATA-018 (DEC-097)
STORY_ERRATUM = "docs/rfc/RFC004-ERRATA-018.md"
# Classes that passed the check "not worse than MoE alone" (RFC004-ERRATA-018 E1, Task 11 of the
# 2026-12-20 wiring plan, measured 2026-12-21): none. Footer: precision 0.510 -> 0.481; header:
# precision 0.515 -> 0.474. The rule stays in the code behind `MergeInput.story_classes`.
STORY_CLASSES: tuple[str, ...] = ()
_STORY_NODE_OF_CLASS = {"page_header": "header", "page_footer": "footer"}  # canonical order
COUNT_PREFIX = "layout_expert:"

BboxPpm = tuple[int, int, int, int]

PPM = 1_000_000
RASTER_DPI = 300
MPT_PER_INCH = 72_000

PARAGRAPH_INSIDE_SHARE = 0.5
TEXT_RECALL_MIN = trr.TEXT_RECALL_MIN
TEXT_PRECISION_MIN = trr.TEXT_PRECISION_MIN
PICTURE_SAME_IOU = 0.5
PICTURE_PAIR_MIN_IOU = 0.1
STORY_BAND_SHARE = 0.15

#: Pinned `typed` of a new table when the page has no other table (OPEN 3 (a)): table left,
#: fixed width, cells with a `single` 0.5 pt `#000000` border, padding 5.4 pt left and right,
#: rows `auto`. Width, indent, column and cell width are always set from the crop.
_SIDES = ("top", "right", "bottom", "left")
NEW_TABLE_DEFAULTS: dict[str, dict[str, Any]] = {
    "table": {
        "/layout/alignment": "left",
        "/layout/autofit": False,
        "/style/background": None,
        "/style/borders": None,
    },
    "row": {
        "/layout/cant_split": False,
        "/layout/height/mode": "auto",
        "/layout/height/value_mpt": 0,
        "/layout/repeat_header": False,
    },
    "cell": {
        "/layout/padding/top_mpt": 0,
        "/layout/padding/right_mpt": 5400,
        "/layout/padding/bottom_mpt": 0,
        "/layout/padding/left_mpt": 5400,
        "/layout/text_direction": "horizontal",
        "/layout/vertical_alignment": "top",
        "/style/background": None,
        **{f"/style/borders/{side}/style": "single" for side in _SIDES},
        **{f"/style/borders/{side}/width_mpt": 500 for side in _SIDES},
        **{f"/style/borders/{side}/color": "#000000" for side in _SIDES},
    },
}

RULES = (
    "table_new_replaces_paragraphs.v0",
    "picture_pairs_and_new_inline_images.v0",
    "story_fill_header_footer.v0",
)
STORY_REFUSALS = (
    "story_refused_no_paragraph",
    "story_refused_outside_band",
    "story_refused_whole_body",
)
STORY_ID_PREFIX = "le."
PICTURE_REFUSALS = (
    "picture_refused_crop",
    "picture_refused_in_table",
    "picture_refused_no_style",
    "picture_refused_same_image",
)
PICTURE_ID_PREFIX = "le.i"
REFUSALS = (
    "read_error",
    "hit_limit",
    "no_crop",
    "no_reading",
    "foreign_content",
    "not_contiguous",
    "text_extra",
    "no_width",
    "no_style",
    "no_table",
    "nested",
    "bad_grid",
    "text_mismatch",
    "has_image",
)
_STORY_TYPES = frozenset({"header", "footer"})
_IMAGE_TYPES = frozenset({"inline_image", "floating_image"})


@dataclass(frozen=True, slots=True)
class MergeInput:
    """`tables_assigned`: how many MoE tables got an expert box (crop source "expert"); the
    caller knows it from the readings, the policy cannot see the crops. It only keeps
    `table_skipped_overlap` honest."""

    expert: ExpertPage
    new_table_readings: tuple[TableReading, ...]
    tables_assigned: int  # no default: the caller must count them
    story_classes: tuple[str, ...] = ()  # () = rule 6 off
    #: the raster could not be cut with the expert's boxes (`CROPS_FAILED_ID` reading): every
    #: expert table is lost, counted `table_crop_failed` instead of `table_skipped_overlap`
    table_crops_failed: bool = False
    #: `table-repair.v0` for this page (the chain reads it from here only); off by default
    table_repair: bool = False

    def __post_init__(self) -> None:
        unknown = sorted(set(self.story_classes) - set(_STORY_NODE_OF_CLASS))
        if unknown:
            raise ValueError(f"story_classes holds unknown classes {unknown}; known: "
                             f"{sorted(_STORY_NODE_OF_CLASS)}")


def service_story_classes() -> tuple[str, ...]:
    """What the service passes as `MergeInput.story_classes`: the classes of rule 6 once the
    erratum is RATIFIED, `()` before that (even with `--layout-expert-weights` on)."""
    return STORY_CLASSES if STORY_RULE_STATUS == "RATIFIED" else ()


@dataclass(frozen=True, slots=True)
class MergeResult:
    hypothesis: hy.PageHypothesis
    counts: Counter[str]
    removed: frozenset[str]  # parser ids of the nodes that went
    region_edits: Mapping[str, BboxPpm]  # parser id of a MoE image -> the expert's box
    new_images: Mapping[str, RecoveredResource]  # parser id of a new image -> its pixels
    #: parser id of an inserted picture -> its box
    new_image_boxes: Mapping[str, BboxPpm] = dataclasses.field(default_factory=dict)
    #: parser id of an inserted table -> the crop it was read from
    new_table_boxes: Mapping[str, BboxPpm] = dataclasses.field(default_factory=dict)


def policy_record() -> dict[str, Any]:
    """The literal policy, embedded in the hashed chain report (integers only)."""
    return {
        "policy_id": POLICY_ID,
        "status": POLICY_STATUS,
        "erratum": ERRATUM,
        "story_rule_status": STORY_RULE_STATUS,
        "story_erratum": STORY_ERRATUM,
        "story_classes": list(STORY_CLASSES),
        "expert": {
            "base_repo": BASE_REPO,
            "base_revision": BASE_REVISION,
            "weights_sha256": EXPECTED_WEIGHTS_SHA256,
            "mix_manifest_sha256": MIX_MANIFEST_SHA256,
            "score_threshold_ppm": round(SCORE_THRESHOLD * PPM),
            "input_size": INPUT_SIZE,
            "dedup_iou_ppm": round(DEDUP_IOU * PPM),
            "class_ids": dict(sorted(CLASS_IDS.items())),
        },
        "table_match_min_share_ppm": round(plan.TABLE_MATCH_MIN_SHARE * PPM),
        "new_table_max_table_overlap_ppm": round(plan.NEW_TABLE_MAX_TABLE_OVERLAP * PPM),
        "paragraph_inside_share_ppm": round(PARAGRAPH_INSIDE_SHARE * PPM),
        "text_recall_min_ppm": round(TEXT_RECALL_MIN * PPM),
        "text_precision_min_ppm": round(TEXT_PRECISION_MIN * PPM),
        "picture_same_iou_ppm": round(PICTURE_SAME_IOU * PPM),
        "picture_pair_min_iou_ppm": round(PICTURE_PAIR_MIN_IOU * PPM),
        "story_band_share_ppm": round(STORY_BAND_SHARE * PPM),
        "raster_dpi": RASTER_DPI,
        "new_table_defaults": NEW_TABLE_DEFAULTS,
        "refusals": list(REFUSALS),
        "picture_refusals": list(PICTURE_REFUSALS),
        "story_refusals": list(STORY_REFUSALS),
        "rules": list(RULES),
    }


class _Refused(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# --- boxes ---------------------------------------------------------------------------


def _union(boxes: Sequence[BboxPpm]) -> BboxPpm:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _area(b: BboxPpm) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a: BboxPpm, b: BboxPpm) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def node_boxes(
    page: sealed.PageDecodeResult, parser_ids: Mapping[str, str]
) -> dict[str, BboxPpm]:
    """parser id -> box of the node in ppm of the page: its own region (status `region`, the union
    when it has several); a node without one, or an abstained one, has no entry."""
    out: dict[str, BboxPpm] = {}
    for prediction in page.region_predictions:
        if prediction.alignment_status != "region" or not prediction.regions:
            continue
        parser_id = parser_ids.get(prediction.local_node_id)
        if parser_id is not None:
            out[parser_id] = _union([r.bbox_ppm for r in prediction.regions])
    return out


def table_boxes_by_id(
    hypothesis: hy.PageHypothesis, boxes: Mapping[str, BboxPpm]
) -> dict[str, BboxPpm]:
    """parser id of every table of the tree -> the union of its own box and those of its
    descendants. The chain takes it BEFORE `table-reader-replace.v0` swaps a table's rows for new
    ones without boxes, and gives it back as `boxes[table id]`, so `picture_refused_in_table`
    still sees the table the reader replaced."""
    found: dict[str, BboxPpm] = {}
    for root in (*hypothesis.sections, *hypothesis.notes):
        for node in _preorder(root):
            if node.node_type == "table":
                box = _subtree_box(node, boxes)
                if box is not None:
                    found[node.local_id] = box
    return found


def _subtree_box(node: hy.PageNode, boxes: Mapping[str, BboxPpm]) -> BboxPpm | None:
    found: list[BboxPpm] = []

    def walk(n: hy.PageNode) -> None:
        box = boxes.get(n.local_id)
        if box is not None and _area(box) > 0:
            found.append(box)
        for child in n.children:
            walk(child)

    walk(node)
    return _union(found) if found else None


def _foreign(block: hy.PageNode, boxes: Mapping[str, BboxPpm], crop: BboxPpm) -> bool:
    """A block that is not a body paragraph (list, table, text frame, story, note, ...) holds
    more than `PARAGRAPH_INSIDE_SHARE` in the crop: as a whole, or in any paragraph beneath it
    (replacing the body paragraphs next to it would duplicate that text in Word)."""
    if _share(_subtree_box(block, boxes), crop) > PARAGRAPH_INSIDE_SHARE:
        return True
    return any(
        n.node_type == "paragraph" and _share(_subtree_box(n, boxes), crop) > PARAGRAPH_INSIDE_SHARE
        for n in _preorder(block)
    )


def _contiguous_run(
    children: Sequence[hy.PageNode], inside: Sequence[hy.PageNode], boxes: Mapping[str, BboxPpm]
) -> list[hy.PageNode]:
    """`inside` plus the empty, boxless body paragraphs between its first and last (MoE flattens a
    table with empty cells into paragraphs without text or region); any other block between them
    is `not_contiguous`: the table would reorder the text around it."""
    ids = {p.local_id for p in inside}
    positions = [i for i, c in enumerate(children) if c.local_id in ids]
    run = list(children[positions[0] : positions[-1] + 1])
    for node in run:
        if node.local_id in ids:
            continue
        if (
            node.node_type != "paragraph"
            or _text_of([node]).strip()
            or _subtree_box(node, boxes) is not None
        ):
            raise _Refused("not_contiguous")
    return run


def _text_of(paragraphs: Sequence[hy.PageNode]) -> str:
    return "".join(
        n.text or "" for p in paragraphs for n in _preorder(p) if n.node_type == "run"
    )


def _share(box: BboxPpm | None, crop: BboxPpm) -> float:
    if box is None:
        return 0.0
    area = _area(box)
    return _inter(box, crop) / area if area else 0.0


def _histogram_key(share: float) -> str:
    if share < 0.1:
        return "lt10"
    if share < 0.5:
        return "10_50"
    if share < 0.9:
        return "50_90"
    return "ge90"


# --- the tree ------------------------------------------------------------------------


def _preorder(node: hy.PageNode):
    yield node
    for child in node.children:
        yield from _preorder(child)


def _first_table(sections: Sequence[hy.PageNode]) -> hy.PageNode | None:
    for section in sections:
        for node in _preorder(section):
            if node.node_type == "table":
                return node
    return None


def _style_from_page_table(sections: Sequence[hy.PageNode]) -> dict[str, dict[str, Any]] | None:
    table = _first_table(sections)
    if table is None:
        return None
    row = next((c for c in table.children if c.node_type == "row"), None)
    cell = next((c for c in row.children if c.node_type == "cell"), None) if row else None
    if row is None or cell is None:
        return None
    return {"table": dict(table.typed), "row": dict(row.typed), "cell": dict(cell.typed)}


def _style_default() -> dict[str, dict[str, Any]]:
    return {kind: dict(typed) for kind, typed in NEW_TABLE_DEFAULTS.items()}


def _crop_ppm(reading: TableReading, expert: ExpertPage) -> BboxPpm:
    assert reading.crop is not None
    x1, y1, x2, y2 = reading.crop.box_px
    w, h = expert.width_px, expert.height_px
    return (
        round(x1 * PPM / w),
        round(y1 * PPM / h),
        round(x2 * PPM / w),
        round(y2 * PPM / h),
    )


def _mpt(pixels: int) -> int:
    return pixels * MPT_PER_INCH // RASTER_DPI


def _helper_table(
    table_id: str,
    paragraphs: tuple[hy.PageNode, ...],
    style: Mapping[str, Mapping[str, Any]],
    *,
    width_mpt: int,
    indent_mpt: int,
) -> hy.PageNode:
    table_typed = {k: v for k, v in style["table"].items() if not k.startswith("/columns")}
    table_typed.pop("/layout/width/value_ppm", None)
    table_typed.update(
        {
            "/layout/width/mode": "absolute",
            "/layout/width/value_mpt": width_mpt,
            "/layout/indent_mpt": indent_mpt,
            "/layout/autofit": False,
            "/columns/0/width_mpt": width_mpt,
            "/columns": 1,
        }
    )
    cell_typed = dict(style["cell"])
    cell_typed.update(
        {"/layout/width_mpt": width_mpt, "/grid_column": 0, "/col_span": 1, "/row_span": 1}
    )
    row_id = f"{table_id}.r0"
    cell = hy.PageNode(f"{row_id}.c0", "cell", paragraphs, None, cell_typed)
    row = hy.PageNode(row_id, "row", (cell,), None, dict(style["row"]))
    return hy.PageNode(table_id, "table", (row,), None, table_typed)


# --- the policy ------------------------------------------------------------------------


def apply(
    hypothesis: hy.PageHypothesis,
    merge: MergeInput,
    *,
    boxes: Mapping[str, BboxPpm],
    raster: bytes | None,
) -> MergeResult:
    """`hypothesis` with every missed table, picture and (rule 6) story inserted, and the counts.
    The same object when nothing changed. `removed` holds the parser ids of the nodes that left
    the tree: the caller drops their region predictions (before `_recover_resources`)."""
    counts: Counter[str] = Counter()
    expert = merge.expert
    if expert.error is not None:
        counts[COUNT_PREFIX + "expert_error"] += 1
        return MergeResult(hypothesis, counts, frozenset(), {}, {})
    seen = len(expert.of("table"))
    counts[COUNT_PREFIX + "tables_seen"] += seen
    if merge.table_crops_failed:
        if seen:
            counts[COUNT_PREFIX + "table_crop_failed"] += seen
    else:
        skipped = seen - merge.tables_assigned - len(merge.new_table_readings)
        if skipped > 0:
            counts[COUNT_PREFIX + "table_skipped_overlap"] += skipped
    dpi_ok = raster is not None and rim.verify_raster_dpi(rim.read_raster_dpi(raster))
    removed: set[str] = set()
    current = hypothesis
    new_table_boxes: dict[str, BboxPpm] = {}
    for reading in merge.new_table_readings:
        try:
            current, gone, local = _insert_one(current, reading, expert, boxes, dpi_ok, counts)
        except _Refused as refusal:
            counts[COUNT_PREFIX + "table_new_refused_" + refusal.reason] += 1
            continue
        removed |= gone
        counts.update(local)
        new_table_boxes[reading.local_node_id] = _crop_ppm(reading, expert)
    region_edits: dict[str, BboxPpm] = {}
    new_images: dict[str, RecoveredResource] = {}
    pictures = expert.of("picture")
    if pictures and not dpi_ok:
        counts[COUNT_PREFIX + "picture_no_verified_raster"] += 1
    elif dpi_ok:
        assert raster is not None
        current = _apply_pictures(
            current, merge, boxes, raster, counts, region_edits, new_images
        )
    for label in _STORY_NODE_OF_CLASS:  # header first, then footer, whatever the tuple's order
        if label in merge.story_classes:
            current = _fill_story(current, label, expert, boxes, counts)
    new_image_boxes = {
        image_id: _expert_box_ppm(box.box_px, expert)
        for k, box in enumerate(pictures)
        if (image_id := f"{PICTURE_ID_PREFIX}{k}") in new_images
    }
    return MergeResult(
        current,
        Counter({k: v for k, v in counts.items() if v}),
        frozenset(removed),
        region_edits,
        new_images,
        new_image_boxes,
        new_table_boxes,
    )


def _insert_one(
    hypothesis: hy.PageHypothesis,
    reading: TableReading,
    expert: ExpertPage,
    boxes: Mapping[str, BboxPpm],
    dpi_ok: bool,
    counts: Counter[str],
) -> tuple[hy.PageHypothesis, set[str], Counter[str]]:
    # the first four refusals are those of `table-reader-replace.v0`, named the same
    if reading.error is not None:
        raise _Refused("read_error")
    if reading.hit_limit:
        raise _Refused("hit_limit")
    if reading.crop is None:
        raise _Refused("no_crop")
    if not reading.html or not reading.html.strip():
        raise _Refused("no_reading")
    crop = _crop_ppm(reading, expert)

    inside_by_section: dict[int, list[hy.PageNode]] = {}
    foreign = False
    for index, section in enumerate(hypothesis.sections):
        for block in section.children:
            share = _share(_subtree_box(block, boxes), crop)
            if block.node_type == "paragraph":
                if share > 0:
                    counts[COUNT_PREFIX + "paragraph_share_" + _histogram_key(share)] += 1
                if share > PARAGRAPH_INSIDE_SHARE:
                    inside_by_section.setdefault(index, []).append(block)
            elif _foreign(block, boxes, crop):
                foreign = True
    for note in hypothesis.notes:
        if _foreign(note, boxes, crop):
            foreign = True
    if foreign or len(inside_by_section) > 1:
        raise _Refused("foreign_content")
    inside = next(iter(inside_by_section.values()), [])
    if inside:
        inside = _contiguous_run(
            hypothesis.sections[next(iter(inside_by_section))].children, inside, boxes
        )
    inside_ids = {p.local_id for p in inside}

    if _reader_text(reading.html).strip() and not _text_of(inside).strip():
        raise _Refused("text_extra")
    if not dpi_ok:
        raise _Refused("no_width")

    section_index, nearest = _target_section(hypothesis, inside_by_section, boxes, crop)
    if not inside and nearest is None:
        raise _Refused("no_style")
    section = hypothesis.sections[section_index]

    table_id = reading.local_node_id
    style = _style_from_page_table(hypothesis.sections) or _style_default()
    margin = section.typed.get("/margins/left_mpt")
    margin = margin if isinstance(margin, int) and not isinstance(margin, bool) else 0
    width = _mpt(reading.crop.box_px[2] - reading.crop.box_px[0])
    indent = max(0, _mpt(reading.crop.box_px[0]) - margin)
    if inside:
        paragraphs = tuple(inside)
    else:
        assert nearest is not None
        paragraphs = (
            hy.PageNode(f"{table_id}.r0.c0.p0", "paragraph", (), None, dict(nearest.typed)),
        )
    helper = _helper_table(table_id, paragraphs, style, width_mpt=width, indent_mpt=indent)

    children: list[hy.PageNode] = []
    placed = False
    if inside:
        for child in section.children:
            if child.local_id == inside[0].local_id:
                children.append(helper)
                placed = True
            elif child.local_id not in inside_ids:
                children.append(child)
    else:
        for child in section.children:
            box = _subtree_box(child, boxes)
            if (
                not placed
                and child.node_type not in _STORY_TYPES
                and box is not None
                and box[1] > crop[1]
            ):
                children.append(helper)
                placed = True
            children.append(child)
        if not placed:
            children.append(helper)
    candidate = dataclasses.replace(
        hypothesis,
        sections=tuple(
            dataclasses.replace(s, children=tuple(children)) if i == section_index else s
            for i, s in enumerate(hypothesis.sections)
        ),
    )

    trr_removed: set[str] = set()
    merged, trr_counts = trr.apply(candidate, [reading], {table_id: table_id}, trr_removed)
    for key in trr_counts:
        if key.startswith(trr.COUNT_PREFIX + "refused_"):
            raise _Refused(key.removeprefix(trr.COUNT_PREFIX + "refused_"))
    local: Counter[str] = Counter()
    for key, value in trr_counts.items():
        suffix = key.removeprefix(trr.COUNT_PREFIX)
        if suffix == "replaced":
            local[COUNT_PREFIX + "table_new_inserted"] += value
        else:
            local[COUNT_PREFIX + suffix] += value
    local[COUNT_PREFIX + "paragraphs_replaced"] += len(inside)
    # `trr_removed`: the helper's old descendants, i.e. `inside` and everything below it
    return merged, trr_removed, local


def _reader_text(html: str) -> str:
    """The text of the reader's grid (cells of a row joined by tab, rows by newline)."""
    return grid_text(parse_html(html) or ())


def _target_section(
    hypothesis: hy.PageHypothesis,
    inside_by_section: Mapping[int, list[hy.PageNode]],
    boxes: Mapping[str, BboxPpm],
    crop: BboxPpm,
) -> tuple[int, hy.PageNode | None]:
    """The section the helper goes into, and (for an empty `inside`) the body paragraph whose
    `typed` it takes: the nearest one to the crop (vertical gap, 0 when they overlap), a paragraph
    without a box only when no paragraph has one."""
    if inside_by_section:
        return next(iter(inside_by_section)), None
    best: tuple[int, int, hy.PageNode] | None = None
    first: tuple[int, hy.PageNode] | None = None
    for index, section in enumerate(hypothesis.sections):
        for block in section.children:
            if block.node_type != "paragraph":
                continue
            if first is None:
                first = (index, block)
            box = _subtree_box(block, boxes)
            if box is None:
                continue
            gap = max(0, box[1] - crop[3], crop[1] - box[3])
            if best is None or gap < best[0]:
                best = (gap, index, block)
    if best is not None:
        return best[1], best[2]
    if first is not None:
        return first
    return 0, None


# --- rule 2: pictures ------------------------------------------------------------------


def _iou(a: BboxPpm, b: BboxPpm) -> float:
    inter = _inter(a, b)
    union = _area(a) + _area(b) - inter
    return inter / union if union else 0.0


def _expert_box_ppm(box_px: tuple[int, int, int, int], expert: ExpertPage) -> BboxPpm | None:
    """The expert's box in ppm of the page, clamped to it; `None` when nothing is left of it."""
    w, h = expert.width_px, expert.height_px
    x1, y1, x2, y2 = (
        min(PPM, max(0, round(v * PPM / d)))
        for v, d in zip(box_px, (w, h, w, h), strict=True)
    )
    return (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None


def _picture_crop(
    raster: bytes, node_id: str, node_type: str, box: BboxPpm | None, score_ppm: int
) -> RecoveredResource | None:
    """The pixels under `box`, or `None` when `exact_crop` does not resolve."""
    if box is None:
        return None
    region = Region(0, box, "complete", score_ppm)
    prediction = RegionHypothesis(node_id, node_type, "region", (region,), score_ppm)
    resource = exact_crop(raster, prediction)
    return resource if resource.status == "resolved" else None


def _moe_images(
    hypothesis: hy.PageHypothesis, boxes: Mapping[str, BboxPpm]
) -> list[tuple[hy.PageNode, BboxPpm]]:
    return [
        (n, boxes[n.local_id])
        for root in (*hypothesis.sections, *hypothesis.notes)
        for n in _preorder(root)
        if n.node_type in _IMAGE_TYPES and n.local_id in boxes and _area(boxes[n.local_id]) > 0
    ]


def _table_boxes(
    hypothesis: hy.PageHypothesis, merge: MergeInput, boxes: Mapping[str, BboxPpm]
) -> list[BboxPpm]:
    """Boxes of the tables of the tree. A table rule 3 inserted holds no box of its own (its
    paragraphs went), so its box is the crop its reading came from."""
    crops = {
        r.local_node_id: _crop_ppm(r, merge.expert)
        for r in merge.new_table_readings
        if r.crop is not None
    }
    found: list[BboxPpm] = []
    for root in (*hypothesis.sections, *hypothesis.notes):
        for node in _preorder(root):
            if node.node_type != "table":
                continue
            box = crops.get(node.local_id) or _subtree_box(node, boxes)
            if box is not None:
                found.append(box)
    return found


def _centre_inside(box: BboxPpm, container: BboxPpm) -> bool:
    cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
    return container[0] <= cx < container[2] and container[1] <= cy < container[3]


def _apply_pictures(
    hypothesis: hy.PageHypothesis,
    merge: MergeInput,
    boxes: Mapping[str, BboxPpm],
    raster: bytes,
    counts: Counter[str],
    region_edits: dict[str, BboxPpm],
    new_images: dict[str, RecoveredResource],
) -> hy.PageHypothesis:
    expert = merge.expert
    scored = [
        (_expert_box_ppm(b.box_px, expert), b.score_ppm) for b in expert.of("picture")
    ]
    moe = _moe_images(hypothesis, boxes)
    candidates = sorted(
        (
            (-iou, m, e)
            for m, (node, box) in enumerate(moe)
            for e, (ppm, _) in enumerate(scored)
            if ppm is not None and (iou := _iou(box, ppm)) >= PICTURE_PAIR_MIN_IOU
        ),
    )
    moe_taken: set[int] = set()
    expert_taken: set[int] = set()
    for negative_iou, m, e in candidates:
        if m in moe_taken or e in expert_taken:
            continue
        moe_taken.add(m)
        expert_taken.add(e)
        node, _ = moe[m]
        ppm, score = scored[e]
        if -negative_iou >= PICTURE_SAME_IOU:
            counts[COUNT_PREFIX + "picture_agrees"] += 1
        elif _picture_crop(raster, node.local_id, node.node_type, ppm, score) is None:
            counts[COUNT_PREFIX + "picture_refused_crop"] += 1
        else:
            assert ppm is not None
            region_edits[node.local_id] = ppm
            counts[COUNT_PREFIX + "picture_region_replaced"] += 1
    counts[COUNT_PREFIX + "picture_moe_only"] += len(moe) - len(moe_taken)

    tables = _table_boxes(hypothesis, merge, boxes)
    occupied = [box for _, box in moe]  # MoE images, then every picture inserted below
    current = hypothesis
    for k, (ppm, score) in enumerate(scored):
        if k in expert_taken:
            continue
        try:
            current = _insert_picture(
                current, k, ppm, score, raster, tables, occupied, boxes, new_images
            )
        except _Refused as refusal:
            counts[COUNT_PREFIX + "picture_refused_" + refusal.reason] += 1
            continue
        assert ppm is not None
        occupied.append(ppm)
        counts[COUNT_PREFIX + "picture_new_inserted"] += 1
    return current


def _insert_picture(
    hypothesis: hy.PageHypothesis,
    k: int,
    ppm: BboxPpm | None,
    score: int,
    raster: bytes,
    tables: Sequence[BboxPpm],
    occupied: Sequence[BboxPpm],
    boxes: Mapping[str, BboxPpm],
    new_images: dict[str, RecoveredResource],
) -> hy.PageHypothesis:
    """`hypothesis` with the picture inserted; `new_images` gets its pixels only on success."""
    if ppm is not None and any(_iou(ppm, box) >= PICTURE_PAIR_MIN_IOU for box in occupied):
        raise _Refused("same_image")
    if ppm is not None and any(_centre_inside(ppm, table) for table in tables):
        raise _Refused("in_table")
    image_id = f"{PICTURE_ID_PREFIX}{k}"
    resource = _picture_crop(raster, image_id, "inline_image", ppm, score)
    if resource is None:
        raise _Refused("crop")
    assert ppm is not None and resource.pixel_width and resource.pixel_height
    if not hypothesis.sections:
        raise _Refused("no_style")

    target: tuple[int, int] | None = None
    for si, section in enumerate(hypothesis.sections):
        for ci, child in enumerate(section.children):
            box = _subtree_box(child, boxes)
            if child.node_type not in _STORY_TYPES and box is not None and box[1] > ppm[1]:
                target = (si, ci)
                break
        if target is not None:
            break
    if target is None:
        last = len(hypothesis.sections) - 1
        children = hypothesis.sections[last].children
        end = len(children)
        while end > 0 and children[end - 1].node_type in _STORY_TYPES:
            end -= 1  # the stories that close the section stay last
        target = (last, end)
    section_index, position = target
    section = hypothesis.sections[section_index]
    before = [c for c in section.children[:position] if c.node_type == "paragraph"]
    after = [c for c in section.children[position:] if c.node_type == "paragraph"]
    model = before[-1] if before else (after[0] if after else None)
    if model is None:
        raise _Refused("no_style")

    image = hy.PageNode(
        image_id,
        "inline_image",
        (),
        None,
        {
            "/alt_text": None,
            "/crop/left_ppm": 0,
            "/crop/top_ppm": 0,
            "/crop/right_ppm": 0,
            "/crop/bottom_ppm": 0,
            "/rotation_mdeg": 0,
            "/size/width_mpt": _mpt(resource.pixel_width),
            "/size/height_mpt": _mpt(resource.pixel_height),
        },
    )
    paragraph = hy.PageNode(
        f"{image_id}.p",
        "paragraph",
        (image,),
        None,
        {**model.typed, "/layout/pagination/page_break_before": False},
    )
    children = (*section.children[:position], paragraph, *section.children[position:])
    new_images[image_id] = resource
    return dataclasses.replace(
        hypothesis,
        sections=tuple(
            dataclasses.replace(s, children=children) if i == section_index else s
            for i, s in enumerate(hypothesis.sections)
        ),
    )


# --- rule 6: header and footer ----------------------------------------------------------


def insert_story(children: Sequence[hy.PageNode], story: hy.PageNode) -> tuple[hy.PageNode, ...]:
    """`children` with `story` in canonical order (headers, footers, body): a header goes first,
    a footer after the stories that lead `children`."""
    position = 0
    if story.node_type != "header":
        while position < len(children) and children[position].node_type in _STORY_TYPES:
            position += 1
    return (*children[:position], story, *children[position:])


def _fill_story(
    hypothesis: hy.PageHypothesis,
    label: str,
    expert: ExpertPage,
    boxes: Mapping[str, BboxPpm],
    counts: Counter[str],
) -> hy.PageHypothesis:
    """`hypothesis` with the start (header) or end (footer) of the body moved into a new story;
    the same object when nothing moves. Never changes a story the tree already has."""
    node_type = _STORY_NODE_OF_CLASS[label]
    header = node_type == "header"
    expert_boxes = expert.of(label)
    if not expert_boxes or not hypothesis.sections:
        return hypothesis
    if any(n.node_type == node_type for s in hypothesis.sections for n in _preorder(s)):
        counts[f"{COUNT_PREFIX}story_kept_moe_{node_type}"] += 1
        return hypothesis

    band = round(STORY_BAND_SHARE * PPM)
    usable: list[BboxPpm] = []
    for expert_box in expert_boxes:
        ppm = _expert_box_ppm(expert_box.box_px, expert)
        if ppm is not None and (ppm[3] <= band if header else ppm[1] >= PPM - band):
            usable.append(ppm)
        else:
            counts[f"{COUNT_PREFIX}story_refused_outside_band_{node_type}"] += 1
    if not usable:
        return hypothesis

    section_index = 0 if header else len(hypothesis.sections) - 1
    section = hypothesis.sections[section_index]
    body = [c for c in section.children if c.node_type not in _STORY_TYPES]
    run: list[hy.PageNode] = []
    for block in body if header else reversed(body):
        if block.node_type != "paragraph" or not any(
            _share(_subtree_box(block, boxes), box) > PARAGRAPH_INSIDE_SHARE for box in usable
        ):
            break  # the first block that is not a candidate ends the run
        run.append(block)
    if not run:
        counts[f"{COUNT_PREFIX}story_refused_no_paragraph_{node_type}"] += 1
        return hypothesis
    if len(run) == len(body):
        counts[f"{COUNT_PREFIX}story_refused_whole_body_{node_type}"] += 1
        return hypothesis

    moved = run if header else run[::-1]
    moved_ids = {p.local_id for p in moved}
    rest = [c for c in section.children if c.local_id not in moved_ids]
    story = hy.PageNode(
        f"{STORY_ID_PREFIX}{node_type}", node_type, tuple(moved), None, {"/kind": "default"}
    )
    children = insert_story(rest, story)
    counts[f"{COUNT_PREFIX}story_created_{node_type}"] += 1
    counts[f"{COUNT_PREFIX}story_paragraphs_moved_{node_type}"] += len(moved)
    return dataclasses.replace(
        hypothesis,
        sections=tuple(
            dataclasses.replace(s, children=children) if i == section_index else s
            for i, s in enumerate(hypothesis.sections)
        ),
    )
