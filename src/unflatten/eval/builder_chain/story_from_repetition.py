"""Opt-in chain policy `story-from-repetition.v0` (RATIFIED, DEC-100;
`docs/rfc/RFC004-ERRATA-021.md`), multi-page only, after
`oversized-story-to-body.v0`.

A body block at the page edge goes into the header (footer) when the document
repeats it. Per parsed page and side, the blocks are walked from that edge
(header: box top ascending; footer: box bottom descending), only visible ones,
at most `MAX_BLOCKS`, only inside the outer `EDGE_BAND_PPM` of the page; the
first block that does not qualify ends the walk.

* Rule A walks the body blocks: a block qualifies when it is the same block
  (`story_blocks.same_block`) as one in a same-kind story of another parsed
  page.
* Rule B needs at least `RULE_B_MIN_PAGES` pages, all parsed, and walks the
  blocks of every container: a block qualifies when each other page has the
  same block (`exact=True`) among its own blocks of that walk; on the footer
  side a block with a picture never qualifies.

A match of either rule also needs the same runs of digits in both texts: the
assembler keeps one page's text for headers that differ only in digits. A block
with a picture matches only a block with one, neither of them with text (equal
text can outweigh a different small logo), and only when the two pages look the
same there (`story_blocks.same_picture`): the assembler ignores pixels.

A block in both edge bands (a full-page scan or picture) never moves: it
qualifies under neither rule, ends the walk that reaches it and is never the
match of another block (no rule A anchor, no rule B "same block" of another
page). So no block can be taken for both sides. A block holding a `note_ref`
never qualifies either (a move would re-bind notes).
Both rules read the pages as they came in; the header side is applied first. A
move that would leave a section without a visible body block is refused for that
side of that page.

Moved blocks go into the page's first story of that kind, each before the first
child there that starts lower, else at its end; with no such story a new one is
made in the first (header) or last (footer) section. Nodes are moved as they
are: ids, text and typed values stay. A page with no edit is returned as the
same object. The fallback counters (`story_blocks`) are reported by `run.py`
when it gives the result without the rules instead.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from unflatten.assembly import hypothesis as hy
from unflatten.eval.builder_chain import layout_expert_merge as lem
from unflatten.eval.builder_chain import story_blocks as sb
from unflatten.model import exact_text as et

POLICY_ID = "story-from-repetition.v0"
POLICY_STATUS = "RATIFIED"
ERRATUM = "docs/rfc/RFC004-ERRATA-021.md"
COUNT_PREFIX = "story_repetition:"

EDGE_BAND_PPM = 250_000  # header: box top below it; footer: box bottom above PPM minus it
MAX_BLOCKS = 10  # per page and side
RULE_B_MIN_PAGES = 3
STORY_ID_PREFIX = "sr."

RULES = (
    "visible_blocks_walked_from_the_edge_within_the_band_first_miss_ends.v0",
    "body_block_same_as_one_in_a_same_kind_story_of_another_page.v0",
    "block_exactly_on_every_page_footer_without_picture_not_flagged_for_both_sides.v0",
    "block_in_both_edge_bands_never_moves_nor_matches.v0",
    "match_needs_the_same_runs_of_digits.v0",
    "match_with_a_picture_needs_the_same_looking_pictures.v0",
    "picture_on_one_side_only_is_no_match.v0",
    "block_with_text_and_a_picture_never_matches.v0",
    "block_with_note_ref_ends_the_walk.v0",
    "header_before_footer_no_section_left_without_a_visible_body_block.v0",
    "first_story_of_the_kind_merged_by_box_top_else_new_default_story.v0",
)


def policy_record() -> dict[str, Any]:
    """The literal policy (no floats: canonical JSON has none)."""
    return {
        "policy_id": POLICY_ID,
        "status": POLICY_STATUS,
        "erratum": ERRATUM,
        "edge_band_ppm": EDGE_BAND_PPM,
        "max_blocks": MAX_BLOCKS,
        "rule_b_min_pages": RULE_B_MIN_PAGES,
        "same_block": sb.constants_record(),
        "rules": list(RULES),
    }


def _from_edge(blocks: Sequence[sb.Block], side: str) -> list[sb.Block]:
    """The visible `blocks`, nearest to the `side` edge first (ties keep tree order)."""
    return sorted(
        (b for b in blocks if b.visible),
        key=lambda b: b.box[1] if side == "header" else -b.box[3],
    )


def _in_band(block: sb.Block, side: str) -> bool:
    if side == "header":
        return block.box[1] < EDGE_BAND_PPM
    return block.box[3] > lem.PPM - EDGE_BAND_PPM


def _full_height(block: sb.Block) -> bool:
    return _in_band(block, "header") and _in_band(block, "footer")


def _matches(
    block: sb.Block,
    source: sb.PageSource,
    other: sb.Block,
    other_source: sb.PageSource,
    side: str,
    *,
    exact: bool = False,
) -> bool:
    """`story_blocks.same_block`, no number differs, and either neither block holds a picture or
    both do, neither has text and they look the same."""
    if not sb.same_block(block, other, side, exact=exact):
        return False
    if sb.digit_runs(block.node) != sb.digit_runs(other.node):
        return False
    if block.image != other.image:
        return False  # the picture would be lost, or appear where the page has none
    if not block.image:
        return True  # no raster is read for text alone
    if block.text or other.text:
        return False  # equal text can hide a different small picture
    return sb.same_picture(block, source, other, other_source)


def _anchored(
    blocks: Sequence[sb.Block],
    source: sb.PageSource,
    anchors: Sequence[tuple[sb.Block, sb.PageSource]],
    side: str,
) -> tuple[set[str], str | None]:
    """Rule A on one page: the ids it takes, and the counted reason that stopped the walk
    (`full_height`, `note_ref`, or None)."""
    taken: set[str] = set()
    for block in _from_edge([b for b in blocks if b.container == "body"], side)[:MAX_BLOCKS]:
        if not _in_band(block, side):
            break
        if _full_height(block):
            return taken, "full_height"
        if not any(_matches(block, source, a, its, side) for a, its in anchors):
            break
        if block.note_ref:
            return taken, "note_ref"
        taken.add(block.node.local_id)
    return taken, None


def _repeated(
    walks: Sequence[Sequence[sb.Block]],
    sources: Sequence[sb.PageSource],
    index: int,
    side: str,
) -> tuple[set[str], str | None]:
    """Rule B on page `index`: the ids flagged for `side` (any container), and the counted
    reason that stopped the walk. `walks` = every page's edge blocks of that side."""
    flagged: set[str] = set()
    others = [
        ([b for b in walk if not _full_height(b)], sources[other])
        for other, walk in enumerate(walks)
        if other != index
    ]
    for block in walks[index]:
        if _full_height(block):
            return flagged, "full_height"
        if not all(
            any(_matches(block, sources[index], o, its, side, exact=True) for o in walk)
            for walk, its in others
        ):
            break
        if side == "footer" and block.image:
            break
        if block.note_ref:
            return flagged, "note_ref"
        flagged.add(block.node.local_id)
    return flagged, None


def _merged(
    children: Sequence[hy.PageNode],
    moved: Sequence[hy.PageNode],
    boxes: Mapping[str, lem.BboxPpm],
) -> tuple[hy.PageNode, ...]:
    """`children` with `moved` put in by box top; each list keeps its own order."""
    out = list(children)
    at = 0
    for node in moved:
        top = lem._subtree_box(node, boxes)[1]
        while at < len(out):
            box = lem._subtree_box(out[at], boxes)
            if box is not None and box[1] > top:
                break
            at += 1
        out.insert(at, node)
        at += 1
    return tuple(out)


def _move(
    hypothesis: hy.PageHypothesis,
    side: str,
    ids: set[str],
    boxes: Mapping[str, lem.BboxPpm],
    visible: set[str],
) -> tuple[hy.PageHypothesis, list[hy.PageNode], bool] | None:
    """`hypothesis` with the body blocks `ids` in its `side` story, those blocks in body order,
    and whether the story is new. None when a section would be left without a body block of
    `visible`."""
    moved: list[hy.PageNode] = []
    kept: list[list[hy.PageNode]] = []
    for section in hypothesis.sections:
        stays = [c for c in section.children if c.local_id not in ids]
        gone = [c for c in section.children if c.local_id in ids]
        if gone and not any(c.local_id in visible for c in stays):
            return None
        moved.extend(gone)
        kept.append(stays)

    target = next(
        (
            (i, j)
            for i, children in enumerate(kept)
            for j, child in enumerate(children)
            if child.node_type == side
        ),
        None,
    )
    if target is None:
        story = hy.PageNode(
            f"{STORY_ID_PREFIX}{side}", side, tuple(moved), None, {"/kind": "default"}
        )
        at = 0 if side == "header" else len(kept) - 1
        kept[at] = list(lem.insert_story(kept[at], story))
    else:
        i, j = target
        story = kept[i][j]
        kept[i][j] = dataclasses.replace(story, children=_merged(story.children, moved, boxes))
    sections = tuple(
        dataclasses.replace(section, children=tuple(children))
        for section, children in zip(hypothesis.sections, kept, strict=True)
    )
    return dataclasses.replace(hypothesis, sections=sections), moved, target is None


def apply(
    hypotheses: Sequence[hy.PageHypothesis],
    sources: Sequence[sb.PageSource | None],  # None = page did not parse: never read, never edited
    *,
    tokenizer: et.QwenTokenizerLike,
) -> tuple[tuple[hy.PageHypothesis, ...], Counter[str]]:
    """`hypotheses` with repeated edge blocks moved into headers and footers, and the counts.
    With fewer than two parsed pages: unchanged, no counts."""
    pages = [
        () if source is None else sb.page_blocks(hypothesis, source, tokenizer=tokenizer)
        for hypothesis, source in zip(hypotheses, sources, strict=True)
    ]
    counts: Counter[str] = Counter()
    out = list(hypotheses)
    parsed = [index for index, source in enumerate(sources) if source is not None]
    if len(parsed) < 2:
        return tuple(out), counts

    every_page = len(parsed) == len(pages) >= RULE_B_MIN_PAGES
    repeated: dict[str, list[tuple[set[str], str | None]]] = {}
    for side in sb.SIDES:
        walks = [
            _from_edge([b for b in page if b.visible and _in_band(b, side)], side)[:MAX_BLOCKS]
            for page in pages
        ]
        repeated[side] = [
            _repeated(walks, sources, index, side) if every_page else (set(), None)
            for index in range(len(pages))
        ]

    for index in parsed:
        blocks, source = pages[index], sources[index]
        body = {b.node.local_id for b in blocks if b.container == "body"}
        visible = {b.node.local_id for b in blocks if b.container == "body" and b.visible}
        edited = False
        for side in sb.SIDES:
            anchors = [
                (b, sources[number])
                for number, page in enumerate(pages)
                if number != index
                for b in page
                if b.container == side and b.visible and not _full_height(b)
            ]
            by_a, stopped_a = _anchored(blocks, source, anchors, side)
            flagged, stopped_b = repeated[side][index]
            by_b = flagged & body
            for reason in {stopped_a, stopped_b} - {None}:
                counts[f"{COUNT_PREFIX}stopped_{reason}_{side}"] += 1
            ids = by_a | by_b
            if not ids:
                continue
            result = _move(out[index], side, ids, source.boxes, visible)
            if result is None:
                counts[f"{COUNT_PREFIX}refused_whole_body_{side}"] += 1
                continue
            out[index], moved, created = result
            edited = True
            outcome = "story_created" if created else "story_extended"
            counts[f"{COUNT_PREFIX}{outcome}_{side}"] += 1
            counts[f"{COUNT_PREFIX}moved_a_{side}"] += len(ids & by_a)
            counts[f"{COUNT_PREFIX}moved_b_{side}"] += len(ids - by_a)
            counts[f"{COUNT_PREFIX}moved_with_page_break_before"] += sum(
                sb.breaks_before(n) for n in moved
            )
        if edited:
            counts[f"{COUNT_PREFIX}pages_edited"] += 1
    return tuple(out), +counts  # unary plus drops the zero counts
