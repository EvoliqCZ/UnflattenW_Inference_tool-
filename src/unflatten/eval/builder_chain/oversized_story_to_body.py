"""Opt-in chain policy `oversized-story-to-body.v0` (RATIFIED, DEC-100;
`docs/rfc/RFC004-ERRATA-021.md`).

The model sometimes writes most of a page into its header or footer. All
stories of one kind on a page move back into the body when together they hold

1. more than `MIN_TOKENS` text tokens,
2. at least `MIN_PAGE_SHARE_PCT` % of the page's text tokens, and
3. less than `MAX_REPEATED_SHARE_PCT` % of those tokens in blocks that are the
   same block (`story_blocks.same_block`) as one in a same-kind story of
   another parsed page, read as the model wrote them.

A header's blocks go before the first body block of the first section, a
footer's after the last child of the last section; the emptied story nodes are
removed. Nodes are moved as they are: ids, text and typed values stay.

Each (parsed page, side) with a story yields exactly one outcome, checked in
this order: `kept_small_<side>`, `kept_minor_share_<side>`,
`kept_repeated_<side>`, `refused_note_ref_<side>` (a move would re-bind notes),
`moved_<side>`. A page without a source (it did not parse) is never read or
edited, and a page with no edit is returned as the same object. The fallback
counters (`story_blocks`) are reported by `run.py` when it gives the result
without the rules instead.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Sequence
from typing import Any

from unflatten.assembly import hypothesis as hy
from unflatten.eval.builder_chain import story_blocks as sb
from unflatten.model import exact_text as et

POLICY_ID = "oversized-story-to-body.v0"
POLICY_STATUS = "RATIFIED"
ERRATUM = "docs/rfc/RFC004-ERRATA-021.md"
COUNT_PREFIX = "oversized_story:"

MIN_TOKENS = 130  # moves only above
MIN_PAGE_SHARE_PCT = 50  # moves at or above
MAX_REPEATED_SHARE_PCT = 50  # moves only below

RULES = (
    "all_stories_of_a_kind_on_a_page_are_judged_together.v0",
    "more_than_min_tokens_then_min_page_share.v0",
    "story_text_repeated_on_another_page_keeps.v0",
    "story_with_note_ref_stays.v0",
    "header_before_first_body_block_footer_after_last_child.v0",
    "emptied_story_node_is_removed.v0",
)


def policy_record() -> dict[str, Any]:
    """The literal policy (no floats: canonical JSON has none)."""
    return {
        "policy_id": POLICY_ID,
        "status": POLICY_STATUS,
        "erratum": ERRATUM,
        "min_tokens": MIN_TOKENS,
        "min_page_share_pct": MIN_PAGE_SHARE_PCT,
        "max_repeated_share_pct": MAX_REPEATED_SHARE_PCT,
        "same_block": sb.constants_record(),
        "rules": list(RULES),
    }


def _repeated_tokens(
    story: Sequence[sb.Block], others: Sequence[sb.Block], side: str
) -> int:
    return sum(a.tokens for a in story if any(sb.same_block(a, b, side) for b in others))


def _decide(
    story: Sequence[sb.Block], page_tokens: int, others: Sequence[sb.Block], side: str
) -> str:
    tokens = sum(b.tokens for b in story)
    if tokens <= MIN_TOKENS:
        return "kept_small"
    if 100 * tokens < MIN_PAGE_SHARE_PCT * page_tokens:
        return "kept_minor_share"
    if 100 * _repeated_tokens(story, others, side) >= MAX_REPEATED_SHARE_PCT * tokens:
        return "kept_repeated"
    if any(b.note_ref for b in story):
        return "refused_note_ref"
    return "moved"


def _move(hypothesis: hy.PageHypothesis, side: str) -> tuple[hy.PageHypothesis, list[hy.PageNode]]:
    """`hypothesis` without its `side` stories, their children put into the body."""
    moved: list[hy.PageNode] = []
    kept: list[list[hy.PageNode]] = []
    for section in hypothesis.sections:
        kept.append([c for c in section.children if c.node_type != side])
        moved.extend(n for c in section.children if c.node_type == side for n in c.children)
    if side == "header":
        first = kept[0]
        at = next(
            (i for i, c in enumerate(first) if c.node_type not in sb.SIDES), len(first)
        )
        first[at:at] = moved
    else:
        kept[-1].extend(moved)
    sections = tuple(
        dataclasses.replace(section, children=tuple(children))
        for section, children in zip(hypothesis.sections, kept, strict=True)
    )
    return dataclasses.replace(hypothesis, sections=sections), moved


def apply(
    hypotheses: Sequence[hy.PageHypothesis],
    sources: Sequence[sb.PageSource | None],  # None = page did not parse: never read, never edited
    *,
    tokenizer: et.QwenTokenizerLike,
) -> tuple[tuple[hy.PageHypothesis, ...], Counter[str]]:
    """`hypotheses` with each oversized story moved into the body, and one count per outcome."""
    pages = [
        () if source is None else sb.page_blocks(hypothesis, source, tokenizer=tokenizer)
        for hypothesis, source in zip(hypotheses, sources, strict=True)
    ]
    counts: Counter[str] = Counter()
    out = list(hypotheses)
    for index, (blocks, source) in enumerate(zip(pages, sources, strict=True)):
        if source is None:
            continue
        page_tokens = sum(b.tokens for b in blocks)
        for side in sb.SIDES:
            # a story node without children has no block but still gets an outcome
            if not any(
                c.node_type == side for s in hypotheses[index].sections for c in s.children
            ):
                continue
            story = [b for b in blocks if b.container == side]
            others = [
                b
                for other, page in enumerate(pages)
                if other != index
                for b in page
                if b.container == side
            ]
            outcome = _decide(story, page_tokens, others, side)
            counts[f"{COUNT_PREFIX}{outcome}_{side}"] += 1
            if outcome != "moved":
                continue
            out[index], moved = _move(out[index], side)
            counts[f"{COUNT_PREFIX}blocks_moved_{side}"] += len(moved)
            counts[f"{COUNT_PREFIX}tokens_moved_{side}"] += sum(b.tokens for b in story)
            breaks = sum(sb.breaks_before(n) for n in moved)
            if breaks:
                counts[f"{COUNT_PREFIX}moved_with_page_break_before"] += breaks
    return tuple(out), counts
