"""Block view of a parsed page and the "same block" and "same picture" tests of the header/footer
chain rules `oversized-story-to-body.v0` and `story-from-repetition.v0`. A helper, not a policy of
its own.

A block is a direct child of a section that is not a story (container `body`), or a direct child of
a `header` / `footer` node. The tree is only read.

The fallback counter names of both rules are here too: `run.py` adds them, under a rule's
`COUNT_PREFIX`, when it gives the result without the rules."""

from __future__ import annotations

import io
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import cached_property
from typing import Any, NamedTuple, Protocol

from PIL import Image, ImageChops, ImageOps

from unflatten.assembly import hypothesis as hy
from unflatten.eval.builder_chain import layout_expert_merge as lem
from unflatten.eval import sealed_pages as sealed
from unflatten.model import composite_vocab as cv
from unflatten.model import exact_text as et

EDGE_TOLERANCE_PPM = 12_000
EXACT_EDGE_TOLERANCE_PPM = 8_000
LEFT_TOLERANCE_PPM = 15_000
WIDTH_TOLERANCE_PPM = 20_000
TEXT_SIMILARITY_MIN = 0.9
SIMILAR_MIN_CHARS = 6
PICTURE_MAX_DIFF_PPM = 200_000  # differing ink over inked, at most
PICTURE_REDUCE = 4  # pictures are compared on the page reduced this many times
PICTURE_MAX_SIZE_DIFF_PX = 2  # between the two reduced pages, in width and in height
PICTURE_MIN_COMMON_HEIGHT_PCT = 50  # of the two boxes' union, at least
PICTURE_MIN_COMMON_WIDTH_PCT = 50  # likewise
SIDES = ("header", "footer")

FALLBACK_STRICT_FAILED = "fallback_strict_failed"
FALLBACK_ASSEMBLY_INVARIANT = "fallback_assembly_invariant"
FALLBACK_OTHER_RESCUE = "fallback_other_rescue"  # multi-page only
FALLBACK_CONTENT_LOST = "fallback_content_lost"  # multi-page only

_DIGITS = re.compile(r"\d+")
_WHITESPACE = re.compile(r"\s+")
_BREAK_BEFORE = "/layout/pagination/page_break_before"

LOGGER = logging.getLogger(__name__)

# what PIL raises on damaged or oversized bytes (`UnidentifiedImageError` is an `OSError`)
_DECODE_ERRORS = (OSError, ValueError, SyntaxError, Image.DecompressionBombError)


class PageRaster:
    """A page's raster (PNG bytes), decoded on first use and only once."""

    def __init__(self, png: bytes) -> None:
        self._png = png

    @cached_property
    def ink(self) -> Image.Image | None:
        """The page in grey as ink (255 - L), reduced `PICTURE_REDUCE` times; None when the
        bytes do not decode."""
        try:
            with Image.open(io.BytesIO(self._png)) as image:
                return ImageOps.invert(image.convert("L").reduce(PICTURE_REDUCE))
        except _DECODE_ERRORS as exc:  # its pictures then match nothing
            LOGGER.warning("page raster does not decode: %s", type(exc).__name__)
            return None


class Boxed(Protocol):
    """What `same_picture` reads of a block: its box (a `Block`, or a picture on its own)."""

    @property
    def box(self) -> lem.BboxPpm | None: ...


class PageSource(NamedTuple):
    boxes: Mapping[str, lem.BboxPpm]  # parser id -> box, new expert pictures included
    run_tokens: Mapping[str, int]  # parser run id -> decoded text tokens
    raster: PageRaster | None = None


@dataclass(frozen=True, slots=True)
class Block:
    node: hy.PageNode
    container: str  # "body" | "header" | "footer"
    section_index: int
    box: lem.BboxPpm | None
    tokens: int
    text: str  # `normalise`d
    image: bool
    field: bool
    note_ref: bool

    @property
    def visible(self) -> bool:
        return self.box is not None and (self.tokens > 0 or self.image or self.field)


def run_token_counts(
    page: sealed.PageDecodeResult,
    parser_ids: Mapping[str, str],
    vocabulary: cv.CompositeVocabulary,
) -> dict[str, int]:
    """parser run id -> number of non-structural tokens of `page.accepted_tokens` between the
    run's open and close positions."""
    tokens = page.accepted_tokens or ()
    out: dict[str, int] = {}
    for state in page.node_states or ():
        start, end = state.open_event_index, state.close_event_index
        if state.node_type != "run" or start is None or end is None:
            continue
        out[parser_ids[state.local_node_id]] = sum(
            not isinstance(vocabulary.unpack(int(t)), cv.StructuralRef)
            for t in tokens[start + 1 : end]
        )
    return out


def normalise(text: str) -> str:
    """Every run of digits -> one `#`, whitespace runs -> one space, stripped."""
    return _WHITESPACE.sub(" ", _DIGITS.sub("#", text)).strip()


def digit_runs(node: hy.PageNode) -> list[str]:
    """The runs of digits of the node's text, in order (what `normalise` hides)."""
    return _DIGITS.findall(lem._text_of([node]))


def breaks_before(node: hy.PageNode) -> int:
    """Paragraphs of the subtree that start a new page."""
    own = node.node_type == "paragraph" and node.typed.get(_BREAK_BEFORE) is True
    return own + sum(breaks_before(c) for c in node.children)


def page_blocks(
    hypothesis: hy.PageHypothesis, source: PageSource, *, tokenizer: et.QwenTokenizerLike
) -> tuple[Block, ...]:
    """The blocks of the page's sections in tree order (notes excluded). A run that
    `source.run_tokens` does not know (written by an earlier policy) is encoded."""

    def block(node: hy.PageNode, container: str, section_index: int) -> Block:
        nodes = tuple(lem._preorder(node))
        types = {n.node_type for n in nodes}
        return Block(
            node=node,
            container=container,
            section_index=section_index,
            box=lem._subtree_box(node, source.boxes),
            tokens=sum(
                source.run_tokens[n.local_id]
                if n.local_id in source.run_tokens
                else len(tokenizer.encode(n.text or ""))
                for n in nodes
                if n.node_type == "run"
            ),
            text=normalise(lem._text_of([node])),
            image=not types.isdisjoint(lem._IMAGE_TYPES),
            field="field" in types,
            note_ref="note_ref" in types,
        )

    out: list[Block] = []
    for index, section in enumerate(hypothesis.sections):
        for child in section.children:
            if child.node_type in lem._STORY_TYPES:
                out.extend(block(n, child.node_type, index) for n in child.children)
            else:
                out.append(block(child, "body", index))
    return tuple(out)


def same_block(a: Block, b: Block, side: str, *, exact: bool = False) -> bool:
    """Whether two blocks of different pages are the same header or footer block. The edge
    compared is the box top (header) or bottom (footer). `exact` (the repetition rule): the
    tighter edge tolerance and equal text, no similarity."""
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    if a.box is None or b.box is None:
        return False
    edge = 1 if side == "header" else 3
    tolerance = EXACT_EDGE_TOLERANCE_PPM if exact else EDGE_TOLERANCE_PPM
    if abs(a.box[edge] - b.box[edge]) > tolerance:
        return False
    if a.text and b.text:
        if a.text == b.text:
            return True
        return (
            not exact
            and min(len(a.text), len(b.text)) >= SIMILAR_MIN_CHARS
            and _similar(a.text, b.text)
        )
    if a.text or b.text:
        return False
    width_a, width_b = a.box[2] - a.box[0], b.box[2] - b.box[0]
    return (
        a.image == b.image
        and abs(a.box[0] - b.box[0]) < LEFT_TOLERANCE_PPM
        and abs(width_a - width_b) < WIDTH_TOLERANCE_PPM
    )


def _similar(a: str, b: str) -> bool:
    """`ratio() >= TEXT_SIMILARITY_MIN`. The two quick ratios are upper bounds of `ratio()` and
    far cheaper, so they are asked first."""
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    return (
        matcher.real_quick_ratio() >= TEXT_SIMILARITY_MIN
        and matcher.quick_ratio() >= TEXT_SIMILARITY_MIN
        and matcher.ratio() >= TEXT_SIMILARITY_MIN
    )


def _total(image: Image.Image) -> int:
    return sum(value * count for value, count in enumerate(image.histogram()))


def _common_area(a: lem.BboxPpm, b: lem.BboxPpm) -> lem.BboxPpm | None:
    """The intersection of the boxes; None when it is empty, or narrower or lower than the
    minimum share of their union."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    union = lem._union([a, b])
    if (
        x1 <= x0
        or y1 <= y0
        or 100 * (x1 - x0) < PICTURE_MIN_COMMON_WIDTH_PCT * (union[2] - union[0])
        or 100 * (y1 - y0) < PICTURE_MIN_COMMON_HEIGHT_PCT * (union[3] - union[1])
    ):
        return None
    return x0, y0, x1, y1


def same_picture(a: Boxed, a_source: PageSource, b: Boxed, b_source: PageSource) -> bool:
    """Whether two blocks without text look the same: over the intersection of their boxes (end
    pixel included: a box drawn too large must not pull text in), the summed ink difference is at
    most `PICTURE_MAX_DIFF_PPM` of the summed larger ink per pixel. The intersection must be at
    least `PICTURE_MIN_COMMON_WIDTH_PCT` of the union's width and `PICTURE_MIN_COMMON_HEIGHT_PCT`
    of its height.

    False without both rasters or such an area, when the reduced pages differ by more than
    `PICTURE_MAX_SIZE_DIFF_PX` (boxes are shares of their own page) and when neither crop holds
    any ink."""
    if a.box is None or b.box is None or a_source.raster is None or b_source.raster is None:
        return False
    common = _common_area(a.box, b.box)
    if common is None:
        return False
    x0, y0, x1, y1 = common
    first, second = a_source.raster.ink, b_source.raster.ink
    if first is None or second is None:
        return False
    if (
        abs(first.width - second.width) > PICTURE_MAX_SIZE_DIFF_PX
        or abs(first.height - second.height) > PICTURE_MAX_SIZE_DIFF_PX
    ):
        return False
    width, height = min(first.width, second.width), min(first.height, second.height)
    area = (
        x0 * width // lem.PPM,
        y0 * height // lem.PPM,
        min(x1 * width // lem.PPM + 1, width),
        min(y1 * height // lem.PPM + 1, height),
    )
    p, q = first.crop(area), second.crop(area)
    differing = _total(ImageChops.difference(p, q))
    inked = _total(ImageChops.lighter(p, q))
    return inked > 0 and differing * lem.PPM <= PICTURE_MAX_DIFF_PPM * inked


def constants_record() -> dict[str, Any]:
    """The constants above, for both policy records (no floats: canonical JSON has none)."""
    return {
        "edge_tolerance_ppm": EDGE_TOLERANCE_PPM,
        "exact_edge_tolerance_ppm": EXACT_EDGE_TOLERANCE_PPM,
        "left_tolerance_ppm": LEFT_TOLERANCE_PPM,
        "width_tolerance_ppm": WIDTH_TOLERANCE_PPM,
        "text_similarity_min_ppm": round(TEXT_SIMILARITY_MIN * 1_000_000),
        "similar_min_chars": SIMILAR_MIN_CHARS,
        "picture_max_diff_ppm": PICTURE_MAX_DIFF_PPM,
        "picture_reduce_factor": PICTURE_REDUCE,
        "picture_max_size_diff_px": PICTURE_MAX_SIZE_DIFF_PX,
        "picture_min_common_height_pct": PICTURE_MIN_COMMON_HEIGHT_PCT,
        "picture_min_common_width_pct": PICTURE_MIN_COMMON_WIDTH_PCT,
        "sides": list(SIDES),
    }
