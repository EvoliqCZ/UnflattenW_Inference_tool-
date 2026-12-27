"""The loss guard of the multi-page chain over `oversized-story-to-body.v0` and
`story-from-repetition.v0`: what a page's own headers and footers hold that Word does not show on
that page. Not a policy: it edits nothing, `run.py` only chooses between the result with the
rules and the one without.

The assembler compares whole headers ignoring digit runs and pixels and shows one page's header
for all pages that are equal (`assembly/stories.py`), so a moved block can make two headers equal
and another page's number or logo disappear. And the kind of a story reaches further in Word than
the assembler's one side: the renderer writes `w:titlePg` when either side of a section has a
`first` story and `w:evenAndOddHeaders` when any story of the document is `even`, so a move can
empty the footer of a page whose header it completed. Both happen in a document that builds.

Compared is all a story holds: every paragraph as the raw text of its runs (white space dropped)
with a marker for each other leaf in its place (a field with its kind), and the same for a leaf
outside a paragraph; those pieces again with digit runs as `#` (a page that showed another page's
number must not now show nothing); the pictures, and how many of them a page shows (likewise)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from typing import NamedTuple

from unflatten.assembly import stories as st
from unflatten.assembly.assemble import AssembledDocumentHypothesis, AssembledNode
from unflatten.eval.builder_chain import layout_expert_merge as lem
from unflatten.eval.builder_chain import story_blocks as sb


class Unshown(NamedTuple):
    """What one page holds in its headers and footers and does not show."""

    texts: Counter[str]  # pieces (see `_pieces`), with how many of each
    shapes: Counter[str]  # the same pieces with every digit run as `#`
    pictures: frozenset[tuple[int, str]]  # (page ordinal, parser id)
    fewer_pictures: int  # how many fewer pictures the page shows than it holds


class _Picture(NamedTuple):
    box: lem.BboxPpm | None


def _mark(node: AssembledNode) -> str:
    """What one node adds to a piece: a run its text without white space, any other leaf, of a
    type known here or not, its type between NULs (XML text has no NUL, so no run collides)."""
    if node.node_type == "run":
        return "".join((node.text or "").split())
    # a picture is compared on its own. A tab is left out by name: it only moves what
    # follows, and a line reads the same with a space, a tab or neither. A leader it draws, like
    # the border of an empty paragraph, is not counted.
    if node.node_type in lem._IMAGE_TYPES or node.node_type == "tab":
        return ""
    if node.node_type == "field":
        return f"\x00field:{node.typed.get('/field_type')}\x00"
    if node.children or node.node_type == "paragraph":  # holds others, or is empty: nothing
        return ""
    return f"\x00{node.node_type}\x00"


def _pieces(node: AssembledNode) -> Iterator[str]:
    """The content below `node`: one piece per paragraph, of all its leaves in order, and one per
    leaf outside a paragraph."""
    for child in node.children:
        if child.node_type == "paragraph":
            yield "".join(_mark(n) for n in lem._preorder(child))
        elif child.children and child.node_type != "field":
            yield from _pieces(child)
        else:
            yield _mark(child)


def _texts(roots: Sequence[AssembledNode]) -> Counter[str]:
    """The pieces of the story `roots`; an empty one (an empty paragraph, a picture's) is none."""
    return Counter(piece for root in roots for piece in _pieces(root) if piece)


def _shapes(texts: Counter[str]) -> Counter[str]:
    shapes: Counter[str] = Counter()
    for text, count in texts.items():
        shapes[sb.normalise(text)] += count
    return shapes


def _images(roots: Sequence[AssembledNode]) -> list[AssembledNode]:
    return [n for root in roots for n in lem._preorder(root) if n.node_type in lem._IMAGE_TYPES]


def _ref(node: AssembledNode, ordinal: int) -> tuple[int, str]:
    return next((page, local_id) for page, local_id in node.sources if page == ordinal)


def _looks_the_same(
    a: tuple[int, str], b: tuple[int, str], sources: Sequence[sb.PageSource | None]
) -> bool:
    """False when it cannot be compared (no source, box or raster)."""
    first, second = sources[a[0]], sources[b[0]]
    if first is None or second is None:
        return False
    return sb.same_picture(
        _Picture(first.boxes.get(a[1])), first, _Picture(second.boxes.get(b[1])), second
    )


class _Word:
    """Which stories Word draws on a page, as the renderer writes the document."""

    def __init__(self, document: AssembledDocumentHypothesis) -> None:
        self._sets = {(s.section_id, s.story_type): s for s in document.story_sets}
        self._order = [section.assembled_id for section in document.sections]
        self._even_and_odd = any(
            story.kind == "even" for s in document.story_sets for story in s.stories
        )

    def _kind(self, section_id: str, page: int) -> str:
        """The kind of BOTH sides on `page` in the section: `first` on its first page when either
        side has a `first` story, else `even` on an even page when the document has any `even`
        story, else `default`. Pages are numbered as the assembler numbers them."""
        sets = [self._sets[section_id, side] for side in sb.SIDES]
        if page == sets[0].pages[0] and any(s.kind == "first" for x in sets for s in x.stories):
            return "first"
        if self._even_and_odd and st._physical(page) % 2 == 0:
            return "even"
        return "default"

    def shown(self, section_id: str, page: int) -> list[st.DerivedStory]:
        """Per side the story of that kind, of the section or else of the nearest section before
        it that has one; a side without any is empty."""
        return [story for _, story in self.sides(section_id, page) if story is not None]

    def sides(self, section_id: str, page: int) -> list[tuple[st.StorySet, st.DerivedStory | None]]:
        """Per side its set in the section and the story Word draws on `page`, if any."""
        kind = self._kind(section_id, page)
        before = self._order[: self._order.index(section_id) + 1]
        return [
            (
                self._sets[section_id, side],
                next(
                    (
                        story
                        for earlier in reversed(before)
                        for story in self._sets[earlier, side].stories
                        if story.kind == kind
                    ),
                    None,
                ),
            )
            for side in sb.SIDES
        ]


def unshown(
    document: AssembledDocumentHypothesis, sources: Sequence[sb.PageSource | None]
) -> dict[int, Unshown]:
    """Page ordinal -> what the page misses; pages that miss nothing are left out. Header and
    footer are taken together, per page and section. `sources[k]` is page `k`'s boxes and
    raster; a picture shown from the page itself needs neither."""
    word = _Word(document)
    own: dict[tuple[int, str], list[AssembledNode]] = {}
    for story in document.stories:
        own.setdefault((story.page_ordinal, story.section_id), []).append(story.node)
    texts: dict[int, Counter[str]] = {}
    shapes: dict[int, Counter[str]] = {}
    pictures: dict[int, set[tuple[int, str]]] = {}
    fewer: Counter[int] = Counter()
    for (page, section_id), roots in own.items():
        shown = word.shown(section_id, page)
        held = _texts(roots)
        drawn = _texts([n for story in shown for n in story.nodes])
        texts.setdefault(page, Counter()).update(held - drawn)
        shapes.setdefault(page, Counter()).update(_shapes(held) - _shapes(drawn))
        refs = [
            _ref(image, story.source_page)
            for story in shown
            for image in _images(story.nodes)
        ]
        held_refs = [_ref(image, page) for image in _images(roots)]
        pictures.setdefault(page, set()).update(
            ref
            for ref in held_refs
            if ref not in refs and not any(_looks_the_same(ref, r, sources) for r in refs)
        )
        fewer[page] += max(0, len(held_refs) - len(refs))
    return {
        page: Unshown(texts[page], shapes[page], frozenset(pictures[page]), fewer[page])
        for page in texts
        if texts[page] or shapes[page] or pictures[page] or fewer[page]
    }


def drawn_sides(document: AssembledDocumentHypothesis) -> set[tuple[str, int, str]]:
    """(section, page, side) of every header and footer Word draws."""
    word = _Word(document)
    return {
        (s.section_id, page, story_set.story_type)
        for s in document.story_sets
        for page in s.pages
        for story_set, story in word.sides(s.section_id, page)
        if story is not None
    }


def loses_more(with_rules: dict[int, Unshown], without: dict[int, Unshown]) -> bool:
    """Whether a page misses something with the rules that it does not miss without them."""
    nothing = Unshown(Counter(), Counter(), frozenset(), 0)
    return any(
        missing.texts - without.get(page, nothing).texts
        or missing.shapes - without.get(page, nothing).shapes
        or missing.pictures - without.get(page, nothing).pictures
        or missing.fewer_pictures > without.get(page, nothing).fewer_pictures
        for page, missing in with_rules.items()
    )
