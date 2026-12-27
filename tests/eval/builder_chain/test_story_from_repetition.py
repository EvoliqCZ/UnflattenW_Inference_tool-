"""`builder_chain.story_from_repetition` (`story-from-repetition.v0`). Documents are built by hand
from invented words; every box is given, so each threshold is hit exactly."""

from __future__ import annotations

import hashlib
import io
from collections import Counter
from types import MappingProxyType

import pytest
from PIL import Image, ImageDraw

from unflatten.assembly import hypothesis as hy
from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import layout_expert_merge as lem
from unflatten.eval.builder_chain import story_blocks as sb
from unflatten.eval.builder_chain import story_from_repetition as sfr

_POLICY_RECORD_SHA256 = "31d281b0a215581432ccbf47f66afdc9d06ed14e1ba419a537df9937e0fa9d16"

PAGE_INPUT = hy.PageInput(page_ordinal=0, width_px=2480, height_px=3508)
BREAK_BEFORE = "/layout/pagination/page_break_before"
# invented words, far enough apart that no two count as the same text
WORDS = (
    "amber", "birch", "cobalt", "dune", "ember", "fjord",
    "gravel", "hazel", "ivory", "juniper", "kelp", "lichen",
)


def _box(top, bottom=None, left=100_000):
    return (left, top, left + 200_000, top + 20_000 if bottom is None else bottom)


def _low(bottom):
    return _box(bottom - 20_000, bottom)


TOP = _box(50_000)
BOTTOM = _low(950_000)
MID = _box(500_000)


class _Tokenizer:
    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))


def _raster(left):
    """A page raster with a black 100 x 100 square `left` pixels from the left, in every quarter
    of its height."""
    image = Image.new("L", (400, 400), 255)
    draw = ImageDraw.Draw(image)
    for top in (0, 100, 200, 300):
        draw.rectangle((left, top, left + 99, top + 99), fill=0)
    out = io.BytesIO()
    image.save(out, "PNG")
    return sb.PageRaster(out.getvalue())


SAME = _raster(100)  # the pictures of every page look alike unless a test says otherwise
DIFFERENT = tuple(_raster(left) for left in (0, 100, 200))  # no two share ink


class _Unusable:
    @property
    def ink(self):
        raise AssertionError("a text-only match must not decode a raster")


def _node(local_id, node_type, *children, text=None, typed=None):
    return hy.PageNode(
        local_id, node_type, tuple(children), text, MappingProxyType(dict(typed or {}))
    )


class _Page:
    """Collects the boxes of the blocks it builds."""

    def __init__(self, raster=SAME) -> None:
        self.boxes: dict[str, tuple[int, int, int, int]] = {}
        self.raster = raster
        self.hypothesis = None

    def p(self, local_id, text="", box=None, *, extra=(), typed=None):
        runs = (_node(f"{local_id}.r", "run", text=text),) if text else ()
        if box is not None:
            self.boxes[local_id] = box
        children = (_node(f"{local_id}.x{i}", kind) for i, kind in enumerate(extra))
        return _node(local_id, "paragraph", *runs, *children, typed=typed)

    def brk(self, local_id, box):
        self.boxes[local_id] = box
        return _node(local_id, "page_break")

    def of(self, *sections):
        built = tuple(_node(f"s{i}", "section", *c) for i, c in enumerate(sections))
        self.hypothesis = hy.PageHypothesis(input=PAGE_INPUT, sections=built, notes=())
        return self

    @property
    def source(self):
        return sb.PageSource(self.boxes, {}, self.raster)


def _header(*children, local_id="h"):
    return _node(local_id, "header", *children, typed={"/kind": "default"})


def _footer(*children, local_id="f"):
    return _node(local_id, "footer", *children, typed={"/kind": "default"})


def _apply(*pages, sources=None):
    return sfr.apply(
        [p.hypothesis for p in pages],
        [p.source for p in pages] if sources is None else sources,
        tokenizer=_Tokenizer(),
    )


def _counts(**counts):
    return Counter({f"story_repetition:{k}": v for k, v in counts.items()})


def _ids(node):
    return [c.local_id for c in node.children]


def _child(section, local_id):
    (found,) = [c for c in section.children if c.local_id == local_id]
    return found


def _anchor(*blocks, side="header"):
    """A page whose `side` story holds `blocks` = (text, box) pairs, plus one body block."""
    page = _Page()
    wrap = _header if side == "header" else _footer
    story = wrap(*(page.p(f"h{i}", text, box) for i, (text, box) in enumerate(blocks)))
    return page.of([story, page.p("z", "zircon", MID)])


def _body(*blocks):
    """A page of body blocks = (id, text, box) triples, plus one mid-page block `z`."""
    page = _Page()
    return page.of([*(page.p(i, t, b) for i, t, b in blocks), page.p("z", "quartz", MID)])


# --- rule A ------------------------------------------------------------------------------


@pytest.mark.parametrize(("side", "box"), [("header", TOP), ("footer", BOTTOM)])
def test_apply_edge_block_matching_another_pages_story_moves(side, box):
    anchor = _anchor(("amber lantern", box), side=side)
    target = _body(("a", "amber lantern", box))

    (first, out), counts = _apply(anchor, target)

    assert first is anchor.hypothesis
    assert _ids(_child(out.sections[0], f"sr.{side}")) == ["a"]
    assert counts == _counts(**{
        f"moved_a_{side}": 1, f"story_created_{side}": 1, "pages_edited": 1,
    })


def test_apply_story_of_the_other_kind_is_no_anchor():
    target = _body(("a", "amber lantern", TOP))

    (_, out), counts = _apply(_anchor(("amber lantern", TOP), side="footer"), target)

    assert out is target.hypothesis
    assert counts == Counter()


def test_apply_the_pages_own_story_is_no_anchor():
    target = _Page()
    target.of([_header(target.p("h", "amber lantern", TOP)),
               target.p("a", "amber lantern", TOP), target.p("z", "quartz", MID)])

    (out, _), counts = _apply(target, _body(("b", "birch", MID)))

    assert out is target.hypothesis
    assert counts == Counter()


@pytest.mark.parametrize(
    ("side", "box", "moves"),
    [
        ("header", _box(249_999), True),
        ("header", _box(250_000), False),
        ("footer", _low(750_001), True),
        ("footer", _low(750_000), False),
    ],
)
def test_apply_rule_a_band_edge(side, box, moves):
    target = _body(("a", "amber lantern", box))

    (_, out), counts = _apply(_anchor(("amber lantern", box), side=side), target)

    assert counts[f"story_repetition:moved_a_{side}"] == int(moves)
    assert (out is target.hypothesis) is not moves


def test_apply_non_matching_block_ends_the_run():
    anchor = _anchor(("amber", _box(20_000)), ("cobalt", _box(100_000)))
    target = _body(("a", "amber", _box(20_000)), ("b", "birch", _box(60_000)),
                   ("c", "cobalt", _box(100_000)))

    (_, out), counts = _apply(anchor, target)

    assert _ids(_child(out.sections[0], "sr.header")) == ["a"]
    assert _ids(out.sections[0]) == ["sr.header", "b", "c", "z"]
    assert counts["story_repetition:moved_a_header"] == 1


def test_apply_footer_run_starts_at_the_bottom_edge():
    anchor = _anchor(("amber", _low(850_000)), ("cobalt", _low(950_000)), side="footer")
    target = _body(("a", "amber", _low(850_000)), ("b", "birch", _low(900_000)),
                   ("c", "cobalt", _low(950_000)))

    (_, out), _counts_ = _apply(anchor, target)

    assert _ids(_child(out.sections[0], "sr.footer")) == ["c"]


@pytest.mark.parametrize("invisible", ["break", "boxless", "empty"])
def test_apply_invisible_block_does_not_end_the_run(invisible):
    anchor = _anchor(("amber", _box(20_000)), ("cobalt", _box(100_000)))
    target = _Page()
    between = {
        "break": lambda: target.brk("b", _box(60_000)),
        "boxless": lambda: target.p("b", "birch"),
        "empty": lambda: target.p("b", box=_box(60_000)),
    }[invisible]()
    target.of([target.p("a", "amber", _box(20_000)), between,
               target.p("c", "cobalt", _box(100_000)), target.p("z", "quartz", MID)])

    (_, out), _counts_ = _apply(anchor, target)

    assert _ids(_child(out.sections[0], "sr.header")) == ["a", "c"]
    assert _ids(out.sections[0]) == ["sr.header", "b", "z"]


def test_apply_invisible_story_block_is_no_anchor():
    anchor = _anchor(("", TOP))  # an empty header paragraph, matching by geometry only
    target = _Page()
    target.of([target.p("a", box=TOP, extra=("field",)), target.p("z", "quartz", MID)])

    (_, out), counts = _apply(anchor, target)

    assert out is target.hypothesis
    assert counts == Counter()


def test_apply_eleventh_block_never_moves():
    blocks = [(WORDS[i], _box(10_000 + 15_000 * i)) for i in range(11)]
    target = _body(*((f"a{i}", t, b) for i, (t, b) in enumerate(blocks)))

    (_, out), counts = _apply(_anchor(*blocks), target)

    assert _ids(_child(out.sections[0], "sr.header")) == [f"a{i}" for i in range(10)]
    assert _ids(out.sections[0]) == ["sr.header", "a10", "z"]
    assert counts["story_repetition:moved_a_header"] == 10


def test_apply_rule_a_cap_counts_body_blocks_only():
    blocks = [(WORDS[i], _box(20_000 + 15_000 * i)) for i in range(10)]
    target = _Page()
    target.of([
        _header(target.p("h1", "yarrow", _box(1_000)), target.p("h2", "xylem", _box(2_000))),
        *(target.p(f"a{i}", text, box) for i, (text, box) in enumerate(blocks)),
        target.p("z", "quartz", MID),
    ])

    (_, out), counts = _apply(_anchor(*blocks), target)

    assert _ids(_child(out.sections[0], "h")) == ["h1", "h2", *(f"a{i}" for i in range(10))]
    assert counts["story_repetition:moved_a_header"] == 10


def test_apply_two_pages_without_any_header_move_nothing():
    one = _body(("a", "amber lantern", TOP))
    two = _body(("b", "amber lantern", TOP))

    (first, second), counts = _apply(one, two)

    assert first is one.hypothesis and second is two.hypothesis
    assert counts == Counter()


def test_apply_one_parsed_page_is_left_alone():
    anchor = _anchor(("amber lantern", TOP))
    target = _body(("a", "amber lantern", TOP))

    (_, out), counts = _apply(anchor, target, sources=[None, target.source])

    assert out is target.hypothesis
    assert counts == Counter()


def test_apply_unparsed_page_is_no_anchor_and_is_not_edited():
    anchor = _anchor(("amber lantern", TOP))
    target = _body(("a", "amber lantern", TOP))
    other = _body(("b", "birch", MID))

    pages, counts = _apply(anchor, target, other, sources=[None, target.source, other.source])

    assert pages[0] is anchor.hypothesis
    assert pages[1] is target.hypothesis
    assert counts == Counter()


def test_apply_rule_a_compares_the_body_block_to_the_story_block(monkeypatch):
    calls = []
    real = sb.same_block

    def spy(a, b, side, *, exact=False):
        calls.append((a.container, b.container, side, exact))
        return real(a, b, side, exact=exact)

    monkeypatch.setattr(sb, "same_block", spy)
    _apply(_anchor(("amber lantern", TOP)), _body(("a", "amber lantern", TOP)))

    assert calls == [("body", "header", "header", False)]


def test_apply_block_moved_on_one_page_is_no_anchor_for_another():
    anchor = _anchor(("amber lantern", _box(50_000)))
    near = _body(("a", "amber lantern", _box(60_000)))  # within 12 000 of the anchor
    far = _body(("b", "amber lantern", _box(70_000)))  # within 12 000 of `near` only

    (_, moved, out), counts = _apply(anchor, near, far)

    assert _ids(moved.sections[0]) == ["sr.header", "z"]
    assert out is far.hypothesis
    assert counts["story_repetition:moved_a_header"] == 1


# --- rule B ------------------------------------------------------------------------------


def _same_on(n, box=TOP, text="amber lantern", extra=()):
    """`n` pages with the same block `a` at `box`; no story anywhere."""
    pages = []
    for i in range(n):
        page = _Page()
        pages.append(page.of([page.p("a", text, box, extra=extra),
                              page.p("z", WORDS[i], MID)]))
    return pages


def _unchanged(result, pages):
    return all(out is page.hypothesis for out, page in zip(result, pages, strict=True))


@pytest.mark.parametrize(("side", "box"), [("header", TOP), ("footer", BOTTOM)])
def test_apply_block_on_every_one_of_three_pages_moves(side, box):
    result, counts = _apply(*_same_on(3, box))

    assert [_ids(_child(p.sections[0], f"sr.{side}")) for p in result] == [["a"]] * 3
    assert counts == _counts(**{
        f"moved_b_{side}": 3, f"story_created_{side}": 3, "pages_edited": 3,
    })


def test_apply_block_on_both_pages_of_two_does_not_move():
    pages = _same_on(2)

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == Counter()


def test_apply_block_missing_on_one_page_of_three_does_not_move():
    pages = [*_same_on(2), _body(("a", "cedar hollow", TOP))]

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == Counter()


def test_apply_rule_b_needs_every_page_parsed():
    pages = _same_on(4)

    result, counts = _apply(*pages, sources=[None, *(p.source for p in pages[1:])])

    assert _unchanged(result, pages)
    assert counts == Counter()


@pytest.mark.parametrize(("delta", "moved"), [(8_000, 3), (8_001, 0)])
def test_apply_rule_b_edge_tolerance(delta, moved):
    pages = [_body(("a", "amber lantern", _box(top)))
             for top in (50_000, 50_000, 50_000 + delta)]

    _, counts = _apply(*pages)

    assert counts["story_repetition:moved_b_header"] == moved


def test_apply_rule_b_refuses_a_similar_text():
    pages = [_body(("a", text, TOP))
             for text in ("abcdefghijklmnopqrst", "abcdefghijklmnopqrst", "abcdefghijklmnopqrsX")]

    _, counts = _apply(*pages)

    assert counts == Counter()


@pytest.mark.parametrize(
    ("side", "box", "moves"),
    [("header", _box(249_999), True), ("header", _box(250_000), False),
     ("footer", _low(750_001), True), ("footer", _low(750_000), False)],
)
def test_apply_rule_b_band_edge(side, box, moves):
    _, counts = _apply(*_same_on(3, box))

    assert counts[f"story_repetition:moved_b_{side}"] == (3 if moves else 0)


def test_apply_rule_b_mate_must_be_among_the_first_ten_band_blocks():
    fillers = [(f"f{i}", WORDS[i], _box(10_000 + 1_000 * i)) for i in range(10)]
    late = _body(*fillers, ("a", "zebrawood", _box(100_000)))  # the 11th
    pages = [late, *(_body(("a", "zebrawood", _box(100_000))) for _ in range(2))]

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == Counter()


def test_apply_footer_picture_block_does_not_move_and_ends_the_run():
    pages = []
    for i in range(3):
        page = _Page()
        pages.append(page.of([
            page.p("a", "amber lantern", _low(850_000)),
            page.p("p", box=_low(950_000), extra=("inline_image",)),
            page.p("z", WORDS[i], MID),
        ]))

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == Counter()


def test_apply_header_picture_block_moves():
    result, counts = _apply(*_same_on(3, TOP, text="", extra=("inline_image",)))

    assert _ids(_child(result[0].sections[0], "sr.header")) == ["a"]
    assert counts["story_repetition:moved_b_header"] == 3


def test_apply_rule_a_and_b_extend_a_story_and_a_counts_first():
    one = _Page()
    one.of([_header(one.p("h", "amber", _box(20_000))),
            one.p("b", "birch", _box(80_000)), one.p("z", "quartz", MID)])
    two, three = (_body(("a", "amber", _box(20_000)), ("b", "birch", _box(80_000)))
                  for _ in range(2))

    result, counts = _apply(one, two, three)

    assert _ids(_child(result[0].sections[0], "h")) == ["h", "b"]
    assert _ids(_child(result[1].sections[0], "sr.header")) == ["a", "b"]
    assert counts == _counts(
        moved_a_header=2, moved_b_header=3, story_extended_header=1, story_created_header=2,
        pages_edited=3,
    )


# --- digits ------------------------------------------------------------------------------


def _texts(*texts, box=TOP):
    """One page per text, the block `a` at `box`."""
    return [_body(("a", text, box)) for text in texts]


@pytest.mark.parametrize(("side", "box"), [("header", TOP), ("footer", BOTTOM)])
def test_apply_rule_b_text_differing_in_digits_stays(side, box):
    pages = _texts("Sheet 1", "Sheet 2", "Sheet 3", box=box)

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == Counter()


@pytest.mark.parametrize(("side", "box"), [("header", TOP), ("footer", BOTTOM)])
def test_apply_rule_a_anchor_with_another_number_is_no_match(side, box):
    target = _body(("a", "Sheet 2", box))

    (_, out), counts = _apply(_anchor(("Sheet 1", box), side=side), target)

    assert out is target.hypothesis
    assert counts == Counter()


def test_apply_rule_a_another_anchor_with_the_same_number_still_counts():
    anchor = _anchor(("Sheet 1", TOP), ("Sheet 2", TOP))

    (_, out), counts = _apply(anchor, _body(("a", "Sheet 2", TOP)))

    assert _ids(_child(out.sections[0], "sr.header")) == ["a"]
    assert counts["story_repetition:moved_a_header"] == 1


def test_apply_same_number_on_every_page_moves():
    result, counts = _apply(*_texts("Report 2026", "Report 2026", "Report 2026"))

    assert [_ids(_child(p.sections[0], "sr.header")) for p in result] == [["a"]] * 3
    assert counts["story_repetition:moved_b_header"] == 3


@pytest.mark.parametrize(
    ("first", "second", "moves"),
    [
        ("Amber lantern sheet 7", "Amber lantern sheets 7", True),  # similar, same number
        ("Amber lantern sheet 7", "Amber lantern sheets 8", False),
        ("Amber lantern 1 of 2", "Amber lantern 2 of 1", False),  # the order counts
    ],
)
def test_apply_rule_a_similar_text_needs_the_same_digit_runs(first, second, moves):
    (_, out), counts = _apply(_anchor((first, TOP)), _body(("a", second, TOP)))

    assert counts["story_repetition:moved_a_header"] == int(moves)


# --- rule B stops at the first block that is not on every page ----------------------------


@pytest.mark.parametrize(
    ("side", "boxes"),
    [
        ("header", (_box(20_000), _box(60_000), _box(100_000))),
        ("footer", (_low(950_000), _low(900_000), _low(850_000))),
    ],
)
def test_apply_rule_b_block_not_on_every_page_ends_the_run(side, boxes):
    pages = [
        _body(("a", "amber", boxes[0]), ("b", WORDS[i + 6], boxes[1]), ("c", "cobalt", boxes[2]))
        for i in range(3)
    ]

    result, counts = _apply(*pages)

    assert [_ids(_child(p.sections[0], f"sr.{side}")) for p in result] == [["a"]] * 3
    assert counts[f"story_repetition:moved_b_{side}"] == 3


# --- a block in both edge bands -----------------------------------------------------------

FULL = _box(50_000, 900_000)  # top within 12 000 of TOP, so a small block there would match it


@pytest.mark.parametrize(
    ("text", "extra"), [("", ("inline_image",)), ("amber lantern", ())]
)
def test_apply_repeated_full_height_block_stays_on_both_sides(text, extra):
    pages = _same_on(3, FULL, text=text, extra=extra)

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    # reached by both rules, counted once per page and side
    assert counts == _counts(stopped_full_height_header=3, stopped_full_height_footer=3)


@pytest.mark.parametrize(
    ("side", "small"), [("header", TOP), ("footer", _low(900_000))]
)
@pytest.mark.parametrize(
    ("text", "extra"), [("", ("inline_image",)), ("amber lantern", ())]
)
def test_apply_full_height_story_block_is_no_anchor(side, small, text, extra):
    anchor = _Page()
    wrap = _header if side == "header" else _footer
    anchor.of([wrap(anchor.p("h", text, FULL, extra=extra)), anchor.p("z", "zircon", MID)])
    target = _Page()
    target.of([target.p("a", text, small, extra=extra), target.p("z", "quartz", MID)])

    (_, out), counts = _apply(anchor, target)

    assert out is target.hypothesis
    assert counts == Counter()


@pytest.mark.parametrize(
    ("small", "text", "extra"),
    [
        (TOP, "", ("inline_image",)),
        (TOP, "amber lantern", ()),
        (_low(900_000), "amber lantern", ()),
    ],
)
def test_apply_full_height_block_is_no_match_for_rule_b(small, text, extra):
    pages = []
    for i, box in enumerate((small, FULL, FULL)):
        page = _Page()
        pages.append(page.of([page.p("a", text, box, extra=extra),
                              page.p("z", WORDS[i], MID)]))

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == _counts(stopped_full_height_header=2, stopped_full_height_footer=2)


@pytest.mark.parametrize(("bottom", "moves"), [(750_000, True), (750_001, False)])
def test_apply_anchor_full_height_limit(bottom, moves):
    target = _body(("a", "amber lantern", TOP))

    (_, out), counts = _apply(_anchor(("amber lantern", _box(50_000, bottom))), target)

    assert counts["story_repetition:moved_a_header"] == int(moves)
    assert (out is target.hypothesis) is not moves


def test_apply_full_height_body_block_does_not_take_a_small_anchor():
    target = _body(("a", "amber lantern", FULL))

    (_, out), counts = _apply(_anchor(("amber lantern", TOP)), target)

    assert out is target.hypothesis
    assert counts == _counts(stopped_full_height_header=1, stopped_full_height_footer=1)


def test_apply_full_height_story_block_ends_the_walk_of_rule_b():
    pages = []
    for i in range(3):
        page = _Page()
        pages.append(page.of([
            _header(page.p("h", box=_box(20_000, 900_000), extra=("inline_image",))),
            page.p("a", "amber lantern", _box(80_000)), page.p("z", WORDS[i], MID),
        ]))

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts["story_repetition:stopped_full_height_header"] == 3


def test_apply_full_height_block_the_walk_never_reaches_is_not_counted():
    target = _body(("a", "cedar hollow", _box(20_000)), ("b", "amber lantern", FULL))

    (_, out), counts = _apply(_anchor(("zebrawood", _box(20_000))), target)

    assert out is target.hypothesis
    assert counts["story_repetition:stopped_full_height_header"] == 0


@pytest.mark.parametrize(
    ("top", "bottom", "side"),
    [
        (249_999, 750_001, None),
        (250_000, 750_001, "footer"),  # not in the header band
        (249_999, 750_000, "header"),  # not in the footer band
    ],
)
@pytest.mark.parametrize("rule", ["a", "b"])
def test_apply_full_height_limits(rule, top, bottom, side):
    box = _box(top, bottom)
    if rule == "a":
        anchor = _Page()
        anchor.of([_header(anchor.p("h", "amber lantern", box)),
                   _footer(anchor.p("f", "amber lantern", box)),
                   anchor.p("z", "zircon", MID)])
        pages = [anchor, _body(("a", "amber lantern", box))]
    else:
        pages = _same_on(3, box)

    result, counts = _apply(*pages)

    moved = {s: counts[f"story_repetition:moved_{rule}_{s}"] for s in sb.SIDES}
    stopped = {s: counts[f"story_repetition:stopped_full_height_{s}"] for s in sb.SIDES}
    if side is None:
        assert _unchanged(result, pages)
        assert moved == {"header": 0, "footer": 0}
        assert stopped["header"] and stopped["footer"]
    else:
        assert [s for s in sb.SIDES if moved[s]] == [side]
        assert stopped == {"header": 0, "footer": 0}


@pytest.mark.parametrize(
    ("side", "small"), [("header", _box(20_000)), ("footer", _low(990_000))]
)
@pytest.mark.parametrize("rule", ["a", "b"])
def test_apply_small_block_reached_before_a_full_height_one_moves(rule, side, small):
    def page_of_both(word):
        page = _Page()
        return page.of([page.p("a", "amber lantern", small),
                        page.p("p", box=FULL, extra=("inline_image",)),
                        page.p("z", word, MID)])

    if rule == "a":
        pages = [_anchor(("amber lantern", small), side=side), page_of_both("quartz")]
    else:
        pages = [page_of_both(WORDS[i]) for i in range(3)]

    result, counts = _apply(*pages)

    assert _ids(_child(result[-1].sections[0], f"sr.{side}")) == ["a"]
    assert "p" in _ids(result[-1].sections[0])
    assert counts[f"story_repetition:stopped_full_height_{side}"] == len(pages) - (rule == "a")


# --- pictures must look the same ---------------------------------------------------------

SHIFTED = _box(55_000)  # within both edge tolerances of TOP


def _picture_pages(rasters, *, text="", boxes=(TOP, TOP, TOP)):
    """One page per raster, its block `a` a picture."""
    pages = []
    for i, (raster, box) in enumerate(zip(rasters, boxes, strict=False)):
        page = _Page(raster)
        pages.append(page.of([page.p("a", text, box, extra=("inline_image",)),
                              page.p("z", WORDS[i], MID)]))
    return pages


def _picture_anchor(raster, text="", box=TOP):
    page = _Page(raster)
    header = _header(page.p("h", text, box, extra=("inline_image",)))
    return page.of([header, page.p("z", "zircon", MID)])


def test_apply_rule_b_different_pictures_at_the_same_place_stay():
    pages = _picture_pages(DIFFERENT)

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == Counter()


def test_apply_rule_b_one_different_picture_among_three_keeps_all():
    pages = _picture_pages((SAME, SAME, DIFFERENT[0]))

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == Counter()


def test_apply_rule_b_same_pictures_in_slightly_different_boxes_move():
    pages = _picture_pages((SAME, SAME, SAME), boxes=(TOP, SHIFTED, TOP))

    _, counts = _apply(*pages)

    assert counts["story_repetition:moved_b_header"] == 3


@pytest.mark.parametrize(("raster", "moves"), [(SAME, True), (DIFFERENT[0], False)])
def test_apply_rule_a_picture_moves_only_when_it_looks_like_the_anchor(raster, moves):
    target = _picture_pages((raster,), boxes=(SHIFTED,))[0]

    (_, out), counts = _apply(_picture_anchor(SAME), target)

    assert counts["story_repetition:moved_a_header"] == int(moves)
    assert (out is target.hypothesis) is not moves


@pytest.mark.parametrize("picture_on", ["anchor", "target"])
def test_apply_rule_a_picture_on_one_side_only_is_no_match_and_reads_no_raster(picture_on):
    anchor = (
        _picture_anchor(_Unusable(), "amber lantern")
        if picture_on == "anchor"
        else _anchor(("amber lantern", TOP))
    )
    extra = ("inline_image",) if picture_on == "target" else ()
    target = _Page(_Unusable())
    target.of([target.p("a", "amber lantern", TOP, extra=extra), target.p("z", "quartz", MID)])
    anchor.raster = _Unusable()

    (_, out), counts = _apply(anchor, target)

    assert out is target.hypothesis
    assert counts == Counter()


@pytest.mark.parametrize("missing", [0, 1])
def test_apply_rule_a_without_a_raster_a_picture_stays(missing):
    pages = [_picture_anchor(SAME), _picture_pages((SAME,))[0]]
    pages[missing].raster = None

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == Counter()


def test_apply_rule_b_without_a_raster_pictures_stay():
    pages = _picture_pages((SAME, None, SAME))

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == Counter()


CORNER = (800_000, 60_000, 900_000, 80_000)


def _logo(size, rectangle):
    """A page of `size` with one black rectangle (pixels of the page reduced 4x)."""
    image = Image.new("L", size, 255)
    x, y, width, height = (4 * v for v in rectangle)
    ImageDraw.Draw(image).rectangle((x, y, x + width - 1, y + height - 1), fill=0)
    out = io.BytesIO()
    image.save(out, "PNG")
    return sb.PageRaster(out.getvalue())


# A4 portrait and landscape, a different logo inside `CORNER` on each
PORTRAIT = _logo((400, 564), (80, 10, 10, 1))
LANDSCAPE = _logo((564, 400), (113, 6, 13, 2))


def test_apply_rule_b_logos_of_portrait_and_landscape_pages_stay():
    pages = _picture_pages((PORTRAIT, LANDSCAPE, PORTRAIT), boxes=(CORNER, CORNER, CORNER))

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == Counter()


def test_apply_rule_a_logo_of_a_landscape_page_is_not_the_portrait_one():
    target = _picture_pages((LANDSCAPE,), boxes=(CORNER,))[0]

    (_, out), counts = _apply(_picture_anchor(PORTRAIT, box=CORNER), target)

    assert out is target.hypothesis
    assert counts == Counter()


def _drawn(*boxes):
    """A page with one black rectangle per box (ppm of the page)."""
    image = Image.new("L", (400, 400), 255)
    draw = ImageDraw.Draw(image)
    for left, top, right, bottom in boxes:
        draw.rectangle(
            (left * 400 // 1_000_000, top * 400 // 1_000_000,
             right * 400 // 1_000_000 - 1, bottom * 400 // 1_000_000 - 1),
            fill=0,
        )
    out = io.BytesIO()
    image.save(out, "PNG")
    return sb.PageRaster(out.getvalue())


def _text_and_logo(local_id, raster, text_box, logo_box):
    """A page whose block `local_id` is a paragraph of text with a picture; the block's box is
    the union of the two."""
    page = _Page(raster)
    block = page.p(local_id, "amber lantern", extra=("inline_image",))
    page.boxes[f"{local_id}.r"] = text_box
    page.boxes[f"{local_id}.x0"] = logo_box
    return page.of([block, page.p("z", "quartz", MID)])


def test_apply_rule_a_text_with_a_picture_below_it_is_not_the_text_only_header():
    text = (100_000, 50_000, 300_000, 90_000)
    picture = (100_000, 90_000, 300_000, 120_000)
    plain = _drawn(text)
    anchors = [_anchor(("amber lantern", text)) for _ in range(3)]
    for page in anchors:
        page.raster = plain
    second = _text_and_logo("a", _drawn(text, picture), text, picture)
    pages = [anchors[0], second, anchors[1], anchors[2]]

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == Counter()


# --- a block with text and a picture ------------------------------------------------------

# three lines of text and a small logo beside them
LINES = ((100_000, 50_000, 700_000, 70_000), (100_000, 90_000, 700_000, 110_000),
         (100_000, 130_000, 700_000, 150_000))
LINES_BOX = (100_000, 50_000, 700_000, 150_000)
MARK_BOX = (750_000, 50_000, 850_000, 90_000)


def _lines_and_mark(shape):
    """A page raster: the three lines in solid ink, and an outline logo of `shape`."""
    image = Image.new("L", (400, 400), 255)
    draw = ImageDraw.Draw(image)
    for left, top, right, bottom in LINES:
        draw.rectangle((left // 2500, top // 2500, right // 2500 - 1, bottom // 2500 - 1), fill=0)
    mark = (300, 20, 339, 35)  # `MARK_BOX` in pixels
    if shape == "oval":
        draw.ellipse(mark, outline=0, width=2)
    else:
        draw.rectangle(mark, outline=0, width=2)
    if shape == "crossed":
        draw.line(mark, fill=0, width=2)
    out = io.BytesIO()
    image.save(out, "PNG")
    return sb.PageRaster(out.getvalue())


@pytest.mark.parametrize(
    "shapes", [("box", "oval", "crossed"), ("box", "box", "box")], ids=["differ", "same"]
)
def test_apply_rule_b_block_with_text_and_a_picture_never_matches(shapes):
    pages = [
        _text_and_logo("a", _lines_and_mark(shape), LINES_BOX, MARK_BOX) for shape in shapes
    ]

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == Counter()


@pytest.mark.parametrize("shape", ["box", "oval"], ids=["same", "differ"])
def test_apply_rule_a_block_with_text_and_a_picture_never_matches(shape):
    anchor = _text_and_logo("h", _lines_and_mark("box"), LINES_BOX, MARK_BOX)
    block, rest = anchor.hypothesis.sections[0].children
    anchor.of([_header(block), rest])
    target = _text_and_logo("a", _lines_and_mark(shape), LINES_BOX, MARK_BOX)

    (_, out), counts = _apply(anchor, target)

    assert out is target.hypothesis
    assert counts == Counter()


def test_apply_blocks_with_text_and_a_picture_never_decode_a_raster():
    pages = [_text_and_logo("a", _Unusable(), LINES_BOX, MARK_BOX) for _ in range(3)]

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == Counter()


def test_apply_rule_b_loosely_drawn_picture_box_still_matches():
    logo = (100_000, 50_000, 300_000, 90_000)
    loose = (100_000, 50_000, 300_000, 130_000)  # also takes in the text below the logo
    boxes = (logo, loose, logo)
    rasters = [_drawn(logo, (left, 100_000, right, 130_000))  # other text on each page
               for left, right in ((100_000, 150_000), (150_000, 300_000), (100_000, 200_000))]

    _, counts = _apply(*_picture_pages(rasters, boxes=boxes))

    assert counts["story_repetition:moved_b_header"] == 3


def test_apply_text_only_matches_never_decode_a_raster():
    anchor = _anchor(("amber lantern", TOP))
    anchor.raster = _Unusable()
    pages = [anchor, *(_body(("a", "amber lantern", TOP)) for _ in range(2))]
    for page in pages[1:]:
        page.raster = _Unusable()

    _, by_a = _apply(*pages[:2])
    _, by_b = _apply(*_text_pages_without_rasters())

    assert by_a["story_repetition:moved_a_header"] == 1
    assert by_b["story_repetition:moved_b_header"] == 3


def _text_pages_without_rasters():
    pages = _same_on(3)
    for page in pages:
        page.raster = _Unusable()
    return pages


# --- where moved blocks land -------------------------------------------------------------


def test_apply_new_header_is_first_in_the_first_section():
    target = _Page()
    target.of([_footer(target.p("f", "cedar", BOTTOM)), target.p("a", "amber lantern", TOP),
               target.p("z", "quartz", MID)],
              [target.p("y", "yarrow", MID)])

    (_, out), _counts_ = _apply(_anchor(("amber lantern", TOP)), target)

    assert _ids(out.sections[0]) == ["sr.header", "f", "z"]
    assert _child(out.sections[0], "sr.header").typed == {"/kind": "default"}
    assert out.sections[1] == target.hypothesis.sections[1]


def test_apply_new_footer_follows_the_header_in_the_last_section():
    target = _Page()
    target.of([target.p("a", "amber lantern", BOTTOM), target.p("y", "yarrow", MID)],
              [_header(target.p("h", "cedar", TOP)), target.p("z", "quartz", MID)])

    (_, out), _counts_ = _apply(_anchor(("amber lantern", BOTTOM), side="footer"), target)

    assert _ids(out.sections[0]) == ["y"]
    assert _ids(out.sections[1]) == ["h", "sr.footer", "z"]
    assert _child(out.sections[1], "sr.footer").typed == {"/kind": "default"}


def _extend(existing, moved):
    """A target whose header holds `existing` = (id, box) and whose body holds `moved` =
    (id, box) in that order; every moved block has its anchor."""
    anchor = _anchor(*((WORDS[i], box) for i, (_, box) in enumerate(moved)))
    target = _Page()
    story = _header(*(target.p(i, WORDS[6 + n], box) for n, (i, box) in enumerate(existing)))
    target.of([story,
               *(target.p(i, WORDS[n], box) for n, (i, box) in enumerate(moved)),
               target.p("z", "quartz", MID)])
    (_, out), counts = _apply(anchor, target)
    return _ids(_child(out.sections[0], "h")), counts


def test_apply_moved_blocks_are_merged_into_the_existing_story_by_box_top():
    ids, counts = _extend([("e1", _box(20_000)), ("e2", _box(100_000))],
                          [("m1", _box(60_000)), ("m2", _box(200_000))])

    assert ids == ["e1", "m1", "e2", "m2"]
    assert counts == _counts(moved_a_header=2, story_extended_header=1, pages_edited=1)


def test_apply_moved_block_with_an_equal_box_top_lands_after_the_existing_child():
    ids, _ = _extend([("e1", _box(60_000))], [("m1", _box(60_000))])

    assert ids == ["e1", "m1"]


def test_apply_existing_children_keep_their_order():
    ids, _ = _extend([("e1", _box(100_000)), ("e2", _box(20_000))], [("m1", _box(60_000))])

    assert ids == ["m1", "e1", "e2"]


def test_apply_moved_blocks_keep_their_body_order():
    ids, _ = _extend([("e1", _box(100_000))],
                     [("low", _box(200_000)), ("high", _box(50_000))])

    assert ids == ["e1", "low", "high"]


def test_apply_existing_child_without_a_box_is_passed_over():
    ids, _ = _extend([("e1", None), ("e2", _box(100_000))], [("m1", _box(60_000))])

    assert ids == ["e1", "m1", "e2"]


def test_apply_first_story_of_the_kind_receives_the_blocks():
    target = _Page()
    target.of([target.p("a", "amber lantern", TOP), target.p("y", "yarrow", MID)],
              [_header(target.p("h1", "cedar", _box(150_000)), local_id="one"),
               target.p("x", "xylem", MID)],
              [_header(target.p("h2", "dune", _box(200_000)), local_id="two"),
               target.p("z", "quartz", MID)])

    (_, out), counts = _apply(_anchor(("amber lantern", TOP)), target)

    assert _ids(out.sections[0]) == ["y"]
    assert _ids(_child(out.sections[1], "one")) == ["a", "h1"]
    assert out.sections[2] == target.hypothesis.sections[2]
    assert counts["story_repetition:story_extended_header"] == 1


# --- guards ------------------------------------------------------------------------------


def test_apply_rule_a_note_ref_block_ends_the_run_and_is_counted():
    blocks = [("amber", _box(20_000)), ("birch", _box(60_000)), ("cobalt", _box(100_000))]
    target = _Page()
    target.of([target.p("a", *blocks[0]), target.p("b", *blocks[1], extra=("note_ref",)),
               target.p("c", *blocks[2]), target.p("z", "quartz", MID)])

    (_, out), counts = _apply(_anchor(*blocks), target)

    assert _ids(_child(out.sections[0], "sr.header")) == ["a"]
    assert counts == _counts(
        moved_a_header=1, story_created_header=1, stopped_note_ref_header=1, pages_edited=1
    )


def test_apply_rule_b_note_ref_block_ends_the_run_and_is_counted():
    pages = _same_on(3, TOP, extra=("note_ref",))

    result, counts = _apply(*pages)

    assert _unchanged(result, pages)
    assert counts == _counts(stopped_note_ref_header=3)


def test_apply_move_that_would_empty_the_section_is_refused():
    target = _Page()
    target.of([target.p("a", "amber lantern", TOP)])

    (_, out), counts = _apply(_anchor(("amber lantern", TOP)), target)

    assert out is target.hypothesis
    assert counts == _counts(refused_whole_body_header=1)


@pytest.mark.parametrize("leftover", ["break", "empty", "boxless"])
def test_apply_move_leaving_no_visible_body_block_is_refused(leftover):
    target = _Page()
    rest = {
        "break": lambda: target.brk("b", MID),
        "empty": lambda: target.p("b", box=MID),
        "boxless": lambda: target.p("b", "birch"),
    }[leftover]()
    target.of([target.p("a", "amber lantern", TOP), rest])

    (_, out), counts = _apply(_anchor(("amber lantern", TOP)), target)

    assert out is target.hypothesis
    assert counts == _counts(refused_whole_body_header=1)


def test_apply_one_emptied_section_refuses_the_whole_side_of_the_page():
    anchor = _anchor(("amber", _box(20_000)), ("birch", _box(60_000)))
    target = _Page()
    target.of([target.p("a", "amber", _box(20_000)), target.p("z", "quartz", MID)],
              [target.p("b", "birch", _box(60_000))])

    (_, out), counts = _apply(anchor, target)

    assert out is target.hypothesis
    assert counts == _counts(refused_whole_body_header=1)


def test_apply_footer_sees_what_the_header_left():
    anchor = _Page()
    anchor.of([_header(anchor.p("h", "amber", TOP)), _footer(anchor.p("f", "birch", BOTTOM)),
               anchor.p("z", "zircon", MID)])
    target = _Page()
    target.of([target.p("a", "amber", TOP), target.p("b", "birch", BOTTOM)])

    (_, out), counts = _apply(anchor, target)

    assert _ids(out.sections[0]) == ["sr.header", "b"]
    assert counts == _counts(
        moved_a_header=1, story_created_header=1, refused_whole_body_footer=1, pages_edited=1
    )


def test_apply_moved_paragraphs_with_a_page_break_before_are_counted():
    target = _Page()
    target.of([target.p("a", "amber lantern", TOP, typed={BREAK_BEFORE: True}),
               target.p("z", "quartz", MID)])

    (_, out), counts = _apply(_anchor(("amber lantern", TOP)), target)

    assert counts["story_repetition:moved_with_page_break_before"] == 1
    assert _child(out.sections[0], "sr.header").children[0].typed == {BREAK_BEFORE: True}


# --- conservation and record -------------------------------------------------------------


def _inventory(hypothesis):
    return Counter(
        (n.local_id, n.node_type, n.text, tuple(sorted(n.typed.items())))
        for section in hypothesis.sections
        for n in lem._preorder(section)
        if not n.local_id.startswith(sfr.STORY_ID_PREFIX)
    )


def test_apply_every_node_keeps_its_id_text_and_typed_values():
    one = _Page()
    one.of([_header(one.p("h", "amber", _box(20_000))),
            one.p("b", "birch", _box(80_000)), one.p("z", "quartz", MID)])
    others = [_body(("a", "amber", _box(20_000)), ("b", "birch", _box(80_000)))
              for _ in range(2)]
    pages = [one, *others]
    before = [_inventory(p.hypothesis) for p in pages]

    result, counts = _apply(*pages)

    assert counts["story_repetition:pages_edited"] == 3
    assert [_inventory(out) for out in result] == before
    assert [_inventory(p.hypothesis) for p in pages] == before
    assert [(out.input, out.notes) for out in result] == [(PAGE_INPUT, ())] * 3


def test_policy_record_status_is_ratified():
    assert sfr.POLICY_STATUS == "RATIFIED"
    assert sfr.policy_record()["status"] == "RATIFIED"


def test_policy_record_holds_the_constants_of_the_rules():
    record = sfr.policy_record()

    assert (record["edge_band_ppm"], record["max_blocks"], record["rule_b_min_pages"]) == (
        250_000, 10, 3
    )
    assert record["same_block"] == sb.constants_record()


def test_policy_record_sha256_is_pinned():
    digest = hashlib.sha256(to_canonical_json(sfr.policy_record())).hexdigest()

    assert digest == _POLICY_RECORD_SHA256


