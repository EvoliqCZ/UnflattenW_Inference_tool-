"""`builder_chain.story_blocks`: the block view of a parsed page and the "same block" test the
header/footer chain rules share. Trees and token streams are built by hand from invented words."""

from __future__ import annotations

import io
import random
from difflib import SequenceMatcher
from types import MappingProxyType, SimpleNamespace

import pytest
from PIL import Image, ImageDraw, UnidentifiedImageError

from unflatten.assembly import hypothesis as hy
from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import gold
from unflatten.eval.builder_chain import sealed_adapter as sa
from unflatten.eval.builder_chain import story_blocks as sb
from unflatten.eval import sealed_pages as sealed
from unflatten.model import composite_vocab as cv
from unflatten.model import events_vocab as ev

PAGE_INPUT = hy.PageInput(page_ordinal=0, width_px=2480, height_px=3508)


class _Tokenizer:
    """One token per word; records what it was asked to encode."""

    def __init__(self) -> None:
        self.encoded: list[str] = []

    def encode(self, text: str) -> list[int]:
        self.encoded.append(text)
        return list(range(len(text.split())))


def _node(local_id, node_type, *children, text=None):
    return hy.PageNode(local_id, node_type, tuple(children), text, MappingProxyType({}))


def _run(local_id, text):
    return _node(local_id, "run", text=text)


def _paragraph(local_id, *texts):
    runs = (_run(f"{local_id}.r{i}", t) for i, t in enumerate(texts))
    return _node(local_id, "paragraph", *runs)


def _page(*sections):
    return hy.PageHypothesis(input=PAGE_INPUT, sections=tuple(sections), notes=())


def _source(boxes=None, run_tokens=None):
    return sb.PageSource(boxes or {}, run_tokens or {})


def _blocks(page, boxes=None, run_tokens=None, tokenizer=None):
    return sb.page_blocks(page, _source(boxes, run_tokens), tokenizer=tokenizer or _Tokenizer())


def _block(text="", box=(100_000, 50_000, 300_000, 70_000), *, image=False):
    return sb.Block(
        node=_node("n1", "paragraph"), container="body", section_index=0, box=box,
        tokens=len(text.split()), text=text, image=image, field=False, note_ref=False,
    )


# --- normalise -------------------------------------------------------------------------


def test_normalise_digit_runs_become_one_hash():
    assert sb.normalise("Page 9 of 10") == "Page # of #"
    assert sb.normalise("Sheet 9") == sb.normalise("Sheet 10")


def test_normalise_whitespace_collapses_and_is_stripped():
    assert sb.normalise("  amber\t\n  lantern  ") == "amber lantern"


def test_normalise_other_scalars_are_left_as_they_are():
    assert sb.normalise("Ámber LANTERN, é.") == "Ámber LANTERN, é."


@pytest.mark.parametrize(
    ("texts", "runs"),
    [
        (("Page 9 of 10",), ["9", "10"]),
        (("Sheet 1", "2 of 007"), ["12", "007"]),  # runs are joined as `normalise` sees them
        (("amber",), []),
    ],
)
def test_digit_runs_are_those_of_the_original_text(texts, runs):
    assert sb.digit_runs(_paragraph("p", *texts)) == runs


def test_breaks_before_counts_the_paragraphs_of_the_subtree():
    def paragraph(local_id, value):
        typed = MappingProxyType({"/layout/pagination/page_break_before": value})
        return hy.PageNode(local_id, "paragraph", (), None, typed)

    node = _node("l", "list", paragraph("a", True), paragraph("b", False), paragraph("c", True))

    assert sb.breaks_before(node) == 2
    assert sb.breaks_before(_paragraph("p", "amber")) == 0


# --- page_blocks -----------------------------------------------------------------------


def test_page_blocks_containers_and_section_indexes_are_in_tree_order():
    page = _page(
        _node("s0", "section",
              _node("h", "header", _paragraph("p1", "amber")),
              _paragraph("p2", "birch")),
        _node("s1", "section",
              _node("f", "footer", _paragraph("p3", "cedar"), _paragraph("p4", "dune")),
              _paragraph("p5", "elm")),
    )

    got = [(b.node.local_id, b.container, b.section_index) for b in _blocks(page)]

    assert got == [
        ("p1", "header", 0), ("p2", "body", 0), ("p3", "footer", 1), ("p4", "footer", 1),
        ("p5", "body", 1),
    ]


def test_page_blocks_list_and_table_are_one_block_each():
    table = _node("t", "table", _node("row", "row", _node("c", "cell", _paragraph("p1", "amber"),
                                                          _paragraph("p2", "birch"))))
    bullets = _node("l", "list", _paragraph("p3", "cedar"))

    got = _blocks(_page(_node("s", "section", table, bullets)))

    assert [(b.node.local_id, b.text) for b in got] == [("t", "amberbirch"), ("l", "cedar")]


def test_page_blocks_text_frame_is_one_block():
    frame = _node("tf", "text_frame", _paragraph("p1", "amber"), _paragraph("p2", "birch"))

    got = _blocks(_page(_node("s", "section", frame)))

    assert [(b.node.local_id, b.container, b.text) for b in got] == [
        ("tf", "body", "amberbirch")
    ]


def test_page_blocks_box_is_the_union_of_the_subtree():
    page = _page(_node("s", "section", _paragraph("p", "amber", "birch")))

    (block,) = _blocks(page, {
        "p.r0": (100, 200, 300, 400), "p.r1": (50, 250, 250, 500), "s": (0, 0, 999, 999),
    })

    assert block.box == (50, 200, 300, 500)


def test_page_blocks_tokens_sum_run_tokens_and_encode_only_missing_runs():
    page = _page(_node("s", "section", _paragraph("p", "amber birch", "cedar dune elm")))
    tokenizer = _Tokenizer()

    (block,) = _blocks(page, run_tokens={"p.r0": 7}, tokenizer=tokenizer)

    assert block.tokens == 7 + 3
    assert tokenizer.encoded == ["cedar dune elm"]


def test_page_blocks_text_is_the_normalised_run_text():
    page = _page(_node("s", "section", _paragraph("p", "  Page  1", "2 of 3 ")))

    (block,) = _blocks(page)

    assert block.text == "Page # of #"


@pytest.mark.parametrize(
    ("child", "flag"),
    [("inline_image", "image"), ("floating_image", "image"), ("field", "field"),
     ("note_ref", "note_ref")],
)
def test_page_blocks_flags_come_from_the_subtree(child, flag):
    page = _page(_node("s", "section", _node("p", "paragraph", _node("x", child))))

    (block,) = _blocks(page)

    assert {name: getattr(block, name) for name in ("image", "field", "note_ref")} == {
        name: name == flag for name in ("image", "field", "note_ref")
    }


BOX = (100, 100, 200, 200)


def test_block_visible_without_a_box_is_false():
    page = _page(_node("s", "section", _paragraph("p", "amber")))

    (block,) = _blocks(page)

    assert block.box is None
    assert not block.visible


@pytest.mark.parametrize(
    ("paragraph", "visible"),
    [
        (_node("p", "paragraph"), False),
        (_paragraph("p", "amber"), True),
        (_node("p", "paragraph", _node("x", "inline_image")), True),
        (_node("p", "paragraph", _node("x", "field")), True),
        (_node("p", "paragraph", _node("x", "note_ref")), False),
    ],
)
def test_block_visible_with_a_box_needs_text_picture_or_field(paragraph, visible):
    (block,) = _blocks(_page(_node("s", "section", paragraph)), {"p": BOX})

    assert block.visible is visible


@pytest.mark.parametrize("break_type", ["page_break", "column_break"])
def test_block_visible_break_is_false(break_type):
    page = _page(_node("s", "section", _node("b", break_type)))

    (block,) = _blocks(page, {"b": BOX})

    assert not block.visible


# --- run_token_counts ------------------------------------------------------------------


def _token_page(second_run_extra=()):
    """section > paragraph > (run, run); model ids differ from the parser's `n<k>`.
    `second_run_extra` are packed ids put into the second run's text."""
    vocabulary = gold.VOCABULARY

    def structural(name):
        return vocabulary.pack(cv.StructuralRef(local_id=ev.TOKEN_IDS[name]))

    def word(native_id):
        return vocabulary.pack(cv.QwenRef(native_id=native_id))

    tokens: list[int] = [structural("FRAGMENT_BEGIN")]
    opened: dict[str, int] = {}
    states = []

    def open_(model_id, node_type, parent):
        opened[model_id] = len(tokens)
        states.append((model_id, node_type, parent))
        tokens.append(structural(ev.OPEN_TOKEN[node_type]))

    closed: dict[str, int] = {}

    def close(model_id, node_type):
        closed[model_id] = len(tokens)
        tokens.append(structural(ev.CLOSE_TOKEN[node_type]))

    def text(*ids, extra=()):
        tokens.append(structural("TEXT_BEGIN"))
        tokens.extend(word(i) for i in ids)
        tokens.extend(extra)
        tokens.append(structural("TEXT_END"))

    open_("m0", "section", None)
    open_("m1", "paragraph", "m0")
    open_("m2", "run", "m1")
    text(1, 2, 3)
    text(4)
    close("m2", "run")
    open_("m3", "run", "m1")
    text(5, 6, extra=second_run_extra)
    close("m3", "run")
    close("m1", "paragraph")
    close("m0", "section")
    tokens.append(structural("END_FRAGMENT"))
    node_states = tuple(
        sealed.NodeStateProjection(
            model_id, "opened_node", node_type, parent,
            open_event_index=opened[model_id], close_event_index=closed[model_id],
        )
        for model_id, node_type, parent in states
    )
    return SimpleNamespace(accepted_tokens=tuple(tokens), node_states=node_states)


def test_run_token_counts_counts_text_tokens_between_open_and_close():
    page = _token_page()
    parser_ids = {"m0": "n0", "m1": "n1", "m2": "n2", "m3": "n3"}

    got = sb.run_token_counts(page, parser_ids, gold.VOCABULARY)

    assert got == {"n2": 4, "n3": 2}


def test_run_token_counts_keys_are_the_ids_of_the_parsed_tree():
    page = _token_page()
    parser_ids = sa.parser_local_ids_by_model_id(page, vocabulary=gold.VOCABULARY)

    class Decoder:
        def decode(self, ids):
            return "w" * len(ids)

    tree = hy.from_token_ids(
        page.accepted_tokens, vocabulary=gold.VOCABULARY, tokenizer=Decoder(),
        typed_by_anchor={}, page_input=PAGE_INPUT,
    )
    got = sb.run_token_counts(page, parser_ids, gold.VOCABULARY)

    (paragraph,) = tree.sections[0].children
    assert got == {paragraph.children[0].local_id: 4, paragraph.children[1].local_id: 2}


def test_run_token_counts_counts_byte_fallback_tokens():
    pack = gold.VOCABULARY.pack
    frame = (
        pack(cv.ByteControlRef(kind="byte_begin")),
        pack(cv.ByteValueRef(value=0xC3)),
        pack(cv.ByteValueRef(value=0xA9)),
        pack(cv.ByteControlRef(kind="byte_end")),
    )
    parser_ids = {"m0": "n0", "m1": "n1", "m2": "n2", "m3": "n3"}

    got = sb.run_token_counts(_token_page(frame), parser_ids, gold.VOCABULARY)

    assert got == {"n2": 4, "n3": 2 + len(frame)}


# --- same_block ------------------------------------------------------------------------


def _moved(box, *, top=0, bottom=0, left=0, width=0):
    x1, y1, x2, y2 = box
    return (x1 + left, y1 + top, x2 + left + width, y2 + bottom)


BASE = (100_000, 50_000, 300_000, 70_000)


@pytest.mark.parametrize(("side", "edge"), [("header", "top"), ("footer", "bottom")])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    ("exact", "delta", "expected"),
    [(False, 12_000, True), (False, 12_001, False), (True, 8_000, True), (True, 8_001, False)],
)
def test_same_block_edge_difference_threshold(side, edge, sign, exact, delta, expected):
    other = _block("amber lantern", _moved(BASE, **{edge: sign * delta}))

    assert sb.same_block(_block("amber lantern", BASE), other, side, exact=exact) is expected


@pytest.mark.parametrize(("side", "other_edge"), [("header", "bottom"), ("footer", "top")])
def test_same_block_the_other_edge_is_ignored(side, other_edge):
    other = _block("amber lantern", _moved(BASE, **{other_edge: 500_000}))

    assert sb.same_block(_block("amber lantern", BASE), other, side)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("abcdefghij", "abcdefghiX", True),  # ratio 0.9
        ("abcdefghijklmnopqrs", "abcdefghijklmnopqXY", False),  # ratio 0.894
        ("abcdef", "abcdefg", True),  # shorter side 6 characters
        ("abcde", "abcdef", False),  # ratio 0.909, shorter side 5 characters
        ("abcde", "abcde", True),  # equal text needs no minimum length
    ],
)
def test_same_block_similar_text_threshold(first, second, expected):
    assert sb.same_block(_block(first), _block(second), "header") is expected


def test_same_block_long_text_similarity_has_no_autojunk():
    text = "ab" * 150

    # the first character differs: with autojunk every other one is "popular" and nothing matches
    assert sb.same_block(_block(text), _block("c" + text[1:]), "header")


def test_same_block_exact_refuses_a_similar_text():
    first, second = _block("abcdefghijklmnopqrst"), _block("abcdefghijklmnopqrsX")  # 0.95

    assert sb.same_block(first, second, "header")
    assert not sb.same_block(first, second, "header", exact=True)


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"left": 14_999}, True),
        ({"left": 15_000}, False),
        ({"left": -15_000}, False),
        ({"width": 19_999}, True),
        ({"width": 20_000}, False),
        ({"width": -20_000}, False),
    ],
)
def test_same_block_textless_geometry_threshold(exact, kwargs, expected):
    first = _block(box=BASE, image=True)
    second = _block(box=_moved(BASE, **kwargs), image=True)

    assert sb.same_block(first, second, "header", exact=exact) is expected


def test_same_block_textless_picture_flag_differs_is_false():
    assert not sb.same_block(_block(image=True), _block(image=False), "header")


@pytest.mark.parametrize("exact", [False, True])
def test_same_block_field_only_blocks_without_a_picture_match(exact):
    page = _page(_node("s", "section", _node("p", "paragraph", _node("x", "field"))))
    (first,) = _blocks(page, {"p": BASE})
    (second,) = _blocks(page, {"p": BASE})

    assert (first.text, first.image) == ("", False)
    assert sb.same_block(first, second, "footer", exact=exact)


@pytest.mark.parametrize("exact", [False, True])
def test_same_block_text_on_one_side_only_is_false(exact):
    with_text, without = _block("amber lantern", image=True), _block("", image=True)

    assert not sb.same_block(with_text, without, "header", exact=exact)
    assert not sb.same_block(without, with_text, "header", exact=exact)


def test_same_block_block_without_a_box_is_false():
    assert not sb.same_block(_block("amber", None), _block("amber"), "header")
    assert not sb.same_block(_block("amber"), _block("amber", None), "footer")


def test_same_block_unknown_side_is_refused():
    with pytest.raises(ValueError, match="side"):
        sb.same_block(_block("amber"), _block("amber"), "body")


# --- same_picture ----------------------------------------------------------------------


def _png(*inked, size=(400, 400)):
    """A white page with black rectangles (x, y, width, height) given in pixels of the page
    reduced 4x, so each one stays sharp there."""
    image = Image.new("L", size, 255)
    draw = ImageDraw.Draw(image)
    for x, y, width, height in inked:
        draw.rectangle((4 * x, 4 * y, 4 * (x + width) - 1, 4 * (y + height) - 1), fill=0)
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def _raster(*inked, size=(400, 400)):
    return sb.PageSource({}, {}, sb.PageRaster(_png(*inked, size=size)))


def _picture(box):
    return _block("", box, image=True)


HALF = (0, 0, 500_000, 500_000)  # pixels 0..50 of the 100 px reduced page, both ends inclusive
SQUARE = (0, 0, 20, 20)  # 400 px of ink


def test_same_picture_identical_pictures_in_slightly_different_boxes():
    first, second = _picture(HALF), _picture((10_000, 10_000, 510_000, 505_000))

    assert sb.same_picture(first, _raster(SQUARE), second, _raster(SQUARE))


def test_same_picture_different_pictures_at_the_same_place():
    block = _picture(HALF)

    assert not sb.same_picture(block, _raster(SQUARE), block, _raster((25, 25, 20, 20)))


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        (((30, 0, 20, 5),), True),  # 100 of 500 inked pixels differ: 0.20
        (((30, 0, 20, 5), (30, 10, 1, 1)), False),  # 101 of 501: just over
    ],
)
def test_same_picture_ink_difference_threshold(extra, expected):
    block = _picture(HALF)

    assert sb.same_picture(block, _raster(SQUARE), block, _raster(SQUARE, *extra)) is expected


@pytest.mark.parametrize(("column", "expected"), [(50, False), (51, True)])
def test_same_picture_is_compared_on_the_intersection_of_the_boxes_end_included(column, expected):
    narrow, wide = _picture(HALF), _picture((0, 0, 600_000, 500_000))
    other = (column, 0, 1, 50)  # 50 px of ink against 100 of the common one; `wide` holds both

    got = sb.same_picture(
        narrow, _raster((0, 0, 10, 10)), wide, _raster((0, 0, 10, 10), other)
    )

    assert got is expected


SHORT = (0, 0, 500_000, 200_000)  # rows 0..20 of the 100 px reduced page
TALL = (0, 0, 500_000, 350_000)  # the same box, drawn down to row 35


def test_same_picture_one_box_extended_over_other_text_still_matches():
    logo = (0, 0, 20, 10)
    first = _raster(logo, (0, 25, 40, 3))
    second = _raster(logo, (0, 29, 25, 3))  # other text under the same logo

    assert sb.same_picture(_picture(SHORT), first, _picture(TALL), second)
    assert sb.same_picture(_picture(TALL), second, _picture(SHORT), first)


def test_same_picture_different_pictures_in_boxes_of_different_height_do_not_match():
    first = _raster((0, 0, 20, 10))
    second = _raster((25, 5, 20, 10))

    assert not sb.same_picture(_picture(SHORT), first, _picture(TALL), second)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ((0, 200_000), (0, 400_000), True),  # exactly half of the union's height
        ((0, 200_000), (0, 400_001), False),
        ((100_000, 300_000), (200_000, 400_000), False),  # a third
    ],
)
def test_same_picture_common_height_threshold(first, second, expected):
    a, b = (_picture((0, top, 500_000, bottom)) for top, bottom in (first, second))
    raster = _raster((0, 0, 50, 40))

    assert sb.same_picture(a, raster, b, raster) is expected
    assert sb.same_picture(b, raster, a, raster) is expected


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ((0, 200_000), (0, 400_000), True),  # exactly half of the union's width
        ((0, 200_000), (0, 400_001), False),
        ((100_000, 300_000), (200_000, 400_000), False),  # a third
    ],
)
def test_same_picture_common_width_threshold(first, second, expected):
    a, b = (_picture((left, 0, right, 500_000)) for left, right in (first, second))
    raster = _raster((0, 0, 40, 50))

    assert sb.same_picture(a, raster, b, raster) is expected
    assert sb.same_picture(b, raster, a, raster) is expected


@pytest.mark.parametrize(
    "other",
    [(300_000, 0, 500_000, 200_000), (200_000, 0, 400_000, 200_000)],
    ids=["apart", "touching"],
)
def test_same_picture_boxes_without_a_common_area_are_false(other):
    raster = _raster((0, 0, 50, 20))  # ink across both boxes

    assert not sb.same_picture(
        _picture((0, 0, 200_000, 200_000)), raster, _picture(other), raster
    )


def test_same_picture_pages_that_differ_by_a_pixel():
    block = _picture((0, 0, 1_000_000, 1_000_000))

    assert sb.same_picture(block, _raster(SQUARE), block, _raster(SQUARE, size=(404, 404)))


def test_same_picture_without_a_raster_is_false():
    block, bare = _picture(HALF), sb.PageSource({}, {})

    assert bare.raster is None
    assert not sb.same_picture(block, bare, block, _raster(SQUARE))
    assert not sb.same_picture(block, _raster(SQUARE), block, bare)
    assert not sb.same_picture(block, bare, block, bare)


@pytest.mark.parametrize("png", [b"", b"not a picture", _png(SQUARE)[:60]])
def test_same_picture_raster_that_does_not_decode_is_false(png):
    block, broken = _picture(HALF), sb.PageSource({}, {}, sb.PageRaster(png))

    assert not sb.same_picture(block, broken, block, _raster(SQUARE))
    assert not sb.same_picture(block, _raster(SQUARE), block, broken)
    assert not sb.same_picture(block, broken, block, broken)


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((408, 400), True),  # reduced pages 2 px wider
        ((400, 408), True),
        ((412, 400), False),  # 3 px
        ((400, 412), False),
    ],
)
def test_same_picture_page_size_difference_threshold(size, expected):
    block, first, second = _picture(HALF), _raster(SQUARE), _raster(SQUARE, size=size)

    assert sb.same_picture(block, first, block, second) is expected
    assert sb.same_picture(block, second, block, first) is expected


CORNER = (800_000, 60_000, 900_000, 80_000)
# A4 portrait and landscape, a different logo inside `CORNER` on each; the crop of the common
# size of the two misses both
PORTRAIT_LOGO = ((80, 10, 10, 1), (400, 564))
LANDSCAPE_LOGO = ((113, 6, 13, 2), (564, 400))


def test_same_picture_portrait_against_landscape_is_false():
    block = _picture(CORNER)
    portrait = _raster(PORTRAIT_LOGO[0], size=PORTRAIT_LOGO[1])
    landscape = _raster(LANDSCAPE_LOGO[0], size=LANDSCAPE_LOGO[1])

    assert not sb.same_picture(block, portrait, block, landscape)


def test_same_picture_two_crops_without_ink_are_not_the_same():
    block = _picture((500_000, 500_000, 600_000, 600_000))  # nothing is drawn there

    assert not sb.same_picture(block, _raster(SQUARE), block, _raster(SQUARE))


@pytest.mark.parametrize(
    "error",
    [OSError, UnidentifiedImageError, ValueError, SyntaxError, Image.DecompressionBombError],
)
def test_page_raster_ink_decode_error_returns_none(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error("bad raster")

    monkeypatch.setattr(Image, "open", fail)

    assert sb.PageRaster(b"").ink is None


def test_page_raster_ink_error_that_is_no_decode_error_propagates(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("a bug")

    monkeypatch.setattr(Image, "open", fail)

    with pytest.raises(RuntimeError):
        _ = sb.PageRaster(b"").ink


def test_page_raster_is_decoded_on_first_use_and_only_once(monkeypatch):
    opened = []
    real = Image.open

    def spy(*args, **kwargs):
        opened.append(1)
        return real(*args, **kwargs)

    block, first, second = _picture(HALF), _raster(SQUARE), _raster(SQUARE)
    monkeypatch.setattr(Image, "open", spy)

    assert opened == []
    for _ in range(3):
        assert sb.same_picture(block, first, block, second)

    assert len(opened) == 2


# --- constants -------------------------------------------------------------------------


def test_constants_record_is_canonical_json_without_floats():
    assert to_canonical_json(sb.constants_record()) == (
        b'{"edge_tolerance_ppm":12000,"exact_edge_tolerance_ppm":8000,'
        b'"left_tolerance_ppm":15000,"picture_max_diff_ppm":200000,'
        b'"picture_max_size_diff_px":2,"picture_min_common_height_pct":50,'
        b'"picture_min_common_width_pct":50,'
        b'"picture_reduce_factor":4,'
        b'"sides":["header","footer"],"similar_min_chars":6,'
        b'"text_similarity_min_ppm":900000,"width_tolerance_ppm":20000}'
    )


def test_same_block_quick_ratios_first_gives_the_result_of_ratio_alone():
    """The cheap upper bounds only skip work: on random near and far strings the answer is that
    of `ratio()` against the threshold."""
    rng = random.Random(7)
    answers = []
    for _ in range(3_000):
        a = "".join(rng.choice("abcde ") for _ in range(rng.randint(6, 30)))
        b = list(a)
        for _ in range(rng.randint(0, 6)):
            at = rng.randrange(len(b))
            b[at:at + rng.randint(0, 1)] = rng.choice(["", "a", "z", "zz"])
        b = "".join(b) if rng.random() < 0.8 else "".join(rng.sample(b, len(b)))
        if len(b) < sb.SIMILAR_MIN_CHARS or a == b:
            continue
        expected = (
            SequenceMatcher(None, a, b, autojunk=False).ratio() >= sb.TEXT_SIMILARITY_MIN
        )
        assert sb.same_block(_block(a), _block(b), "header") is expected, (a, b)
        answers.append(expected)

    assert answers.count(True) > 100 and answers.count(False) > 100
