"""`builder_chain.layout_expert_merge` rule 3 -- a table the main model missed replaces the MoE
paragraphs inside its crop (RFC004-ERRATA-016 E2 rule 3).

Fixtures are real P0 gold pages (`gold.gold_page`). The P0 corpus has no page with more than one
body paragraph, so a test adds copies of a paragraph to the raw document (new ids, new text), then
`canonicalize` and `gold_page` (the way `run._placeholder_hypothesis` makes a tree). Paragraph
boxes are a hand-written `boxes` mapping (parser id -> ppm). The "real door" assembles the result
and runs `ab.build_strict`."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from unflatten.assembly import assemble as asm
from unflatten.assembly import hypothesis as hy
from unflatten.assembly import policy as pol
from unflatten.ast.canonical_json import to_canonical_json
from unflatten.ast.canonicalizer import canonicalize
from unflatten.eval.builder_chain import gold
from unflatten.eval.builder_chain import layout_expert_merge as lem
from unflatten.eval import sealed_pages as sealed
from unflatten.layout_expert import ExpertBox, ExpertPage
from unflatten.model import ast_builder as ab
from unflatten.model.region_codec import Region
from unflatten.model.region_decode import RegionHypothesis
from unflatten.model.resource_recovery import exact_crop
from unflatten.table_reader import TableReading
from unflatten.table_reader.crop import TableCrop

# Pinned SHA-256 of to_canonical_json(lem.policy_record()). Computed once; never derived in the
# test. Re-pin on a deliberate change of the record (a later rule adds its own entries).
_POLICY_RECORD_SHA256 = "b172ec7444a6bec17282326a245da2568d2e483478e606971bc9ce2ec6926abc"

W_PX, H_PX = 2000, 3000
TEXTS = ("Intro line", "Alpha beta", "Gamma delta", "Outro line")
X0, X1 = 260_000, 880_000  # horizontal extent of every paragraph box (ppm)

# crop in ppm: x 250000..900000, y 300000..420000 -> px 500..1800, 900..1260
CROP_PPM = (250_000, 300_000, 900_000, 420_000)


def _px(ppm_box):
    x1, y1, x2, y2 = ppm_box
    return (x1 * W_PX // 1_000_000, y1 * H_PX // 1_000_000,
            x2 * W_PX // 1_000_000, y2 * H_PX // 1_000_000)


CROP = _px(CROP_PPM)

HTML_2X2 = (
    "<table><tr><td>Alpha beta</td><td>Gamma delta</td></tr>"
    "<tr><td></td><td></td></tr></table>"
)
HTML_ONE = "<table><tr><td>Alpha beta</td></tr></table>"
HTML_EXTRA = (
    "<table><tr><td>Alpha beta</td><td>Gamma delta</td></tr>"
    "<tr><td>Completely different words follow here</td>"
    "<td>and more of them for the precision check</td></tr></table>"
)
HTML_OTHER = "<table><tr><td>Zzzz qqqq</td><td>Xxxx wwww</td></tr></table>"
HTML_EMPTY_CELLS = "<table><tr><td></td><td></td></tr></table>"


def _png(dpi=300):
    buf = io.BytesIO()
    Image.new("RGB", (40, 60), "white").save(buf, "PNG", dpi=(dpi, dpi))
    return buf.getvalue()


PNG_300DPI = _png(300)


def _paragraph(pid, rid, text, template):
    node = copy.deepcopy(template)
    node["id"] = pid
    node["children"][0]["id"] = rid
    node["children"][0]["text"] = text
    return node


def _page_from(raw, extra_children, *, replace_children=None):
    raw = copy.deepcopy(raw)
    section = raw["sections"][0]
    section["children"] = (
        replace_children if replace_children is not None else section["children"]
    ) + extra_children
    canonical = canonicalize(raw)
    return canonical, gold.gold_page(canonical)


def _raw(fixture):
    return json.loads((gold.CORPUS / fixture).read_text())


def _four_paragraphs():
    raw = _raw("valid/minimal_paragraph.json")
    template = raw["sections"][0]["children"][0]
    kids = [_paragraph(f"p{i + 1}", f"r{i + 1}", TEXTS[i], template) for i in range(4)]
    return _page_from(raw, [], replace_children=kids)


CANONICAL, PAGE = _four_paragraphs()
# gold ids: n0 section, n1/n2 Intro, n3/n4 Alpha, n5/n6 Gamma, n7/n8 Outro
BOXES = {
    "n1": (X0, 100_000, X1, 150_000),
    "n3": (X0, 310_000, X1, 340_000),
    "n5": (X0, 360_000, X1, 400_000),
    "n7": (X0, 700_000, X1, 750_000),
}


def _expert(*table_boxes, error=None, pictures=(), headers=(), footers=()):
    return ExpertPage(
        (
            *(ExpertBox("table", 900_000, b) for b in table_boxes),
            *(ExpertBox("picture", 900_000, _px(b)) for b in pictures),  # pictures: ppm boxes
            *(ExpertBox("page_header", 900_000, _px(b)) for b in headers),  # ppm boxes
            *(ExpertBox("page_footer", 900_000, _px(b)) for b in footers),  # ppm boxes
        ),
        W_PX,
        H_PX,
        error,
    )


def _reading(html=HTML_2X2, *, box=CROP, k=0, error=None, hit_limit=False, crop=True):
    node = f"le.t{k}"
    return TableReading(
        node, TableCrop(node, box, "expert_new", ()) if crop else None, html, hit_limit, error
    )


def _merge(
    readings=None, *, boxes=(CROP,), assigned=0, error=None, pictures=(), headers=(), footers=(),
    story_classes=(),
):
    readings = [_reading()] if readings is None else readings
    return lem.MergeInput(
        _expert(*boxes, error=error, pictures=pictures, headers=headers, footers=footers),
        tuple(readings), assigned, story_classes,
    )


def _apply(page=PAGE, merge=None, *, boxes=BOXES, raster=PNG_300DPI):
    return lem.apply(page, merge or _merge(), boxes=boxes, raster=raster)


def _walk(node):
    yield node
    for child in node.children:
        yield from _walk(child)


def _body(h, index=0):
    return h.sections[index].children


def _find(h, local_id):
    return next(n for s in h.sections for n in _walk(s) if n.local_id == local_id)


def _assembled_ids(document, wanted):
    """parser id of a node -> id of the assembled node that owns it (page ordinal 0)."""
    found = {}

    def walk(node):
        for ordinal, parser_id in node.sources:
            if ordinal == 0 and parser_id in wanted:
                found[parser_id] = node.assembled_id
        for child in node.children:
            walk(child)

    for root in (*document.sections, *document.notes, *(s.node for s in document.stories)):
        walk(root)
    return found


def _strict(h, canonical=CANONICAL, recovered=None):
    """`recovered`: parser id -> RecoveredResource, mapped to assembled ids as `run.py` does."""
    document = asm.assemble([h], pol.POLICY_B0, profile=canonical["profile"])
    owners = _assembled_ids(document, recovered or {})
    mapped = {
        owners[pid]: dataclasses.replace(resource, slot=owners[pid])
        for pid, resource in (recovered or {}).items()
    }
    return ab.build_strict(
        document, recovered=mapped or None, profile=canonical["profile"],
        ast_version="0.1.0", document_id="d",
    )


def _texts(table):
    def cell_text(cell):
        return "\n".join("".join(r.text or "" for r in p.children) for p in cell.children)

    return [[cell_text(c) for c in row.children] for row in table.children]


# --- the real door ----------------------------------------------------------------------


def test_missed_table_replaces_the_paragraphs_inside_its_crop_and_builds_strictly():
    result = _apply()
    body = _body(result.hypothesis)
    assert [n.node_type for n in body] == ["paragraph", "table", "paragraph"]
    assert [body[0].local_id, body[2].local_id] == ["n1", "n7"]
    assert body[1].local_id == "le.t0"
    assert result.counts["layout_expert:table_new_inserted"] == 1
    assert result.counts["layout_expert:paragraphs_replaced"] == 2
    assert {"n3", "n4", "n5", "n6"} <= result.removed
    assert not ({"n1", "n2", "n7", "n8"} & result.removed)
    assert not any(k.startswith("layout_expert:paragraph_share_lt10") for k in result.counts)
    assert _texts(body[1]) == [["Alpha beta", "Gamma delta"], ["", ""]]
    assert _strict(result.hypothesis).status == "built"  # real door: assemble + build_strict


def test_new_table_geometry_comes_from_the_crop_in_mpt():
    table = _find(_apply().hypothesis, "le.t0")
    # crop 500..1800 px at 300 DPI -> x 500 px = 120000 mpt, width 1300 px = 312000 mpt
    assert table.typed["/layout/width/mode"] == "absolute"
    assert table.typed["/layout/width/value_mpt"] == 312_000
    assert table.typed["/layout/indent_mpt"] == 120_000 - 72_000
    assert [table.typed[f"/columns/{i}/width_mpt"] for i in range(2)] == [156_000, 156_000]
    assert sum(c.typed["/layout/width_mpt"] for c in table.children[0].children) == 312_000


def test_crop_left_of_the_margin_gets_indent_zero():
    box = _px((50_000, 300_000, 900_000, 420_000))  # x 100 px = 24000 mpt < margin 72000
    result = _apply(merge=_merge([_reading(box=box)], boxes=(box,)))
    assert _find(result.hypothesis, "le.t0").typed["/layout/indent_mpt"] == 0


def test_inserted_page_is_a_new_tree_and_the_input_is_untouched():
    before = [n.local_id for n in _body(PAGE)]
    result = _apply()
    assert result.hypothesis is not PAGE
    assert [n.local_id for n in _body(PAGE)] == before


# --- the share --------------------------------------------------------------------------


def test_paragraph_exactly_half_inside_stays_and_just_over_half_goes():
    half = dict(BOXES, n5=(X0, 400_000, X1, 440_000))  # 20000 of 40000 below the crop
    result = _apply(merge=_merge([_reading(HTML_ONE)]), boxes=half)
    assert [n.local_id for n in _body(result.hypothesis)] == ["n1", "le.t0", "n5", "n7"]
    assert result.counts["layout_expert:paragraphs_replaced"] == 1
    over = dict(BOXES, n5=(X0, 400_000, X1, 439_000))  # 20000 of 39000
    result = _apply(merge=_merge([_reading()]), boxes=over)
    assert [n.local_id for n in _body(result.hypothesis)] == ["n1", "le.t0", "n7"]


def test_inside_paragraphs_with_a_block_between_them_are_refused_not_contiguous():
    boxes = dict(BOXES, n7=(X0, 380_000, X1, 410_000))  # n3 and n7 inside ...
    boxes["n5"] = (X0, 500_000, X1, 540_000)  # ... n5 between them lies outside the crop
    html = "<table><tr><td>Alpha beta</td><td>Outro line</td></tr></table>"
    result = _apply(merge=_merge([_reading(html)]), boxes=boxes)
    assert result.hypothesis is PAGE
    assert result.counts["layout_expert:table_new_refused_not_contiguous"] == 1
    assert result.removed == frozenset()
    # without the block between them the same two paragraphs are replaced
    boxes["n5"] = (X0, 360_000, X1, 400_000)
    html = "<table><tr><td>Alpha beta</td><td>Gamma delta</td><td>Outro line</td></tr></table>"
    result = _apply(merge=_merge([_reading(html)]), boxes=boxes)
    assert [n.local_id for n in _body(result.hypothesis)] == ["n1", "le.t0"]


def _page_with_between(node):
    body = []
    for n in _body(PAGE):
        body.append(n)
        if n.local_id == "n3":
            body.append(node)
    return dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=tuple(body)),)
    )


def test_empty_paragraph_without_a_box_between_inside_paragraphs_is_absorbed():
    # MoE flattens a table with empty cells into paragraphs; an empty one has no region
    empty = hy.PageNode("E1", "paragraph", (), None, dict(_find(PAGE, "n3").typed))
    page = _page_with_between(empty)
    result = _apply(page)
    assert [n.local_id for n in _body(result.hypothesis)] == ["n1", "le.t0", "n7"]
    assert {"E1", "n3", "n5"} <= result.removed
    assert result.counts["layout_expert:table_new_inserted"] == 1
    assert _strict(result.hypothesis).status == "built"
    blank = hy.PageNode("E1", "paragraph", (hy.PageNode("E2", "run", (), "  ", {}),), None, {})
    result = _apply(_page_with_between(blank))  # whitespace is no text either
    assert [n.local_id for n in _body(result.hypothesis)] == ["n1", "le.t0", "n7"]
    assert {"E1", "E2"} <= result.removed


@pytest.mark.parametrize("kind", ["box", "text", "not_a_paragraph"])
def test_block_between_inside_paragraphs_that_is_not_empty_and_boxless_still_refuses(kind):
    run = hy.PageNode("E2", "run", (), "words", {})
    node = {
        "box": hy.PageNode("E1", "paragraph", (), None, {}),  # empty, but has a region
        "text": hy.PageNode("E1", "paragraph", (run,), None, {}),
        "not_a_paragraph": hy.PageNode("E1", "page_break", (), None, {}),
    }[kind]
    page = _page_with_between(node)
    boxes = dict(BOXES, E1=(X0, 500_000, X1, 540_000)) if kind == "box" else BOXES
    result = _apply(page, boxes=boxes)
    assert result.hypothesis is page
    assert result.counts["layout_expert:table_new_refused_not_contiguous"] == 1


def test_paragraph_box_is_the_union_of_its_runs():
    runs_only = {"n4": (X0, 310_000, X1, 340_000), "n6": (X0, 360_000, X1, 400_000)}
    result = _apply(boxes=runs_only)
    assert [n.local_id for n in _body(result.hypothesis)] == ["n1", "le.t0", "n7"]


def test_paragraph_without_a_box_is_not_inside():
    boxes = {k: v for k, v in BOXES.items() if k != "n5"}
    result = _apply(merge=_merge([_reading(HTML_ONE)]), boxes=boxes)
    assert [n.local_id for n in _body(result.hypothesis)] == ["n1", "le.t0", "n5", "n7"]


def test_share_histogram_counts_touching_paragraphs_in_four_bins():
    # crop y 300000..420000, boxes 100000 tall: overlaps 5 %, 10 %, 50 %, 90 %
    boxes = {
        "n1": (X0, 205_000, X1, 305_000),
        "n3": (X0, 210_000, X1, 310_000),
        "n5": (X0, 250_000, X1, 350_000),
        "n7": (X0, 330_000, X1, 430_000),
    }
    result = _apply(merge=_merge([_reading("<table><tr><td>Outro line</td></tr></table>")]),
                    boxes=boxes)
    for key in ("lt10", "10_50", "50_90", "ge90"):
        assert result.counts[f"layout_expert:paragraph_share_{key}"] == 1, key
    assert [n.local_id for n in _body(result.hypothesis)][:3] == ["n1", "n3", "n5"]


# --- refusals ---------------------------------------------------------------------------


def test_reader_text_beyond_the_paragraphs_is_refused_and_tree_is_the_same_object():
    result = _apply(merge=_merge([_reading(HTML_EXTRA)]))
    assert result.hypothesis is PAGE
    assert result.counts["layout_expert:table_new_refused_text_extra"] == 1
    assert result.removed == frozenset()


def test_reader_text_absent_from_the_paragraphs_is_refused_text_mismatch():
    result = _apply(merge=_merge([_reading(HTML_OTHER)]))
    assert result.hypothesis is PAGE
    assert result.counts["layout_expert:table_new_refused_text_mismatch"] == 1


def test_inside_paragraphs_without_text_while_the_reader_has_text_are_refused_text_extra():
    # the text checks of ERRATA-015 skip a table without text, so this is the only guard
    bare = tuple(dataclasses.replace(n, children=()) if n.local_id in ("n3", "n5") else n
                 for n in _body(PAGE))
    page = dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=bare),)
    )
    result = _apply(page)
    assert result.hypothesis is page
    assert result.counts["layout_expert:table_new_refused_text_extra"] == 1
    assert result.counts["layout_expert:table_new_refused_no_style"] == 0
    # whitespace-only text is no text either
    blank = tuple(
        dataclasses.replace(n, children=(dataclasses.replace(n.children[0], text="  "),))
        if n.local_id in ("n3", "n5") else n for n in _body(PAGE)
    )
    page = dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=blank),)
    )
    assert _apply(page).counts["layout_expert:table_new_refused_text_extra"] == 1


def test_empty_crop_with_reader_text_is_refused_text_extra():
    box = _px((250_000, 500_000, 900_000, 600_000))
    result = _apply(merge=_merge([_reading(box=box)], boxes=(box,)))
    assert result.hypothesis is PAGE
    assert result.counts["layout_expert:table_new_refused_text_extra"] == 1


def test_empty_crop_with_empty_cells_inserts_the_table_by_position():
    box = _px((250_000, 500_000, 900_000, 600_000))
    result = _apply(merge=_merge([_reading(HTML_EMPTY_CELLS, box=box)], boxes=(box,)))
    assert [n.local_id for n in _body(result.hypothesis)] == ["n1", "n3", "n5", "le.t0", "n7"]
    assert result.counts["layout_expert:table_new_inserted"] == 1
    assert "layout_expert:paragraphs_replaced" not in result.counts
    assert result.removed == frozenset()
    table = _find(result.hypothesis, "le.t0")
    assert _texts(table) == [["", ""]]
    # the empty cell paragraph is typed like the nearest body paragraph
    assert table.children[0].children[0].children[0].typed == _find(PAGE, "n5").typed
    assert _strict(result.hypothesis).status == "built"


def test_empty_crop_goes_before_a_block_that_starts_below_its_top_edge_only():
    box = _px((250_000, 500_000, 900_000, 600_000))
    reading = _merge([_reading(HTML_EMPTY_CELLS, box=box)], boxes=(box,))
    starts_at_the_top_edge = dict(BOXES, n7=(X0, 500_000, X1, 800_000))  # 1/3 inside: stays
    result = _apply(merge=reading, boxes=starts_at_the_top_edge)
    assert [n.local_id for n in _body(result.hypothesis)][-2:] == ["n7", "le.t0"]
    starts_just_below = dict(BOXES, n7=(X0, 500_001, X1, 800_000))
    result = _apply(merge=reading, boxes=starts_just_below)
    assert [n.local_id for n in _body(result.hypothesis)][-2:] == ["le.t0", "n7"]


def test_empty_crop_below_every_block_goes_to_the_end_of_the_body():
    box = _px((250_000, 800_000, 900_000, 900_000))
    result = _apply(merge=_merge([_reading(HTML_EMPTY_CELLS, box=box)], boxes=(box,)))
    assert [n.local_id for n in _body(result.hypothesis)] == ["n1", "n3", "n5", "n7", "le.t0"]
    assert _strict(result.hypothesis).status == "built"


def test_empty_crop_on_a_page_without_a_paragraph_is_refused_no_style():
    bare = dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=()),)
    )
    result = _apply(bare, _merge([_reading(HTML_EMPTY_CELLS)]), boxes={})
    assert result.hypothesis is bare
    assert result.counts["layout_expert:table_new_refused_no_style"] == 1


@pytest.mark.parametrize("node_type", ["list", "table", "text_frame"])
def test_other_block_in_the_crop_is_refused_foreign_content(node_type):
    n5 = _find(PAGE, "n5")
    block = hy.PageNode("X1", node_type, (n5,), None, {})
    body = tuple(block if n.local_id == "n5" else n for n in _body(PAGE))
    page = dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=body),)
    )
    result = _apply(page)
    assert result.hypothesis is page
    assert result.counts["layout_expert:table_new_refused_foreign_content"] == 1


def _page_with_container(node_type):
    """Body n1, n3 (its text holds both texts), container X1 holding n5 and the far n7."""
    n3 = _find(PAGE, "n3")
    run = dataclasses.replace(n3.children[0], text="Alpha beta Gamma delta")
    n3 = dataclasses.replace(n3, children=(run,))
    items = (
        (hy.PageNode("I1", "list_item", (_find(PAGE, "n5"),), None, {}),
         hy.PageNode("I2", "list_item", (_find(PAGE, "n7"),), None, {}))
        if node_type == "list" else (_find(PAGE, "n5"), _find(PAGE, "n7"))
    )
    block = hy.PageNode("X1", node_type, items, None, {})
    body = (_find(PAGE, "n1"), n3, block)
    return dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=body),)
    )


@pytest.mark.parametrize("node_type", ["list", "header", "footer"])
def test_paragraph_in_a_list_or_story_inside_the_crop_is_refused_foreign_content(node_type):
    # the container as a whole is only ~10 % in the crop, but its paragraph n5 is entirely in it:
    # replacing n3 alone would duplicate n5's text in Word
    page = _page_with_container(node_type)
    result = _apply(page, _merge([_reading(HTML_2X2)]))
    assert result.hypothesis is page
    assert result.counts["layout_expert:table_new_refused_foreign_content"] == 1


def test_paragraph_in_a_note_inside_the_crop_is_refused_foreign_content():
    far = hy.PageNode("F2", "paragraph", (), None, {})
    note = hy.PageNode("F1", "footnote", (_find(PAGE, "n5"), far), None, {})
    body = tuple(n for n in _body(PAGE) if n.local_id != "n5")
    page = dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=body),), notes=(note,)
    )
    boxes = dict(BOXES, F2=(X0, 800_000, X1, 990_000))  # the note as a whole: ~10 % in the crop
    result = _apply(page, _merge([_reading(HTML_ONE)]), boxes=boxes)
    assert result.hypothesis is page
    assert result.counts["layout_expert:table_new_refused_foreign_content"] == 1


def test_list_with_a_minor_share_in_the_crop_does_not_refuse():
    n7 = _find(PAGE, "n7")
    block = hy.PageNode("X1", "list", (n7,), None, {})
    body = tuple(block if n.local_id == "n7" else n for n in _body(PAGE))
    page = dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=body),)
    )
    boxes = dict(BOXES, n7=(X0, 410_000, X1, 450_000))  # 10000 of 40000 in the crop: 25 %
    assert _apply(page, boxes=boxes).counts["layout_expert:table_new_inserted"] == 1
    boxes = dict(BOXES, n7=(X0, 400_000, X1, 440_000))  # exactly half: stays
    assert _apply(page, boxes=boxes).counts["layout_expert:table_new_inserted"] == 1


def test_block_outside_the_crop_does_not_refuse():
    n7 = _find(PAGE, "n7")
    block = hy.PageNode("X1", "list", (n7,), None, {})
    body = tuple(block if n.local_id == "n7" else n for n in _body(PAGE))
    page = dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=body),)
    )
    assert _apply(page).counts["layout_expert:table_new_inserted"] == 1


def test_footnote_in_the_crop_is_refused_foreign_content():
    note = hy.PageNode("F1", "footnote", (), None, {})
    page = dataclasses.replace(PAGE, notes=(note,))
    result = _apply(page, boxes=dict(BOXES, F1=(X0, 320_000, X1, 340_000)))
    assert result.hypothesis is page
    assert result.counts["layout_expert:table_new_refused_foreign_content"] == 1
    quarter = dict(BOXES, F1=(X0, 410_000, X1, 450_000))  # 25 % in the crop: no refusal
    assert _apply(page, boxes=quarter).counts["layout_expert:table_new_inserted"] == 1
    half = dict(BOXES, F1=(X0, 400_000, X1, 440_000))  # exactly half: no refusal
    assert _apply(page, boxes=half).counts["layout_expert:table_new_inserted"] == 1


def test_paragraphs_in_two_sections_are_refused_foreign_content():
    first = dataclasses.replace(PAGE.sections[0], children=_body(PAGE)[:2])
    second = dataclasses.replace(PAGE.sections[0], local_id="n90", children=_body(PAGE)[2:])
    page = dataclasses.replace(PAGE, sections=(first, second))
    result = _apply(page)
    assert result.hypothesis is page
    assert result.counts["layout_expert:table_new_refused_foreign_content"] == 1


def test_raster_without_300_dpi_is_refused_no_width():
    for raster in (_png(96), None, b"not an image"):
        result = _apply(raster=raster)
        assert result.hypothesis is PAGE, raster
        assert result.counts["layout_expert:table_new_refused_no_width"] == 1


def test_image_in_a_replaced_paragraph_is_refused_by_the_reader_policy():
    image = hy.PageNode("IMG", "inline_image", (), None, {})
    n5 = _find(PAGE, "n5")
    n5 = dataclasses.replace(n5, children=(*n5.children, image))
    body = tuple(n5 if n.local_id == "n5" else n for n in _body(PAGE))
    page = dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=body),)
    )
    result = _apply(page)
    assert result.hypothesis is page
    assert result.counts["layout_expert:table_new_refused_has_image"] == 1


@pytest.mark.parametrize(
    ("reading", "reason"),
    [
        (_reading(error="OutOfMemoryError"), "read_error"),
        (_reading(hit_limit=True), "hit_limit"),
        (_reading(crop=False), "no_crop"),
        (_reading(None), "no_reading"),
        (_reading("<p>no table</p>"), "no_table"),
        (_reading("<table><tr><td>Alpha beta</td><td><table><tr><td>x</td></tr></table></td>"
                  "</tr></table>"), "nested"),
        (_reading("<table><tr><td>Alpha beta</td><td colspan=3>Gamma delta</td></tr>"
                  "<tr><td>x</td></tr></table>"), "bad_grid"),
    ],
)
def test_reader_refusals_are_counted_per_reason_and_leave_the_tree(reading, reason):
    result = _apply(merge=_merge([reading]))
    assert result.hypothesis is PAGE
    assert result.counts[f"layout_expert:table_new_refused_{reason}"] == 1
    assert result.counts["layout_expert:table_new_inserted"] == 0


def test_refusal_names_cover_those_of_the_reader_policy():
    from unflatten.eval.builder_chain import table_reader_replace as trr

    assert set(trr.REFUSALS) <= set(lem.REFUSALS)
    first_four = ("read_error", "hit_limit", "no_crop", "no_reading")
    assert lem.REFUSALS[:4] == trr.REFUSALS[:4] == first_four
    assert {"foreign_content", "not_contiguous"} <= set(lem.REFUSALS)


def test_a_refused_reading_does_not_stop_the_next_one():
    other = _px((250_000, 690_000, 900_000, 760_000))
    boxes = (CROP, other)
    readings = [
        _reading(HTML_OTHER, k=0),
        _reading("<table><tr><td>Outro line</td></tr></table>", box=other, k=1),
    ]
    result = _apply(merge=_merge(readings, boxes=boxes))
    ids = [n.local_id for n in _body(result.hypothesis)]
    assert ids == ["n1", "n3", "n5", "le.t1"]
    assert result.counts["layout_expert:table_new_refused_text_mismatch"] == 1
    assert result.counts["layout_expert:table_new_inserted"] == 1


def test_two_new_tables_are_inserted_one_after_the_other():
    other = _px((250_000, 690_000, 900_000, 760_000))
    readings = [
        _reading(HTML_2X2, k=0),
        _reading("<table><tr><td>Outro line</td></tr></table>", box=other, k=1),
    ]
    result = _apply(merge=_merge(readings, boxes=(CROP, other)))
    assert [n.local_id for n in _body(result.hypothesis)] == ["n1", "le.t0", "le.t1"]
    assert result.counts["layout_expert:table_new_inserted"] == 2
    assert result.counts["layout_expert:paragraphs_replaced"] == 3
    assert _strict(result.hypothesis).status == "built"


# --- the style --------------------------------------------------------------------------


def _page_with_a_table():
    raw = _raw("valid/simple_table_2x2.json")
    table = raw["sections"][0]["children"][0]
    table["rows"][0]["cells"][0]["layout"]["padding"]["left_mpt"] = 2222
    template = _raw("valid/minimal_paragraph.json")["sections"][0]["children"][0]
    extra = [_paragraph(f"q{i}", f"qr{i}", TEXTS[i + 1], template) for i in range(2)]
    return _page_from(raw, extra)


def test_style_comes_from_another_table_of_the_page_when_there_is_one():
    canonical, page = _page_with_a_table()
    ids = [n.local_id for n in _body(page)]
    paragraph_ids = ids[1:]  # after the table n1
    boxes = {paragraph_ids[0]: (X0, 310_000, X1, 340_000),
             paragraph_ids[1]: (X0, 360_000, X1, 400_000)}
    result = _apply(page, _merge([_reading(HTML_2X2)]), boxes=boxes)
    table = _find(result.hypothesis, "le.t0")
    assert table.children[0].children[0].typed["/layout/padding/left_mpt"] == 2222
    # a second reader cell has no helper cell at its index: it takes the first one's style
    assert table.children[0].children[1].typed["/layout/padding/left_mpt"] == 2222
    assert table.typed["/layout/alignment"] == "left" and "/style/borders" in table.typed
    # geometry is the crop's, whatever the other table had (it is auto width, autofit on)
    assert _find(page, "n1").typed["/layout/autofit"] is True
    assert table.typed["/layout/autofit"] is False
    assert table.typed["/layout/width/mode"] == "absolute"
    assert _find(result.hypothesis, "n1") is _find(page, "n1")  # the other table is untouched
    assert _strict(result.hypothesis, canonical).status == "built"


def test_default_style_builds_strictly_and_carries_single_borders():
    result = _apply()
    cell = _find(result.hypothesis, "le.t0").children[0].children[0]
    assert cell.typed["/layout/padding/left_mpt"] == 5400
    assert cell.typed["/layout/padding/right_mpt"] == 5400
    built = _strict(result.hypothesis)
    assert built.status == "built" and built.issues == ()
    table = next(n for n in built.ast["sections"][0]["children"] if n["type"] == "table")
    borders = table["rows"][0]["cells"][0]["style"]["borders"]
    for side in ("top", "right", "bottom", "left"):
        assert borders[side] == {"style": "single", "width_mpt": 500, "color": "#000000"}
    assert table["rows"][0]["layout"]["height"]["mode"] == "auto"
    assert table["layout"]["autofit"] is False


# --- expert error, counts ----------------------------------------------------------------


def test_expert_error_changes_nothing_and_is_counted_once():
    result = _apply(merge=_merge([_reading()], error="ValueError"))
    assert result.hypothesis is PAGE
    assert dict(result.counts) == {"layout_expert:expert_error": 1}
    assert result.removed == frozenset() and not result.region_edits and not result.new_images


def test_expert_that_found_nothing_is_not_an_error():
    result = _apply(merge=_merge([], boxes=()))
    assert result.hypothesis is PAGE
    assert result.counts["layout_expert:expert_error"] == 0
    assert dict(result.counts) == {}


def test_tables_seen_and_skipped_overlap_are_counted():
    merge = _merge([_reading()], boxes=(CROP, (10, 10, 20, 20), (30, 30, 40, 40)), assigned=1)
    result = _apply(merge=merge)
    assert result.counts["layout_expert:tables_seen"] == 3
    assert result.counts["layout_expert:table_skipped_overlap"] == 1


def test_merge_input_requires_the_assigned_table_count_explicitly():
    with pytest.raises(TypeError):
        lem.MergeInput(_expert(CROP), (_reading(),))


def test_unused_result_slots_are_empty_for_rule_3():
    result = _apply()
    assert dict(result.region_edits) == {} and dict(result.new_images) == {}


# --- rule 2: pictures ---------------------------------------------------------------------

IMG = "n3"  # the inline image of valid/inline_image_with_resource.json (n1 paragraph, n2 run)
CANONICAL_IMG, PAGE_IMG = _page_from(_raw("valid/inline_image_with_resource.json"), [])
MOE_IMG_BOX = (300_000, 500_000, 700_000, 600_000)  # 400000 x 100000 ppm
HALF = (300_000, 500_000, 700_000, 550_000)  # IoU with MOE_IMG_BOX exactly 0.5
JUST_BELOW_HALF = (300_000, 500_000, 700_000, 549_000)  # IoU 0.49
INK = (190, 30, 30)


def _ppm(box_px):
    return tuple(round(v * 1_000_000 / d) for v, d in zip(box_px, (W_PX, H_PX, W_PX, H_PX)))


def _raster(*ppm_boxes, dpi=300):
    """A white page of W_PX x H_PX px with a dark rectangle at every box."""
    image = Image.new("RGB", (W_PX, H_PX), "white")
    for box in ppm_boxes:
        ImageDraw.Draw(image).rectangle(_px(box), fill=INK)
    buf = io.BytesIO()
    image.save(buf, "PNG", dpi=(dpi, dpi))
    return buf.getvalue()


def _pictures(*boxes, page=PAGE, boxes_map=BOXES, raster=None):
    merge = _merge([], boxes=(), pictures=boxes)
    return lem.apply(
        page, merge, boxes=boxes_map, raster=_raster(*boxes) if raster is None else raster
    )


def _with_image_box(box):
    return {IMG: box}


def test_moe_image_overlapping_well_is_left_alone():
    result = _pictures(HALF, page=PAGE_IMG, boxes_map=_with_image_box(MOE_IMG_BOX))
    assert result.hypothesis is PAGE_IMG
    assert dict(result.region_edits) == {} and dict(result.new_images) == {}
    assert dict(result.counts) == {"layout_expert:picture_agrees": 1}


def test_imprecise_moe_image_gets_the_expert_box():
    result = _pictures(JUST_BELOW_HALF, page=PAGE_IMG, boxes_map=_with_image_box(MOE_IMG_BOX))
    assert result.region_edits == {IMG: JUST_BELOW_HALF}
    assert result.hypothesis is PAGE_IMG
    assert dict(result.counts) == {"layout_expert:picture_region_replaced": 1}
    assert dict(result.new_images) == {}


def test_expert_box_needs_a_crop_with_pixels_to_replace_the_moe_box():
    blank = (300_000, 590_000, 700_000, 600_000)  # on a page that has no ink there
    raster = _raster()  # a white page
    result = _pictures(blank, page=PAGE_IMG, boxes_map=_with_image_box(MOE_IMG_BOX), raster=raster)
    assert dict(result.region_edits) == {}
    assert dict(result.counts) == {"layout_expert:picture_refused_crop": 1}


def test_pairing_starts_at_iou_exactly_one_tenth_of_the_moe_box():
    moe = {IMG: MOE_IMG_BOX}
    tenth = (300_000, 590_000, 700_000, 600_000)  # inside the MoE box: IoU 40e8/400e8 = 0.1
    result = _pictures(tenth, page=PAGE_IMG, boxes_map=moe)
    assert result.region_edits == {IMG: tenth}
    below = (300_000, 591_000, 700_000, 600_000)  # IoU 0.09: another picture, not a better box
    result = _pictures(below, page=PAGE_IMG, boxes_map=moe)
    assert dict(result.region_edits) == {}
    assert result.counts["layout_expert:picture_moe_only"] == 1
    assert result.counts["layout_expert:picture_new_inserted"] == 1


def test_expert_box_overlapping_exactly_half_agrees_and_just_below_replaces():
    moe = _with_image_box(MOE_IMG_BOX)
    assert _pictures(HALF, page=PAGE_IMG, boxes_map=moe).counts["layout_expert:picture_agrees"] == 1
    below = (300_000, 500_000, 700_000, 549_000)
    assert _pictures(below, page=PAGE_IMG, boxes_map=moe).region_edits == {IMG: below}


def test_each_expert_box_pairs_at_most_once_and_the_best_overlap_goes_first():
    moe = _with_image_box(MOE_IMG_BOX)
    worse = (300_000, 500_000, 700_000, 530_000)  # IoU 0.3, listed second
    better = (300_000, 500_000, 700_000, 560_000)  # IoU 0.6
    result = _pictures(worse, better, page=PAGE_IMG, boxes_map=moe)
    assert result.counts["layout_expert:picture_agrees"] == 1  # `better` took the image
    assert dict(result.region_edits) == {}  # `worse` did not take the image second
    # `worse` is the same image as the MoE one (IoU 0.3 >= 0.1): refused, not a second image
    assert result.counts["layout_expert:picture_refused_same_image"] == 1
    assert result.counts["layout_expert:picture_new_inserted"] == 0
    assert dict(result.new_images) == {} and result.hypothesis is PAGE_IMG
    result = _pictures(better, worse, page=PAGE_IMG, boxes_map=moe)
    assert result.counts["layout_expert:picture_refused_same_image"] == 1


def test_expert_box_overlapping_a_moe_image_from_one_tenth_is_refused_as_the_same_image():
    # a MoE image that is already taken (paired, agrees) still holds its place
    moe = _with_image_box(MOE_IMG_BOX)
    own = (300_000, 500_000, 700_000, 560_000)  # pairs, agrees
    tenth = (300_000, 590_000, 700_000, 600_000)  # IoU exactly 0.1 with the MoE box, unpaired
    result = _pictures(own, tenth, page=PAGE_IMG, boxes_map=moe)
    assert result.counts["layout_expert:picture_refused_same_image"] == 1
    assert result.counts["layout_expert:picture_new_inserted"] == 0
    # a hair under a tenth is another picture
    below = (300_000, 591_000, 700_000, 600_000)
    result = _pictures(own, below, page=PAGE_IMG, boxes_map=moe)
    assert result.counts["layout_expert:picture_refused_same_image"] == 0
    assert result.counts["layout_expert:picture_new_inserted"] == 1


def test_second_expert_box_over_the_same_empty_spot_is_refused_as_the_same_image():
    first = NEW_PICTURE  # between n5 and n7, no MoE image there
    second = (260_000, 460_000, 740_000, 640_000)  # IoU with `first` far above 0.1
    result = _pictures(first, second)
    assert result.counts["layout_expert:picture_new_inserted"] == 1
    assert result.counts["layout_expert:picture_refused_same_image"] == 1
    assert sorted(result.new_images) == ["le.i0"]  # the first one in the expert's list wins
    assert [n.local_id for n in _body(result.hypothesis)].count("le.i0.p") == 1
    assert "le.i1.p" not in [n.local_id for n in _body(result.hypothesis)]
    # exactly a tenth of the first one is still the same picture; just below it is another
    top = (250_000, 450_000, 750_000, 650_000)  # 500000 x 200000
    tenth = (250_000, 640_000, 750_000, 650_000)  # inside `top`: 10000/200000 = 0.05 -> below
    apart = _pictures(top, tenth)
    assert apart.counts["layout_expert:picture_new_inserted"] == 2
    tenth = (250_000, 630_000, 750_000, 650_000)  # 20000/200000 = 0.1 exactly
    same = _pictures(top, tenth)
    assert same.counts["layout_expert:picture_refused_same_image"] == 1


def test_one_expert_box_pairs_with_one_moe_image_only():
    raw = _raw("valid/inline_image_with_resource.json")
    paragraph = raw["sections"][0]["children"][0]
    second = copy.deepcopy(paragraph["children"][1])
    second["id"] = "img2"
    paragraph["children"].append(second)
    _, page = _page_from(raw, [])
    boxes = {"n3": (300_000, 500_000, 700_000, 600_000), "n4": (300_000, 520_000, 700_000, 620_000)}
    result = _pictures((300_000, 520_000, 700_000, 620_000), page=page, boxes_map=boxes)
    assert result.counts["layout_expert:picture_agrees"] == 1
    assert result.counts["layout_expert:picture_moe_only"] == 1
    assert result.counts["layout_expert:picture_new_inserted"] == 0


def test_floating_image_is_a_moe_image_too():
    _, page = _page_from(_raw("visual_v1/valid/floating_image_anchored.json"), [])
    # gold ids: n3 floating image in the first paragraph, n5 in the second
    boxes = {"n3": MOE_IMG_BOX}
    result = _pictures(JUST_BELOW_HALF, page=page, boxes_map=boxes)
    assert result.region_edits == {"n3": JUST_BELOW_HALF}


def test_moe_image_without_expert_box_is_counted_and_unchanged():
    result = _pictures(page=PAGE_IMG, boxes_map=_with_image_box(MOE_IMG_BOX))
    assert result.hypothesis is PAGE_IMG
    assert dict(result.counts) == {"layout_expert:picture_moe_only": 1}
    assert dict(result.region_edits) == {}


def test_moe_image_without_a_box_is_not_counted():
    result = _pictures(page=PAGE_IMG, boxes_map={})
    assert dict(result.counts) == {}


NEW_PICTURE = (250_000, 450_000, 750_000, 650_000)  # between n5 (360..400k) and n7 (700k)


def test_picture_without_a_moe_image_becomes_an_inline_image_with_pixels():
    result = _pictures(NEW_PICTURE)
    assert [n.local_id for n in _body(result.hypothesis)] == [
        "n1", "n3", "n5", "le.i0.p", "n7"]
    paragraph = _find(result.hypothesis, "le.i0.p")
    assert paragraph.node_type == "paragraph" and paragraph.text is None
    image = _find(result.hypothesis, "le.i0")
    assert image.node_type == "inline_image" and image.children == ()
    assert paragraph.children == (image,)
    resource = result.new_images["le.i0"]
    assert resource.status == "resolved" and resource.mime_type == "image/png"
    # crop 500..1500 px x 1350..1950 px
    assert (resource.pixel_width, resource.pixel_height) == (1000, 600)
    assert image.typed == {
        "/alt_text": None,
        "/crop/left_ppm": 0, "/crop/top_ppm": 0, "/crop/right_ppm": 0, "/crop/bottom_ppm": 0,
        "/rotation_mdeg": 0,
        "/size/width_mpt": 1000 * 72_000 // 300,
        "/size/height_mpt": 600 * 72_000 // 300,
    }
    assert dict(result.counts) == {"layout_expert:picture_new_inserted": 1}
    assert dict(result.region_edits) == {}
    assert result.hypothesis is not PAGE
    built = _strict(result.hypothesis, recovered=result.new_images)
    assert built.status == "built", built.issues
    kinds = [n["type"] for n in built.ast["sections"][0]["children"]]
    assert kinds == ["paragraph"] * 5
    assert built.ast["sections"][0]["children"][3]["children"][0]["type"] == "inline_image"


def test_new_image_node_without_its_pixels_does_not_build():
    # why the policy crops BEFORE it creates the node: the image would be RESOURCE_SLOT_UNRESOLVED
    result = _pictures(NEW_PICTURE)
    built = _strict(result.hypothesis)  # the resource is not handed over
    assert built.status == "failed"
    assert [i.code for i in built.issues] == ["RESOURCE_SLOT_UNRESOLVED"]


def test_blank_expert_box_is_refused_and_no_node_is_created():
    result = _pictures(NEW_PICTURE, raster=_raster())  # no ink under the box
    assert result.hypothesis is PAGE
    assert dict(result.counts) == {"layout_expert:picture_refused_crop": 1}
    assert dict(result.new_images) == {} and dict(result.region_edits) == {}
    assert _strict(result.hypothesis).status == "built"


def test_expert_box_too_small_to_crop_is_refused():
    tiny = (250_000, 450_000, 250_500, 451_000)  # 1 x 3 px
    result = _pictures(tiny, raster=_raster(tiny))
    assert result.hypothesis is PAGE
    assert result.counts["layout_expert:picture_refused_crop"] == 1


def test_picture_new_paragraph_is_typed_like_the_preceding_body_paragraph():
    n5 = _find(PAGE, "n5")
    typed = {
        **n5.typed, "/layout/alignment": "center", "/layout/pagination/page_break_before": True
    }
    n5 = dataclasses.replace(n5, typed=typed)
    body = tuple(n5 if n.local_id == "n5" else n for n in _body(PAGE))
    page = dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=body),)
    )
    result = _pictures(NEW_PICTURE, page=page)
    paragraph = _find(result.hypothesis, "le.i0.p")
    assert paragraph.typed == {**typed, "/layout/pagination/page_break_before": False}
    assert _find(result.hypothesis, "n5").typed["/layout/pagination/page_break_before"] is True


def test_new_picture_paragraph_never_copies_a_page_break():
    n1 = _find(PAGE, "n1")
    n1 = dataclasses.replace(
        n1, typed={**n1.typed, "/layout/pagination/page_break_before": True}
    )
    body = tuple(n1 if n.local_id == "n1" else n for n in _body(PAGE))
    page = dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=body),)
    )
    above_all = (250_000, 20_000, 750_000, 80_000)  # above n1: the next paragraph is the model
    result = _pictures(above_all, page=page)
    assert [n.local_id for n in _body(result.hypothesis)][:2] == ["le.i0.p", "n1"]
    typed = _find(result.hypothesis, "le.i0.p").typed
    assert typed["/layout/pagination/page_break_before"] is False


def test_picture_goes_before_a_block_that_starts_below_its_top_edge_only():
    top = 700_000  # n7 starts at 700000
    box = (250_000, top, 750_000, 800_000)
    result = _pictures(box)
    assert [n.local_id for n in _body(result.hypothesis)][-2:] == ["n7", "le.i0.p"]
    moved = dict(BOXES, n7=(X0, top + 1, X1, 750_000))
    result = _pictures(box, boxes_map=moved)
    assert [n.local_id for n in _body(result.hypothesis)][-2:] == ["le.i0.p", "n7"]


@pytest.mark.parametrize("story", ["header", "footer"])
def test_picture_is_never_placed_by_the_box_of_a_story(story):
    # a story sits among the section's children but belongs to the page margin, not to the flow
    note = hy.PageNode("S2", "paragraph", (), None, {})
    node = hy.PageNode("S1", story, (note,), None, {})
    page = dataclasses.replace(
        PAGE,
        sections=(dataclasses.replace(PAGE.sections[0], children=(node, *_body(PAGE))),),
    )
    boxes = dict(BOXES, S2=(X0, 900_000, X1, 950_000))  # starts below the picture's top edge
    result = _pictures(NEW_PICTURE, page=page, boxes_map=boxes)
    assert [n.local_id for n in _body(result.hypothesis)] == [
        "S1", "n1", "n3", "n5", "le.i0.p", "n7"]


def test_picture_below_every_block_stays_before_the_stories_that_close_the_section():
    footer = hy.PageNode("S1", "footer", (hy.PageNode("S2", "paragraph", (), None, {}),), None, {})
    page = dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=(*_body(PAGE), footer)),)
    )
    result = _pictures((250_000, 800_000, 750_000, 900_000), page=page)
    assert [n.local_id for n in _body(result.hypothesis)] == [
        "n1", "n3", "n5", "n7", "le.i0.p", "S1"]
    two = dataclasses.replace(
        page,
        sections=(dataclasses.replace(
            page.sections[0],
            children=(*_body(PAGE), footer, dataclasses.replace(footer, local_id="S3")),
        ),),
    )
    result = _pictures((250_000, 800_000, 750_000, 900_000), page=two)
    assert [n.local_id for n in _body(result.hypothesis)][-3:] == ["le.i0.p", "S1", "S3"]


def test_picture_below_every_block_goes_to_the_end_of_the_body():
    result = _pictures((250_000, 800_000, 750_000, 900_000))
    assert [n.local_id for n in _body(result.hypothesis)][-2:] == ["n7", "le.i0.p"]
    assert _strict(result.hypothesis, recovered=result.new_images).status == "built"


def test_two_new_pictures_get_their_own_paragraphs_and_resources():
    first, second = NEW_PICTURE, (250_000, 800_000, 750_000, 900_000)
    result = _pictures(first, second)
    assert [n.local_id for n in _body(result.hypothesis)] == [
        "n1", "n3", "n5", "le.i0.p", "n7", "le.i1.p"]
    assert sorted(result.new_images) == ["le.i0", "le.i1"]
    assert result.counts["layout_expert:picture_new_inserted"] == 2
    assert _strict(result.hypothesis, recovered=result.new_images).status == "built"


def test_picture_inside_a_table_is_refused():
    canonical, page = _page_with_a_table()
    ids = [n.local_id for n in _body(page)]
    boxes = {ids[0]: (200_000, 400_000, 800_000, 600_000)}  # the table n1
    inside = (300_000, 450_000, 500_000, 550_000)  # centre in the table
    result = _pictures(inside, page=page, boxes_map=boxes)
    assert result.hypothesis is page
    assert dict(result.counts) == {"layout_expert:picture_refused_in_table": 1}
    assert dict(result.new_images) == {}
    # the centre decides, not the overlap: wide box whose centre is outside the table
    wide = (100_000, 560_000, 900_000, 800_000)  # centre y 680000 > 600000
    result = _pictures(wide, page=page, boxes_map=boxes)
    assert result.counts["layout_expert:picture_new_inserted"] == 1


def test_picture_centre_on_the_table_edge_is_outside_it():
    canonical, page = _page_with_a_table()
    table = _body(page)[0].local_id
    boxes = {table: (200_000, 400_000, 800_000, 600_000)}
    on_the_edge = (300_000, 500_000, 700_000, 700_000)  # centre y = 600000 = table bottom
    result = _pictures(on_the_edge, page=page, boxes_map=boxes)
    assert result.counts["layout_expert:picture_new_inserted"] == 1


def test_picture_inside_a_table_the_policy_just_inserted_is_refused():
    # the helper table's paragraphs (and their boxes) are gone: the crop is the table's box
    inside = (300_000, 320_000, 800_000, 400_000)  # centre inside CROP_PPM
    merge = _merge([_reading()], pictures=(inside,))
    result = lem.apply(PAGE, merge, boxes=BOXES, raster=_raster(inside))
    assert result.counts["layout_expert:table_new_inserted"] == 1
    assert result.counts["layout_expert:picture_refused_in_table"] == 1
    assert dict(result.new_images) == {}
    assert [n.local_id for n in _body(result.hypothesis)] == ["n1", "le.t0", "n7"]


def test_picture_on_a_page_without_a_body_paragraph_is_refused_no_style():
    bare = dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=()),)
    )
    result = _pictures(NEW_PICTURE, page=bare, boxes_map={})
    assert result.hypothesis is bare
    assert dict(result.counts) == {"layout_expert:picture_refused_no_style": 1}
    assert dict(result.new_images) == {}


def test_picture_on_a_page_without_a_section_is_refused_no_style():
    page = dataclasses.replace(PAGE, sections=())
    result = _pictures(NEW_PICTURE, page=page, boxes_map={})
    assert result.hypothesis is page
    assert result.counts["layout_expert:picture_refused_no_style"] == 1


@pytest.mark.parametrize("raster", [None, b"not an image", "96dpi"])
def test_without_a_verified_raster_rule_2_does_not_run(raster):
    if raster == "96dpi":
        raster = _raster(NEW_PICTURE, dpi=96)
    merge = _merge([], boxes=(), pictures=(NEW_PICTURE, (250_000, 800_000, 750_000, 900_000)))
    result = lem.apply(PAGE_IMG, merge, boxes=_with_image_box(MOE_IMG_BOX), raster=raster)
    assert result.hypothesis is PAGE_IMG
    assert dict(result.counts) == {"layout_expert:picture_no_verified_raster": 1}
    assert dict(result.region_edits) == {} and dict(result.new_images) == {}


def test_no_expert_picture_means_nothing_to_report_without_a_raster():
    result = lem.apply(PAGE, _merge([], boxes=()), boxes=BOXES, raster=None)
    assert dict(result.counts) == {}


def test_expert_error_writes_no_picture_edit():
    merge = _merge([], boxes=(), pictures=(NEW_PICTURE,), error="ValueError")
    result = lem.apply(PAGE, merge, boxes=BOXES, raster=_raster(NEW_PICTURE))
    assert result.hypothesis is PAGE
    assert dict(result.counts) == {"layout_expert:expert_error": 1}
    assert dict(result.new_images) == {}


def test_picture_rule_sees_the_tree_after_the_table_rule():
    # the table rule replaced n3 and n5; the picture goes before n7 by the boxes of the tree
    merge = _merge([_reading()], pictures=(NEW_PICTURE,))
    result = lem.apply(PAGE, merge, boxes=BOXES, raster=_raster(NEW_PICTURE))
    assert [n.local_id for n in _body(result.hypothesis)] == ["n1", "le.t0", "le.i0.p", "n7"]
    assert result.counts["layout_expert:table_new_inserted"] == 1
    assert result.counts["layout_expert:picture_new_inserted"] == 1


# --- node_boxes ---------------------------------------------------------------------------


def _prediction(node_id, status, *boxes):
    regions = tuple(
        sealed.SealedRegion(0, b, "complete", 900_000) for b in boxes
    )
    return sealed.SealedRegionPrediction(node_id, "paragraph", status, regions, 900_000)


def test_node_boxes_takes_own_region_unions_several_and_skips_abstained_and_unmapped():
    page = SimpleNamespace(
        region_predictions=(
            _prediction("d1", "region", (10, 20, 30, 40)),
            _prediction("d2", "region", (10, 20, 30, 40), (5, 25, 50, 35)),
            _prediction("d3", "abstain_container"),
            _prediction("d4", "abstain_not_visible", (1, 2, 3, 4)),
            _prediction("d5", "region", (1, 2, 3, 4)),
        )
    )
    parser_ids = {"d1": "n1", "d2": "n2", "d3": "n3", "d4": "n4"}
    assert lem.node_boxes(page, parser_ids) == {"n1": (10, 20, 30, 40), "n2": (5, 20, 50, 40)}


# --- rule 6: header and footer (PROPOSED, RFC004-ERRATA-018 E1) ---------------------------------


def _n_paragraphs(count):
    """A `word-visual-v1` page (the profile that allows stories) of `count` body paragraphs."""
    raw = _raw("visual_v1/valid/header_footer_default.json")
    template = raw["sections"][0]["children"][0]
    raw["sections"][0]["headers"] = []
    raw["sections"][0]["footers"] = []
    kids = [_paragraph(f"p{i + 1}", f"r{i + 1}", f"Line {i + 1}", template) for i in range(count)]
    return _page_from(raw, [], replace_children=kids)


S_CANONICAL, S_PAGE = _n_paragraphs(6)
# gold ids: n0 section, paragraph k is n(2k-1) with its run n(2k)
STORY_BOXES = {
    "n1": (X0, 20_000, X1, 60_000),  # header band: y2 <= 150000
    "n3": (X0, 70_000, X1, 120_000),
    "n5": (X0, 300_000, X1, 340_000),
    "n7": (X0, 500_000, X1, 540_000),
    "n9": (X0, 880_000, X1, 910_000),  # footer band: y1 >= 850000
    "n11": (X0, 920_000, X1, 960_000),
}
HEADER_BOX = (200_000, 10_000, 900_000, 130_000)  # covers n1, n3
FOOTER_BOX = (200_000, 860_000, 900_000, 980_000)  # covers n9, n11
BOTH = ("page_header", "page_footer")


def _story(page=S_PAGE, *, boxes=STORY_BOXES, **merge_kwargs):
    merge = _merge([], boxes=(), **merge_kwargs)
    return lem.apply(page, merge, boxes=boxes, raster=None)


def _kinds(h, index=0):
    return [(n.local_id, n.node_type) for n in _body(h, index)]


def _with_stories(page, *stories):
    section = dataclasses.replace(page.sections[0], children=(*stories, *_body(page)))
    return dataclasses.replace(page, sections=(section,))


def _moe_story(node_type, local_id):
    note = hy.PageNode(f"{local_id}.p", "paragraph", (), None, {})
    return hy.PageNode(local_id, node_type, (note,), None, {"/kind": "default"})


def test_last_body_paragraphs_in_the_bottom_band_move_into_a_footer():
    result = _story(footers=[FOOTER_BOX], story_classes=("page_footer",))
    section = result.hypothesis.sections[-1]
    footer = section.children[0]
    assert (footer.local_id, footer.node_type) == ("le.footer", "footer")
    assert footer.text is None and dict(footer.typed) == {"/kind": "default"}
    assert [c.local_id for c in footer.children] == ["n9", "n11"]
    assert [c.local_id for c in section.children[1:]] == ["n1", "n3", "n5", "n7"]
    assert result.counts["layout_expert:story_created_footer"] == 1
    assert result.counts["layout_expert:story_paragraphs_moved_footer"] == 2
    assert result.removed == frozenset()
    assert dict(result.region_edits) == {} and dict(result.new_images) == {}
    built = _strict(result.hypothesis, S_CANONICAL)
    assert built.status == "built", built.issues  # real door: assemble + build_strict
    section_ast = built.ast["sections"][0]
    assert [n["type"] for n in section_ast["children"]] == ["paragraph"] * 4
    assert [n["children"][0]["text"] for n in section_ast["footers"][0]["children"]] == [
        "Line 5", "Line 6"]


def test_first_body_paragraphs_in_the_top_band_move_into_a_header():
    result = _story(headers=[HEADER_BOX], story_classes=("page_header",))
    section = result.hypothesis.sections[0]
    header = section.children[0]
    assert (header.local_id, header.node_type) == ("le.header", "header")
    assert header.text is None and dict(header.typed) == {"/kind": "default"}
    assert [c.local_id for c in header.children] == ["n1", "n3"]
    assert [c.local_id for c in section.children[1:]] == ["n5", "n7", "n9", "n11"]
    assert result.counts["layout_expert:story_created_header"] == 1
    assert result.counts["layout_expert:story_paragraphs_moved_header"] == 2
    assert result.removed == frozenset()
    built = _strict(result.hypothesis, S_CANONICAL)
    assert built.status == "built", built.issues
    section_ast = built.ast["sections"][0]
    assert [n["children"][0]["text"] for n in section_ast["headers"][0]["children"]] == [
        "Line 1", "Line 2"]


def test_header_and_footer_in_one_pass_build_strictly_in_canonical_order():
    result = _story(headers=[HEADER_BOX], footers=[FOOTER_BOX], story_classes=BOTH)
    assert _kinds(result.hypothesis) == [
        ("le.header", "header"), ("le.footer", "footer"),
        ("n5", "paragraph"), ("n7", "paragraph")]
    built = _strict(result.hypothesis, S_CANONICAL)
    assert built.status == "built", built.issues
    assert built.ast["sections"][0]["headers"] and built.ast["sections"][0]["footers"]


def test_story_rule_is_off_without_story_classes():
    result = _story(footers=[FOOTER_BOX], headers=[HEADER_BOX])
    assert result.hypothesis is S_PAGE
    assert dict(result.counts) == {}


def test_story_rule_runs_for_the_named_class_only():
    result = _story(footers=[FOOTER_BOX], headers=[HEADER_BOX], story_classes=("page_footer",))
    assert [n.node_type for n in _body(result.hypothesis)][:1] == ["footer"]
    assert not any(n.node_type == "header" for n in _body(result.hypothesis))


def test_unknown_story_class_is_refused_instead_of_silently_doing_nothing():
    with pytest.raises(ValueError, match="page_table"):
        _merge([], boxes=(), story_classes=("page_table",))


def test_story_rule_needs_no_raster_and_leaves_the_input_untouched():
    before = _kinds(S_PAGE)
    result = _story(footers=[FOOTER_BOX], story_classes=("page_footer",))
    assert result.hypothesis is not S_PAGE
    assert _kinds(S_PAGE) == before


def test_page_with_a_moe_footer_keeps_it_and_counts():
    page = _with_stories(S_PAGE, _moe_story("footer", "S1"))
    result = _story(page, footers=[FOOTER_BOX], story_classes=("page_footer",))
    assert result.hypothesis is page
    assert dict(result.counts) == {"layout_expert:story_kept_moe_footer": 1}


def test_a_moe_story_in_a_later_section_also_keeps_the_page_as_it_is():
    sections = (
        dataclasses.replace(S_PAGE.sections[0], children=_body(S_PAGE)[:3]),
        dataclasses.replace(
            S_PAGE.sections[0], local_id="n100",
            children=(*_body(S_PAGE)[3:], _moe_story("header", "S1")),
        ),
    )
    page = dataclasses.replace(S_PAGE, sections=sections)
    result = _story(page, headers=[HEADER_BOX], story_classes=("page_header",))
    assert result.hypothesis is page
    assert result.counts["layout_expert:story_kept_moe_header"] == 1


def test_a_moe_header_does_not_stop_the_footer():
    page = _with_stories(S_PAGE, _moe_story("header", "S1"))
    result = _story(
        page, headers=[HEADER_BOX], footers=[FOOTER_BOX], story_classes=BOTH)
    assert result.counts["layout_expert:story_kept_moe_header"] == 1
    assert result.counts["layout_expert:story_created_footer"] == 1
    assert "layout_expert:story_created_header" not in result.counts
    # canonical order: the MoE header, then the new footer, then the body
    assert _kinds(result.hypothesis)[:3] == [
        ("S1", "header"), ("le.footer", "footer"), ("n1", "paragraph")]
    assert _find(result.hypothesis, "S1") is _find(page, "S1")


def test_a_moe_footer_does_not_stop_the_header_which_goes_first():
    page = _with_stories(S_PAGE, _moe_story("footer", "S1"))
    result = _story(page, headers=[HEADER_BOX], story_classes=("page_header",))
    assert _kinds(result.hypothesis)[:3] == [
        ("le.header", "header"), ("S1", "footer"), ("n5", "paragraph")]


def test_page_without_expert_boxes_of_the_class_counts_nothing():
    page = _with_stories(S_PAGE, _moe_story("footer", "S1"))
    result = _story(page, headers=[HEADER_BOX], story_classes=("page_footer",))
    assert result.hypothesis is page
    assert dict(result.counts) == {}


@pytest.mark.parametrize(
    ("y1", "accepted"), [(850_000, True), (849_667, False)], ids=["on_the_edge", "just_above"]
)
def test_footer_box_must_lie_entirely_in_the_bottom_band(y1, accepted):
    result = _story(footers=[(200_000, y1, 900_000, 980_000)], story_classes=("page_footer",))
    if accepted:
        assert result.counts["layout_expert:story_created_footer"] == 1
    else:
        assert result.hypothesis is S_PAGE
        assert dict(result.counts) == {"layout_expert:story_refused_outside_band_footer": 1}


@pytest.mark.parametrize(
    ("y2", "accepted"), [(150_000, True), (150_334, False)], ids=["on_the_edge", "just_below"]
)
def test_header_box_must_lie_entirely_in_the_top_band(y2, accepted):
    result = _story(headers=[(200_000, 10_000, 900_000, y2)], story_classes=("page_header",))
    if accepted:
        assert result.counts["layout_expert:story_created_header"] == 1
    else:
        assert result.hypothesis is S_PAGE
        assert dict(result.counts) == {"layout_expert:story_refused_outside_band_header": 1}


def test_footer_box_reaching_up_to_the_body_is_refused_outside_the_band():
    # it covers n9 and n11 but starts at 500000: the rule never reads a tall box as a footer
    result = _story(footers=[(200_000, 500_000, 900_000, 980_000)], story_classes=("page_footer",))
    assert result.hypothesis is S_PAGE
    assert dict(result.counts) == {"layout_expert:story_refused_outside_band_footer": 1}


def test_a_box_outside_the_band_is_counted_and_another_one_still_works():
    result = _story(
        footers=[(200_000, 500_000, 900_000, 980_000), FOOTER_BOX], story_classes=("page_footer",))
    assert result.counts["layout_expert:story_refused_outside_band_footer"] == 1
    assert result.counts["layout_expert:story_created_footer"] == 1


def test_a_degenerate_expert_box_is_outside_the_band():
    result = _story(footers=[(200_000, 900_000, 900_000, 900_000)], story_classes=("page_footer",))
    assert result.hypothesis is S_PAGE
    assert dict(result.counts) == {"layout_expert:story_refused_outside_band_footer": 1}


def test_paragraph_in_the_band_but_not_at_the_end_of_the_body_stays():
    only_n9 = (200_000, 860_000, 900_000, 915_000)  # covers n9, not n11 which ends the body
    result = _story(footers=[only_n9], story_classes=("page_footer",))
    assert result.hypothesis is S_PAGE
    assert dict(result.counts) == {"layout_expert:story_refused_no_paragraph_footer": 1}


def test_only_the_trailing_run_moves_when_an_earlier_paragraph_is_in_the_box_too():
    boxes = dict(STORY_BOXES, n7=(X0, 860_000, X1, 870_000), n5=(X0, 872_000, X1, 878_000))
    # n7 and n5 lie in the box; n9, n11 too: all four (a contiguous run) move, n3 and n1 do not
    result = _story(boxes=boxes, footers=[FOOTER_BOX], story_classes=("page_footer",))
    assert [c.local_id for c in result.hypothesis.sections[0].children[0].children] == [
        "n5", "n7", "n9", "n11"]
    # a paragraph in the box that is cut off from the end by one that is not in it stays
    cut = dict(STORY_BOXES, n9=(X0, 300_000, X1, 340_000), n7=(X0, 870_000, X1, 880_000))
    result = _story(boxes=cut, footers=[FOOTER_BOX], story_classes=("page_footer",))
    assert [c.local_id for c in result.hypothesis.sections[0].children[0].children] == ["n11"]
    assert "n7" in [c.local_id for c in _body(result.hypothesis)]


@pytest.mark.parametrize("node_type", ["table", "list"])
def test_block_that_is_not_a_paragraph_ends_the_run_even_inside_the_box(node_type):
    block = hy.PageNode("B1", node_type, (), None, {})
    section = dataclasses.replace(S_PAGE.sections[0], children=(*_body(S_PAGE), block))
    page = dataclasses.replace(S_PAGE, sections=(section,))
    boxes = dict(STORY_BOXES, B1=(X0, 965_000, X1, 975_000))  # in the footer box, in the band
    result = _story(page, boxes=boxes, footers=[FOOTER_BOX], story_classes=("page_footer",))
    assert result.hypothesis is page
    assert dict(result.counts) == {"layout_expert:story_refused_no_paragraph_footer": 1}


def test_block_without_a_box_that_is_not_a_paragraph_ends_the_run():
    block = hy.PageNode("T1", "table", (), None, {})
    section = dataclasses.replace(S_PAGE.sections[0], children=(*_body(S_PAGE), block))
    page = dataclasses.replace(S_PAGE, sections=(section,))
    result = _story(page, footers=[FOOTER_BOX], story_classes=("page_footer",))
    assert result.hypothesis is page
    assert dict(result.counts) == {"layout_expert:story_refused_no_paragraph_footer": 1}


def _logo_page():
    """word-visual-v1 page: paragraph 1 holds only an inline image (a logo), then 3 text ones."""
    raw = _raw("visual_v1/valid/header_footer_default.json")
    core = _raw("valid/inline_image_with_resource.json")
    section = raw["sections"][0]
    template = section["children"][0]
    image = copy.deepcopy(core["sections"][0]["children"][0]["children"][1])
    assert image["type"] == "inline_image"
    logo = copy.deepcopy(template)
    logo["id"], logo["children"] = "p1", [image]
    section["headers"], section["footers"] = [], []
    raw["resources"] = core["resources"]
    kids = [logo] + [
        _paragraph(f"p{i}", f"r{i}", f"Line {i}", template) for i in (2, 3, 4)]
    return _page_from(raw, [], replace_children=kids)


def test_moe_logo_paragraph_in_the_top_band_moves_into_a_header_and_builds_strictly():
    canonical, page = _logo_page()
    image = next(n for n in _walk(page.sections[0]) if n.node_type == "inline_image")
    paragraph = next(n for n in _body(page) if n.node_type == "paragraph")
    logo = (X0, 20_000, X1, 60_000)
    boxes = {image.local_id: logo, "n3": (X0, 300_000, X1, 340_000),
             "n5": (X0, 500_000, X1, 540_000), "n7": (X0, 700_000, X1, 740_000)}
    assert paragraph.children == (image,)
    result = _story(page, boxes=boxes, headers=[HEADER_BOX], story_classes=("page_header",))
    header = result.hypothesis.sections[0].children[0]
    assert (header.node_type, [c.local_id for c in header.children]) == (
        "header", [paragraph.local_id])
    assert _find(result.hypothesis, image.local_id) is image  # the node moved as it was
    region = Region(0, logo, "complete", 900_000)
    prediction = RegionHypothesis(image.local_id, "inline_image", "region", (region,), 900_000)
    resource = exact_crop(_raster(logo), prediction)
    assert resource.status == "resolved"
    built = _strict(result.hypothesis, canonical, recovered={image.local_id: resource})
    assert built.status == "built", built.issues  # real door: assemble + build_strict
    header_ast = built.ast["sections"][0]["headers"][0]
    assert header_ast["children"][0]["children"][0]["type"] == "inline_image"
    assert [n["children"][0]["text"] for n in built.ast["sections"][0]["children"]] == [
        "Line 2", "Line 3", "Line 4"]


def test_stories_at_the_end_of_the_children_are_not_body_blocks():
    page = dataclasses.replace(
        S_PAGE,
        sections=(dataclasses.replace(
            S_PAGE.sections[0], children=(*_body(S_PAGE), _moe_story("header", "S1"))),),
    )
    result = _story(page, footers=[FOOTER_BOX], story_classes=("page_footer",))
    assert [c.local_id for c in result.hypothesis.sections[0].children[0].children] == [
        "n9", "n11"]
    assert _body(result.hypothesis)[-1].local_id == "S1"  # the MoE header stays where it was


def test_paragraph_without_a_box_is_not_moved():
    boxes = {k: v for k, v in STORY_BOXES.items() if k != "n11"}
    result = _story(boxes=boxes, footers=[FOOTER_BOX], story_classes=("page_footer",))
    assert result.hypothesis is S_PAGE
    assert dict(result.counts) == {"layout_expert:story_refused_no_paragraph_footer": 1}


def test_paragraph_exactly_half_in_the_box_stays_and_just_over_half_goes():
    boxes = dict(STORY_BOXES, n3=(X0, 70_000, X1, 130_000))  # 60000 high
    half = (200_000, 100_000, 900_000, 130_000)  # 30000 of 60000 of n3
    over = (200_000, 99_000, 900_000, 130_000)  # 31000 of 60000
    # n1 must be inside too, otherwise the leading run is empty: a second box covers it
    top = (200_000, 10_000, 900_000, 65_000)
    result = _story(boxes=boxes, headers=[top, half], story_classes=("page_header",))
    assert [c.local_id for c in result.hypothesis.sections[0].children[0].children] == ["n1"]
    result = _story(boxes=boxes, headers=[top, over], story_classes=("page_header",))
    assert [c.local_id for c in result.hypothesis.sections[0].children[0].children] == [
        "n1", "n3"]


B_CANONICAL, B_PAGE = _n_paragraphs(4)


def _bottom_page():
    boxes = {
        "n1": (X0, 860_000, X1, 880_000), "n3": (X0, 885_000, X1, 905_000),
        "n5": (X0, 910_000, X1, 930_000), "n7": (X0, 935_000, X1, 955_000),
    }
    return boxes


def test_box_covering_every_body_paragraph_is_refused_whole_body():
    result = _story(
        B_PAGE, boxes=_bottom_page(), footers=[FOOTER_BOX], story_classes=("page_footer",))
    assert result.hypothesis is B_PAGE
    assert dict(result.counts) == {"layout_expert:story_refused_whole_body_footer": 1}


def test_box_covering_all_but_one_body_paragraph_leaves_that_one():
    boxes = dict(_bottom_page(), n1=(X0, 300_000, X1, 340_000))
    result = _story(B_PAGE, boxes=boxes, footers=[FOOTER_BOX], story_classes=("page_footer",))
    assert [c.local_id for c in result.hypothesis.sections[0].children[0].children] == [
        "n3", "n5", "n7"]
    assert [c.local_id for c in _body(result.hypothesis)[1:]] == ["n1"]
    assert _strict(result.hypothesis, B_CANONICAL).status == "built"


def test_header_and_footer_never_empty_the_body_between_them():
    page_c, page = _n_paragraphs(2)
    boxes = {"n1": (X0, 20_000, X1, 60_000), "n3": (X0, 880_000, X1, 910_000)}
    result = _story(
        page, boxes=boxes, headers=[HEADER_BOX], footers=[FOOTER_BOX], story_classes=BOTH)
    assert result.counts["layout_expert:story_created_header"] == 1
    assert result.counts["layout_expert:story_refused_whole_body_footer"] == 1
    assert [n.local_id for n in _body(result.hypothesis)] == ["le.header", "n3"]
    assert _strict(result.hypothesis, page_c).status == "built"


def _two_sections():
    first = dataclasses.replace(S_PAGE.sections[0], children=_body(S_PAGE)[:3])
    second = dataclasses.replace(S_PAGE.sections[0], local_id="n100", children=_body(S_PAGE)[3:])
    return dataclasses.replace(S_PAGE, sections=(first, second))


def test_header_goes_to_the_first_section_and_footer_to_the_last():
    page = _two_sections()  # n1 n3 n5 | n7 n9 n11
    result = _story(page, headers=[HEADER_BOX], footers=[FOOTER_BOX], story_classes=BOTH)
    assert _kinds(result.hypothesis, 0) == [
        ("le.header", "header"), ("n5", "paragraph")]
    assert _kinds(result.hypothesis, 1) == [("le.footer", "footer"), ("n7", "paragraph")]


def test_header_takes_only_the_leading_run_of_the_first_section():
    page = _two_sections()
    # the box covers n3 but not n1 at the start of the body: nothing moves
    only_n3 = (200_000, 65_000, 900_000, 130_000)
    result = _story(page, headers=[only_n3], story_classes=("page_header",))
    assert result.hypothesis is page
    assert dict(result.counts) == {"layout_expert:story_refused_no_paragraph_header": 1}
    # a paragraph of the second section that lies in the box is not touched
    boxes = dict(STORY_BOXES, n9=(X0, 20_000, X1, 60_000))
    result = _story(page, boxes=boxes, headers=[HEADER_BOX], story_classes=("page_header",))
    assert [c.local_id for c in result.hypothesis.sections[0].children[0].children] == [
        "n1", "n3"]
    assert _kinds(result.hypothesis, 1) == _kinds(page, 1)


def test_header_and_footer_are_decided_independently():
    high = (200_000, 500_000, 900_000, 980_000)  # outside the band
    result = _story(headers=[HEADER_BOX], footers=[high], story_classes=BOTH)
    assert result.counts["layout_expert:story_created_header"] == 1
    assert result.counts["layout_expert:story_refused_outside_band_footer"] == 1
    assert not any(n.node_type == "footer" for n in _body(result.hypothesis))
    result = _story(headers=[(200_000, 10_000, 900_000, 400_000)], footers=[FOOTER_BOX],
                    story_classes=BOTH)
    assert result.counts["layout_expert:story_refused_outside_band_header"] == 1
    assert result.counts["layout_expert:story_created_footer"] == 1


def test_story_rule_runs_after_the_table_and_picture_rules():
    boxes = dict(STORY_BOXES, n5=(X0, 310_000, X1, 340_000))
    merge = _merge(
        [_reading("<table><tr><td>Line 3</td></tr></table>")], footers=[FOOTER_BOX],
        pictures=[NEW_PICTURE],
        story_classes=("page_footer",))
    result = lem.apply(S_PAGE, merge, boxes=boxes, raster=_raster(NEW_PICTURE))
    ids = [n.local_id for n in _body(result.hypothesis)]
    assert ids[0] == "le.footer" and "le.t0" in ids and "le.i0.p" in ids
    assert {"n9", "n11"} == {c.local_id for c in _body(result.hypothesis)[0].children}
    assert result.counts["layout_expert:table_new_inserted"] == 1
    assert result.counts["layout_expert:picture_new_inserted"] == 1
    assert result.counts["layout_expert:story_created_footer"] == 1


def test_failed_expert_creates_no_story():
    result = _story(footers=[FOOTER_BOX], story_classes=("page_footer",), error="RuntimeError")
    assert result.hypothesis is S_PAGE
    assert dict(result.counts) == {"layout_expert:expert_error": 1}


def test_service_story_classes_stay_empty_while_the_rule_is_proposed(monkeypatch):
    # mutant 1: status PROPOSED with non-empty classes must give ()
    monkeypatch.setattr(lem, "STORY_RULE_STATUS", "PROPOSED")
    monkeypatch.setattr(lem, "STORY_CLASSES", ("page_footer", "page_header"))
    assert lem.service_story_classes() == ()
    # mutant 2: status RATIFIED with empty classes must give () too
    monkeypatch.setattr(lem, "STORY_RULE_STATUS", "RATIFIED")
    monkeypatch.setattr(lem, "STORY_CLASSES", ())
    assert lem.service_story_classes() == ()
    monkeypatch.setattr(lem, "STORY_CLASSES", ("page_footer",))
    assert lem.service_story_classes() == ("page_footer",)


def test_the_shipped_story_rule_is_ratified_with_no_measured_class_so_the_service_gets_none():
    # DEC-097: RFC004-ERRATA-018 RATIFIED; the 2026-12-21 check passed no class
    assert lem.STORY_RULE_STATUS == "RATIFIED"
    assert lem.STORY_CLASSES == ()
    assert lem.service_story_classes() == ()


# --- the record ---------------------------------------------------------------------------


def test_policy_record_names_the_pins_and_every_constant_as_an_integer():
    record = lem.policy_record()
    assert (lem.POLICY_ID, lem.POLICY_STATUS) == ("layout-expert-merge.v0", "RATIFIED")
    assert lem.ERRATUM == "docs/rfc/RFC004-ERRATA-016.md"
    # no class passed the check "not worse than MoE alone" (Task 11, 2026-12-21): the list is empty
    assert (lem.STORY_RULE_STATUS, lem.STORY_CLASSES) == ("RATIFIED", ())
    assert lem.COUNT_PREFIX == "layout_expert:"
    assert record["expert"] == {
        "base_repo": "docling-project/docling-layout-heron",
        "base_revision": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8",
        "weights_sha256": "fe0ae1d2b7357226de8a4391093767d34e09e02658645dd03e4d902ddff9abd6",
        "mix_manifest_sha256": "53b69283657706ae7bf6c0c70ffa3db1500f9a8e320b5e959d4c9bac95bd124d",
        "score_threshold_ppm": 650_000,
        "input_size": 640,
        "dedup_iou_ppm": 800_000,
        "class_ids": {"page_footer": 4, "page_header": 5, "picture": 6, "table": 8},
    }
    assert {k: record[k] for k in (
        "table_match_min_share_ppm", "new_table_max_table_overlap_ppm",
        "paragraph_inside_share_ppm", "text_recall_min_ppm", "text_precision_min_ppm",
        "picture_same_iou_ppm", "picture_pair_min_iou_ppm", "story_band_share_ppm",
    )} == {
        "table_match_min_share_ppm": 500_000,
        "new_table_max_table_overlap_ppm": 100_000,
        "paragraph_inside_share_ppm": 500_000,
        "text_recall_min_ppm": 600_000,
        "text_precision_min_ppm": 800_000,
        "picture_same_iou_ppm": 500_000,
        "picture_pair_min_iou_ppm": 100_000,
        "story_band_share_ppm": 150_000,
    }
    assert record["rules"] == [
        "table_new_replaces_paragraphs.v0", "picture_pairs_and_new_inline_images.v0",
        "story_fill_header_footer.v0"]
    assert record["story_erratum"] == "docs/rfc/RFC004-ERRATA-018.md"
    assert record["story_rule_status"] == "RATIFIED"
    assert record["story_refusals"] == [
        "story_refused_no_paragraph", "story_refused_outside_band", "story_refused_whole_body"]
    assert record["picture_refusals"] == [
        "picture_refused_crop", "picture_refused_in_table", "picture_refused_no_style",
        "picture_refused_same_image"]
    cell = record["new_table_defaults"]["cell"]
    assert cell["/layout/padding/left_mpt"] == cell["/layout/padding/right_mpt"] == 5400
    assert cell["/style/borders/left/width_mpt"] == 500


def test_policy_record_sha256_is_pinned():
    payload = to_canonical_json(lem.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


def test_table_boxes_by_id_unions_the_table_and_its_descendants_and_skips_boxless_tables():
    _, page = _page_with_a_table()
    boxes = {"n2": (200_000, 400_000, 500_000, 500_000), "n4": (300_000, 450_000, 800_000, 600_000)}
    assert lem.table_boxes_by_id(page, boxes) == {"n1": (200_000, 400_000, 800_000, 600_000)}
    assert lem.table_boxes_by_id(page, {}) == {}
    assert lem.table_boxes_by_id(PAGE, BOXES) == {}  # a page without a table


def test_policy_record_reports_the_constants_the_crop_planner_uses(monkeypatch):
    from unflatten.layout_expert import plan

    monkeypatch.setattr(plan, "TABLE_MATCH_MIN_SHARE", 0.4)
    monkeypatch.setattr(plan, "NEW_TABLE_MAX_TABLE_OVERLAP", 0.2)
    record = lem.policy_record()
    assert record["table_match_min_share_ppm"] == 400_000
    assert record["new_table_max_table_overlap_ppm"] == 200_000
    assert not hasattr(lem, "TABLE_MATCH_MIN_SHARE")  # one definition: layout_expert/plan.py


def test_a_failed_crop_cut_counts_the_expert_tables_as_crop_failed_not_as_overlap():
    merge = dataclasses.replace(_merge([], boxes=(CROP, CROP)), table_crops_failed=True)
    result = _apply(merge=merge)
    assert result.counts["layout_expert:tables_seen"] == 2
    assert result.counts["layout_expert:table_crop_failed"] == 2
    assert "layout_expert:table_skipped_overlap" not in result.counts
    assert result.hypothesis is PAGE


def test_without_a_failed_cut_the_unassigned_tables_are_still_skipped_overlap():
    result = _apply(merge=_merge([], boxes=(CROP, CROP)))
    assert result.counts["layout_expert:table_skipped_overlap"] == 2
    assert "layout_expert:table_crop_failed" not in result.counts


# --- table-repair.v0: a table the main model drew as a picture -------------------------------


# over CROP_PPM (250..900 x 300..420): covers 87 % of it
OVER = (260_000, 305_000, 880_000, 415_000)
TEN_WORDS = (
    "<table><tr><td>one two three</td><td>four five six</td></tr>"
    "<tr><td>seven eight</td><td>nine ten</td></tr></table>"
)


def _picture_page(*images, text=None):
    """Intro, one paragraph per image id (holding only that image; `text`: also a run), Outro."""
    image = _find(PAGE_IMG, IMG)
    paragraphs = []
    for image_id in images:
        children = (dataclasses.replace(image, local_id=image_id),)
        if text is not None:
            run = _find(PAGE, "n5").children[0]
            children = (dataclasses.replace(run, local_id=f"{image_id}.t", text=text), *children)
        paragraphs.append(
            dataclasses.replace(_find(PAGE, "n5"), local_id=f"{image_id}.p", children=children)
        )
    body = (_find(PAGE, "n1"), *paragraphs, _find(PAGE, "n7"))
    return dataclasses.replace(
        PAGE, sections=(dataclasses.replace(PAGE.sections[0], children=body),)
    )


def test_apply_image_over_an_expert_only_table_table_repair_on_same_as_off():
    """`table-repair.v0` takes no image out of the tree: a picture drawn over the whole table
    stays and the reader's table is refused, for the same reason, with the flag on as off."""
    page = _picture_page("img")
    boxes = {**BOXES, "img": OVER}
    off, on = (
        lem.apply(
            page,
            dataclasses.replace(_merge([_reading(TEN_WORDS)]), table_repair=repair),
            boxes=boxes,
            raster=_raster(OVER),
        )
        for repair in (False, True)
    )
    assert on.hypothesis is page and on.removed == frozenset()
    assert on.counts == off.counts
    assert on.counts["layout_expert:table_new_refused_text_extra"] == 1
