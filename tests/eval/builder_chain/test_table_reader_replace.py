"""`builder_chain.table_reader_replace` -- the opt-in chain policy that swaps a predicted table's
rows, cells, spans and text in the page tree for the table reader's HTML grid.

Fixtures are real gold pages of the P0 corpus (`gold.gold_page`), so every `typed` key is one the
builder knows. The "real door" test assembles the swapped page and runs `ab.build_strict`."""

from __future__ import annotations

import dataclasses
import hashlib

import pytest

from unflatten.assembly import assemble as asm
from unflatten.assembly import policy as pol
from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import gold
from unflatten.eval.builder_chain import table_reader_replace as trr
from unflatten.model import ast_builder as ab
from unflatten.table_reader import TableReading
from unflatten.table_reader.crop import TableCrop
from unflatten.table_reader.html_grid import ReaderCell

# Pinned SHA-256 of to_canonical_json(trr.policy_record()) with POLICY_STATUS == "RATIFIED".
# Computed once; never derive it in the test. Re-pinned at the DEC-093 ratification.
_POLICY_RECORD_SHA256 = "2dc8d7eb27865572f770f114dd926e8efe580bd67e133f06415694e2f537a9de"

# gold n1: 2 x 2, columns 100000 + 100000, texts A1 B1 / A2 B2
TABLE_FIXTURE = "valid/simple_table_2x2.json"
NESTED_FIXTURE = "visual_v1/valid/nested_table.json"  # gold n1 holds a table in its cell n3
IDS = {"d1": "n1"}

TEXT_OK = (
    "<table><tr><td>A1</td><td>B1</td></tr><tr><td>A2</td><td>B2</td></tr></table>"
)
RAGGED = "<table><tr><td>A1</td><td>B1</td><td>A2</td></tr><tr><td>B2</td></tr></table>"
MERGED = (
    "<table><tr><td>A1</td><td colspan=2>B1</td></tr>"
    "<tr><td>A2</td><td>B2</td><td></td></tr></table>"
)


def _crop(edges=(), node="d1"):
    return TableCrop(node, (0, 0, 100, 100), "moe", tuple(edges))


def _reading(html=TEXT_OK, *, edges=(), node="d1", crop=True, hit_limit=False, error=None):
    return TableReading(node, _crop(edges, node) if crop else None, html, hit_limit, error)


def _page(fixture=TABLE_FIXTURE):
    canonical = gold.load(fixture)
    return canonical, gold.gold_page(canonical)


def _table(hypothesis, local_id="n1"):
    def walk(node):
        yield node
        for child in node.children:
            yield from walk(child)

    return next(n for s in hypothesis.sections for n in walk(s) if n.local_id == local_id)


def _cells(table):
    return [[c for c in row.children] for row in table.children]


def _texts(table):
    return [
        ["\n".join("".join(r.text for r in p.children) for p in c.children) for c in row]
        for row in _cells(table)
    ]


def _widths(table):
    out, i = [], 0
    while f"/columns/{i}/width_mpt" in table.typed:
        out.append(table.typed[f"/columns/{i}/width_mpt"])
        i += 1
    return out


def _strict(canonical, hypothesis):
    document = asm.assemble([hypothesis], pol.POLICY_B0, profile=canonical["profile"])
    return ab.build_strict(
        document, profile=canonical["profile"], ast_version="0.1.0", document_id="d"
    )


def _rename(node, suffix):
    return dataclasses.replace(
        node, local_id=node.local_id + suffix,
        children=tuple(_rename(c, suffix) for c in node.children),
    )


def _with_text(node, mapping):
    if node.node_type == "run":
        return dataclasses.replace(node, text=mapping.get(node.text, node.text))
    return dataclasses.replace(node, children=tuple(_with_text(c, mapping) for c in node.children))


# --- the policy record ---------------------------------------------------------------

def test_policy_is_ratified_and_names_its_constants():
    record = trr.policy_record()
    assert trr.POLICY_ID == "table-reader-replace.v0" and trr.POLICY_STATUS == "RATIFIED"
    assert record["status"] == "RATIFIED" and record["erratum"] == "docs/rfc/RFC004-ERRATA-015.md"
    assert trr.COUNT_PREFIX == "table_reader:" and trr.TEXT_RECALL_MIN == 0.6
    assert record["text_recall_min_ppm"] == 600_000
    assert trr.TEXT_PRECISION_MIN == 0.8 and record["text_precision_min_ppm"] == 800_000


def test_policy_record_sha256_is_pinned():
    payload = to_canonical_json(trr.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


# --- replacing ------------------------------------------------------------------------

def test_apply_replaces_grid_and_strict_build_passes():
    canonical, h = _page()
    h2, n = trr.apply(h, [_reading(MERGED)], IDS)
    assert dict(n) == {"table_reader:replaced": 1, "table_reader:widths_equal": 1}
    table = _table(h2)
    assert _texts(table) == [["A1", "B1"], ["A2", "B2", ""]]
    assert [[c.typed["/col_span"] for c in row] for row in _cells(table)] == [[1, 2], [1, 1, 1]]
    assert [[c.typed["/grid_column"] for c in row] for row in _cells(table)] == [[0, 1], [0, 1, 2]]
    assert table.typed["/columns"] == 3 and _widths(table) == [66_666, 66_666, 66_668]
    # the real door: assemble, then the strict AST build, without a single issue
    result = _strict(canonical, h2)
    assert result.issues == () and result.status == "built"
    rows = result.ast["sections"][0]["children"][0]["rows"]
    assert [[c["col_span"] for c in r["cells"]] for r in rows] == [[1, 2], [1, 1, 1]]
    assert [c["layout"]["width_mpt"] for c in rows[0]["cells"]] == [66_666, 133_334]
    empty = rows[1]["cells"][2]["children"]
    assert len(empty) == 1 and empty[0]["type"] == "paragraph" and empty[0]["children"] == []


def test_apply_ids_follow_table_row_cell_paragraph_run():
    _, h = _page()
    h2, _ = trr.apply(h, [_reading()], IDS)
    table = _table(h2)
    assert table.local_id == "n1"
    assert table.children[0].local_id == "n1.r0"
    cell = table.children[1].children[1]
    assert cell.local_id == "n1.r1.c1" and cell.children[0].local_id == "n1.r1.c1.p0"
    assert cell.children[0].children[0].local_id == "n1.r1.c1.p0.t"


def test_apply_style_comes_from_the_main_models_nodes_at_the_same_place():
    canonical, h = _page()
    table = _table(h)
    bold = dataclasses.replace(
        table.children[1].children[1].children[0].children[0],
        typed={**table.children[1].children[1].children[0].children[0].typed, "/style/bold": True},
    )
    marked = dataclasses.replace(
        table.children[1].children[1].children[0], children=(bold,)
    )
    cell = dataclasses.replace(table.children[1].children[1], children=(marked,))
    row = dataclasses.replace(
        table.children[1], children=(table.children[1].children[0], cell)
    )
    table = dataclasses.replace(table, children=(table.children[0], row))
    h = dataclasses.replace(
        h,
        sections=(
            dataclasses.replace(
                h.sections[0], children=(table,)
            ),
        ),
    )
    h2, _ = trr.apply(h, [_reading()], IDS)
    new = _table(h2)
    assert new.children[1].children[1].children[0].children[0].typed["/style/bold"] is True
    assert new.children[0].children[0].children[0].children[0].typed["/style/bold"] is False
    assert _strict(canonical, h2).status == "built"


def test_apply_splits_cell_text_on_newline_into_paragraphs(monkeypatch):
    canonical, h = _page()
    rows = (
        (ReaderCell("A1\nB1", 0, 1, 1), ReaderCell("", 1, 1, 1)),
        (ReaderCell("A2", 0, 1, 1), ReaderCell("B2", 1, 1, 1)),
    )
    monkeypatch.setattr(trr, "parse_html", lambda text: rows)
    h2, n = trr.apply(h, [_reading()], IDS)
    assert n["table_reader:replaced"] == 1
    cell = _table(h2).children[0].children[0]
    assert [p.children[0].text for p in cell.children] == ["A1", "B1"]
    assert _strict(canonical, h2).status == "built"


def test_apply_br_in_cell_becomes_two_paragraphs_and_strict_build_passes():
    canonical, h = _page()
    html = (
        "<table><tr><td>A1<br>B1</td><td>A2</td></tr><tr><td>B2</td><td></td></tr></table>"
    )
    h2, n = trr.apply(h, [_reading(html)], IDS)
    assert n["table_reader:replaced"] == 1
    cell = _table(h2).children[0].children[0]
    assert [p.children[0].text for p in cell.children] == ["A1", "B1"]
    result = _strict(canonical, h2)
    assert result.issues == () and result.status == "built"
    ast_cell = result.ast["sections"][0]["children"][0]["rows"][0]["cells"][0]
    assert [p["children"][0]["text"] for p in ast_cell["children"]] == ["A1", "B1"]


def _with_row_heights(h, mode, value):
    table = _table(h)
    rows = tuple(
        dataclasses.replace(
            r, typed={**r.typed, "/layout/height/mode": mode, "/layout/height/value_mpt": value}
        )
        for r in table.children
    )
    table = dataclasses.replace(table, children=rows)
    return dataclasses.replace(h, sections=(dataclasses.replace(h.sections[0], children=(table,)),))


def test_apply_row_count_changed_drops_row_heights_and_strict_build_passes():
    canonical, h = _page()
    h = _with_row_heights(h, "exact", 30_000)
    html = (
        "<table><tr><td>A1</td><td>B1</td></tr><tr><td>A2</td><td>B2</td></tr>"
        "<tr><td></td><td></td></tr></table>"
    )
    h2, n = trr.apply(h, [_reading(html)], IDS)
    assert n["table_reader:replaced"] == 1 and len(_table(h2).children) == 3
    for row in _table(h2).children:
        assert row.typed["/layout/height/mode"] == "auto"
        assert row.typed["/layout/height/value_mpt"] == 0
    result = _strict(canonical, h2)
    assert result.issues == () and result.status == "built"


def test_apply_same_row_count_keeps_row_heights():
    canonical, h = _page()
    h = _with_row_heights(h, "exact", 30_000)
    h2, _ = trr.apply(h, [_reading()], IDS)
    for row in _table(h2).children:
        assert row.typed["/layout/height/mode"] == "exact"
        assert row.typed["/layout/height/value_mpt"] == 30_000
    assert _strict(canonical, h2).status == "built"


def test_apply_vertical_merge_builds_strictly():
    canonical, h = _page()
    html = (
        "<table><tr><td rowspan=2>A1 A2</td><td>B1</td></tr><tr><td>B2</td></tr></table>"
    )
    h2, n = trr.apply(h, [_reading(html)], IDS)
    assert n["table_reader:replaced"] == 1
    result = _strict(canonical, h2)
    assert result.issues == () and result.status == "built"


# --- refusals ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "reading,reason",
    [
        (_reading(error="CUDA out of memory", crop=False), "read_error"),
        (_reading(hit_limit=True), "hit_limit"),
        (_reading(crop=False), "no_crop"),
        (_reading(None), "no_reading"),
        (_reading("   "), "no_reading"),
        (_reading(node="d9"), "no_reading"),  # the decoder id maps to no parser id
        (_reading("no table here at all"), "no_table"),
        (_reading("<table></table>"), "no_table"),
        (_reading(RAGGED), "bad_grid"),
        (_reading("<table><tr><td rowspan=3>A1 B1 A2 B2</td></tr></table>"), "bad_grid"),
    ],
)
def test_apply_refusal_keeps_moe_table_and_counts_it(reading, reason):
    _, h = _page()
    h2, n = trr.apply(h, [reading], IDS)
    assert h2 is h
    assert dict(n) == {f"table_reader:refused_{reason}": 1}


@pytest.mark.parametrize(
    "span",
    [
        'colspan="99999999"', 'rowspan="99999999"', 'colspan="119"',
        'colspan="99999999" rowspan="99999999"',
    ],
)
def test_apply_absurd_span_is_refused_bad_grid_quickly(span):
    import time

    _, h = _page()
    html = f"<table><tr><td {span}>A1 B1 A2 B2</td></tr></table>"
    start = time.monotonic()
    h2, n = trr.apply(h, [_reading(html)], IDS)
    assert time.monotonic() - start < 2
    assert h2 is h
    assert dict(n) == {"table_reader:refused_bad_grid": 1}


def test_apply_text_mismatch_keeps_moe_table():
    _, h = _page()
    html = "<table><tr><td>Zebra quartz</td><td>Vexing jumbo</td></tr></table>"
    h2, n = trr.apply(h, [_reading(html)], IDS)
    assert h2 is h
    assert dict(n) == {"table_reader:refused_text_mismatch": 1}


_EXTRA_ROW = "<tr><td>{}</td><td></td></tr>"
_TWO_ROWS = "<tr><td>A1</td><td>B1</td></tr><tr><td>A2</td><td>B2</td></tr>"


def test_apply_text_extra_keeps_moe_table():
    # recall of MoE's text is 1.0, but most of the reader's text is not in the MoE table
    _, h = _page()
    html = "<table>" + _TWO_ROWS + _EXTRA_ROW.format("Lorem ipsum dolor sit amet") + "</table>"
    h2, n = trr.apply(h, [_reading(html)], IDS)
    assert h2 is h
    assert dict(n) == {"table_reader:refused_text_extra": 1}


def test_apply_text_precision_just_above_min_replaces():
    _, h = _page()
    html = "<table>" + _TWO_ROWS + _EXTRA_ROW.format("Q") + "</table>"  # precision 0.818
    _, n = trr.apply(h, [_reading(html)], IDS)
    assert n["table_reader:replaced"] == 1


def test_apply_empty_moe_text_skips_the_text_check():
    canonical, h = _page()
    table = _table(h)

    def empty(cell):
        paragraph = dataclasses.replace(cell.children[0], children=())
        return dataclasses.replace(cell, children=(paragraph,))

    rows = tuple(
        dataclasses.replace(r, children=tuple(empty(c) for c in r.children)) for r in table.children
    )
    table = dataclasses.replace(table, children=rows)
    h = dataclasses.replace(h, sections=(dataclasses.replace(h.sections[0], children=(table,)),))
    # no run is left to take a run style from: refused for that, not for the text
    h2, n = trr.apply(h, [_reading()], IDS)
    assert h2 is h and dict(n) == {"table_reader:refused_no_style": 1}


def test_apply_nested_table_in_reader_html_refused():
    _, h = _page()
    html = (
        "<table><tr><td>A1<table><tr><td>x</td></tr></table></td><td>B1</td></tr></table>"
    )
    h2, n = trr.apply(h, [_reading(html)], IDS)
    assert h2 is h and dict(n) == {"table_reader:refused_nested": 1}


def test_apply_moe_cell_holding_a_table_refused():
    _, h = _page(NESTED_FIXTURE)
    h2, n = trr.apply(h, [_reading("<table><tr><td>Outer</td></tr></table>")], IDS)
    assert h2 is h and dict(n) == {"table_reader:refused_nested": 1}


# --- widths -----------------------------------------------------------------------------

def test_apply_same_column_count_keeps_moe_widths():
    _, h = _page()
    h2, n = trr.apply(h, [_reading(edges=(0, 100_000, 1_000_000))], IDS)
    assert n["table_reader:widths_moe"] == 1 and "table_reader:widths_lines" not in n
    assert _widths(_table(h2)) == [100_000, 100_000]


def test_apply_widths_from_column_edges_sum_to_moe_width():
    _, h = _page()
    h2, n = trr.apply(h, [_reading(MERGED, edges=(0, 333_333, 666_666, 1_000_000))], IDS)
    assert n["table_reader:widths_lines"] == 1 and "table_reader:widths_equal" not in n
    widths = _widths(_table(h2))
    assert sum(widths) == 200_000 and len(widths) == 3
    assert widths == [66_667, 66_667, 66_666]
    cells = _cells(_table(h2))
    assert [c.typed["/layout/width_mpt"] for c in cells[0]] == [66_667, 133_333]


def test_apply_widths_equal_counted_when_no_edges():
    canonical, h = _page()
    h2, n = trr.apply(h, [_reading(MERGED)], IDS)
    assert n["table_reader:widths_equal"] == 1
    widths = _widths(_table(h2))
    assert sum(widths) == 200_000 and widths[0] == widths[1]
    assert _strict(canonical, h2).status == "built"


def test_apply_edges_that_do_not_fit_the_column_count_fall_back_to_equal():
    _, h = _page()
    h2, n = trr.apply(h, [_reading(MERGED, edges=(0, 500_000, 1_000_000))], IDS)
    assert n["table_reader:widths_equal"] == 1 and "table_reader:widths_lines" not in n


def test_apply_removes_old_column_widths_beyond_the_new_count():
    canonical, h = _page("valid/table_with_colspan_rowspan.json")  # three columns
    html = (
        "<table><tr><td>Spans 2 cols</td></tr><tr><td>Spans 2 rows</td></tr>"
        "<tr><td>A2</td></tr><tr><td>B2</td></tr></table>"
    )
    h2, n = trr.apply(h, [_reading(html)], IDS)
    table = _table(h2)
    assert n["table_reader:replaced"] == 1 and len(_widths(table)) == 1
    assert "/columns/1/width_mpt" not in table.typed and table.typed["/columns"] == 1
    assert sum(_widths(table)) == 300_000
    assert _strict(canonical, h2).status == "built"


# --- two tables, no readings ------------------------------------------------------------

def test_apply_two_tables_only_read_one_changes():
    canonical, h = _page()
    second = _with_text(_rename(_table(h), "b"), {"A1": "C1", "B1": "D1", "A2": "C2", "B2": "D2"})
    section = dataclasses.replace(h.sections[0], children=(_table(h), second))
    h = dataclasses.replace(h, sections=(section,))
    # decoder ids are not the parser ids: the reader read the SECOND table only
    ids = {"d7": "n1b", "d8": "n1"}
    html = "<table><tr><td>C1</td><td>D1</td></tr><tr><td>C2</td><td>D2</td><td>E</td></tr></table>"
    # a reader that answers for d7 with a ragged grid is refused; the first table stays too
    h2, n = trr.apply(h, [_reading(html, node="d7")], ids)
    assert h2 is h and dict(n) == {"table_reader:refused_bad_grid": 1}
    html = "<table><tr><td>C1</td><td>D1</td></tr><tr><td>C2</td><td>D2 +</td></tr></table>"
    h2, n = trr.apply(h, [_reading(html, node="d7")], ids)
    assert n["table_reader:replaced"] == 1
    assert _table(h2, "n1") is _table(h, "n1")
    assert _texts(_table(h2, "n1b")) == [["C1", "D1"], ["C2", "D2 +"]]
    assert _strict(canonical, h2).status == "built"


def test_apply_without_readings_returns_same_object():
    _, h = _page()
    h2, n = trr.apply(h, [], IDS)
    assert h2 is h and dict(n) == {}


# --- images and removed ids ---------------------------------------------------------------

def _with_image_in_cell(h, image_type="inline_image"):
    """The gold table with an image node (`n99`) in the paragraph of its first cell."""
    image = trr.hy.PageNode("n99", image_type, (), None, {})

    def walk(node):
        if node.local_id == "n4":
            return dataclasses.replace(node, children=(*node.children, image))
        return dataclasses.replace(node, children=tuple(walk(c) for c in node.children))

    return dataclasses.replace(h, sections=tuple(walk(s) for s in h.sections))


@pytest.mark.parametrize("image_type", ["inline_image", "floating_image"])
def test_apply_table_holding_an_image_is_refused_has_image(image_type):
    _, h = _page()
    h = _with_image_in_cell(h, image_type)
    removed: set[str] = set()
    h2, n = trr.apply(h, [_reading()], IDS, removed=removed)
    assert h2 is h and dict(n) == {"table_reader:refused_has_image": 1}
    assert removed == set()


def test_has_image_is_a_named_refusal():
    assert "has_image" in trr.REFUSALS
    assert "has_image" in trr.policy_record()["refusals"]


def test_apply_reports_the_ids_of_the_old_descendants_it_removed():
    _, h = _page()
    removed: set[str] = set()
    h2, n = trr.apply(h, [_reading()], IDS, removed=removed)
    assert n["table_reader:replaced"] == 1
    assert removed == {f"n{i}" for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)}
    assert "n1" not in removed  # the table itself keeps its id


def test_apply_refusal_reports_no_removed_ids():
    _, h = _page()
    removed: set[str] = set()
    trr.apply(h, [_reading(error="X")], IDS, removed=removed)
    assert removed == set()


# --- table-repair.v0 R1: a tab in a cell of the main model's table --------------------

TABBED = (
    "<table><tr><td>A1 ab</td><td>B1</td></tr><tr><td>A2</td><td>B2</td></tr></table>"
)


def _with_in_first_cell(h, *nodes):
    """The gold table with `nodes` appended to the paragraph `n4` of its first cell."""

    def walk(node):
        if node.local_id == "n4":
            return dataclasses.replace(node, children=(*node.children, *nodes))
        return dataclasses.replace(node, children=tuple(walk(c) for c in node.children))

    return dataclasses.replace(h, sections=tuple(walk(s) for s in h.sections))


def _tab_and_run():
    return (
        trr.hy.PageNode("n98", "tab", (), None, {}),
        trr.hy.PageNode("n99", "run", (), "ab", {}),
    )


def test_apply_tab_in_cell_replaced_only_when_allowed():
    canonical, h = _page()
    h = _with_in_first_cell(h, *_tab_and_run())
    for kwargs in ({}, {"allow_tabs": False}):
        h2, n = trr.apply(h, [_reading(TABBED)], IDS, **kwargs)
        assert h2 is h and dict(n) == {"table_reader:refused_nested": 1}
    removed: set[str] = set()
    h2, n = trr.apply(h, [_reading(TABBED)], IDS, removed, allow_tabs=True)
    assert n["table_reader:replaced"] == 1
    assert {"n98", "n99"} <= removed
    assert _texts(_table(h2)) == [["A1 ab", "B1"], ["A2", "B2"]]
    assert _strict(canonical, h2).issues == ()


def test_apply_tab_text_is_one_space_in_the_text_checks():
    _, h = _page()
    cell = trr.hy.PageNode("x", "cell", (trr.hy.PageNode(
        "y", "paragraph", (trr.hy.PageNode("r", "run", (), "ab", {}), *_tab_and_run()), None, {}
    ),), None, {})
    row = trr.hy.PageNode("w", "row", (cell,), None, {})
    table = trr.hy.PageNode("t", "table", (row,), None, {})
    assert trr._own_text(table) == "ab ab"


@pytest.mark.parametrize("other", ["footnote_reference", "field", "list", "inline_image"])
def test_apply_tab_and_note_ref_still_refused(other):
    _, h = _page()
    h = _with_in_first_cell(h, *_tab_and_run(), trr.hy.PageNode("n97", other, (), None, {}))
    h2, n = trr.apply(h, [_reading(TABBED)], IDS, allow_tabs=True)
    reason = "has_image" if other == "inline_image" else "nested"
    assert h2 is h and dict(n) == {f"table_reader:refused_{reason}": 1}
