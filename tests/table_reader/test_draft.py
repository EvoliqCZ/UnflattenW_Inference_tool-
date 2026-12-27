"""The main model's tables as the reader writes them. Invented text only, byte-frame tokens."""

from __future__ import annotations

from tests.assembly.test_hypothesis import _T, TOKENIZER, VOCABULARY, _ids, _raw
from tests.eval.builder_chain.test_sealed_adapter import _page_decode_result
from unflatten.model import events_vocab as ev
from unflatten.model.typed_decode import TypedPrediction
from unflatten.table_reader import assisted, draft
from unflatten.table_reader.html_grid import parse_html


def _cell(*paragraphs: str) -> list:
    """One cell; each argument is the text of one paragraph of one run ("" = empty paragraph)."""
    items: list = ["CELL_OPEN"]
    for text in paragraphs:
        items += ["PARAGRAPH_OPEN", "RUN_OPEN", _T(text), "RUN_CLOSE", "PARAGRAPH_CLOSE"]
    return [*items, "CELL_CLOSE"]


def _table(*rows: list) -> list:
    items: list = ["TABLE_OPEN"]
    for cells in rows:
        items += ["ROW_OPEN", *[x for cell in cells for x in cell], "ROW_CLOSE"]
    return [*items, "TABLE_CLOSE"]


def _html(body: list, spans: dict[int, dict[str, int]] | None = None) -> tuple[str, ...]:
    """`spans`: cell ordinal (preorder of CELL_OPEN) -> pointer -> value."""
    items = ["FRAGMENT_BEGIN", "SECTION_OPEN", *body, "SECTION_CLOSE", "END_FRAGMENT"]
    bare = _raw(items)
    cells = [s for s in bare.node_states if s.node_type == "cell"]
    cells.sort(key=lambda s: s.open_event_index)
    typed = tuple(
        TypedPrediction(cells[n].local_node_id, "cell", pointer, "h.cell", value)
        for n, pointers in (spans or {}).items()
        for pointer, value in pointers.items()
    )
    page = _page_decode_result(_raw(items, typed))
    return draft.page_tables_html(page, vocabulary=VOCABULARY, tokenizer=TOKENIZER)


def test_page_tables_html_plain_grid_matches_reader_format():
    body = _table([_cell("alpha"), _cell("beta")], [_cell(), _cell("")])
    assert _html(body) == (
        "<table>\n<tr><td>alpha</td><td>beta</td></tr>\n<tr><td></td><td></td></tr>\n</table>",
    )


def test_page_tables_html_spans_and_line_breaks():
    broken = [
        "CELL_OPEN", "PARAGRAPH_OPEN", "RUN_OPEN", _T("one   two "), "RUN_CLOSE",
        "TAB", "RUN_OPEN", _T("three"), "RUN_CLOSE", ev.LEAF_TOKEN["line_break"],
        "RUN_OPEN", _T("four"), "RUN_CLOSE", "PARAGRAPH_CLOSE", "CELL_CLOSE",
    ]
    body = _table([_cell("a", "", "b"), broken, _cell("c")])
    out = _html(
        body,
        spans={0: {"/row_span": 3, "/col_span": 2}, 1: {"/col_span": 1, "/row_span": 1},
               2: {"/row_span": 2}},
    )
    assert out == (
        '<table>\n<tr><td colspan="2" rowspan="3">a<br>b</td><td>one two three<br>four</td>'
        '<td rowspan="2">c</td></tr>\n</table>',
    )


def test_page_tables_html_escapes_markup():
    out = _html(_table([_cell("""<b> & "q" 'r'""")]))
    assert out == ("""<table>\n<tr><td>&lt;b&gt; &amp; "q" 'r'</td></tr>\n</table>""",)
    assert parse_html(out[0])[0][0].text == """<b> & "q" 'r'"""


def test_page_tables_html_nested_table_and_image_give_no_error():
    outer = [
        "CELL_OPEN", "PARAGRAPH_OPEN", ev.LEAF_TOKEN["inline_image"], "RUN_OPEN", _T("own"),
        "RUN_CLOSE", "PARAGRAPH_CLOSE", *_table([_cell("inner")]), "CELL_CLOSE",
    ]
    image_only = [
        "CELL_OPEN", "PARAGRAPH_OPEN", ev.LEAF_TOKEN["inline_image"], "PARAGRAPH_CLOSE",
        "CELL_CLOSE",
    ]
    body = [*_table([outer, image_only]), *_table([]), *_table()]
    assert _html(body) == (
        "<table>\n<tr><td>own</td><td></td></tr>\n</table>",
        "<table>\n<tr><td>inner</td></tr>\n</table>",
        "<table>\n<tr></tr>\n</table>",
        "<table>\n\n</table>",
    )


def test_page_tables_html_no_table_is_empty():
    assert _html(["PARAGRAPH_OPEN", "PARAGRAPH_CLOSE"]) == ()
    assert _ids(["SECTION_OPEN"])  # the helper builds real tokens


def test_policy_record_holds_the_rule_numbers():
    assert draft.policy_record() == {
        "policy_id": "table-reader-draft.v0",
        "status": "RATIFIED",
        "max_draft": 31,
        "longest_match": 8,
        "shortest_match": 1,
    }
    assert (assisted.MAX_DRAFT, assisted.LONGEST_MATCH, assisted.SHORTEST_MATCH) == (31, 8, 1)
