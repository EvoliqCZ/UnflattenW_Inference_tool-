from unflatten.table_reader import html_grid as hg


def _shape(rows):
    return [[(c.text, c.grid_column, c.col_span, c.row_span) for c in r] for r in rows]


def test_parse_html_spans_and_empty_cells_get_grid_columns():
    text = ("```html\n<table><tr><td rowspan=\"2\">A</td><td colspan=\"2\">B <br> c</td></tr>"
            "<tr><td></td><td>D</td></tr></table>\n```")
    assert _shape(hg.parse_html(text)) == [
        [("A", 0, 1, 2), ("B\nc", 1, 2, 1)],
        [("", 1, 1, 1), ("D", 2, 1, 1)],
    ]


def test_parse_html_without_table_returns_none():
    assert hg.parse_html("I cannot read this image.") is None


def test_parse_html_ignores_rows_of_a_nested_table():
    rows = hg.parse_html(
        "<table><tr><td>x<table><tr><td>in</td></tr></table></td><td>y</td></tr></table>"
    )
    assert len(rows) == 1 and [c.grid_column for c in rows[0]] == [0, 1]


def test_has_nested_table_true_only_for_inner_table():
    assert hg.has_nested_table(
        "<table><tr><td>x<table><tr><td>i</td></tr></table></td></tr></table>"
    )
    assert not hg.has_nested_table("<table><tr><td>x</td></tr></table>")


def test_text_recall_matches_grid_audit_on_pinned_cases():
    assert hg.text_recall("", "anything") == 1.0
    assert hg.text_recall("Názov zákazky", "Názov  zákazky\nPopis") == 1.0
    assert hg.text_recall("abc def", "xyz") < 0.6


def test_grid_text_joins_cells_with_tab_and_rows_with_newline():
    rows = hg.parse_html("<table><tr><td>a</td><td>b</td></tr><tr><td>c</td></tr></table>")
    assert hg.grid_text(rows) == "a\tb\nc"


def test_parse_html_br_ends_a_line_and_spaces_collapse_elsewhere():
    rows = hg.parse_html(
        "<table><tr><td>one  two<br/>three<br><br>four <b>x</b>\n y<br></td></tr></table>"
    )
    assert rows[0][0].text == "one two\nthree\nfour x y"
    assert hg.parse_html("<table><tr><td>a   b</td></tr></table>")[0][0].text == "a b"


def test_parse_html_absurd_spans_are_clamped_above_the_cap_and_parse_fast():
    import time

    start = time.monotonic()
    rows = hg.parse_html(
        '<table><tr><td colspan="99999999" rowspan="99999999">a</td><td>b</td></tr></table>'
    )
    assert time.monotonic() - start < 2
    cell = rows[0][0]
    assert cell.col_span > hg.MAX_SPAN and cell.row_span > len(rows)


def test_parse_html_span_with_thousands_of_digits_does_not_raise():
    rows = hg.parse_html('<table><tr><td colspan="' + "9" * 5000 + '">a</td></tr></table>')
    assert rows[0][0].col_span > hg.MAX_SPAN
