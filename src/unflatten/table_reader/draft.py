"""The main model's tables as the table reader writes them (`table-reader-draft.v0`).

The HTML is only a source of proposed tokens for `assisted.generate_checked`, which keeps nothing
the reader would not have written itself. It is document text: nothing here logs or stores it."""

from __future__ import annotations

import html
from collections.abc import Iterator
from typing import Any

from unflatten.assembly import hypothesis as hy
from unflatten.eval.builder_chain import sealed_adapter as sa
from unflatten.eval import sealed_pages as sealed
from unflatten.model import composite_vocab as cv
from unflatten.table_reader import assisted

POLICY_ID = "table-reader-draft.v0"
POLICY_STATUS = "RATIFIED"  # DEC-105, RFC004-ERRATA-026


def policy_record() -> dict[str, Any]:
    return {
        "policy_id": POLICY_ID,
        "status": POLICY_STATUS,
        "max_draft": assisted.MAX_DRAFT,
        "longest_match": assisted.LONGEST_MATCH,
        "shortest_match": assisted.SHORTEST_MATCH,
    }


def page_tables_html(
    page: sealed.PageDecodeResult, *, vocabulary: cv.CompositeVocabulary, tokenizer: Any
) -> tuple[str, ...]:
    """Every table of a terminated page, nested ones too, in the order they open."""
    hypothesis = sa.page_hypothesis(page, vocabulary=vocabulary, tokenizer=tokenizer)
    return tuple(
        _table_html(node)
        for root in (*hypothesis.sections, *hypothesis.notes)
        for node in _preorder(root)
        if node.node_type == "table"
    )


def _preorder(node: hy.PageNode) -> Iterator[hy.PageNode]:
    yield node
    for child in node.children:
        yield from _preorder(child)


def _table_html(table: hy.PageNode) -> str:
    rows = [
        "<tr>" + "".join(_cell_html(c) for c in row.children if c.node_type == "cell") + "</tr>"
        for row in table.children
        if row.node_type == "row"
    ]
    return "<table>\n" + "\n".join(rows) + "\n</table>"


def _cell_html(cell: hy.PageNode) -> str:
    attributes = "".join(
        f' {name}="{span}"'
        for name, pointer in (("colspan", "/col_span"), ("rowspan", "/row_span"))
        if isinstance(span := cell.typed.get(pointer), int) and span > 1
    )
    lines = (" ".join(line.split()) for line in _cell_lines(cell))
    text = "<br>".join(html.escape(line, quote=False) for line in lines if line)
    return f"<td{attributes}>{text}</td>"


def _cell_lines(node: hy.PageNode) -> Iterator[str]:
    """The lines of every paragraph below `node`; a nested table is its own entry, not text."""
    for child in node.children:
        if child.node_type == "paragraph":
            yield from _paragraph_lines(child)
        elif child.node_type != "table":
            yield from _cell_lines(child)


def _paragraph_lines(paragraph: hy.PageNode) -> list[str]:
    lines = [""]
    for node in _preorder(paragraph):
        if node.node_type == "line_break":
            lines.append("")
        elif node.node_type == "tab":
            lines[-1] += " "
        elif node.node_type == "run":
            lines[-1] += node.text or ""
    return lines
