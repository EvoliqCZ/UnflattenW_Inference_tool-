"""Opt-in chain policy `table-reader-replace.v0` (RATIFIED by DEC-093,
`docs/rfc/RFC004-ERRATA-015.md`; DEC-092 step 2). Off by default; the diagnostic service and the
eval CLI switch it on only when reader weights are given.

What. The fine-tuned table reader (arm L) reads the crop of a table the main model predicted and
answers HTML. This policy swaps the rows, cells, spans and text of that table in the page tree
(`PageHypothesis`) for the reader's grid; the table's own `typed` values (layout, style, paragraph
and run style) stay the main model's. It runs on the tree of every page after
`sa.page_hypothesis` and BEFORE `assemble`, so section joining (DEC-089) sees the swapped table.
Only the tree is touched, never OOXML.

Rules, per reading (readings name DECODER ids; `parser_ids` maps them to the tree's ids):

1. refusals, each counted as `table_reader:refused_<reason>` and the table left exactly as it was:
   `read_error` (the reader failed), `hit_limit` (decode stopped at the token cap), `no_crop`,
   `no_reading` (no HTML, or the id names no table of the tree), `no_table` (the HTML holds no
   rows), `nested` (a nested table in the HTML, or a cell of the main model's table holding
   anything but paragraphs of runs: that content would be lost), `bad_grid` (the reader's grid
   leaves a column slot uncovered, a row without cells or a row span past the last row: the strict
   AST build would refuse the whole document), `no_style` (the table holds no node to take a
   paragraph, run, row or cell style from), `no_width` (no width for the columns), `text_mismatch`
   (recall of the main model's text in the reader's text under `TEXT_RECALL_MIN`; no text on the
   main model's side skips this check), `text_extra` (precision: the share of the reader's text
   found in the main model's table under `TEXT_PRECISION_MIN`; one crop over several tables or
   text outside the table would duplicate text in Word; checked only when the main model's table
   holds text), `has_image` (the main model's table holds an image node:
   the reader answers text only, the image would be lost);
2. a replaced table gets rows `<id>.r<i>`, cells `<id>.r<i>.c<j>`, paragraphs `<cell>.p<k>` (one
   per line of the cell text) and runs `<paragraph>.t`; an empty line is a paragraph without runs,
   the form the decoder gives an empty paragraph;
3. `typed` of a new row, cell, paragraph, run comes from the main model's node at the same place
   (row i, cell j, first paragraph, first run), else from the first node of that type in the
   table; when the reader's row count differs from the main model's, row heights are not carried
   over (mode "auto", value 0, where the keys exist); a cell then gets `/grid_column`,
   `/col_span`, `/row_span`, `/layout/width_mpt` from the reader;
4. with `allow_tabs` (`table-repair.v0` R1, PROPOSED, off by default) a paragraph of the main
   model's table may hold `tab` nodes beside its runs: they are not `nested`, they count as one
   space in the two text checks and they leave with the old cells. Only for a table the main model
   wrote, never for the helper table of `layout-expert-merge.v0`;
5. column widths, in this order: the main model's `/columns/i/width_mpt` when it has as many as
   the reader has columns (`widths_moe`); else the vertical lines of the crop when they number
   columns + 1 (`widths_lines`; scaled to the main model's total width, the rounding remainder to
   the last column); else equal widths (`widths_equal`). Columns beyond the new count are removed.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from unflatten.assembly import hypothesis as hy
from unflatten.table_reader import TableReading
from unflatten.table_reader.html_grid import (
    MAX_SPAN,
    ReaderCell,
    grid_text,
    has_nested_table,
    parse_html,
    text_recall,
)

POLICY_ID = "table-reader-replace.v0"
POLICY_STATUS = "RATIFIED"
ERRATUM = "docs/rfc/RFC004-ERRATA-015.md"
COUNT_PREFIX = "table_reader:"

#: Same threshold the table gate uses for `joined`: the main model's text must be found in the
#: reader's at least this far, else the reader looked at the wrong place.
TEXT_RECALL_MIN = 0.6
#: Share of the reader's text found in the main model's table text; below it the crop holds more
#: than this table (measured: >= 0.95 for single tables, 0.07-0.4 for shared crops).
TEXT_PRECISION_MIN = 0.8
RULES = (
    "refuse_unreadable_and_lossy.v0",
    "grid_from_reader_html.v0",
    "style_from_main_model_nodes.v0",
    "widths_moe_lines_equal.v0",
)
REFUSALS = (
    "read_error",
    "hit_limit",
    "no_crop",
    "no_reading",
    "no_table",
    "nested",
    "bad_grid",
    "no_style",
    "no_width",
    "text_mismatch",
    "text_extra",
    "has_image",
)
#: Node types an image has in the page tree (the same pair `run._IMAGE_NODE_TYPES` recovers).
_IMAGE_TYPES = frozenset({"inline_image", "floating_image"})

_GRID = "/grid_column"
_COL_SPAN = "/col_span"
_ROW_SPAN = "/row_span"
_CELL_WIDTH = "/layout/width_mpt"
_COLUMNS = "/columns"
#: Row height of a row whose old height is not carried over: `default_policy` gives mode "auto";
#: its value is 0, as in every gold "auto" row.
_AUTO_HEIGHT = {"/layout/height/mode": "auto", "/layout/height/value_mpt": 0}


def policy_record() -> dict[str, Any]:
    """The literal policy, embedded in the hashed chain report (integers only)."""
    return {
        "policy_id": POLICY_ID,
        "status": POLICY_STATUS,
        "erratum": ERRATUM,
        "inputs": [
            "reading:html",
            "reading:crop.column_edges_ppm",
            "table:/columns/i/width_mpt",
            "table:text",
        ],
        "writes": [
            "table:rows_cells_paragraphs_runs",
            "table:/columns/i/width_mpt",
            "cell:/grid_column",
            "cell:/col_span",
            "cell:/row_span",
            "cell:/layout/width_mpt",
        ],
        "text_recall_min_ppm": round(TEXT_RECALL_MIN * 1_000_000),
        "text_precision_min_ppm": round(TEXT_PRECISION_MIN * 1_000_000),
        "refusals": list(REFUSALS),
        "width_sources": ["moe", "lines", "equal"],
        "rules": list(RULES),
    }


class _Refused(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# --- the tree ------------------------------------------------------------------------


def _find(nodes: Sequence[hy.PageNode], local_id: str) -> hy.PageNode | None:
    for node in nodes:
        if node.local_id == local_id:
            return node
        found = _find(node.children, local_id)
        if found is not None:
            return found
    return None


def _swap(
    nodes: tuple[hy.PageNode, ...], local_id: str, new: hy.PageNode
) -> tuple[hy.PageNode, ...]:
    """`nodes` with the node `local_id` replaced; the same tuple when it is not below them."""
    out = []
    changed = False
    for node in nodes:
        if node.local_id == local_id:
            out.append(new)
            changed = True
            continue
        children = _swap(node.children, local_id, new)
        if children is node.children:
            out.append(node)
        else:
            out.append(dataclasses.replace(node, children=children))
            changed = True
    return tuple(out) if changed else nodes


def _first(node: hy.PageNode, node_type: str) -> hy.PageNode | None:
    """First node of `node_type` below `node`, in document order."""
    for child in node.children:
        if child.node_type == node_type:
            return child
        found = _first(child, node_type)
        if found is not None:
            return found
    return None


def _descendant_ids(node: hy.PageNode) -> set[str]:
    out: set[str] = set()
    for child in node.children:
        out.add(child.local_id)
        out |= _descendant_ids(child)
    return out


def _holds_image(node: hy.PageNode) -> bool:
    return any(c.node_type in _IMAGE_TYPES or _holds_image(c) for c in node.children)


def _kids(node: hy.PageNode | None, node_type: str) -> list[hy.PageNode]:
    return [c for c in node.children if c.node_type == node_type] if node else []


def _own_text(table: hy.PageNode) -> str:
    """Text of the table, one line per paragraph (runs of a paragraph are one string, a tab is
    one space)."""
    lines = []
    for row in _kids(table, "row"):
        for cell in _kids(row, "cell"):
            for paragraph in _kids(cell, "paragraph"):
                lines.append("".join(
                    " " if n.node_type == "tab" else n.text or ""
                    for n in paragraph.children
                    if n.node_type in ("run", "tab")
                ))
    return "\n".join(lines)


def _holds_only_paragraphs_of_runs(table: hy.PageNode, allow_tabs: bool) -> bool:
    inline = ("run", "tab") if allow_tabs else ("run",)
    for row in table.children:
        if row.node_type != "row":
            return False
        for cell in row.children:
            if cell.node_type != "cell":
                return False
            for paragraph in cell.children:
                if paragraph.node_type != "paragraph":
                    return False
                if any(node.node_type not in inline for node in paragraph.children):
                    return False
    return True


def _moe_column_widths(table: hy.PageNode) -> list[int]:
    widths: list[int] = []
    while True:
        value = table.typed.get(f"{_COLUMNS}/{len(widths)}/width_mpt")
        if isinstance(value, bool) or not isinstance(value, int):
            return widths
        widths.append(value)


# --- the reader's grid ----------------------------------------------------------------


def _checked_grid(rows: tuple[tuple[ReaderCell, ...], ...]) -> int:
    """Number of columns, or `_Refused("bad_grid")` when the strict build would refuse the table."""
    if any(not row for row in rows):
        raise _Refused("bad_grid")
    if any(c.col_span > MAX_SPAN or c.row_span > len(rows) for row in rows for c in row):
        raise _Refused("bad_grid")  # before the loops below, which run row_span x col_span
    columns = max(c.grid_column + c.col_span for row in rows for c in row)
    taken: set[tuple[int, int]] = set()
    for i, row in enumerate(rows):
        for cell in row:
            if i + cell.row_span > len(rows):
                raise _Refused("bad_grid")
            for r in range(i, i + cell.row_span):
                for c in range(cell.grid_column, cell.grid_column + cell.col_span):
                    if (r, c) in taken:
                        raise _Refused("bad_grid")
                    taken.add((r, c))
    if len(taken) != len(rows) * columns:
        raise _Refused("bad_grid")
    return columns


def _widths(
    table: hy.PageNode, reading: TableReading, columns: int, counts: Counter[str]
) -> list[int]:
    moe = _moe_column_widths(table)
    if len(moe) == columns:
        counts[COUNT_PREFIX + "widths_moe"] += 1
        return moe
    total = sum(moe)
    if total <= 0:
        raise _Refused("no_width")
    edges = reading.crop.column_edges_ppm if reading.crop else ()
    if len(edges) == columns + 1:
        gaps = [b - a for a, b in zip(edges, edges[1:])]
        if all(g > 0 for g in gaps):
            widths = [round(g * total / sum(gaps)) for g in gaps]
            widths[-1] += total - sum(widths)
            if all(w > 0 for w in widths):
                counts[COUNT_PREFIX + "widths_lines"] += 1
                return widths
    widths = [total // columns] * columns
    widths[-1] += total - sum(widths)
    if widths[0] <= 0:
        raise _Refused("no_width")
    counts[COUNT_PREFIX + "widths_equal"] += 1
    return widths


def _build_table(
    table: hy.PageNode,
    rows: tuple[tuple[ReaderCell, ...], ...],
    columns: int,
    widths: list[int],
) -> hy.PageNode:
    old_rows = _kids(table, "row")

    def fallback(node_type: str) -> hy.PageNode:
        found = _first(table, node_type)
        if found is None:
            raise _Refused("no_style")
        return found

    new_rows = []
    for i, row in enumerate(rows):
        old_row = old_rows[i] if i < len(old_rows) else fallback("row")
        old_cells = _kids(old_row, "cell") if i < len(old_rows) else []
        row_id = f"{table.local_id}.r{i}"
        new_cells = []
        for j, cell in enumerate(row):
            old_cell = old_cells[j] if j < len(old_cells) else fallback("cell")
            cell_id = f"{row_id}.c{j}"
            old_paragraph = _first(old_cell, "paragraph") or fallback("paragraph")
            old_run = _first(old_paragraph, "run")
            lines = cell.text.split("\n")
            paragraphs = []
            for k, line in enumerate(lines):
                paragraph_id = f"{cell_id}.p{k}"
                runs: tuple[hy.PageNode, ...] = ()
                if line.strip():
                    run_style = old_run or _first(table, "run")
                    if run_style is None:
                        raise _Refused("no_style")
                    runs = (
                        hy.PageNode(f"{paragraph_id}.t", "run", (), line, dict(run_style.typed)),
                    )
                paragraphs.append(
                    hy.PageNode(paragraph_id, "paragraph", runs, None, dict(old_paragraph.typed))
                )
            typed = dict(old_cell.typed)
            typed[_GRID] = cell.grid_column
            typed[_COL_SPAN] = cell.col_span
            typed[_ROW_SPAN] = cell.row_span
            typed[_CELL_WIDTH] = sum(widths[cell.grid_column : cell.grid_column + cell.col_span])
            new_cells.append(hy.PageNode(cell_id, "cell", tuple(paragraphs), None, typed))
        row_typed = dict(old_row.typed)
        if len(rows) != len(old_rows):  # the old heights belonged to other rows
            for pointer, value in _AUTO_HEIGHT.items():
                if pointer in row_typed:
                    row_typed[pointer] = value
        new_rows.append(hy.PageNode(row_id, "row", tuple(new_cells), None, row_typed))
    typed = {k: v for k, v in table.typed.items() if not _is_column_width(k)}
    for index, width in enumerate(widths):
        typed[f"{_COLUMNS}/{index}/width_mpt"] = width
    if _COLUMNS in typed:
        typed[_COLUMNS] = columns
    return dataclasses.replace(table, children=tuple(new_rows), typed=typed)


def _is_column_width(pointer: str) -> bool:
    parts = pointer.split("/")
    return len(parts) == 4 and parts[1] == "columns" and parts[3] == "width_mpt"


# --- the policy ------------------------------------------------------------------------


def apply(
    hypothesis: hy.PageHypothesis,
    readings: Sequence[TableReading],
    parser_ids: Mapping[str, str],
    removed: set[str] | None = None,
    *,
    allow_tabs: bool = False,
) -> tuple[hy.PageHypothesis, Counter[str]]:
    """`hypothesis` with every read table's grid and text swapped for the reader's, and the counts.

    Returns the same object when nothing changed. When `removed` is given, the tree ids of the
    rows, cells, paragraphs and runs the replaced tables had (the old descendants; a table keeps
    its own id) are added to it: the caller drops the region predictions of those nodes.
    `allow_tabs` is rule 4."""
    counts: Counter[str] = Counter()
    current = hypothesis
    for reading in readings:
        try:
            replaced, gone = _replace_one(current, reading, parser_ids, counts, allow_tabs)
        except _Refused as refusal:
            counts[COUNT_PREFIX + "refused_" + refusal.reason] += 1
            continue
        if removed is not None:
            removed |= gone
        counts[COUNT_PREFIX + "replaced"] += 1
        current = replaced
    return current, Counter({k: v for k, v in counts.items() if v})


def _replace_one(
    hypothesis: hy.PageHypothesis,
    reading: TableReading,
    parser_ids: Mapping[str, str],
    counts: Counter[str],
    allow_tabs: bool,
) -> tuple[hy.PageHypothesis, set[str]]:
    if reading.error is not None:
        raise _Refused("read_error")
    if reading.hit_limit:
        raise _Refused("hit_limit")
    if reading.crop is None:
        raise _Refused("no_crop")
    if not reading.html or not reading.html.strip():
        raise _Refused("no_reading")
    parser_id = parser_ids.get(reading.local_node_id)
    table = _find((*hypothesis.sections, *hypothesis.notes), parser_id) if parser_id else None
    if table is None or table.node_type != "table":
        raise _Refused("no_reading")
    rows = parse_html(reading.html)
    if not rows:
        raise _Refused("no_table")
    if _holds_image(table):
        raise _Refused("has_image")
    if has_nested_table(reading.html) or not _holds_only_paragraphs_of_runs(table, allow_tabs):
        raise _Refused("nested")
    own = _own_text(table)
    if own.strip() and text_recall(own, grid_text(rows)) < TEXT_RECALL_MIN:
        raise _Refused("text_mismatch")
    if own.strip() and text_recall(grid_text(rows), own) < TEXT_PRECISION_MIN:
        raise _Refused("text_extra")
    columns = _checked_grid(rows)
    local = Counter[str]()
    widths = _widths(table, reading, columns, local)
    new = _build_table(table, rows, columns, widths)
    counts.update(local)
    replaced = dataclasses.replace(
        hypothesis,
        sections=_swap(hypothesis.sections, table.local_id, new),
        notes=_swap(hypothesis.notes, table.local_id, new),
    )
    return replaced, _descendant_ids(table) - _descendant_ids(new)
