"""HTML table -> grid of cells, and the text-agreement check used by `table-reader-replace.v0`.

Ported from the development scripts:
  - ``qwen-tables-20261217/qwen_tables.py::parse_html``
    (sha256 9956201d4fcb4214a7ebfd731c25734f5e0ba6843560ed025a4e21b1f1dfa4d8)
  - ``s6-ft-tables-20261216/grid_audit.py::{norm, grams, recall}``
    (sha256 d57f3537441bf4e431ff9c5167a2993ee2ff0aed511d076dd7baa03ad1e896c9)
Differences from the original: cells are a frozen dataclass instead of a dict; a `<br>` ends a line of the
cell text (cell text is newline-joined lines, one paragraph each) where the original joined everything with
spaces; and spans are clamped (see `MAX_SPAN`) so an absurd `colspan` cannot stall the parse.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from lxml import html

_SPACE = re.compile(r"\s+")
#: The model head's 118 column slots (DEC-048). `parse_html` clamps a `colspan` to one more than
#: this and a `rowspan` to one more than the row count, so the chain sees the span is out of range
#: (it refuses `bad_grid`) without ever looping over the declared size.
MAX_SPAN = 118
_BREAK = "\ue000"  # private-use mark of a <br> until the cell text is split into lines


@dataclass(frozen=True)
class ReaderCell:
    text: str
    grid_column: int
    col_span: int
    row_span: int


def _root_table(text: str):
    start = text.lower().find("<table")
    if start < 0:
        return None
    return html.fromstring("<div>" + text[start:] + "</div>").find(".//table")


def parse_html(text: str) -> tuple[tuple[ReaderCell, ...], ...] | None:
    """Rows of cells of the first <table>, or None when the output has no table."""
    root = _root_table(text)
    if root is None:
        return None
    taken: set[tuple[int, int]] = set()
    rows = []
    trs = [tr for tr in root.iter("tr") if tr.getparent() is not None
           and next(tr.iterancestors("table")) is root]
    for r, tr in enumerate(trs):
        col, row = 0, []
        for td in tr:
            if td.tag not in ("td", "th"):
                continue
            while (r, col) in taken:
                col += 1
            col_span, row_span = [
                max(1, int(re.sub(r"\D", "", td.get(k) or "1")[:9] or 1))  # 9 digits: no int cap
                for k in ("colspan", "rowspan")
            ]
            col_span = min(col_span, MAX_SPAN + 1)
            row_span = min(row_span, len(trs) + 1)
            for dr in range(row_span):
                for dc in range(col_span):
                    taken.add((r + dr, col + dc))
            for br in td.iter("br"):  # a line break ends a line of the cell: one paragraph each
                br.tail = _BREAK + (br.tail or "")
            texts = [" ".join(t.split()) for t in td.itertext()]
            joined = " ".join(t for t in texts if t)
            lines = (" ".join(line.split()) for line in joined.split(_BREAK))
            text = "\n".join(line for line in lines if line)
            row.append(ReaderCell(text, col, col_span, row_span))
            col += col_span
        rows.append(tuple(row))
    return tuple(rows)


def has_nested_table(text: str) -> bool:
    """True when the first <table> contains another <table>."""
    root = _root_table(text)
    return root is not None and root.find(".//table") is not None


def _norm(text: str) -> str:
    return _SPACE.sub(" ", text).strip()


@lru_cache(maxsize=200_000)
def _grams(text: str) -> Counter:
    text = _norm(text)
    if len(text) < 3:
        return Counter([text]) if text else Counter()
    return Counter(text[i:i + 3] for i in range(len(text) - 2))


def text_recall(part: str, whole: str) -> float:
    """Share of ``part``'s character trigrams found in ``whole``; empty ``part`` gives 1.0."""
    ga, gb = _grams(part), _grams(whole)
    n = sum(ga.values())
    if not n:
        return 1.0
    if len(ga) > len(gb):
        ga, gb = gb, ga
    return sum(min(c, gb[g]) for g, c in ga.items()) / n


def grid_text(rows) -> str:
    """Rows joined by newline, cells of a row by tab."""
    return "\n".join("\t".join(c.text for c in row) for row in rows)
