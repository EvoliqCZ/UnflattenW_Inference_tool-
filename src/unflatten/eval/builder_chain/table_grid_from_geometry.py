"""Opt-in chain policy `table-grid-from-geometry.v0` (RATIFIED,
`docs/rfc/RFC004-ERRATA-013.md`, DEC-088, owner 2026-12-16). Off by default;
the diagnostic service applies it always, first, in both chains.

Why. Today a table's Word grid comes from `/col_span` and `/row_span`, one
independent regression per cell (`headless-defaults.v0` rule 4 then lets the
widest row set the column count). Measured on MoE 98k, 214 bordered tables on
600 pages: on a CORRECT prefix the span head is right for 31 of 426
horizontally merged cells and 1 of 42 vertically merged ones (value 1 wins by
majority), while the same model places the text of a cell within 0.4 % of the
page width (median) and its cell widths put a column line within 2.5 % of the
table width. The numbers the grid is built from are the ones the model
cannot learn; the positions it reads well are not used.

What. Per table, the grid is read from two predictions of the model itself:
every cell's `/layout/width_mpt` (a point estimate of where its row's lines
are) and the region of its text (a line between two cells must lie right of
the ink on its left and left of the ink on its right). The table then gets
the shortest description that explains all rows: rows share layouts, layouts
share column edges, and one more edge or layout is accepted only when it
explains more than it costs (costs in nats, from the measured errors of the
model's widths and regions). One noisy row cannot add a column, a genuinely merged row can.
`/col_span` and `/grid_column` are not read. The Tree Decoder stays the only
authority on which rows and cells exist (RFC004 §53.1): nothing is added,
removed or moved between rows.

Rules, per table (tables in `open_event_index` order):

1. inputs: rows and cells in tree order; a cell's width, its predicted
   `/row_span` (a predicted vertical merge is kept: the solver holds its place
   in the rows below), and the x-extent of its first region; the table's place
   on the page from the section page width, left margin and table indent;
2. refusals, counted, table left exactly as decoded: no cell at all; a row
   with more cells than the column head has slots (a decoder loop); a row
   whose texts overlap (two rows joined into one); no row with every width
   known; more columns than slots; a predicted vertical merge the geometry
   puts elsewhere;
3. placement: the predicted table width is fitted onto the ink (the frame may
   move and grow, every step away from the prediction costs);
4. spans from the shortest description (above); widths = column shares times
   the table width, snapped to the text width (page minus margins) when
   within `SNAP` of it -- 74 of 159 gold tables are within 3 % of it; a column
   is widened to hold `ROOM` of the widest single-column ink in it, the room
   taken from the columns with the most to spare;
5. writes: every cell's `/col_span`, `/row_span`, `/layout/width_mpt` (the sum
   of its columns) and the table's `/columns/i/width_mpt`.

Chain order: FIRST, before `headless-defaults.v0`, whose rule 4 then derives
every `/grid_column` from these spans (first free column) and finds rows that
already fill the table; `table-geometry.v0` afterwards reads the same widths.
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from statistics import median
from typing import Any

from unflatten.eval import sealed_pages as sealed

POLICY_ID = "table-grid-from-geometry.v0"
POLICY_STATUS = "RATIFIED"
ERRATUM = "docs/rfc/RFC004-ERRATA-013.md"
COUNT_PREFIX = "table_grid_from_geometry:"
_HEAD_ID = "policy." + POLICY_ID

# MoE 98k P1 cohort, 16.12.2026. NOISE and INK are measured errors; CAP, EDGE, PATTERN, REACH,
# MIN_COLUMN and OVERLAP are set once, not searched; SNAP and ROOM were chosen on these same pages
# (SNAP from 5/10/15/20 %, ROOM after 1.0 made two pages worse), so only the G2 pages judge them.
NOISE = 0.036  # width-based lines miss by 2.5 % of the table width (median), 7 % (90 %)
INK = 0.008  # ink edges miss by 0.4 % of the page width (median), 1.3 % (90 %)
CAP = 8.0  # no single line can cost more than this: some predictions are simply wrong
EDGE = 4.0  # describing one more column edge: about 1 in 50 positions
PATTERN = 2.0  # describing one more row layout
REACH = 0.25  # edges further apart are never the same line
MIN_COLUMN = 0.004
OVERLAP = 0.005  # a text starting this far left of the middle of the previous one: rows were joined
SNAP = 0.15  # predicted table widths miss by 3 % (half of them) to 14 % (one in ten)
ROOM = 0.8  # share of a cell's ink width its column must hold at least
MAX_CELLS = 118  # slots of the model's column head; `table-geometry.v0` caps there too
RULES = (
    "rows_and_cells_in_tree_order.v0",
    "refuse_contradicting_geometry.v0",
    "table_placed_on_the_ink.v0",
    "spans_from_shortest_description.v0",
    "widths_snapped_and_roomy.v0",
)


def _ppm(x: float) -> int:
    return round(x * 1_000_000)


def policy_record() -> dict[str, Any]:
    """The literal policy, embedded in the hashed chain report (integers only)."""
    return {
        "policy_id": POLICY_ID,
        "status": POLICY_STATUS,
        "erratum": ERRATUM,
        "inputs": [
            "cell:/layout/width_mpt",
            "cell:/row_span",
            "cell:region",
            "section:/page/width_mpt",
            "section:/margins/left_mpt",
            "section:/margins/right_mpt",
            "table:/layout/indent_mpt",
        ],
        "writes": [
            "cell:/col_span",
            "cell:/row_span",
            "cell:/layout/width_mpt",
            "table:/columns/i/width_mpt",
        ],
        "constants_ppm": {
            "noise": _ppm(NOISE),
            "ink": _ppm(INK),
            "reach": _ppm(REACH),
            "min_column": _ppm(MIN_COLUMN),
            "overlap": _ppm(OVERLAP),
            "snap": _ppm(SNAP),
            "room": _ppm(ROOM),
        },
        "costs_milli_nats": {
            "cap": round(CAP * 1000),
            "edge": round(EDGE * 1000),
            "pattern": round(PATTERN * 1000),
        },
        "placement": {
            "grow_steps": [-3, 20],
            "grow_ppm": 25_000,
            "shift_steps": [-12, 12],
            "shift_ppm": 5_000,
            "outside_cap_ppm": 100_000,
            "shift_cost_ppm": 400,
            "grow_cost_ppm": 800,
        },
        "max_cells_per_row": MAX_CELLS,
        "rules": list(RULES),
    }


# --- policy on a decoded page ---------------------------------------------------


class _Predictions:
    def __init__(self, predictions: tuple[Any, ...]) -> None:
        self.out: list[dict[str, Any]] = list(predictions)
        self._index = {(p["local_node_id"], p["pointer"]): i for i, p in enumerate(self.out)}

    def get_int(self, node: str, pointer: str) -> int | None:
        i = self._index.get((node, pointer))
        value = self.out[i]["value"] if i is not None else None
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def set(self, node: str, node_type: str, pointer: str, value: int) -> bool:
        i = self._index.get((node, pointer))
        if i is None:
            self._index[(node, pointer)] = len(self.out)
            self.out.append(
                {
                    "head_id": _HEAD_ID,
                    "local_node_id": node,
                    "node_type": node_type,
                    "pointer": pointer,
                    "value": value,
                }
            )
            return True
        old = self.out[i]["value"]
        if type(old) is type(value) and old == value:
            return False
        self.out[i] = {**self.out[i], "value": value}
        return True


def apply(page: sealed.PageDecodeResult) -> tuple[sealed.PageDecodeResult, Counter[str]]:
    """`page` with every table's spans and widths read from its geometry, and the counts."""
    counts: Counter[str] = Counter()
    if page.node_states is None:
        return page, counts
    preds = _Predictions(page.typed_predictions)
    states = sorted(page.node_states, key=lambda s: s.open_event_index or 0)
    children: dict[str | None, list[str]] = {}
    kind: dict[str, str] = {}
    parent: dict[str, str | None] = {}
    for s in states:
        kind[s.local_node_id], parent[s.local_node_id] = s.node_type, s.parent_local_node_id
        children.setdefault(s.parent_local_node_id, []).append(s.local_node_id)
    boxes = {x.local_node_id: x.regions[0].bbox_ppm for x in page.region_predictions if x.regions}
    for table in (s.local_node_id for s in states if s.node_type == "table"):
        rows = [
            [c for c in children.get(r, ()) if kind[c] == "cell"]
            for r in children.get(table, ())
            if kind[r] == "row"
        ]
        section: str | None = table
        while section is not None and kind.get(section) != "section":
            section = parent.get(section)
        page_width = preds.get_int(section, "/page/width_mpt") if section else None
        left = (preds.get_int(section, "/margins/left_mpt") or 0) if section else 0
        right = (preds.get_int(section, "/margins/right_mpt") or 0) if section else 0
        guess = left + (preds.get_int(table, "/layout/indent_mpt") or 0)
        cells = [
            [
                {
                    "width": preds.get_int(c, "/layout/width_mpt"),
                    "down": max(1, preds.get_int(c, "/row_span") or 1),
                    "box": [boxes[c][0] / 1e6, boxes[c][2] / 1e6] if c in boxes else None,
                }
                for c in row
            ]
            for row in rows
        ]
        grid, reason = table_grid(
            cells,
            page_width,
            guess / page_width if page_width else 0.0,
            page_width - left - right if page_width else None,
        )
        if grid is None:
            counts[COUNT_PREFIX + str(reason)] += 1
            continue
        widths = grid["widths"]
        for i, w in enumerate(widths):
            preds.set(table, "table", f"/columns/{i}/width_mpt", w)
        for spans, down, row in zip(grid["spans"], grid["down"], rows):
            for (at, n), d, cell in zip(spans, down, row):
                counts[COUNT_PREFIX + "col_span_changed"] += preds.set(cell, "cell", "/col_span", n)
                counts[COUNT_PREFIX + "row_span_changed"] += preds.set(cell, "cell", "/row_span", d)
                preds.set(cell, "cell", "/layout/width_mpt", sum(widths[at : at + n]))
        counts[COUNT_PREFIX + "tables_regridded"] += 1
    counts = Counter({k: v for k, v in counts.items() if v})
    edited = dataclasses.replace(page, typed_predictions=type(page.typed_predictions)(preds.out))
    return edited, counts


# --- one table -------------------------------------------------------------------


def table_grid(
    rows: list[list[dict[str, Any]]],
    page_width: int | None,
    guess: float,
    text_width: int | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """(grid, None), or (None, reason) when the table's geometry contradicts itself.

    rows: cells {"width": mpt|None, "box": [x0, x1] page shares|None, "down": predicted row
    span}; page_width in mpt; guess = predicted left edge as a page share; text_width = page
    minus margins. grid = {"spans": [[(first column, columns)]], "down", "widths": mpt}."""
    if not any(rows):
        return None, "refused_no_cells"
    if max(map(len, rows)) > MAX_CELLS:
        return None, "refused_too_many_cells"
    for (
        row
    ) in rows:  # the texts of one row stand side by side; when they overlap, two rows were joined
        ink = [c["box"] for c in row if c.get("box")]
        if any(b[0] < (a[0] + a[1]) / 2 - OVERLAP for a, b in zip(ink, ink[1:])):
            return None, "refused_overlapping_text"
    placed = bool(page_width and page_width > 0)
    full = [[c if placed else {**c, "box": None} for c in r] for r in rows]
    ghosts = []
    for r, row in enumerate(
        [list(r) for r in full]
    ):  # a predicted vertical merge holds its place below
        for k, cell in enumerate(row):
            for below in range(r + 1, min(len(rows), r + (cell.get("down") or 1))):
                ghost = {"width": cell["width"], "box": None}
                full[below].insert(min(k, len(full[below])), ghost)
                ghosts.append((ghost, cell))
    weighted = sorted(
        (sum(c["width"] for c in r), len(r))
        for r in full
        if r and all(c["width"] and c["width"] > 0 for c in r)
    )
    if not weighted:
        return None, "refused_no_widths"
    half, run = sum(n for _, n in weighted) / 2, 0
    for whole, n in weighted:  # the cell-weighted median row width
        run += n
        if run >= half:
            break
    place = page_place(full, whole / page_width, guess) if placed else None
    if place:
        whole = (place[1] - place[0]) * page_width
    spans, columns = solve(full, *(place or (0.0, 1.0)))
    if len(columns) > MAX_CELLS:
        return None, "refused_too_many_columns"
    position = {id(c): s for row, cells in zip(spans, full) for s, c in zip(row, cells)}
    if any(position[id(g)] != position[id(owner)] for g, owner in ghosts):
        return None, "refused_vertical_merge_conflict"
    if text_width and abs(whole / text_width - 1) <= SNAP:
        whole = text_width
    widths = [x * whole for x in columns]
    if placed:
        widths = roomy(widths, full, spans, page_width)
    ghost_ids = {id(g) for g, _ in ghosts}
    keep = [
        [s for s, c in zip(row, cells) if id(c) not in ghost_ids] for row, cells in zip(spans, full)
    ]
    down = [[min(c.get("down") or 1, len(rows) - r) for c in row] for r, row in enumerate(rows)]
    return {"spans": keep, "down": down, "widths": [max(1, round(w)) for w in widths]}, None


def roomy(widths, rows, spans, page_width):
    """Columns wide enough for most of the ink they hold; the room comes from the columns with
    the most to spare."""
    need = [1.0] * len(widths)
    for row, places in zip(rows, spans):
        for cell, (at, n) in zip(row, places):
            if n == 1 and cell.get("box"):
                need[at] = max(need[at], ROOM * (cell["box"][1] - cell["box"][0]) * page_width)
    short = sum(max(0.0, n - w) for n, w in zip(need, widths))
    spare = sum(max(0.0, w - n) for n, w in zip(need, widths))
    if not short:
        return widths
    keep = max(0.0, 1 - short / spare) if spare else 0.0
    return [n if w < n else n + (w - n) * keep for n, w in zip(need, widths)]


def page_place(rows, width, guess):
    """(left, right) of the table in page shares, starting from the predicted place.

    The predicted width is often too small, the ink is not: the frame may move and grow as far
    as it takes to bring the ink inside the cells, and pays for every step away."""
    cells = []
    for row in rows:
        lines = row_lines([c["width"] for c in row]) if row else None
        if lines is None:
            continue
        stops = [0.0, *lines, 1.0]
        cells += [(stops[k], stops[k + 1], c["box"]) for k, c in enumerate(row) if c.get("box")]
    if not cells or not width:
        return None
    best = None
    for grow in range(-3, 21):
        for step in range(-12, 13):
            w = width * (1 + 0.025 * grow)
            lo = guess + step * 0.005 * width
            out = sum(
                min(0.1, max(0.0, lo + a * w - b[0]) / w)
                + min(0.1, max(0.0, b[1] - lo - z * w) / w)
                for a, z, b in cells
            ) / len(cells)
            score = out + 0.0004 * abs(step) + 0.0008 * abs(grow)
            if best is None or score < best[0]:
                best = score, (lo, lo + w)
    return best[1]


# --- the solver ---------------------------------------------------------------------


def row_lines(widths):
    """Inner vertical lines of one row as shares of its width; None when a width is missing."""
    if not widths or any(not w or w <= 0 for w in widths):
        return None
    total, out, run = sum(widths), [], 0
    for w in widths[:-1]:
        run += w
        out.append(run / total)
    return out


def row_marks(row, left, right):
    """Inner lines of a row as (position, lowest, highest) shares of the table width."""
    n = len(row)
    lines = row_lines([c["width"] for c in row]) or [(k + 1) / n for k in range(n - 1)]
    span = right - left
    ink = [
        None
        if not c.get("box") or span <= 0
        else ((c["box"][0] - left) / span, (c["box"][1] - left) / span)
        for c in row
    ]
    out = []
    for k, line in enumerate(lines):
        low = max((b[1] for b in ink[: k + 1] if b), default=0.0)
        high = min((b[0] for b in ink[k + 1 :] if b), default=1.0)
        if low > high:
            low = high = (low + high) / 2
        out.append([min(max(line, low), high), low, high])
    for k in range(1, len(out)):  # keep the order when clipping made two lines meet
        out[k][0] = max(out[k][0], out[k - 1][0])
    return [tuple(min(max(x, 0.0), 1.0) for x in m) for m in out]


def cost(mark, edge):
    at, low, high = mark
    return min(CAP, abs(at - edge) / NOISE + max(0.0, low - edge, edge - high) / INK)


def place_edge(marks):
    """Best position for the lines that share an edge: their median, moved out of the ink."""
    at = median(m[0] for m in marks)
    spots = {at, *(x for m in marks for x in m if 0.0 < x < 1.0)}
    if len(spots) > 60:
        spots = {at, *sorted(spots)[:: len(spots) // 60 + 1]}
    return min(sorted(spots), key=lambda x: (round(sum(cost(m, x) for m in marks), 6), abs(x - at)))


class Layouts:
    """Rows grouped into layouts; a layout is a tuple of edge names in one shared edge table."""

    def __init__(self, marks, groups, names=None, at=None):
        self.marks, self.groups = marks, groups  # groups: lists of row numbers
        self.names, self.at = names or [None] * len(groups), dict(at or {})
        fresh = [g for g, mine in enumerate(self.names) if mine is None]
        for g in fresh:  # a new layout starts with edges of its own
            self.names[g] = [(len(groups), g, k) for k in range(len(marks[groups[g][0]]))]
        for g in fresh:
            last = 0.0
            for name in self.names[g]:  # the lines of one row never cross
                last = self.at[name] = max(place_edge(self.users(name)), last + 1e-6)
        used = {n for mine in self.names for n in mine}
        self.at = {n: x for n, x in self.at.items() if n in used}

    def replaced(self, g, parts):
        """The same layouts with layout `g` split into two new ones."""
        return Layouts(
            self.marks,
            [*self.groups[:g], *parts, *self.groups[g + 1 :]],
            [*map(list, self.names[:g]), None, None, *map(list, self.names[g + 1 :])],
            self.at,
        )

    def users(self, *names):
        return [
            self.marks[r][k]
            for rows, mine in zip(self.groups, self.names)
            for k, name in enumerate(mine)
            if name in names
            for r in rows
        ]

    def misfit(self, name):
        return sum(cost(m, self.at[name]) for m in self.users(name))

    def merged(self):
        """Join edges of different layouts while the description gets shorter."""
        gains = {}
        while True:
            best = None
            order = sorted(self.at, key=lambda n: self.at[n])
            for i, a in enumerate(order):
                for b in order[i + 1 :]:
                    if self.at[b] - self.at[a] > REACH:
                        break
                    if any(a in mine and b in mine for mine in self.names):
                        continue
                    if (a, b) not in gains:
                        users = self.users(a, b)
                        spot = place_edge(users)
                        gains[a, b] = (
                            EDGE
                            + self.misfit(a)
                            + self.misfit(b)
                            - sum(cost(m, spot) for m in users),
                            spot,
                        )
                    gain, spot = gains[a, b]
                    if (
                        gain > 1e-9
                        and (best is None or gain > best[0])
                        and all(
                            self.fits(mine, a, b, spot)
                            for mine in self.names
                            if a in mine or b in mine
                        )
                    ):
                        best = gain, a, b, spot
            if best is None:
                return self
            _, a, b, spot = best
            self.names = [[a if n == b else n for n in mine] for mine in self.names]
            del self.at[b]
            self.at[a] = spot
            gains = {k: v for k, v in gains.items() if a not in k and b not in k}

    def fits(self, mine, a, b, spot):
        """Would the layout keep its lines in order if its edge a or b moved to `spot`?"""
        line = [spot if n in (a, b) else self.at[n] for n in mine]
        return all(x < y for x, y in zip(line, line[1:]))

    def total(self):
        rows = sum(map(len, self.groups))
        return (
            EDGE * len(self.at)
            + PATTERN * len(self.groups)
            + sum(map(self.misfit, self.at))
            - sum(len(g) * math.log(len(g) / rows) for g in self.groups)
        )


def distance(a, b):
    """Disagreement of two rows with the same number of lines."""
    return sum(
        min(cost(x, place_edge([x, y])) + cost(y, place_edge([x, y])), CAP) for x, y in zip(a, b)
    )


def split(marks, rows):
    """Two-way split of rows that share a layout: the two most different rows attract the others."""
    if len(rows) < 2:
        return None
    keys = {}
    for r in rows:
        keys.setdefault(tuple(marks[r]), r)
    some = list(keys.values())[:40]
    far = max(
        ((distance(marks[x], marks[y]), x, y) for i, x in enumerate(some) for y in some[i + 1 :]),
        default=None,
    )
    if far is None or far[0] < 1.0:
        return None
    centres = [marks[far[1]], marks[far[2]]]
    parts = None
    for _ in range(5):
        new = [[], []]
        for r in rows:
            d = [sum(cost(m, c[0]) for m, c in zip(marks[r], centre)) for centre in centres]
            new[d[1] < d[0]].append(r)
        if new == parts or not new[0] or not new[1]:
            break
        parts = new
        centres = [
            [(place_edge([marks[r][k] for r in part]), 0, 1) for k in range(len(marks[rows[0]]))]
            for part in parts
        ]
    return parts


def solve(rows, left=0.0, right=1.0):
    """rows -> (spans, columns): spans[r][c] = (start, width in columns), columns = width shares."""
    marks = [row_marks(r, left, right) if r else [] for r in rows]
    by_count = {}
    for r, m in enumerate(marks):
        if m:
            by_count.setdefault(len(m), []).append(r)
    best = Layouts(marks, list(by_count.values())).merged() if by_count else None
    tried = set()
    while best is not None:
        trial = None
        for g, members in enumerate(best.groups):
            if tuple(members) in tried:
                continue
            parts = split(marks, members)
            option = best.replaced(g, parts).merged() if parts else None
            if option is None or option.total() >= best.total() - 1e-9:
                tried.add(tuple(members))
            elif trial is None or option.total() < trial.total():
                trial = option
        if trial is None:
            break
        best = trial
    at = dict(best.at) if best else {}
    order = sorted(at, key=lambda n: at[n])
    edges = [at[n] for n in order]
    for k in range(len(edges)):  # distinct lines keep a visible width
        edges[k] = max(edges[k], (edges[k - 1] if k else 0.0) + MIN_COLUMN)
    rank = {n: k + 1 for k, n in enumerate(order)}
    stops = (
        {
            r: [rank[n] for n in mine]
            for members, mine in zip(best.groups, best.names)
            for r in members
        }
        if best
        else {}
    )
    out = []
    for r, row in enumerate(rows):
        at_row = [0, *stops.get(r, []), len(edges) + 1]
        out.append([(a, b - a) for a, b in zip(at_row, at_row[1:])] if row else [])
    bounds = [0.0, *edges, max(1.0, edges[-1] + MIN_COLUMN if edges else 1.0)]
    return out, [b - a for a, b in zip(bounds, bounds[1:])]
