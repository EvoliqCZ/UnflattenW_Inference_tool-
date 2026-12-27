"""Pixel crops of the tables the main model predicted, for the table reader (DEC-092 step 2).

Algorithms are ported with unchanged constants from ops/qwen-tables-20261217 (`ruled_tables.py`,
`qwen_tables.frame_box` and `pixel_crop`, `qwen_tables_moe.extend_by_borders`; sha256 in the
plan's Sources table). Differences from the probe: boxes are pixels throughout, the ruled-table
pairing uses the stretched MoE box (the probe paired with the gold box), and `column_edges_ppm` is
new. The page raster is document text: nothing here logs or stores it.

`table-repair.v0` (RATIFIED, off by default, `repair=True` of `table_crops`; only with layout
expert boxes): a main-model table that got no expert box, but whose rows reach one that would be
read as a new table, takes that box and its nearby rows when the crop then holds all its rows, its
own box and no other text of the page (C1), and an expert box stretched along the borders stops at
the next expert table above or below it, a crop margin outside its own box at the least; a
main-model table, with an expert box or without one, takes a crop that differs from its crop
without C2 only when that crop too holds its rows, its own box and no other text, and a table only
the expert found goes back to its crop without C2 when a text block of the page lies mostly in it
and mostly in another crop (C2).

A horizontal line is a run of dark pixels at least 4 % of the page wide; a vertical one at least
1.5 % of the page high (taller than a glyph stroke). Rows or columns of one thick line merge.
Lines that touch (within `touch` px) form one structure; a structure with a vertical line is a
table when it has two lines of one kind and its box is at least 1 % high and 5 % wide. Horizontal
lines left alone (tables ruled by rows only) chain when they overlap by half the shorter one and
are at most 6 % of the page apart; a chain of two or more is a table, unless it lies inside a
framed one. Boxes are pixels (x0, y0, x1, y1), x1/y1 exclusive.
"""

from __future__ import annotations

import functools
import io
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

from unflatten.eval import sealed_pages as sealed

DARK = 140
PPM = 10**6
# vertical lines closer than this share of the crop width are one column edge
EDGE_MERGE_SHARE = 0.01
# a vertical line belongs to a crop when it spans at least this share of the crop height
EDGE_MIN_HEIGHT_SHARE = 0.5
# table-repair.v0 C1: a row box joins an expert crop when it starts at most this share of the page
# height from it, at most this share of its area lies in another expert box and it is not higher
# than the expert box
ROW_GAP_PPM = 30_000
ROW_OTHER_BOX_MAX_SHARE = 0.5
# table-repair.v0: a row, or a table's own box, lies mostly in a box when more than this share of
# its area is in it (C1 needs it of one row in the expert box; C1 and C2 need it of every row and
# the own box of a main-model table in the crop they cut)
ROW_IN_BOX_MIN_SHARE = 0.5
# table-repair.v0 C1 and C2: no paragraph, list, other table or row of one may have more than this
# share of its area in the crop they cut for a main-model table; C2 also uses it to tell that a
# block lies mostly in two crops
OTHER_BLOCK_IN_CROP_MAX_SHARE = 0.5
_BLOCK_TYPES = ("paragraph", "list", "table", "row")

Box = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class TableCrop:
    """`source` is "ruled" (a detected table box replaced the MoE box), "moe", "expert" (the layout
    expert's box replaced the MoE box) or "expert_new" (a table only the expert found);
    `column_edges_ppm` are x positions of vertical lines in millionths of the crop width,
    ascending, outer edges
    included; empty when fewer than two."""

    local_node_id: str
    box_px: Box
    source: str
    column_edges_ppm: tuple[int, ...]


# --- ruled_tables.py
# ---------------------------------------------------------------------------------------------
def runs(mask, min_len):
    """[(line index, start, end)] of dark runs along axis 1 at least min_len long."""
    pad = np.zeros((mask.shape[0], 1), dtype=np.int8)
    edges = np.diff(np.concatenate([pad, mask.astype(np.int8), pad], axis=1), axis=1)
    ys, xs = np.nonzero(edges)
    out = []
    starts = {}
    for y, x in zip(ys.tolist(), xs.tolist()):
        if edges[y, x] == 1:
            starts[y] = x
        else:
            if x - starts[y] >= min_len:
                out.append((y, starts[y], x))
    return out


def merge(segments, near=2):
    """Runs on neighbouring lines with nearly the same extent -> one line [l0, l1, s0, s1] (l1
    exclusive)."""
    lines = []
    for y, a, b in sorted(segments):
        for ln in reversed(lines[-50:]):
            if y - ln[1] <= near - 1 and min(b, ln[3]) - max(a, ln[2]) >= 0.8 * min(
                b - a, ln[3] - ln[2]
            ):
                ln[1], ln[2], ln[3] = y + 1, min(a, ln[2]), max(b, ln[3])
                break
        else:
            lines.append([y, y + 1, a, b])
    return lines


def find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _lines(dark):
    """(horizontal, vertical) lines of a dark mask as pixel boxes (x0, y0, x1, y1)."""
    h, w = dark.shape
    hor = [(x0, y0, x1, y1) for y0, y1, x0, x1 in merge(runs(dark, max(40, int(0.04 * w))))]
    ver = [(x0, y0, x1, y1) for x0, x1, y0, y1 in merge(runs(dark.T, max(30, int(0.015 * h))))]
    return hor, ver


def detect_ruled(gray, touch=6):
    """Table boxes (pixels) of one page image (PIL)."""
    dark = np.asarray(gray.convert("L")) < DARK
    h, w = dark.shape
    hor, ver = _lines(dark)
    lines = [("h", *b) for b in hor] + [("v", *b) for b in ver]
    parent = list(range(len(lines)))
    nh = len(hor)
    for i in range(nh):
        hx0, hy0, hx1, hy1 = hor[i]
        for j in range(len(ver)):
            vx0, vy0, vx1, vy1 = ver[j]
            if (
                hx0 - touch <= vx0
                and vx1 <= hx1 + touch
                and vy0 - touch <= hy0
                and hy1 <= vy1 + touch
            ):
                parent[find(parent, i)] = find(parent, nh + j)
    groups = {}
    for i in range(len(lines)):
        groups.setdefault(find(parent, i), []).append(lines[i])

    def box(members):
        return (
            min(m[1] for m in members),
            min(m[2] for m in members),
            max(m[3] for m in members),
            max(m[4] for m in members),
        )

    tables, alone = [], []
    for members in groups.values():
        kinds = [m[0] for m in members]
        if "v" not in kinds:
            alone += [m[1:] for m in members]
            continue
        b = box(members)
        if (
            (kinds.count("h") >= 2 or kinds.count("v") >= 2)
            and b[3] - b[1] >= 0.01 * h
            and b[2] - b[0] >= 0.05 * w
        ):
            tables.append(b)

    def inside(b):
        return any(
            t[0] - touch <= b[0]
            and b[2] <= t[2] + touch
            and t[1] - touch <= b[1]
            and b[3] <= t[3] + touch
            for t in tables
        )

    alone = sorted((b for b in alone if not inside(b)), key=lambda b: b[1])
    chains = []
    for b in alone:
        for c in chains:
            last = c[-1]
            if b[1] - last[3] <= 0.06 * h and min(b[2], last[2]) - max(b[0], last[0]) >= 0.5 * min(
                b[2] - b[0], last[2] - last[0]
            ):
                c.append(b)
                break
        else:
            chains.append([b])
    for c in chains:
        if len(c) >= 2:
            tables.append(
                (
                    min(b[0] for b in c),
                    min(b[1] for b in c),
                    max(b[2] for b in c),
                    max(b[3] for b in c),
                )
            )
    return tables


# --- qwen_tables.py: frame_box, pixel_crop
# -----------------------------------------------------------------------
def frame_box(gray, box, gap=0.05, near=0.02):
    """Grow an ink box (pixels x0, y0, x1, y1) to the table's ruling lines.

    Gold boxes cover ink only, so the empty rows at the bottom of a bordered table, and empty
    columns at its side, fall outside them. A ruling line is a pixel row whose longest dark run
    spans the ink box's width (1 % slack), so form underscores and text do not count. The bottom
    walks down from line to line while the next one is within `gap` of the page height. The top
    takes the line just above the ink within `near` of the page height. Left and right follow the
    kept lines' ends.
    """
    dark = np.asarray(gray.convert("L")) < DARK
    h = dark.shape[0]
    x0, y0, x1, y1 = box
    slack = dark.shape[1] // 100
    need = max(8, x1 - x0 - 2 * slack)

    def run(y):
        row = np.concatenate(([0], dark[y].astype(np.int8), [0]))
        edges = np.flatnonzero(np.diff(row))
        starts, ends = edges[0::2], edges[1::2]
        if not len(starts):
            return None
        k = int(np.argmax(ends - starts))
        a, b = int(starts[k]), int(ends[k])
        return (a, b) if a <= x0 + slack and b >= x1 - slack else None

    lines = {}
    for y in np.flatnonzero(dark.sum(axis=1) >= need):
        found = run(int(y))
        if found:
            lines[int(y)] = found
    if not lines:
        return box
    ys = sorted(lines)
    top = max([y for y in ys if y0 - near * h <= y <= y0] or [y0])
    bottom = y1
    while True:
        below = [y for y in ys if bottom < y <= bottom + gap * h]
        if not below:
            break
        bottom = max(below) if max(below) - bottom <= 4 else min(below)
    kept = [lines[y] for y in ys if top <= y <= bottom]
    if not kept:
        return box
    return (
        min([x0] + [a for a, _ in kept]),
        min(top, y0),
        max([x1] + [b for _, b in kept]),
        max(bottom, y1),
    )


def _margin(page_width):
    """The margin of a crop around its table: 0.5 % of the page width."""
    return page_width // 200


def pixel_crop(page, box, others=()):
    """Pixel crop of one table: the ink box (pixels) grown to the ruling lines, plus 0.5 % of the
    page.

    The growth never reaches another table of the page (`others`, pixel boxes): a table directly
    below with the same width would otherwise be read as more rows of this one.
    """
    w, h = page.size
    ink = box
    a, b, c, d = frame_box(page, ink)
    m = _margin(w)
    a, b, c, d = max(0, a - m), max(0, b - m), min(w, c + m), min(h, d + m)
    for o in others:
        if o[2] <= ink[0] or o[0] >= ink[2]:
            continue  # no horizontal overlap
        if o[1] >= ink[3]:
            d = min(d, o[1] - 1)
        elif o[3] <= ink[1]:
            b = max(b, o[3] + 1)
    return a, b, c, d


# --- qwen_tables_moe.py: extend_by_borders
# -----------------------------------------------------------------------
def extend_by_borders(page, box, gap=4):
    """MoE's table box (pixels) stretched along the table's own vertical ruling lines.

    MoE's box often stops rows short of the table's end. A column inside the box (or 1 % of the
    page beside it) that is dark over at least 90 % of the box height is a vertical border; it is
    followed up and down past the box while it stays dark (gaps of at most `gap` px). The box
    takes the farthest ends; without such a column it is returned unchanged. Rows dark over 90 %
    of the (stretched) box width are horizontal rulings, followed left and right the same way.
    frame_box then snaps the ends onto the lines as before.
    """
    dark = np.asarray(page.convert("L")) < DARK
    h, w = dark.shape
    x0, y0, x1, y1 = box
    if y1 - y0 < 4:
        return box
    lo, hi = max(0, x0 - w // 100), min(w, x1 + w // 100)
    share = dark[y0:y1, lo:hi].mean(axis=0)
    top, bottom = y0, y1
    for x in np.flatnonzero(share >= 0.9) + lo:
        col = dark[:, x]
        y, miss = y1, 0
        while y < h and miss <= gap:
            miss = 0 if col[y] else miss + 1
            y += 1
        bottom = max(bottom, y - miss)
        y, miss = y0 - 1, 0
        while y >= 0 and miss <= gap:
            miss = 0 if col[y] else miss + 1
            y -= 1
        top = min(top, y + miss + 1)
    left, right = x0, x1
    lo, hi = max(0, top - h // 100), min(h, bottom + h // 100)
    share = dark[lo:hi, x0:x1].mean(axis=1) if x1 > x0 else np.zeros(0)
    for y in np.flatnonzero(share >= 0.9) + lo:  # horizontal rulings: the same walk left and right
        row = dark[y]
        x, miss = x1, 0
        while x < w and miss <= gap:
            miss = 0 if row[x] else miss + 1
            x += 1
        right = max(right, x - miss)
        x, miss = x0 - 1, 0
        while x >= 0 and miss <= gap:
            miss = 0 if row[x] else miss + 1
            x -= 1
        left = min(left, x + miss + 1)
    return left, top, right, bottom


# --- new: crops from the predicted regions
# -----------------------------------------------------------------------
def _area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0


def _table_boxes_ppm(page):
    """[(table id, box in ppm of the page)] in `open_event_index` order, tables with at least one
    box only.
    A table's own box wins; else the union of the boxes of the rows and cells below it."""
    states = {s.local_node_id: s for s in (page.node_states or ())}
    boxes = {p.local_node_id: p.regions[0].bbox_ppm for p in page.region_predictions if p.regions}

    below: dict[str, list] = {}
    for node_id, box in boxes.items():
        state = states.get(node_id)
        if (
            state is not None
            and state.node_type in ("row", "cell")
            and (t := _ancestor(states, node_id, "table")) is not None
        ):
            below.setdefault(t, []).append(box)
    out = []
    tables = sorted(
        (s for s in states.values() if s.node_type == "table"),
        key=lambda s: (s.open_event_index is None, s.open_event_index or 0),
    )
    for s in tables:
        parts = (
            [boxes[s.local_node_id]] if s.local_node_id in boxes else below.get(s.local_node_id, [])
        )
        if parts:
            out.append((s.local_node_id, _union(parts)))
    return out


def _union(boxes):
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _ancestor(states, node_id, node_type):
    """The nearest node of `node_type` above `node_id`, else None."""
    seen = set()
    while node_id in states and node_id not in seen:
        seen.add(node_id)
        node_id = states[node_id].parent_local_node_id
        if node_id in states and states[node_id].node_type == node_type:
            return node_id
    return None


def _row_boxes_ppm(page):
    """table id -> one box per row: the union of the first regions of the paragraphs, runs and
    cells of the row."""
    states = {s.local_node_id: s for s in (page.node_states or ())}
    rows: dict[tuple[str, str], list] = {}
    for p in page.region_predictions:
        state = states.get(p.local_node_id)
        if not p.regions or state is None or state.node_type not in ("paragraph", "run", "cell"):
            continue
        row = _ancestor(states, p.local_node_id, "row")
        table = _ancestor(states, row, "table")
        if table is not None:
            rows.setdefault((table, row), []).append(p.regions[0].bbox_ppm)
    out: dict[str, list] = {}
    for (table, _), boxes in rows.items():
        out.setdefault(table, []).append(_union(boxes))
    return out


def _other_blocks_ppm(page, table_id):
    """One box per paragraph, list, table and row outside table `table_id` (None: every one of the
    page): the union of its first region and those below it."""
    states = {s.local_node_id: s for s in (page.node_states or ())}
    blocks: dict[str, list] = {}
    for p in page.region_predictions:
        chain, node_id = [], p.local_node_id
        while node_id in states and node_id not in chain:
            chain.append(node_id)
            node_id = states[node_id].parent_local_node_id
        if not p.regions or table_id in chain:
            continue
        for node_id in chain:
            if states[node_id].node_type in _BLOCK_TYPES:
                blocks.setdefault(node_id, []).append(p.regions[0].bbox_ppm)
    return [_union(boxes) for boxes in blocks.values()]


def _px_inside(box, width, height):
    """A ppm box in pixels, rounded outwards and kept on the page."""
    return (
        max(0, box[0] * width // PPM),
        max(0, box[1] * height // PPM),
        min(width, -(-box[2] * width // PPM)),
        min(height, -(-box[3] * height // PPM)),
    )


def _rematch_by_rows(plan, tables, rows, expert_tables, expert_box, page_height):
    """C1: `{table id: expert index}` for tables `plan` left unmatched whose own box together with
    the rows the growth from that expert box would take matches an expert box `plan` calls new;
    one of those rows lies mostly in it. Larger overlaps win; what `plan` matched stays."""
    from unflatten.layout_expert.plan import plan_tables

    pairs = []
    for i, (node_id, box) in enumerate(tables):
        if node_id in plan.matched or node_id not in rows:
            continue
        for k in plan.new:
            _, near = _reach(expert_box(k), rows[node_id], expert_tables, k, page_height)
            if not any(_mostly_in(r, expert_tables[k], ROW_IN_BOX_MIN_SHARE) for r in near):
                continue
            reach = _union([box, *near])
            if plan_tables([(node_id, reach)], [expert_tables[k]]).matched:
                pairs.append((-_overlap(reach, expert_tables[k]), i, k, node_id))
    matched: dict[str, int] = {}
    for _, _, k, node_id in sorted(pairs):
        if node_id not in matched and k not in matched.values():
            matched[node_id] = k
    return matched


def _mostly_in(box, container, share):
    return _overlap(box, container) > share * _area(box)


def _holds_the_table(framed, table_boxes, other_blocks):
    """C1 and C2: every one of `table_boxes` (the table's rows and its own box) lies mostly in the
    crop, and no other block of the page does."""
    return all(_mostly_in(b, framed, ROW_IN_BOX_MIN_SHARE) for b in table_boxes) and not any(
        _mostly_in(b, framed, OTHER_BLOCK_IN_CROP_MAX_SHARE) for b in other_blocks
    )


def _without_shared_text(crops, today, text_blocks):
    """C2: `crops`, where a table only the expert found has its crop of `today` again when one of
    `text_blocks` lies mostly in it and mostly in another crop. A crop given back may share a block
    in its turn, so this repeats; all of one round go back together, so the order of the tables
    does not matter."""

    def mostly_in(block, c):
        return _mostly_in(block, c.box_px, OTHER_BLOCK_IN_CROP_MAX_SHARE)

    while True:
        back = {
            i
            for i, c in enumerate(crops)
            if c.source == "expert_new"
            and c != today[c.local_node_id]
            and any(
                mostly_in(b, c) and any(mostly_in(b, o) for j, o in enumerate(crops) if j != i)
                for b in text_blocks
            )
        }
        if not back:
            return tuple(crops)
        crops = [today[c.local_node_id] if i in back else c for i, c in enumerate(crops)]


def _short_of_neighbours(box, expert_tables, k, margin):
    """C2: `box`, stretched or framed from expert box `k`, ends at the near edge of another expert
    box that overlaps expert box `k` horizontally and has its centre above or below it, but never
    closer to expert box `k` than `margin`: the frame of the table lies just outside the box."""
    own = expert_tables[k]
    x0, y0, x1, y1 = box
    for j, other in enumerate(expert_tables):
        if j == k or other[2] <= own[0] or other[0] >= own[2]:
            continue
        centre = (other[1] + other[3]) / 2
        if centre > own[3]:
            y1 = min(y1, max(own[3] + margin, other[1]))
        elif centre < own[1]:
            y0 = max(y0, min(own[1] - margin, other[3]))
    return x0, y0, x1, y1


def _with_margin(framed, own, today, margin):
    """C2: `framed` with `margin` around expert box `own` above and below, as far as the crop of
    that box without C2 (`today`) reaches: clipping against a cut neighbour can take it away."""
    x0, y0, x1, y1 = framed
    return (
        x0,
        min(y0, max(own[1] - margin, today[1])),
        x1,
        max(y1, min(own[3] + margin, today[3])),
    )


def _reach(box, rows, expert_tables, k, page_height):
    """C1: `(box grown, rows taken)`: `box` with every row box that starts at most `ROW_GAP_PPM`
    from it, repeated until nothing changes; a row mostly inside an expert box other than `k` is
    that table's, and a row higher than expert box `k` itself is a wrong box."""
    gap = page_height * ROW_GAP_PPM // PPM
    others = [other for j, other in enumerate(expert_tables) if j != k]
    height = expert_tables[k][3] - expert_tables[k][1]
    own = [
        r for r in rows
        if r[3] - r[1] <= height
        and all(_overlap(r, o) <= ROW_OTHER_BOX_MAX_SHARE * _area(r) for o in others)
    ]
    while True:
        near = [r for r in own if r[1] <= box[3] + gap and r[3] >= box[1] - gap]
        grown = _union([box, *near])
        if grown == box:
            return box, near
        box = grown


def _column_edges_ppm(ver, crop_box):
    """Vertical lines (page pixels) that span the crop -> merged x edges in ppm of the crop
    width."""
    x0, y0, x1, y1 = crop_box
    width, height = x1 - x0, y1 - y0
    if width <= 0 or height <= 0:
        return ()
    xs = sorted(
        (v[0] + v[2]) / 2
        for v in ver
        if x0 <= (v[0] + v[2]) / 2 <= x1
        and min(v[3], y1) - max(v[1], y0) >= EDGE_MIN_HEIGHT_SHARE * height
    )
    merged: list[list[float]] = []
    for x in xs:
        if merged and x - merged[-1][-1] < EDGE_MERGE_SHARE * width:
            merged[-1].append(x)
        else:
            merged.append([x])
    edges = tuple(min(PPM, max(0, round((sum(g) / len(g) - x0) * PPM / width))) for g in merged)
    return edges if len(edges) >= 2 else ()


def table_crops(
    page: sealed.PageDecodeResult,
    png: bytes,
    expert_tables: Sequence[Box] | None = None,
    *,
    repair: bool = False,
) -> tuple[TableCrop, ...]:
    """One crop per `table` node that has a box, in `open_event_index` order.

    The MoE box is stretched along the table's own borders; a ruled table box that covers at least
    half of the MoE box replaces it (largest overlap, ties to the smaller box); `pixel_crop` then
    frames it, stopping short of
    the other tables of the page.

    `expert_tables` (layout expert boxes, pixels; RFC004-ERRATA-016 E2 rule 1): a MoE table that
    `plan_tables` assigns a box takes that box (stretched along the borders, `source` "expert", no
    ruled detection); the others go as above. An expert box without a MoE table becomes a crop
    `le.t<k>` (`source` "expert_new", `k` its index) after the MoE ones. `None` is today's
    behaviour.

    `repair` (`table-repair.v0`, off by default, no effect without expert boxes): C1 -- a MoE
    table without an expert box takes one that would be new when its own box and nearby rows
    together match it, and grows from it by its rows (`source` "expert"); the match is dropped
    (both are cut as without it) unless the framed crop holds every row of the table, its own box
    and no other text block of the page; C2 -- no stretched expert box runs into the expert table
    above or below it, neither when stretched nor when framed, and keeps the crop margin around
    its own box; a MoE table, matched or not, takes a crop that differs from the one it has
    without C2 only when it holds what C1 asks for; a new expert table has its crop without C2
    again when a text block of the page lies mostly in the limited one and in another crop."""
    tables = _table_boxes_ppm(page)
    if not tables and not expert_tables:
        return ()
    gray = Image.open(io.BytesIO(png)).convert("L")
    w, h = gray.size
    found = detect_ruled(gray)
    stretched_boxes = []
    for node_id, b in tables:
        px = (b[0] * w // PPM, b[1] * h // PPM, -(-b[2] * w // PPM), -(-b[3] * h // PPM))
        stretched_boxes.append((node_id, extend_by_borders(gray, px)))
    plan = None
    if expert_tables:
        from unflatten.layout_expert import NEW_TABLE_ID_PREFIX
        from unflatten.layout_expert.plan import plan_tables

        plan = plan_tables(stretched_boxes, expert_tables)

    margin = _margin(w)

    @functools.cache  # C1 asks for one box once per table without one
    def expert_box(k, limit):
        box = extend_by_borders(gray, tuple(expert_tables[k]))
        return _short_of_neighbours(box, expert_tables, k, margin) if limit else box

    rows: dict[str, list] = {}
    regrown: dict[str, int] = {}
    if plan is not None and repair:
        rows = {
            table: [_px_inside(b, w, h) for b in boxes]
            for table, boxes in _row_boxes_ppm(page).items()
        }
        regrown = _rematch_by_rows(
            plan, stretched_boxes, rows, expert_tables, lambda k: expert_box(k, True), h
        )
    _, ver = _lines(np.asarray(gray) < DARK)

    def cut(regrown, today):
        """The crops with the C1 matches `regrown`. `today` (expert index -> box of its crop
        without C2) turns C2 on."""
        limit = today is not None
        prepared = []
        owner: dict[str, int] = {}  # crop id -> the expert box it was cut from
        for node_id, stretched in stretched_boxes:
            if plan is not None and node_id in plan.matched:
                k = plan.matched[node_id]
                prepared.append((node_id, expert_box(k, limit), "expert"))
                owner[node_id] = k
                continue
            if node_id in regrown:
                k = regrown[node_id]
                grown, _ = _reach(expert_box(k, limit), rows[node_id], expert_tables, k, h)
                grown = _short_of_neighbours(grown, expert_tables, k, margin)
                prepared.append((node_id, grown, "expert"))
                owner[node_id] = k
                continue
            hit = [f for f in found if _overlap(f, stretched) >= 0.5 * _area(stretched)]
            if hit:
                prepared.append(
                    (node_id, min(hit, key=lambda f: (-_overlap(f, stretched), _area(f))), "ruled")
                )
            else:
                prepared.append((node_id, stretched, "moe"))
        if plan is not None:
            for k in plan.new:
                if k not in regrown.values():
                    node_id = f"{NEW_TABLE_ID_PREFIX}{k}"
                    prepared.append((node_id, expert_box(k, limit), "expert_new"))
                    owner[node_id] = k
        out = []
        for k, (node_id, box, source) in enumerate(prepared):
            others = [p[1] for j, p in enumerate(prepared) if j != k]
            framed = pixel_crop(gray, box, others)
            if limit and node_id in owner:  # the framing walks down rulings: hold it too
                j = owner[node_id]
                framed = _short_of_neighbours(framed, expert_tables, j, margin)
                framed = _with_margin(framed, expert_tables[j], today[j], margin)
            out.append(TableCrop(node_id, framed, source, _column_edges_ppm(ver, framed)))
        return tuple(out)

    unlimited = cut({}, None)  # today's crops
    if not repair or plan is None:
        return unlimited
    before = {c.local_node_id: c for c in unlimited}
    today = {k: before[node_id].box_px for node_id, k in plan.matched.items()}
    today |= {k: before[f"{NEW_TABLE_ID_PREFIX}{k}"].box_px for k in plan.new}
    own = {node_id: _px_inside(b, w, h) for node_id, b in tables}

    def holds(c):
        return _holds_the_table(
            c.box_px,
            [*rows.get(c.local_node_id, []), own[c.local_node_id]],
            [_px_inside(b, w, h) for b in _other_blocks_ppm(page, c.local_node_id)],
        )

    while True:
        out = cut(regrown, today)
        dropped = [c.local_node_id for c in out if c.local_node_id in regrown and not holds(c)]
        if not dropped:
            break
        for node_id in dropped:  # both are cut as without the match
            del regrown[node_id]
    # a MoE table the expert missed changes too: it is clipped against its neighbours' crops
    out = [
        before[c.local_node_id] if c.local_node_id in own and not holds(c) else c for c in out
    ]
    blocks = [_px_inside(b, w, h) for b in _other_blocks_ppm(page, None)]
    return _without_shared_text(out, before, blocks)
