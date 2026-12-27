"""Tests for `unflatten.assembly.assemble` (assembler design §5, §6, §5.4, task T2).

Every page is a literal tree serialized to composite token ids and parsed
by the real `from_token_ids`, so the engine sees exactly what gold and a
model hand it. Expected outputs are hand-derived outlines -- one line per
assembled node: id, type, the page pieces it owns (`page:local_id`), run
text and resolved typed values -- never computed from the code under test.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import pytest

from tests.assembly.test_hypothesis import _T, TOKENIZER, VOCABULARY, _refs
from unflatten.assembly import assemble as asm
from unflatten.assembly import hypothesis as hy
from unflatten.assembly import policy as pol
from unflatten.model import events_vocab as ev
from unflatten.model import grammar

PROFILE = "word-visual-v1.1"

ALIGN = "/layout/alignment"
FIRST = "/layout/indent/first_line_mpt"
AFTER = "/layout/spacing/after_mpt"
BOLD = "/style/bold"
VALIGN = "/vertical_alignment"
WIDTH = "/page/width_mpt"
COLS = "#card:/columns"
COL0 = "/columns/0/width_mpt"
COL1 = "/columns/1/width_mpt"
REPEAT = "/layout/repeat_header"
CANT = "/layout/cant_split"
GRID = "/grid_column"
KIND = "/list_kind"
START = "/marker/start"
BREAK = "/break_type"
ROW_SPAN = "/row_span"

PARA_ALWAYS = pol.JoinPolicy(
    name="para-always", enabled=pol.POLICY_B0.enabled | {"PARA"}, para=lambda a, b: True
)
ROW_ALWAYS = pol.JoinPolicy(
    name="row-always", enabled=pol.POLICY_B0.enabled | {"ROW"}, row=lambda a, b: True
)

# ---------------------------------------------------------------------------
# Literal page builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class N:
    node_type: str
    children: tuple[N, ...] = ()
    text: str | None = None
    typed: Mapping[str, hy.TypedValue] = field(default_factory=dict)


def S(*children: N, typed: Mapping[str, hy.TypedValue] | None = None) -> N:  # noqa: N802
    return N("section", children, typed=typed or {})


def P(*children: N, typed: Mapping[str, hy.TypedValue] | None = None) -> N:  # noqa: N802
    return N("paragraph", children, typed=typed or {})


def R(text: str, typed: Mapping[str, hy.TypedValue] | None = None) -> N:  # noqa: N802
    return N("run", text=text, typed=typed or {})


def C(column: int, *children: N) -> N:  # noqa: N802
    return N("cell", children, typed={GRID: column})


def node(node_type: str, *children: N, **typed: hy.TypedValue) -> N:
    return N(node_type, children, typed=typed)


def page(ordinal: int, *roots: N, width: int = 2480, height: int = 3508) -> hy.PageHypothesis:
    items: list[str | _T] = ["FRAGMENT_BEGIN"]
    typed_by_anchor: dict[int, Mapping[str, hy.TypedValue]] = {}

    def emit(item: N) -> None:
        if item.typed:
            typed_by_anchor[len(_refs(items))] = item.typed
        if item.node_type in ev.LEAF_TOKEN:
            items.append(ev.LEAF_TOKEN[item.node_type])
            return
        items.append(ev.OPEN_TOKEN[item.node_type])
        if item.text is not None:
            items.append(_T(item.text))
        for child in item.children:
            emit(child)
        items.append(ev.CLOSE_TOKEN[item.node_type])

    for root in roots:
        emit(root)
    items.append("END_FRAGMENT")
    return hy.from_token_ids(
        [VOCABULARY.pack(ref) for ref in _refs(items)],
        vocabulary=VOCABULARY,
        tokenizer=TOKENIZER,
        typed_by_anchor=typed_by_anchor,
        page_input=hy.PageInput(page_ordinal=ordinal, width_px=width, height_px=height),
    )


def outline(document: asm.AssembledDocumentHypothesis) -> list[str]:
    lines: list[str] = []

    def walk(item: asm.AssembledNode, depth: int, prefix: str = "") -> None:
        sources = " ".join(f"{o}:{i}" for o, i in item.sources)
        text = "" if item.text is None else f" {item.text!r}"
        typed = f" {json.dumps(dict(item.typed), sort_keys=True)}" if item.typed else ""
        lines.append(
            f"{'  ' * depth}{prefix}{item.assembled_id} {item.node_type} [{sources}]{text}{typed}"
        )
        for child in item.children:
            walk(child, depth + 1)

    for section in document.sections:
        walk(section, 0)
    for note in document.notes:
        walk(note, 0, "note ")
    for story in document.stories:
        walk(story.node, 0, f"story p{story.page_ordinal} of {story.section_id}: ")
    return lines


def decisions(document: asm.AssembledDocumentHypothesis) -> list[str]:
    return [
        f"{d.rule} {d.seam[0]}|{d.seam[1]} {d.level} {d.left}|{d.right} "
        + ("join" if d.joined else "keep")
        for d in document.seam_decisions
    ]


# ---------------------------------------------------------------------------
# Fixtures (3 pages each unless stated)
# ---------------------------------------------------------------------------

# A paragraph split over three pages; page 2 adds a second paragraph. The
# section's /vertical_alignment disagrees on page 2 (a conflict), and the
# last piece carries a first-line indent a continuation cannot observe.
SPLIT_PARAGRAPH = [
    page(0, S(P(R("Alpha beta ", {BOLD: False}), typed={FIRST: 360, ALIGN: "left", AFTER: 0}),
              typed={WIDTH: 12240, VALIGN: "top"})),
    page(1, S(P(R("gamma delta ", {BOLD: False}), typed={ALIGN: "left"}),
              typed={WIDTH: 12240, VALIGN: "top"})),
    page(2, S(P(R("epsilon.", {BOLD: False}), typed={ALIGN: "left", AFTER: 240, FIRST: 0}),
              P(R("Next."), typed={ALIGN: "left"}),
              typed={WIDTH: 12240, VALIGN: "center"})),
]

_TABLE = {COLS: 2, COL0: 4000, COL1: 5000}

# A table split 0|1 whose second row is split too (page 1 holds only its
# column-1 cell); page 2 starts a different table (3 columns).
SPLIT_TABLE = [
    page(0, S(node("table",
                   node("row", C(0, P(R("H1"))), C(1, P(R("H2"))), **{REPEAT: True, CANT: False}),
                   node("row", C(0, P(R("r1a"))), C(1, P(R("r1b "))),
                        **{REPEAT: False, CANT: False}),
                   **_TABLE))),
    page(1, S(node("table",
                   node("row", C(1, P(R("more"))), **{REPEAT: False, CANT: False}),
                   node("row", C(0, P(R("r2a"))), C(1, P(R("r2b"))),
                        **{REPEAT: False, CANT: False}),
                   **_TABLE))),
    page(2, S(node("table", node("row", C(0, P(R("x")))), **{COLS: 3}))),
]

# A list split 0|1 inside its second item; page 1 predicts a different
# start number; page 2 opens with a table right after the list.
SPLIT_LIST_ITEM = [
    page(0, S(node("list", node("list_item", P(R("one"))), node("list_item", P(R("two "))),
                   **{KIND: "bullet", START: 1}))),
    page(1, S(node("list", node("list_item", P(R("cont"))), node("list_item", P(R("three"))),
                   **{KIND: "bullet", START: 5}))),
    page(2, S(node("table", node("row", C(0, P(R("t"))))), P(R("tail")))),
]

# Page 2 is landscape: a new section. Every page carries a header; page 1
# carries a footnote.
NEW_SECTION = [
    page(0, S(node("header", P(R("Head"))), P(R("a")))),
    page(1, S(node("header", P(R("Head"))), P(R("b"))), node("footnote", P(R("note")))),
    page(2, S(node("header", P(R("Other"))), P(R("c"))), width=3508, height=2480),
]

# Pages 0, 1 and 3: page 2 is a hole.
HOLE = [
    page(0, S(P(R("a")))),
    page(1, S(P(R("b")))),
    page(3, S(P(R("c")))),
]

# A row join whose paired cells concatenate to a cell ending in a table
# (the ERRATA-002 E1 correction-2 mechanism).
ROW_INTO_INVALID_CELL = [
    page(0, S(node("table", node("row", C(0, P(R("x"))))))),
    page(1, S(node("table", node("row", C(0, node("table", node("row", C(0, P(R("y")))))))))),
]

FIXTURES = {
    "split_paragraph": SPLIT_PARAGRAPH,
    "split_table": SPLIT_TABLE,
    "split_list_item": SPLIT_LIST_ITEM,
    "new_section": NEW_SECTION,
    "hole": HOLE,
    "row_into_invalid_cell": ROW_INTO_INVALID_CELL,
}
POLICIES = {
    "B0": pol.POLICY_B0,
    "B00": pol.POLICY_B00,
    "para": PARA_ALWAYS,
    "row": ROW_ALWAYS,
}


def _assemble(pages: Sequence[hy.PageHypothesis], policy: pol.JoinPolicy):
    return asm.assemble(pages, policy, profile=PROFILE)


# ---------------------------------------------------------------------------
# Split paragraph: PARA variant A vs a joining predicate, the §6 resolver
# ---------------------------------------------------------------------------


def test_assemble_split_paragraph_b0_joins_section_keeps_paragraphs() -> None:
    document = _assemble(SPLIT_PARAGRAPH, pol.POLICY_B0)

    assert outline(document) == [
        'a0 section [0:n0 1:n0 2:n0] {"/page/width_mpt": 12240}',
        '  a1 paragraph [0:n1] {"/layout/alignment": "left", '
        '"/layout/indent/first_line_mpt": 360, "/layout/spacing/after_mpt": 0}',
        "    a2 run [0:n2] 'Alpha beta ' {\"/style/bold\": false}",
        '  a3 paragraph [1:n1] {"/layout/alignment": "left"}',
        "    a4 run [1:n2] 'gamma delta ' {\"/style/bold\": false}",
        '  a5 paragraph [2:n1] {"/layout/alignment": "left", '
        '"/layout/indent/first_line_mpt": 0, "/layout/spacing/after_mpt": 240}',
        "    a6 run [2:n2] 'epsilon.' {\"/style/bold\": false}",
        '  a7 paragraph [2:n3] {"/layout/alignment": "left"}',
        "    a8 run [2:n4] 'Next.'",
    ]
    assert decisions(document) == [
        "SEC 0|1 section n0|n0 join",
        "PARA 0|1 paragraph n1|n1 keep",
        "SEC 1|2 section n0|n0 join",
        "PARA 1|2 paragraph n1|n1 keep",
    ]


def test_assemble_split_paragraph_joined_takes_first_and_last_piece_pointers() -> None:
    document = _assemble(SPLIT_PARAGRAPH, PARA_ALWAYS)

    assert outline(document) == [
        'a0 section [0:n0 1:n0 2:n0] {"/page/width_mpt": 12240}',
        '  a1 paragraph [0:n1 1:n1 2:n1] {"/layout/alignment": "left", '
        '"/layout/indent/first_line_mpt": 360, "/layout/spacing/after_mpt": 240}',
        "    a2 run [0:n2 1:n2 2:n2] 'Alpha beta gamma delta epsilon.' {\"/style/bold\": false}",
        '  a3 paragraph [2:n3] {"/layout/alignment": "left"}',
        "    a4 run [2:n4] 'Next.'",
    ]
    assert decisions(document) == [
        "SEC 0|1 section n0|n0 join",
        "PARA 0|1 paragraph n1|n1 join",
        "RUN 0|1 run n2|n2 join",
        "SEC 1|2 section n0|n0 join",
        "PARA 1|2 paragraph n1|n1 join",
        "RUN 1|2 run n2|n2 join",
    ]


def test_assemble_conflicting_values_are_unresolved_never_a_winner() -> None:
    document = _assemble(SPLIT_PARAGRAPH, pol.POLICY_B0)

    assert VALIGN not in document.sections[0].typed
    assert document.conflicts == (
        asm.PropertyConflict(
            assembled_id="a0",
            pointer=VALIGN,
            values=((0, "top"), (1, "top"), (2, "center")),
            issue="ASSEMBLER_PROPERTY_CONFLICT",
        ),
    )


def test_assemble_section_break_type_resolves_from_first_piece_no_conflict() -> None:
    """DEC-049 point 7, item 9.2: `section /break_type` is withdrawn on a
    continuation piece, so the resolver reads it from the first piece only
    -- a real corpus continuation piece disagreeing with its section's
    true (first-piece) break type must never become a
    `ASSEMBLER_PROPERTY_CONFLICT` (M1 §5.3/§5.4)."""
    pages = [
        page(0, S(P(R("a")), typed={WIDTH: 12240, BREAK: "next_page"})),
        page(1, S(P(R("b")), typed={WIDTH: 12240, BREAK: "continuous"})),
    ]
    document = _assemble(pages, pol.POLICY_B0)

    assert document.conflicts == ()
    assert document.sections[0].typed[BREAK] == "next_page"


def test_assemble_cell_row_span_resolves_from_first_piece_no_conflict() -> None:
    """DEC-049 point 7, item 9.2: `cell /row_span` is withdrawn on a
    continuation piece (the merge's anchor cell is its first piece)."""
    pages = [
        page(0, S(node("table", node("row", node("cell", P(R("a")), **{GRID: 0,
                                                                         ROW_SPAN: 2}))))),
        page(1, S(node("table", node("row", node("cell", P(R("b")), **{GRID: 0,
                                                                         ROW_SPAN: 1}))))),
    ]
    document = _assemble(pages, ROW_ALWAYS)

    assert document.conflicts == ()
    row = document.sections[0].children[0].children[0]
    assert row.children[0].typed[ROW_SPAN] == 2


def test_assemble_b00_joins_nothing() -> None:
    document = _assemble(SPLIT_PARAGRAPH, pol.POLICY_B00)

    assert [s.sources for s in document.sections] == [((0, "n0"),), ((1, "n0"),), ((2, "n0"),)]
    assert decisions(document) == [
        "SEC 0|1 section n0|n0 keep",
        "SEC 1|2 section n0|n0 keep",
    ]
    assert document.conflicts == ()


def test_assemble_known_differing_para_key_forbids_join() -> None:
    pages = [
        page(0, S(P(R("a"), typed={ALIGN: "left"}))),
        page(1, S(P(R("b"), typed={ALIGN: "center"}))),
    ]

    assert decisions(_assemble(pages, PARA_ALWAYS)) == [
        "SEC 0|1 section n0|n0 join",
        "PARA 0|1 paragraph n1|n1 keep",
    ]


def test_assemble_differing_run_pointer_keeps_runs_apart() -> None:
    pages = [
        page(0, S(P(R("a", {BOLD: True})))),
        page(1, S(P(R("b", {BOLD: False})))),
    ]

    assert decisions(_assemble(pages, PARA_ALWAYS))[-1] == "RUN 0|1 run n2|n2 keep"


# ---------------------------------------------------------------------------
# Split table with a split row: TABLE, ROW variant A vs a joining predicate
# ---------------------------------------------------------------------------

_TABLE_TYPED = '{"#card:/columns": 2, "/columns/0/width_mpt": 4000, "/columns/1/width_mpt": 5000}'


def test_assemble_split_table_b0_joins_table_keeps_rows() -> None:
    document = _assemble(SPLIT_TABLE, pol.POLICY_B0)

    assert outline(document) == [
        "a0 section [0:n0 1:n0 2:n0]",
        f"  a1 table [0:n1 1:n1] {_TABLE_TYPED}",
        '    a2 row [0:n2] {"/layout/cant_split": false, "/layout/repeat_header": true}',
        '      a3 cell [0:n3] {"/grid_column": 0}',
        "        a4 paragraph [0:n4]",
        "          a5 run [0:n5] 'H1'",
        '      a6 cell [0:n6] {"/grid_column": 1}',
        "        a7 paragraph [0:n7]",
        "          a8 run [0:n8] 'H2'",
        '    a9 row [0:n9] {"/layout/cant_split": false, "/layout/repeat_header": false}',
        '      a10 cell [0:n10] {"/grid_column": 0}',
        "        a11 paragraph [0:n11]",
        "          a12 run [0:n12] 'r1a'",
        '      a13 cell [0:n13] {"/grid_column": 1}',
        "        a14 paragraph [0:n14]",
        "          a15 run [0:n15] 'r1b '",
        # rows of a later table piece: repeat_header unresolved (design §6)
        '    a16 row [1:n2] {"/layout/cant_split": false}',
        '      a17 cell [1:n3] {"/grid_column": 1}',
        "        a18 paragraph [1:n4]",
        "          a19 run [1:n5] 'more'",
        '    a20 row [1:n6] {"/layout/cant_split": false}',
        '      a21 cell [1:n7] {"/grid_column": 0}',
        "        a22 paragraph [1:n8]",
        "          a23 run [1:n9] 'r2a'",
        '      a24 cell [1:n10] {"/grid_column": 1}',
        "        a25 paragraph [1:n11]",
        "          a26 run [1:n12] 'r2b'",
        '  a27 table [2:n1] {"#card:/columns": 3}',
        "    a28 row [2:n2]",
        '      a29 cell [2:n3] {"/grid_column": 0}',
        "        a30 paragraph [2:n4]",
        "          a31 run [2:n5] 'x'",
    ]
    assert decisions(document) == [
        "SEC 0|1 section n0|n0 join",
        "TABLE 0|1 table n1|n1 join",
        "ROW 0|1 row n9|n2 keep",
        "SEC 1|2 section n0|n0 join",
        "TABLE 1|2 table n1|n1 keep",
    ]


def test_assemble_split_table_row_join_pairs_cells_by_grid_column() -> None:
    document = _assemble(SPLIT_TABLE, ROW_ALWAYS)

    assert outline(document)[9:25] == [
        '    a9 row [0:n9 1:n2] {"/layout/cant_split": false, "/layout/repeat_header": false}',
        '      a10 cell [0:n10] {"/grid_column": 0}',
        "        a11 paragraph [0:n11]",
        "          a12 run [0:n12] 'r1a'",
        '      a13 cell [0:n13 1:n3] {"/grid_column": 1}',
        "        a14 paragraph [0:n14]",
        "          a15 run [0:n15] 'r1b '",
        "        a16 paragraph [1:n4]",
        "          a17 run [1:n5] 'more'",
        '    a18 row [1:n6] {"/layout/cant_split": false}',
        '      a19 cell [1:n7] {"/grid_column": 0}',
        "        a20 paragraph [1:n8]",
        "          a21 run [1:n9] 'r2a'",
        '      a22 cell [1:n10] {"/grid_column": 1}',
        "        a23 paragraph [1:n11]",
        "          a24 run [1:n12] 'r2b'",
    ]
    assert decisions(document) == [
        "SEC 0|1 section n0|n0 join",
        "TABLE 0|1 table n1|n1 join",
        "ROW 0|1 row n9|n2 join",
        "ROW 0|1 cell n13|n3 join",
        "PARA 0|1 paragraph n14|n4 keep",
        "SEC 1|2 section n0|n0 join",
        "TABLE 1|2 table n1|n1 keep",
    ]


def test_assemble_row_with_unknown_grid_column_is_never_joined() -> None:
    pages = [
        page(0, S(node("table", node("row", C(0, P(R("a"))))))),
        page(1, S(node("table", node("row", N("cell", (P(R("b")),)))))),
    ]

    assert decisions(_assemble(pages, ROW_ALWAYS))[-1] == "ROW 0|1 row n2|n2 keep"


def test_assemble_row_join_into_invalid_cell_raises_grammar_violation() -> None:
    with pytest.raises(asm.AssemblyInvariantViolation, match="CELL_CLOSE") as caught:
        _assemble(ROW_INTO_INVALID_CELL, ROW_ALWAYS)

    assert caught.value.check == "grammar"


# ---------------------------------------------------------------------------
# Split list item: LIST, ITEM through PARA, numbering from the first piece
# ---------------------------------------------------------------------------


def test_assemble_split_list_b0_joins_list_keeps_items() -> None:
    document = _assemble(SPLIT_LIST_ITEM, pol.POLICY_B0)

    assert outline(document) == [
        "a0 section [0:n0 1:n0 2:n0]",
        '  a1 list [0:n1 1:n1] {"/list_kind": "bullet", "/marker/start": 1}',
        "    a2 list_item [0:n2]",
        "      a3 paragraph [0:n3]",
        "        a4 run [0:n4] 'one'",
        "    a5 list_item [0:n5]",
        "      a6 paragraph [0:n6]",
        "        a7 run [0:n7] 'two '",
        "    a8 list_item [1:n2]",
        "      a9 paragraph [1:n3]",
        "        a10 run [1:n4] 'cont'",
        "    a11 list_item [1:n5]",
        "      a12 paragraph [1:n6]",
        "        a13 run [1:n7] 'three'",
        "  a14 table [2:n1]",
        "    a15 row [2:n2]",
        '      a16 cell [2:n3] {"/grid_column": 0}',
        "        a17 paragraph [2:n4]",
        "          a18 run [2:n5] 't'",
        "  a19 paragraph [2:n6]",
        "    a20 run [2:n7] 'tail'",
    ]
    assert decisions(document) == [
        "SEC 0|1 section n0|n0 join",
        "LIST 0|1 list n1|n1 join",
        "ITEM 0|1 list_item n5|n2 keep",
        "SEC 1|2 section n0|n0 join",
    ]


def test_assemble_split_list_item_joins_when_para_joins() -> None:
    document = _assemble(SPLIT_LIST_ITEM, PARA_ALWAYS)

    assert outline(document)[:11] == [
        "a0 section [0:n0 1:n0 2:n0]",
        '  a1 list [0:n1 1:n1] {"/list_kind": "bullet", "/marker/start": 1}',
        "    a2 list_item [0:n2]",
        "      a3 paragraph [0:n3]",
        "        a4 run [0:n4] 'one'",
        "    a5 list_item [0:n5 1:n2]",
        "      a6 paragraph [0:n6 1:n3]",
        "        a7 run [0:n7 1:n4] 'two cont'",
        "    a8 list_item [1:n5]",
        "      a9 paragraph [1:n6]",
        "        a10 run [1:n7] 'three'",
    ]
    assert decisions(document) == [
        "SEC 0|1 section n0|n0 join",
        "LIST 0|1 list n1|n1 join",
        "ITEM 0|1 list_item n5|n2 join",
        "PARA 0|1 paragraph n6|n3 join",
        "RUN 0|1 run n7|n4 join",
        "SEC 1|2 section n0|n0 join",
    ]


# ---------------------------------------------------------------------------
# New section on a different page size; stories and notes
# ---------------------------------------------------------------------------


def test_assemble_new_page_size_starts_new_section_and_lifts_stories() -> None:
    document = _assemble(NEW_SECTION, pol.POLICY_B0)

    assert outline(document) == [
        "a0 section [0:n0 1:n0]",
        "  a1 paragraph [0:n4]",
        "    a2 run [0:n5] 'a'",
        "  a3 paragraph [1:n4]",
        "    a4 run [1:n5] 'b'",
        "a5 section [2:n0]",
        "  a6 paragraph [2:n4]",
        "    a7 run [2:n5] 'c'",
        "note a8 footnote [1:n6]",
        "  a9 paragraph [1:n7]",
        "    a10 run [1:n8] 'note'",
        "story p0 of a0: a11 header [0:n1]",
        "  a12 paragraph [0:n2]",
        "    a13 run [0:n3] 'Head'",
        "story p1 of a0: a14 header [1:n1]",
        "  a15 paragraph [1:n2]",
        "    a16 run [1:n3] 'Head'",
        "story p2 of a5: a17 header [2:n1]",
        "  a18 paragraph [2:n2]",
        "    a19 run [2:n3] 'Other'",
    ]
    assert decisions(document) == [
        "SEC 0|1 section n0|n0 join",
        "PARA 0|1 paragraph n4|n4 keep",
        "SEC 1|2 section n0|n0 keep",
    ]


@pytest.mark.parametrize(("width", "joined"), [(2482, True), (2483, False)])
def test_assemble_section_page_size_tolerance_is_two_px(width: int, joined: bool) -> None:
    pages = [page(0, S(P(R("a")))), page(1, S(P(R("b"))), width=width)]

    assert _assemble(pages, pol.POLICY_B0).seam_decisions[0].joined is joined


# ---------------------------------------------------------------------------
# Holes
# ---------------------------------------------------------------------------


def test_assemble_nothing_joins_across_a_hole() -> None:
    document = _assemble(HOLE, PARA_ALWAYS)

    assert outline(document) == [
        "a0 section [0:n0 1:n0]",
        "  a1 paragraph [0:n1 1:n1]",
        "    a2 run [0:n2 1:n2] 'ab'",
        "a3 section [3:n0]",
        "  a4 paragraph [3:n1]",
        "    a5 run [3:n2] 'c'",
    ]
    assert decisions(document) == [
        "SEC 0|1 section n0|n0 join",
        "PARA 0|1 paragraph n1|n1 join",
        "RUN 0|1 run n2|n2 join",
    ]


def test_assemble_page_without_sections_breaks_the_spine() -> None:
    pages = [page(0, S(P(R("a")))), page(1, node("footnote", P(R("n")))), page(2, S(P(R("b"))))]

    document = _assemble(pages, PARA_ALWAYS)

    assert [s.sources for s in document.sections] == [((0, "n0"),), ((2, "n0"),)]
    assert document.seam_decisions == ()


def test_assemble_unordered_pages_raise() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        _assemble([HOLE[1], HOLE[0]], pol.POLICY_B0)


# ---------------------------------------------------------------------------
# Every emitted document replays through the grammar (test-side serializer)
# ---------------------------------------------------------------------------


def _tokens(item: asm.AssembledNode) -> list[str]:
    if item.node_type in ev.LEAF_TOKEN:
        return [ev.LEAF_TOKEN[item.node_type]]
    text = ["TEXT_BEGIN", "TEXT_END"] if item.text else []
    inner = [token for child in item.children for token in _tokens(child)]
    return [ev.OPEN_TOKEN[item.node_type], *text, *inner, ev.CLOSE_TOKEN[item.node_type]]


@pytest.mark.parametrize("policy_name", sorted(POLICIES))
@pytest.mark.parametrize("fixture_name", sorted(FIXTURES))
def test_assemble_no_emitted_document_fails_grammar_step(
    fixture_name: str, policy_name: str
) -> None:
    try:
        document = _assemble(FIXTURES[fixture_name], POLICIES[policy_name])
    except asm.AssemblyInvariantViolation as exc:
        assert exc.check == "grammar"  # refused, never emitted
        return
    state = grammar.fresh(PROFILE)
    tokens = ["FRAGMENT_BEGIN"]
    for root in (*document.sections, *document.notes):
        tokens += _tokens(root)
    for token in [*tokens, "END_FRAGMENT"]:
        state = grammar.step(state, token)


# ---------------------------------------------------------------------------
# check_invariants: one tampered document per side of each invariant
# ---------------------------------------------------------------------------


def _replace_run(
    item: asm.AssembledNode, assembled_id: str, **changes: object
) -> asm.AssembledNode:
    if item.assembled_id == assembled_id:
        return dataclasses.replace(item, **changes)
    children = tuple(_replace_run(child, assembled_id, **changes) for child in item.children)
    return dataclasses.replace(item, children=children)


def _tampered(**changes: object) -> asm.AssembledDocumentHypothesis:
    document = _assemble(SPLIT_PARAGRAPH, PARA_ALWAYS)
    sections = tuple(_replace_run(s, "a2", **changes) for s in document.sections)
    return dataclasses.replace(document, sections=sections)


@pytest.mark.parametrize(
    "text",
    ["Alpha beta gamma delta ", "Alpha beta gamma delta epsilon.epsilon.",
     "gamma delta Alpha beta epsilon."],
)
def test_check_invariants_text_lost_duplicated_or_reordered_raises(text: str) -> None:
    with pytest.raises(asm.AssemblyInvariantViolation, match="^text: body") as caught:
        asm.check_invariants(SPLIT_PARAGRAPH, _tampered(text=text), profile=PROFILE)

    assert caught.value.check == "text"


@pytest.mark.parametrize(
    ("sources", "message"),
    [
        (((0, "n2"), (1, "n2")), "page 2 node n2 maps to 0"),  # orphan
        (((0, "n2"), (1, "n2"), (2, "n2"), (2, "n4")), "page 2 node n4 maps to 2"),  # double
        ((), "owns no input token"),
    ],
)
def test_check_invariants_orphan_or_double_owner_raises(
    sources: tuple[asm.PieceRef, ...], message: str
) -> None:
    with pytest.raises(asm.AssemblyInvariantViolation, match=message) as caught:
        asm.check_invariants(SPLIT_PARAGRAPH, _tampered(sources=sources), profile=PROFILE)

    assert caught.value.check == "ownership"


def test_check_invariants_node_count_must_match_recorded_joins() -> None:
    document = _assemble(SPLIT_PARAGRAPH, PARA_ALWAYS)
    fewer_joins = dataclasses.replace(document, seam_decisions=document.seam_decisions[1:])

    message = "5 assembled nodes != 11 input nodes - 5 joins"
    with pytest.raises(asm.AssemblyInvariantViolation, match=message):
        asm.check_invariants(SPLIT_PARAGRAPH, fewer_joins, profile=PROFILE)


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"enabled": frozenset({"PARA"})}, "PARA enabled without a predicate"),
        ({"enabled": frozenset({"ROW"})}, "ROW enabled without a predicate"),
        ({"enabled": frozenset({"CELL"})}, "unknown rule ids"),
    ],
)
def test_join_policy_invalid_raises(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        pol.JoinPolicy(name="bad", **kwargs)  # type: ignore[arg-type]


def test_assembly_policy_hash_covers_join_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    before = pol.assembly_policy_hash()
    monkeypatch.setitem(pol.JOIN_KEYS, "SEC", ("/page/*",))

    assert pol.assembly_policy_hash() != before
