"""`builder_chain.leader_fill` -- the opt-in post-assembly policy that turns a
DEC-036 canonical fill leader (`____`) back into a line running to a tab stop.

Expected positions are hand-computed literals (section text width 496 000 mpt =
612 000 - 56 000 - 60 000, minus the 6 000 edge safety = 490 000;
11 pt font, 0.5 em per character = 5 500 mpt)."""

from __future__ import annotations

from tests.assembly.test_assemble import PROFILE, N, P, R, S, page
from unflatten.assembly import assemble as asm
from unflatten.assembly import policy as pol
from unflatten.eval.builder_chain import leader_fill as lf

SECTION = {"/page/width_mpt": 612_000, "/margins/left_mpt": 56_000, "/margins/right_mpt": 60_000}
FONT = {"/style/font_size_mpt": 11_000}
PARA = {
    "/layout/alignment": "left",
    "/layout/indent/left_mpt": 0,
    "/layout/indent/right_mpt": 0,
    "/layout/indent/first_line_mpt": 0,
    "/layout/indent/hanging_mpt": 0,
    "/layout/tabs": 1,
    "/layout/tabs/0/position_mpt": 405_000,
    "/layout/tabs/0/alignment": "left",
    "/layout/tabs/0/leader": "none",
}


def _doc(*paragraphs, section=SECTION):
    return asm.assemble([page(0, S(*paragraphs, typed=section))], pol.POLICY_B0, profile=PROFILE)


def _para(document, index=0):
    return document.sections[0].children[index]


def _stops(node):
    return [
        (node.typed[f"/layout/tabs/{i}/position_mpt"], node.typed[f"/layout/tabs/{i}/leader"])
        for i in range(node.typed["/layout/tabs"])
    ]


def _shape(node):
    return [c.text if c.node_type == "run" else f"<{c.node_type}>" for c in node.children]


def test_apply_trailing_underscore_leader_runs_to_right_edge():
    document, counts = lf.apply(_doc(P(R("Date: ____", typed=FONT), typed=PARA)))
    paragraph = _para(document)
    assert _shape(paragraph) == ["Date: ", "<tab>"]
    # "Date: " = 6 chars x 5 500 = 33 000; the stop ends at 490 000
    assert _stops(paragraph) == [(490_000, "underscore")]
    assert counts == {"leader_fill:paragraphs_rewritten": 1, "leader_fill:leaders_filled": 1}


def test_apply_two_leaders_share_free_width_and_keep_text_between():
    document, _ = lf.apply(_doc(P(R("A: ____ B: ....", typed=FONT), typed=PARA)))
    paragraph = _para(document)
    assert _shape(paragraph) == ["A: ", "<tab>", " B: ", "<tab>"]
    # text 3 + 4 chars = 38 500; free 451 500; share 225 750
    assert _stops(paragraph) == [(16_500 + 225_750, "underscore"), (490_000, "dots")]


def test_apply_whole_line_leader_paragraph_becomes_single_tab():
    document, _ = lf.apply(_doc(P(R("________", typed=FONT), typed=PARA)))
    assert _shape(_para(document)) == ["<tab>"]
    assert _stops(_para(document)) == [(490_000, "underscore")]


def test_apply_leaves_paragraph_without_leader_uncounted():
    original = _doc(P(R("plain ___ text", typed=FONT), typed=PARA))
    document, counts = lf.apply(original)
    assert document is original
    assert counts == {}


def test_apply_refuses_centered_paragraph():
    centered = {**PARA, "/layout/alignment": "center"}
    document, counts = lf.apply(_doc(P(R("x ____", typed=FONT), typed=centered)))
    assert _shape(_para(document)) == ["x ____"]
    assert counts == {"leader_fill:skipped_alignment": 1}


def test_apply_refuses_paragraph_with_existing_tab():
    _, counts = lf.apply(_doc(P(R("x ____", typed=FONT), N("tab"), R("y"), typed=PARA)))
    assert counts == {"leader_fill:skipped_existing_tab": 1}


def test_apply_refuses_unknown_section_width():
    _, counts = lf.apply(_doc(P(R("x ____", typed=FONT), typed=PARA), section={}))
    assert counts == {"leader_fill:skipped_unknown_width": 1}


def test_apply_refuses_when_text_leaves_no_room():
    long_text = "w" * 89 + " ____"  # 94 chars x 5 500 = 517 000 > 490 000
    _, counts = lf.apply(_doc(P(R(long_text, typed=FONT), typed=PARA)))
    assert counts == {"leader_fill:skipped_no_room": 1}


def test_apply_is_idempotent():
    once, _ = lf.apply(_doc(P(R("Date: ____", typed=FONT), typed=PARA)))
    twice, counts = lf.apply(once)
    assert twice is once
    assert counts == {}


def test_apply_keeps_run_sources_on_text_pieces_and_never_on_tabs():
    original = _doc(P(R("A: ____", typed=FONT), R("____", typed=FONT), typed=PARA))
    runs = _para(original).children
    document, _ = lf.apply(original)
    produced = _para(document).children
    assert [c.node_type for c in produced] == ["run", "tab", "tab"]
    assert runs[0].sources  # the fixture really has a source to keep
    assert produced[0].sources == runs[0].sources
    assert produced[1].sources == () and produced[2].sources == ()


def test_apply_leaves_standalone_hyphen_placeholder_alone():
    document, counts = lf.apply(_doc(P(R("----", typed=FONT), typed=PARA)))
    assert _shape(_para(document)) == ["----"]
    assert counts == {"leader_fill:skipped_standalone_hyphen": 1}


def test_apply_fills_hyphen_leader_that_follows_text():
    document, _ = lf.apply(_doc(P(R("Name: ----", typed=FONT), typed=PARA)))
    assert _shape(_para(document)) == ["Name: ", "<tab>"]
    assert _stops(_para(document)) == [(490_000, "hyphen")]
