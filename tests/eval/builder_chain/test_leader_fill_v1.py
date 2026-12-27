"""`builder_chain.leader_fill_v1` -- the RATIFIED (DEC-077) alternative to `leader-fill.v0`:
a leader right after an existing tab rides on that tab, a looped chain of
leader groups collapses to two, everything else behaves as v0.

Positions are hand-computed literals on the v0 test fixture (section text
width 496 000 mpt, minus the 6 000 edge safety = 490 000; 11 pt font at
0.5 em per character = 5 500 mpt per character)."""

from __future__ import annotations

import hashlib

from tests.assembly.test_assemble import PROFILE, N, P, R, S, page
from tests.eval.builder_chain.test_leader_fill import FONT, PARA, SECTION, _shape, _stops
from unflatten.assembly import assemble as asm
from unflatten.assembly import policy as pol
from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import leader_fill as lf
from unflatten.eval.builder_chain import leader_fill_v1 as v1

# Pinned SHA-256 of to_canonical_json(v1.policy_record()) with POLICY_STATUS
# == "RATIFIED" (2026-10-16, DEC-077). Computed once; never derive it in the test.
_POLICY_RECORD_SHA256 = "9acc21093f2367330d58422521ea75492d21281671db421668d62beeddab4800"


def _doc(*paragraphs, section=SECTION):
    return asm.assemble([page(0, S(*paragraphs, typed=section))], pol.POLICY_B0, profile=PROFILE)


def _para(document, index=0):
    return document.sections[0].children[index]


# --- policy record -----------------------------------------------------------


def test_policy_status_is_ratified_and_names_v0_as_the_alternative():
    assert v1.POLICY_STATUS == "RATIFIED"
    record = v1.policy_record()
    assert record["status"] == "RATIFIED"
    assert record["policy_id"] == "leader-fill.v1"
    assert record["alternative_to"] == "leader-fill.v0"
    assert record["erratum"] == "docs/rfc/RFC004-ERRATA-011.md"
    assert record["default_tab_mpt"] == 36_000
    assert record["rules"] == list(v1.RULES)


def test_policy_record_canonical_json_sha256_is_pinned():
    payload = to_canonical_json(v1.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


def test_v0_module_is_not_modified_by_importing_v1():
    assert lf.POLICY_ID == "leader-fill.v0"
    assert lf.POLICY_STATUS == "RATIFIED"


# --- rule 1: existing tab ----------------------------------------------------


def test_leader_right_after_tab_rides_on_that_tab_and_the_run_is_dropped():
    document, counts = v1.apply(_doc(P(R("Text: ", typed=FONT), N("tab"), R("____", typed=FONT),
                                       typed=PARA)))
    paragraph = _para(document)
    assert _shape(paragraph) == ["Text: ", "<tab>"]
    # "Text: " = 6 chars x 5 500 = 33 000; one leader takes the whole free width
    assert _stops(paragraph) == [(490_000, "underscore")]
    assert counts == {
        "leader_fill_v1:paragraphs_rewritten": 1,
        "leader_fill_v1:leaders_filled": 1,
        "leader_fill_v1:paragraphs_with_existing_tab": 1,
    }


def test_plain_tab_gets_a_default_stop_and_the_leader_tab_the_rest():
    document, _ = v1.apply(_doc(P(R("A", typed=FONT), N("tab"), R("B ", typed=FONT), N("tab"),
                                  R("____", typed=FONT), typed=PARA)))
    paragraph = _para(document)
    assert _shape(paragraph) == ["A", "<tab>", "B ", "<tab>"]
    # "A" = 5 500 -> plain tab advances to the next 36 000 boundary (36 000);
    # "B " = 11 000 -> 47 000; free = 490 000 - 16 500 - 36 000 = 437 500 -> stop 484 500
    assert _stops(paragraph) == [(36_000, "none"), (484_500, "underscore")]


def test_v0_would_have_refused_the_same_paragraph():
    _, counts = lf.apply(_doc(P(R("Text: ", typed=FONT), N("tab"), R("____", typed=FONT),
                                typed=PARA)))
    assert counts == {"leader_fill:skipped_existing_tab": 1}


# --- without a tab: v0 behaviour ----------------------------------------------


def test_paragraph_without_tab_matches_v0_exactly():
    original = _doc(P(R("A: ____ B: ....", typed=FONT), typed=PARA))
    ours, our_counts = v1.apply(original)
    theirs, their_counts = lf.apply(original)
    assert _shape(_para(ours)) == _shape(_para(theirs)) == ["A: ", "<tab>", " B: ", "<tab>"]
    assert _stops(_para(ours)) == _stops(_para(theirs))
    assert {k.removeprefix("leader_fill_v1:"): v for k, v in our_counts.items()} == {
        k.removeprefix("leader_fill:"): v for k, v in their_counts.items()
    }


# --- rule 2: collapse ----------------------------------------------------------


def test_four_leader_groups_collapse_to_two_and_are_counted():
    looped = "1/ M. ou Mme …………..………….………….…………."
    document, counts = v1.apply(_doc(P(R(looped, typed=FONT), typed=PARA)))
    paragraph = _para(document)
    assert _shape(paragraph) == ["1/ M. ou Mme ", "<tab>", "..", "<tab>", "."]
    assert [kind for _, kind in _stops(paragraph)] == ["dots", "dots"]
    assert counts["leader_fill_v1:leader_groups_collapsed"] == 2
    assert counts["leader_fill_v1:leaders_filled"] == 2


def test_two_leader_groups_are_not_collapsed():
    assert v1.collapse("né(e) le………….…………") == ("né(e) le………….…………", 0)
    assert v1.collapse("Date: ____ Dept: ____") == ("Date: ____ Dept: ____", 0)


def test_collapse_keeps_separate_chains_apart():
    text, dropped = v1.collapse("a ………….………….…………. b ………….…………")
    # the first chain keeps its first two groups (and the trailing separator of
    # the dropped group stays as text); the two-group chain after "b" is untouched
    assert text == "a ………….…………. b ………….…………"
    assert dropped == 1


# --- refusals ------------------------------------------------------------------


def test_leading_leader_is_refused_and_counted():
    original = _doc(P(R("____ Promotion", typed=FONT), typed=PARA))
    document, counts = v1.apply(original)
    assert document is original
    assert counts == {"leader_fill_v1:skipped_leading_leader": 1}


def test_v0_refusals_are_kept_under_the_v1_prefix():
    centered = {**PARA, "/layout/alignment": "center"}
    _, counts = v1.apply(_doc(P(R("x ____", typed=FONT), typed=centered)))
    assert counts == {"leader_fill_v1:skipped_alignment": 1}
    _, counts = v1.apply(_doc(P(R("x ____", typed=FONT), typed=PARA), section={}))
    assert counts == {"leader_fill_v1:skipped_unknown_width": 1}


def test_paragraph_without_leader_returns_the_same_object():
    original = _doc(P(R("plain ___ text", typed=FONT), N("tab"), R("y"), typed=PARA))
    document, counts = v1.apply(original)
    assert document is original
    assert counts == {}


def test_apply_is_idempotent():
    once, _ = v1.apply(_doc(P(R("Text: ", typed=FONT), N("tab"), R("____", typed=FONT),
                              typed=PARA)))
    twice, counts = v1.apply(once)
    assert twice is once
    assert counts == {}
