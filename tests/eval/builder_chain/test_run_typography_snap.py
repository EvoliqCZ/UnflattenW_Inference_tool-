"""`builder_chain.run_typography_snap` -- the opt-in chain policy that removes
regression noise from a run's typography predictions using what gold never
does (measured 2026-10-16 on 40 cohort pages, 1 255 gold runs): gold font
sizes sit 100 % on a 0.5 pt grid and a paragraph carries ONE size in 94-96 %
of paragraphs; gold character spacing is 0 on every cohort run (|v| >= 0.25 pt
on 3.6 % of 150 corpus pages). The model predicted a continuous size with a
>= 1 pt spread inside 63 % of paragraphs and negative character spacing
(< -0.5 pt) on 30 % of runs -- the "compressed text" in the Word output."""

from __future__ import annotations

import hashlib

from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import run_typography_snap as rts
from unflatten.eval.sealed_pages import NodeStateProjection, PageDecodeResult

# Pinned SHA-256 of to_canonical_json(rts.policy_record()) with POLICY_STATUS
# == "RATIFIED" (2026-10-16, DEC-077). Computed once; never derive it in the test.
_POLICY_RECORD_SHA256 = "4c65a99eb65c49cb940c01c87921f6a0cc56dd87c471797ea4264509fd39bb5f"

SIZE = "/style/font_size_mpt"
SPACING = "/style/character_spacing_mpt"


def _pred(node_id, pointer, value, node_type="run"):
    return {"head_id": "h", "local_node_id": node_id, "node_type": node_type,
            "pointer": pointer, "value": value}


def _page(preds, *, tree=None):
    """`tree`: {node_id: (node_type, parent_id)}; default = one paragraph `p`
    owning every run named in `preds`."""
    if tree is None:
        tree = {"p": ("paragraph", "s")}
        for p in preds:
            if p["node_type"] == "run":
                tree[p["local_node_id"]] = ("run", "p")
    states = tuple(
        NodeStateProjection(nid, "opened_node", ntype, parent, open_event_index=i + 1,
                            close_event_index=i + 2)
        for i, (nid, (ntype, parent)) in enumerate(tree.items())
    )
    return PageDecodeResult(
        document_bundle_id="doc", outcome="terminated", accepted_tokens=(0, 1),
        node_states=states, typed_predictions=tuple(preds),
    )


def _values(page):
    return {(p["local_node_id"], p["pointer"]): p["value"] for p in page.typed_predictions}


def _counts(counts):
    return {k: v for k, v in counts.items() if v}


# --- policy record -----------------------------------------------------------


def test_policy_status_is_ratified():
    assert rts.POLICY_STATUS == "RATIFIED"
    assert rts.policy_record()["status"] == "RATIFIED"


def test_policy_record_canonical_json_sha256_is_pinned():
    payload = to_canonical_json(rts.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


def test_policy_record_names_erratum_constants_and_rules():
    record = rts.policy_record()
    assert record["policy_id"] == "run-typography-snap.v0"
    assert record["erratum"] == "docs/rfc/RFC004-ERRATA-011.md"
    assert record["char_spacing_zero_below_mpt"] == rts.CHAR_SPACING_ZERO_BELOW_MPT
    assert record["font_size_grid_mpt"] == rts.FONT_SIZE_GRID_MPT
    assert record["paragraph_unify_range_mpt"] == rts.PARAGRAPH_UNIFY_RANGE_MPT
    assert record["rules"] == list(rts.RULES)


# --- character spacing -----------------------------------------------------------


def test_small_character_spacing_is_zeroed_either_sign():
    page = _page([_pred("r1", SPACING, -160), _pred("r2", SPACING, 400)])
    edited, counts = rts.apply(page)
    v = _values(edited)
    assert v[("r1", SPACING)] == 0 and v[("r2", SPACING)] == 0
    assert _counts(counts) == {"run_typography:char_spacing_zeroed": 2}


def test_large_character_spacing_is_kept():
    page = _page([_pred("r1", SPACING, 1500), _pred("r2", SPACING, -1200)])
    edited, counts = rts.apply(page)
    assert edited is page
    assert _counts(counts) == {"run_typography:char_spacing_kept": 2}


def test_zero_spacing_is_not_counted_as_an_edit():
    page = _page([_pred("r1", SPACING, 0)])
    edited, counts = rts.apply(page)
    assert edited is page
    assert _counts(counts) == {}


# --- font size ----------------------------------------------------------------------


def test_font_size_rounds_to_the_half_point_grid():
    page = _page([_pred("r1", SIZE, 10_697)])
    edited, counts = rts.apply(page)
    assert _values(edited)[("r1", SIZE)] == 10_500
    assert _counts(counts) == {"run_typography:font_size_rounded": 1,
                               "run_typography:paragraph_single_size": 1}


def test_runs_of_one_paragraph_within_the_range_get_the_median_size():
    page = _page([_pred("r1", SIZE, 9_800), _pred("r2", SIZE, 10_250), _pred("r3", SIZE, 10_750)])
    edited, counts = rts.apply(page)
    v = _values(edited)
    assert [v[("r1", SIZE)], v[("r2", SIZE)], v[("r3", SIZE)]] == [10_500, 10_500, 10_500]
    assert _counts(counts) == {"run_typography:font_size_rounded": 3,
                               "run_typography:paragraph_size_unified": 1}


def test_paragraph_with_a_real_size_contrast_is_left_mixed():
    # 10 pt body run next to a 14 pt run: beyond the unify range, both kept.
    page = _page([_pred("r1", SIZE, 10_000), _pred("r2", SIZE, 14_000)])
    edited, counts = rts.apply(page)
    assert edited is page
    assert _counts(counts) == {"run_typography:paragraph_size_mixed_kept": 1}


def test_run_inside_a_hyperlink_belongs_to_the_enclosing_paragraph():
    tree = {"p": ("paragraph", "s"), "r1": ("run", "p"), "h": ("hyperlink", "p"),
            "r2": ("run", "h")}
    page = _page([_pred("r1", SIZE, 11_000), _pred("r2", SIZE, 10_000)], tree=tree)
    edited, counts = rts.apply(page)
    v = _values(edited)
    assert v[("r1", SIZE)] == v[("r2", SIZE)]
    assert _counts(counts) == {"run_typography:paragraph_size_unified": 1}


def test_runs_of_different_paragraphs_are_unified_separately():
    tree = {"p1": ("paragraph", "s"), "p2": ("paragraph", "s"), "r1": ("run", "p1"),
            "r2": ("run", "p1"), "r3": ("run", "p2")}
    page = _page([_pred("r1", SIZE, 10_000), _pred("r2", SIZE, 11_000), _pred("r3", SIZE, 16_000)],
                 tree=tree)
    edited, counts = rts.apply(page)
    v = _values(edited)
    assert v[("r1", SIZE)] == v[("r2", SIZE)]
    assert v[("r3", SIZE)] == 16_000
    assert _counts(counts) == {"run_typography:paragraph_size_unified": 1,
                               "run_typography:paragraph_single_size": 1}


# --- scope and refusals ---------------------------------------------------------------


def test_non_run_predictions_and_other_pointers_are_untouched():
    page = _page([_pred("p", "/layout/spacing/after_mpt", 1_234, node_type="paragraph"),
                  _pred("r1", "/style/bold", True)])
    edited, counts = rts.apply(page)
    assert edited is page
    assert _counts(counts) == {}


def test_page_without_node_states_is_returned_as_is():
    page = PageDecodeResult(document_bundle_id="doc", outcome="decode_failed")
    edited, counts = rts.apply(page)
    assert edited is page
    assert _counts(counts) == {}


def test_apply_is_idempotent():
    page = _page([_pred("r1", SIZE, 9_800), _pred("r2", SIZE, 10_750), _pred("r1", SPACING, -300)])
    once, _ = rts.apply(page)
    twice, counts = rts.apply(once)
    assert _values(once) == _values(twice)
    assert _counts(counts) == {"run_typography:paragraph_single_size": 1}
