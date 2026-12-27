"""`builder_chain.tab_stops_from_regions` -- the opt-in chain policy that derives a
paragraph's `/layout/tabs` from the regions of the runs that follow its TAB
groups (prototype 2026-10-16: the model writes `text TAB TAB TAB value` with no
stops, so values land on Word's default stops row by row)."""

from __future__ import annotations

import dataclasses
import hashlib

from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import tab_stops_from_regions as ts
from unflatten.eval.sealed_pages import (
    NodeStateProjection,
    PageDecodeResult,
    SealedRegion,
    SealedRegionPrediction,
)

# Pinned SHA-256 of to_canonical_json(ts.policy_record()) with POLICY_STATUS
# == "RATIFIED" (2026-10-16, DEC-077). Computed once; never derive it in the test.
_POLICY_RECORD_SHA256 = "bed84bd617eb2d767f5b6b090abb3abae5946148cc0ea74979b67fcc0807dff7"

WIDTH_MPT, LEFT_MARGIN_MPT = 595_300, 72_000
PPM = 1_000_000


def _pred(node_id, node_type, pointer, value):
    return {"head_id": "h", "local_node_id": node_id, "node_type": node_type,
            "pointer": pointer, "value": value}


def _region(node_id, x0_ppm, *, node_type="run"):
    return SealedRegionPrediction(
        local_node_id=node_id, node_type=node_type, alignment_status="region",
        regions=(SealedRegion(page_ordinal=0, bbox_ppm=(x0_ppm, 100_000, x0_ppm + 50_000, 120_000),
                              continuation="complete", confidence_ppm=990_000),),
        confidence_ppm=990_000,
    )


def _opened(node_id, node_type, parent, index):
    return NodeStateProjection(node_id, "opened_node", node_type, parent,
                               open_event_index=index, close_event_index=index + 100)


def _leaf(node_id, node_type, parent, index):
    return NodeStateProjection(node_id, "leaf", node_type, parent, leaf_event_index=index)


def _page(*, sequence, in_cell=False, alignment="left", geometry=True, regions=None,
          paragraph_preds=()):
    """One section `s` with one paragraph `p` whose children follow `sequence`:
    a list of 'run' / 'tab' in token order (runs get ids r0, r1, ...; tabs t0, ...).
    `regions` maps run id -> x0_ppm (default: every run at 400 000 ppm)."""
    states = [_opened("s", "section", None, 1)]
    index = 2
    parent = "s"
    if in_cell:
        states += [_opened("tbl", "table", "s", 2), _opened("row", "row", "tbl", 3),
                   _opened("c", "cell", "row", 4)]
        index, parent = 5, "c"
    states.append(_opened("p", "paragraph", parent, index))
    index += 1
    runs, tabs = [], []
    for kind in sequence:
        if kind == "run":
            node_id = f"r{len(runs)}"
            runs.append(node_id)
            states.append(_opened(node_id, "run", "p", index))
        else:
            node_id = f"t{len(tabs)}"
            tabs.append(node_id)
            states.append(_leaf(node_id, "tab", "p", index))
        index += 1
    regions = {r: 400_000 for r in runs} if regions is None else regions
    region_predictions = tuple(_region(r, x) for r, x in regions.items() if x is not None)
    preds = [_pred("p", "paragraph", "/layout/alignment", alignment),
             _pred("p", "paragraph", "/layout/tabs", 0), *paragraph_preds]
    if geometry:
        preds += [_pred("s", "section", "/page/width_mpt", WIDTH_MPT),
                  _pred("s", "section", "/margins/left_mpt", LEFT_MARGIN_MPT)]
    return PageDecodeResult(
        document_bundle_id="doc", outcome="terminated", accepted_tokens=(0, 1),
        node_states=tuple(states), typed_predictions=tuple(preds),
        region_predictions=region_predictions,
    )


def _tabs(page, para="p"):
    v = {p["pointer"]: p["value"] for p in page.typed_predictions if p["local_node_id"] == para}
    n = v["/layout/tabs"]
    return [(v[f"/layout/tabs/{i}/position_mpt"], v[f"/layout/tabs/{i}/alignment"],
             v[f"/layout/tabs/{i}/leader"]) for i in range(n)]


def _counts(counts):
    return {k: v for k, v in counts.items() if v}


# target of a run at x0 = 400 000 ppm: 400 000 / 1e6 * 595 300 - 72 000
TARGET = round(400_000 / PPM * WIDTH_MPT) - LEFT_MARGIN_MPT  # 166 120


# --- policy record -----------------------------------------------------------


def test_policy_status_is_ratified():
    assert ts.POLICY_STATUS == "RATIFIED"
    assert ts.policy_record()["status"] == "RATIFIED"


def test_policy_record_canonical_json_sha256_is_pinned():
    payload = to_canonical_json(ts.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


def test_policy_record_names_erratum_and_rules():
    record = ts.policy_record()
    assert record["policy_id"] == "tab-stops-from-regions.v0"
    assert record["erratum"] == "docs/rfc/RFC004-ERRATA-011.md"
    assert record["stop_step_mpt"] == 1_500
    assert record["rules"] == list(ts.RULES)


# --- stops from regions --------------------------------------------------------


def test_one_group_of_three_tabs_gets_three_stops_ending_at_the_run():
    page = _page(sequence=["run", "tab", "tab", "tab", "run"])
    edited, counts = ts.apply(page)
    assert _tabs(edited) == [(TARGET - 3_000, "left", "none"), (TARGET - 1_500, "left", "none"),
                             (TARGET, "left", "none")]
    assert _counts(counts) == {"tab_stops:paragraph_stops_written": 1}


def test_two_groups_give_increasing_stops_at_each_following_run():
    page = _page(sequence=["run", "tab", "run", "tab", "tab", "run"],
                 regions={"r0": 50_000, "r1": 400_000, "r2": 700_000})
    edited, counts = ts.apply(page)
    second = round(700_000 / PPM * WIDTH_MPT) - LEFT_MARGIN_MPT
    assert [p for p, _, _ in _tabs(edited)] == [TARGET, second - 1_500, second]
    assert _counts(counts) == {"tab_stops:paragraph_stops_written": 1}


def test_predicted_stops_are_replaced_and_counted():
    predicted = [_pred("p", "paragraph", "/layout/tabs/0/position_mpt", 50_000),
                 _pred("p", "paragraph", "/layout/tabs/0/alignment", "left"),
                 _pred("p", "paragraph", "/layout/tabs/0/leader", "none")]
    page = _page(sequence=["run", "tab", "run"], paragraph_preds=predicted)
    page = dataclasses.replace(page, typed_predictions=tuple(
        _pred("p", "paragraph", "/layout/tabs", 1) if p["pointer"] == "/layout/tabs" else p
        for p in page.typed_predictions))
    edited, counts = ts.apply(page)
    assert _tabs(edited) == [(TARGET, "left", "none")]
    assert sum(p["pointer"].startswith("/layout/tabs") for p in edited.typed_predictions
               if p["local_node_id"] == "p") == 4
    assert _counts(counts) == {"tab_stops:paragraph_stops_written": 1,
                               "tab_stops:predicted_stops_overridden": 1}


def test_other_pointers_and_other_nodes_are_untouched():
    page = _page(sequence=["run", "tab", "run"])
    edited, _ = ts.apply(page)
    before = {(p["local_node_id"], p["pointer"]): p["value"] for p in page.typed_predictions
              if not p["pointer"].startswith("/layout/tabs")}
    after = {(p["local_node_id"], p["pointer"]): p["value"] for p in edited.typed_predictions
             if not p["pointer"].startswith("/layout/tabs")}
    assert before == after
    assert edited.region_predictions == page.region_predictions
    assert edited.accepted_tokens == page.accepted_tokens


# --- skips -------------------------------------------------------------------------


def test_paragraph_in_a_table_cell_is_skipped():
    page = _page(sequence=["run", "tab", "run"], in_cell=True)
    edited, counts = ts.apply(page)
    assert edited is page
    assert _counts(counts) == {"tab_stops:paragraph_skipped_in_cell": 1}


def test_run_without_region_leaves_the_paragraph_as_predicted():
    page = _page(sequence=["run", "tab", "run", "tab", "run"],
                 regions={"r0": 50_000, "r1": 400_000, "r2": None})
    edited, counts = ts.apply(page)
    assert edited is page
    assert _counts(counts) == {"tab_stops:paragraph_skipped_run_without_region": 1}


def test_trailing_tabs_without_a_run_are_ignored():
    page = _page(sequence=["run", "tab", "tab"])
    edited, counts = ts.apply(page)
    assert edited is page
    assert _counts(counts) == {"tab_stops:trailing_tab_ignored": 1,
                               "tab_stops:paragraph_skipped_no_gap": 1}


def test_centered_paragraph_is_skipped():
    page = _page(sequence=["run", "tab", "run"], alignment="center")
    edited, counts = ts.apply(page)
    assert edited is page
    assert _counts(counts) == {"tab_stops:paragraph_skipped_alignment": 1}


def test_missing_section_geometry_is_a_counted_refusal():
    page = _page(sequence=["run", "tab", "run"], geometry=False)
    edited, counts = ts.apply(page)
    assert edited is page
    assert _counts(counts) == {"tab_stops:paragraph_skipped_no_section_geometry": 1}


def test_paragraph_without_tabs_is_not_counted():
    page = _page(sequence=["run", "run"])
    edited, counts = ts.apply(page)
    assert edited is page
    assert _counts(counts) == {}


def test_page_without_node_states_is_returned_as_is():
    page = PageDecodeResult(document_bundle_id="doc", outcome="decode_failed")
    edited, counts = ts.apply(page)
    assert edited is page
    assert _counts(counts) == {}


def test_apply_is_idempotent():
    page = _page(sequence=["run", "tab", "tab", "run"])
    once, _ = ts.apply(page)
    twice, counts = ts.apply(once)
    assert twice is once
    assert _counts(counts) == {"tab_stops:paragraph_left_as_predicted": 1}
