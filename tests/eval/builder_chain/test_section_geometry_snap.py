"""`builder_chain.section_geometry_snap` -- the opt-in (RATIFIED, RFC004-ERRATA-014,
DEC-089) chain policy that copies the left page's last-section geometry onto the right
page's first section when the two differ only within tolerance, so the
assembler's exact `SEC` rule joins them."""

from __future__ import annotations

import dataclasses
import hashlib

import pytest

from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import section_geometry_snap as sgs
from unflatten.eval.sealed_pages import NodeStateProjection, PageDecodeResult

# Pinned SHA-256 of to_canonical_json(sgs.policy_record()) with POLICY_STATUS ==
# "RATIFIED" (RFC004-ERRATA-014, DEC-089). Computed once; never derive it in the test.
_POLICY_RECORD_SHA256 = "f996240ef1cc985bb302988294995e2aa09f17828e34c0a7950a663130f23d30"

BASE = {
    "/page/orientation": "portrait",
    "/page/width_mpt": 595_300,
    "/page/height_mpt": 841_900,
    "/columns/count": 1,
    "/columns/equal_width": True,
    "/margins/top_mpt": 72_000,
    "/margins/bottom_mpt": 72_000,
    "/margins/left_mpt": 70_900,
    "/margins/right_mpt": 70_900,
    "/margins/header_mpt": 35_000,
    "/margins/footer_mpt": 35_000,
    "/margins/gutter_mpt": 0,
}
REQUIRED = tuple(BASE)
WRONG_TYPE = {
    "/page/orientation": (1, 1.5, None),
    "/columns/count": (1.0, True, "1"),
    "/columns/equal_width": (1, 1.5, "yes"),
}


def _pred(node_id, pointer, value):
    return {"head_id": "h", "local_node_id": node_id, "node_type": "section",
            "pointer": pointer, "value": value}


def make_page(*sections, outcome="terminated", doc="d"):
    """One page; each section is a dict `pointer -> value` (a `...` value is omitted)."""
    states = tuple(
        NodeStateProjection(f"s{i}", "opened_node", "section", None, open_event_index=i + 1)
        for i in range(len(sections))
    )
    preds = tuple(
        _pred(f"s{i}", pointer, value)
        for i, section in enumerate(sections)
        for pointer, value in section.items()
    )
    if outcome != "terminated":
        return PageDecodeResult(document_bundle_id=doc, outcome=outcome)
    return PageDecodeResult(
        document_bundle_id=doc, outcome=outcome, accepted_tokens=(1, 2),
        node_states=states, typed_predictions=preds,
    )


def values(page, section="s0"):
    return {p["pointer"]: p["value"] for p in page.typed_predictions
            if p["local_node_id"] == section}


def counts(counter):
    return {k.removeprefix(sgs.COUNT_PREFIX): v for k, v in counter.items() if v}


def shifted(**delta):
    return {**BASE, **delta}


def test_policy_status_is_ratified():
    assert sgs.POLICY_STATUS == "RATIFIED"
    record = sgs.policy_record()
    assert record["status"] == "RATIFIED"
    assert record["policy_id"] == "section-geometry-snap.v0"
    assert record["erratum"] == "docs/rfc/RFC004-ERRATA-014.md"
    assert sgs.COUNT_PREFIX == "section_geometry_snap:"


def test_apply_within_tolerances_copies_left_values_and_counts_applied():
    left = make_page(BASE)
    right = make_page(shifted(**{"/margins/left_mpt": 74_000, "/margins/top_mpt": 70_000,
                                 "/page/width_mpt": 595_350}))
    out, c = sgs.apply((left, right))
    assert values(out[1]) == BASE
    assert out[0] is left
    assert counts(c) == {"applied": 1, "values_changed": 3}
    assert dataclasses.replace(out[1], typed_predictions=right.typed_predictions) == right


def test_apply_margin_difference_12000_applies():
    out, c = sgs.apply((make_page(BASE), make_page(shifted(**{"/margins/left_mpt": 82_900}))))
    assert counts(c)["applied"] == 1
    assert values(out[1])["/margins/left_mpt"] == 70_900


def test_apply_margin_difference_12001_refuses_margin():
    right = make_page(shifted(**{"/margins/left_mpt": 82_901}))
    out, c = sgs.apply((make_page(BASE), right))
    assert counts(c) == {"refused_margin": 1}
    assert out[1] is right


def test_apply_page_size_difference_12000_applies_and_12001_refuses_size():
    _, ok = sgs.apply((make_page(BASE), make_page(shifted(**{"/page/height_mpt": 853_900}))))
    assert counts(ok) == {"applied": 1, "values_changed": 1}
    right = make_page(shifted(**{"/page/width_mpt": 595_300 + 12_001}))
    out, c = sgs.apply((make_page(BASE), right))
    assert counts(c) == {"refused_size": 1}
    assert out[1] is right


def test_apply_a4_versus_letter_refuses_size():
    _, c = sgs.apply((make_page(BASE), make_page(shifted(**{"/page/width_mpt": 612_000,
                                                            "/page/height_mpt": 792_000}))))
    assert counts(c) == {"refused_size": 1}


@pytest.mark.parametrize("pointer,other", [
    ("/page/orientation", "landscape"), ("/columns/count", 2), ("/columns/equal_width", False),
])
def test_apply_exact_pointer_differs_refuses_exact(pointer, other):
    right = make_page(shifted(**{pointer: other}))
    out, c = sgs.apply((make_page(BASE), right))
    assert counts(c) == {"refused_exact": 1}
    assert out[1] is right


def test_apply_exact_compares_type_not_only_value():
    # 1 == True in Python, but the assembler's `_same` says they differ.
    left = make_page(shifted(**{"/columns/equal_width": True}))
    right = make_page(shifted(**{"/columns/equal_width": 1}))
    # int where bool is expected is an unknown value, so this refuses before the exact check
    _, c = sgs.apply((left, right))
    assert counts(c) == {"refused_unknown": 1}


def _bad_values(pointer):
    return (..., None, 1.5, True) if pointer not in WRONG_TYPE else (..., *WRONG_TYPE[pointer])


def _unknown_cases():
    for pointer in REQUIRED:
        for side in ("left", "right"):
            for bad in _bad_values(pointer):
                yield pytest.param(pointer, side, bad, id=f"{pointer}-{side}-{bad!r}")


@pytest.mark.parametrize("pointer,side,bad", list(_unknown_cases()))
def test_apply_required_pointer_unknown_refuses_unknown(pointer, side, bad):
    section = {k: v for k, v in BASE.items() if k != pointer}
    if bad is not ...:
        section[pointer] = bad
    good = dict(BASE)
    left, right = (make_page(section), make_page(good)) if side == "left" else (
        make_page(good), make_page(section))
    out, c = sgs.apply((left, right))
    assert counts(c) == {"refused_unknown": 1}
    assert out[0] is left and out[1] is right


def test_apply_break_type_differs_stays_untouched():
    left = make_page({**BASE, "/break_type": "next_page"})
    right = make_page(shifted(**{"/margins/left_mpt": 72_000, "/break_type": "continuous"}))
    out, c = sgs.apply((left, right))
    assert values(out[1])["/break_type"] == "continuous"
    assert values(out[1])["/margins/left_mpt"] == 70_900
    assert counts(c) == {"applied": 1, "values_changed": 1}


def test_apply_pointer_unknown_on_left_stays_untouched():
    left = make_page(BASE)
    right = make_page({**BASE, "/margins/left_mpt": 72_000, "/header/distance_mpt": 5})
    out, _ = sgs.apply((left, right))
    assert values(out[1])["/header/distance_mpt"] == 5


def test_apply_pointer_known_on_left_with_none_value_is_copied():
    left = make_page({**BASE, "/extra": None})
    right = make_page({**BASE, "/margins/left_mpt": 72_000, "/extra": 7})
    out, c = sgs.apply((left, right))
    assert values(out[1])["/extra"] is None
    assert counts(c) == {"applied": 1, "values_changed": 2}


def test_apply_values_changed_counts_only_values_that_differed():
    right = make_page(shifted(**{"/margins/left_mpt": 72_000}))
    out, c = sgs.apply((make_page(BASE), right))
    assert counts(c) == {"applied": 1, "values_changed": 1}
    assert values(out[1]) == BASE


def test_apply_values_changed_counts_type_only_difference():
    left = make_page({**BASE, "/extra": 1})
    right = make_page({**BASE, "/extra": True})
    out, c = sgs.apply((left, right))
    assert counts(c) == {"applied": 1, "values_changed": 1}
    assert values(out[1])["/extra"] == 1 and type(values(out[1])["/extra"]) is int


def test_apply_third_page_is_compared_with_snapped_second_page():
    p0 = make_page(BASE)
    p1 = make_page(shifted(**{"/margins/left_mpt": 80_000}))
    p2 = make_page(shifted(**{"/margins/left_mpt": 90_000}))  # 19 100 from p0, 10 000 from raw p1
    out, c = sgs.apply((p0, p1, p2))
    # anchor is the snapped p1 (== p0), so p2 is 19 100 away: refused, not chained
    assert values(out[1]) == BASE
    assert counts(c) == {"applied": 1, "values_changed": 1, "refused_margin": 1}
    assert out[2] is p2


def test_apply_third_page_within_tolerance_of_anchor_is_snapped():
    p0 = make_page(BASE)
    p1 = make_page(shifted(**{"/margins/left_mpt": 80_000}))
    p2 = make_page(shifted(**{"/margins/left_mpt": 75_000}))
    out, c = sgs.apply((p0, p1, p2))
    assert values(out[2]) == BASE
    assert counts(c) == {"applied": 2, "values_changed": 2}


def test_apply_compares_last_section_of_left_with_first_section_of_right():
    other = shifted(**{"/page/orientation": "landscape", "/margins/left_mpt": 1})
    left = make_page(other, BASE)
    right = make_page(shifted(**{"/margins/left_mpt": 72_000}), other)
    out, c = sgs.apply((left, right))
    assert values(out[1], "s0") == BASE
    assert values(out[1], "s1") == other
    assert counts(c) == {"applied": 1, "values_changed": 1}


def test_apply_non_terminated_neighbour_skips_and_counts():
    ok = make_page(BASE)
    bad = make_page(outcome="max_steps_exceeded")
    out, c = sgs.apply((ok, bad, ok))
    assert counts(c) == {"skipped_not_terminated": 2}
    assert all(a is b for a, b in zip(out, (ok, bad, ok), strict=True))


def test_apply_terminated_page_without_sections_skips():
    empty = dataclasses.replace(make_page(BASE), node_states=(), typed_predictions=())
    _, c = sgs.apply((make_page(BASE), empty))
    assert counts(c) == {"skipped_not_terminated": 1}


def test_apply_counts_sum_to_seam_count():
    pages = (
        make_page(BASE),
        make_page(shifted(**{"/margins/left_mpt": 72_000})),
        make_page(shifted(**{"/page/orientation": "landscape"})),
        make_page(outcome="max_steps_exceeded"),
        make_page(BASE),
        make_page({k: v for k, v in BASE.items() if k != "/columns/count"}),
        make_page(BASE),
        make_page(shifted(**{"/page/width_mpt": 700_000})),
        make_page(BASE),
        make_page(shifted(**{"/margins/top_mpt": 150_000})),
    )
    _, c = sgs.apply(pages)
    got = counts(c)
    seams = sum(v for k, v in got.items()
                if k in ("applied", "skipped_not_terminated") or k.startswith("refused_"))
    assert seams == len(pages) - 1
    assert got["applied"] == 1 and got["skipped_not_terminated"] == 2
    assert {k for k in got if k.startswith("refused_")} == {
        "refused_exact", "refused_unknown", "refused_size", "refused_margin"}


def test_apply_no_edit_returns_same_page_objects():
    pages = (make_page(BASE), make_page(BASE), make_page(shifted(**{"/page/orientation": "x"})))
    out, c = sgs.apply(pages)
    assert all(a is b for a, b in zip(out, pages, strict=True))
    assert counts(c) == {"applied": 1, "refused_exact": 1}


def test_apply_never_adds_or_removes_entries_nodes_or_tokens():
    right = make_page(shifted(**{"/margins/left_mpt": 72_000}))
    out, _ = sgs.apply((make_page(BASE), right))
    assert len(out[1].typed_predictions) == len(right.typed_predictions)
    assert out[1].node_states is right.node_states
    assert out[1].accepted_tokens is right.accepted_tokens
    assert [(p["local_node_id"], p["pointer"]) for p in out[1].typed_predictions] == [
        (p["local_node_id"], p["pointer"]) for p in right.typed_predictions]


def test_apply_single_page_and_empty_return_unchanged_with_no_counts():
    page = make_page(BASE)
    assert sgs.apply((page,)) == ((page,), sgs.Counter())
    assert sgs.apply(()) == ((), sgs.Counter())


def test_policy_constants():
    assert sgs.MARGIN_TOLERANCE_MPT == 12_000 and sgs.PAGE_SIZE_TOLERANCE_MPT == 12_000
    assert sgs.NEVER_COPIED == ("/break_type",)
    assert len(sgs.EXACT_POINTERS + sgs.SIZE_POINTERS + sgs.MARGIN_POINTERS) == 12
    assert sgs.FALLBACK_STRICT_FAILED == "fallback_strict_failed"
    assert sgs.FALLBACK_ASSEMBLY_INVARIANT == "fallback_assembly_invariant"


# --- pinned hash (last) -------------------------------------------------------------


def test_policy_record_canonical_json_sha256_is_pinned():
    payload = to_canonical_json(sgs.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256
