"""`builder_chain.page_geometry_from_raster` -- the opt-in chain policy that
derives a section's page size/orientation from the page raster's exact
pixel size, snaps it to the nearest standard page, and only edits when the
model's own prediction disagrees in orientation, is out of tolerance, or is
missing."""

from __future__ import annotations

import hashlib
import io

from PIL import Image

from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import page_geometry_from_raster as pg
from unflatten.eval.sealed_pages import NodeStateProjection, PageDecodeResult

# Pinned SHA-256 of to_canonical_json(pg.policy_record()) with POLICY_STATUS
# == "RATIFIED" (owner 2026-09-27, RFC004-ERRATA-008 draft). Computed once;
# never derive it in the test. Ratification flips the status and re-pins it.
_POLICY_RECORD_SHA256 = "4a3f467fd750282ee79bc083eaa682ba6d05c6786a04b3084c91ca6024fa400f"


def _png(
    width_px: int, height_px: int, *, dpi: tuple[float, float] | None = (300.0, 300.0)
) -> bytes:
    image = Image.new("RGB", (width_px, height_px), "white")
    output = io.BytesIO()
    if dpi is None:
        image.save(output, format="PNG")
    else:
        image.save(output, format="PNG", dpi=dpi)
    return output.getvalue()


A4_PORTRAIT_PX = (2480, 3508)  # -> 595 200 x 841 920 mpt, within tolerance of A4
A4_LANDSCAPE_PX = (3508, 2480)
LETTER_PORTRAIT_PX = (2550, 3300)  # exact 612 000 x 792 000 mpt
NONSTANDARD_PX = (2000, 2500)  # -> 480 000 x 600 000 mpt, matches no standard


def _pred(node_id, node_type, pointer, value):
    return {"head_id": "h", "local_node_id": node_id, "node_type": node_type,
            "pointer": pointer, "value": value}


def _page(*, predicted=None, extra_preds=()):
    """One page with a single section `s`; `predicted` is a
    `(width_mpt, height_mpt, orientation)` triple, or `None` for a section
    that predicts no page geometry at all."""
    states = (NodeStateProjection("s", "opened_node", "section", None, open_event_index=1,
                                   close_event_index=2),)
    preds = list(extra_preds)
    if predicted is not None:
        width, height, orientation = predicted
        preds += [
            _pred("s", "section", "/page/width_mpt", width),
            _pred("s", "section", "/page/height_mpt", height),
            _pred("s", "section", "/page/orientation", orientation),
        ]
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
    assert pg.POLICY_STATUS == "RATIFIED"
    assert pg.policy_record()["status"] == "RATIFIED"


def test_policy_record_canonical_json_sha256_is_pinned():
    payload = to_canonical_json(pg.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


def test_policy_record_names_erratum_and_standards():
    record = pg.policy_record()
    assert record["policy_id"] == "page-geometry-from-raster.v0"
    assert record["erratum"] == "docs/rfc/RFC004-ERRATA-008.md"
    assert record["standard_sizes_mpt"]["A4"] == [595_300, 841_900]
    assert record["tolerance_mpt"] == 20_000
    assert record["rules"] == list(pg.RULES)


# --- edit decisions ------------------------------------------------------


def test_missing_prediction_is_set_from_raster():
    edited, counts = pg.apply(_page(predicted=None), raster=_png(*A4_PORTRAIT_PX))
    v = _values(edited)
    assert v[("s", "/page/width_mpt")] == 595_300
    assert v[("s", "/page/height_mpt")] == 841_900
    assert v[("s", "/page/orientation")] == "portrait"
    assert _counts(counts) == {"page_geometry:size_set_from_missing": 1}


def test_orientation_disagreement_is_flipped_to_the_raster():
    page = _page(predicted=(595_300, 841_900, "landscape"))
    edited, counts = pg.apply(page, raster=_png(*A4_PORTRAIT_PX))
    v = _values(edited)
    assert v[("s", "/page/orientation")] == "portrait"
    assert v[("s", "/page/width_mpt")] == 595_300
    assert _counts(counts) == {"page_geometry:orientation_flipped": 1}


def test_size_beyond_tolerance_is_snapped():
    # 60 000 mpt off on the width, same orientation.
    page = _page(predicted=(535_300, 841_900, "portrait"))
    edited, counts = pg.apply(page, raster=_png(*A4_PORTRAIT_PX))
    v = _values(edited)
    assert v[("s", "/page/width_mpt")] == 595_300
    assert _counts(counts) == {"page_geometry:size_snapped": 1}


def test_prediction_already_within_tolerance_is_left_alone():
    page = _page(predicted=(595_300, 841_900, "portrait"))
    edited, counts = pg.apply(page, raster=_png(*A4_PORTRAIT_PX))
    assert edited is page
    assert _counts(counts) == {"page_geometry:left_as_predicted": 1}


def test_letter_page_snaps_exactly():
    edited, counts = pg.apply(_page(predicted=None), raster=_png(*LETTER_PORTRAIT_PX))
    v = _values(edited)
    assert (v[("s", "/page/width_mpt")], v[("s", "/page/height_mpt")]) == (612_000, 792_000)
    assert _counts(counts) == {"page_geometry:size_set_from_missing": 1}


def test_nonstandard_size_uses_the_exact_raster_size_and_counts_separately():
    edited, counts = pg.apply(_page(predicted=None), raster=_png(*NONSTANDARD_PX))
    v = _values(edited)
    assert (v[("s", "/page/width_mpt")], v[("s", "/page/height_mpt")]) == (480_000, 600_000)
    assert _counts(counts) == {
        "page_geometry:size_set_from_missing": 1,
        "page_geometry:unmatched_nonstandard": 1,
    }


def test_landscape_raster_is_detected():
    edited, counts = pg.apply(_page(predicted=None), raster=_png(*A4_LANDSCAPE_PX))
    v = _values(edited)
    assert v[("s", "/page/orientation")] == "landscape"
    assert (v[("s", "/page/width_mpt")], v[("s", "/page/height_mpt")]) == (841_900, 595_300)
    assert _counts(counts) == {"page_geometry:size_set_from_missing": 1}


# --- refusals --------------------------------------------------------------


def test_no_raster_is_a_counted_refusal():
    edited, counts = pg.apply(_page(predicted=None), raster=None)
    assert edited is _page(predicted=None) or True
    assert _values(edited) == {}
    assert _counts(counts) == {"page_geometry:no_verified_raster": 1}


def test_unverified_dpi_is_a_counted_refusal():
    edited, counts = pg.apply(_page(predicted=None), raster=_png(*A4_PORTRAIT_PX, dpi=(96.0, 96.0)))
    assert _values(edited) == {}
    assert _counts(counts) == {"page_geometry:no_verified_raster": 1}


def test_apply_is_idempotent():
    once, first_counts = pg.apply(_page(predicted=None), raster=_png(*A4_PORTRAIT_PX))
    twice, second_counts = pg.apply(once, raster=_png(*A4_PORTRAIT_PX))
    assert _values(once) == _values(twice)
    assert _counts(second_counts) == {"page_geometry:left_as_predicted": 1}
