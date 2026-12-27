"""`builder_chain.image_region_snap` -- the opt-in chain policy that tightens a
predicted image region to the ink the 300 DPI raster actually shows there,
before resource recovery cuts the crop (offline measurement 2026-10-16: the
model's image boxes are the right size but shifted by ~0.3 of the image, so
15 of 25 cohort logos were cropped; snapping cut that to 4)."""

from __future__ import annotations

import hashlib
import io

from PIL import Image, ImageDraw

from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import image_region_snap as irs
from unflatten.eval.sealed_pages import (
    NodeStateProjection,
    PageDecodeResult,
    SealedRegion,
    SealedRegionPrediction,
)

# Pinned SHA-256 of to_canonical_json(irs.policy_record()) with POLICY_STATUS
# == "RATIFIED" (2026-10-16, DEC-077). Computed once; never derive it in the test.
_POLICY_RECORD_SHA256 = "02786e991564c135fda9bcc024a41a2545bdff4cff654a928c74cbb6a4a7bdf8"

PAGE_PX = (2480, 3508)  # A4 at 300 DPI
PPM = 1_000_000


def _png(boxes_px, *, dpi=(300.0, 300.0), fill="black") -> bytes:
    """A white A4 page with solid rectangles (pixel boxes) drawn on it."""
    image = Image.new("RGB", PAGE_PX, "white")
    draw = ImageDraw.Draw(image)
    for x0, y0, x1, y1 in boxes_px:
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=fill)
    out = io.BytesIO()
    if dpi is None:
        image.save(out, format="PNG")
    else:
        image.save(out, format="PNG", dpi=dpi)
    return out.getvalue()


def _ppm(box_px):
    w, h = PAGE_PX
    return (round(box_px[0] / w * PPM), round(box_px[1] / h * PPM),
            round(box_px[2] / w * PPM), round(box_px[3] / h * PPM))


def _prediction(node_id, node_type, bbox_ppm, *, status="region"):
    regions = () if status != "region" else (
        SealedRegion(page_ordinal=0, bbox_ppm=tuple(bbox_ppm), continuation="complete",
                     confidence_ppm=990_000),
    )
    return SealedRegionPrediction(local_node_id=node_id, node_type=node_type,
                                  alignment_status=status, regions=regions,
                                  confidence_ppm=990_000)


def _page(predictions):
    states = tuple(
        NodeStateProjection(p.local_node_id, "opened_node", p.node_type, None,
                            open_event_index=i + 1, close_event_index=i + 2)
        for i, p in enumerate(predictions)
    )
    return PageDecodeResult(
        document_bundle_id="doc", outcome="terminated", accepted_tokens=(0, 1),
        node_states=states, typed_predictions=(), region_predictions=tuple(predictions),
    )


def _box(page, node_id):
    pred = next(p for p in page.region_predictions if p.local_node_id == node_id)
    return pred.regions[0].bbox_ppm


def _close(a, b, tol_ppm=4_000):
    """Within ~1 % of the page on every edge (the analysis runs at 1/4 resolution)."""
    return all(abs(x - y) <= tol_ppm for x, y in zip(a, b, strict=True))


def _counts(counts):
    return {k: v for k, v in counts.items() if v}


LOGO = (300, 400, 700, 640)  # a 400 x 240 px logo, top-left of the page


# --- policy record -----------------------------------------------------------


def test_policy_status_is_ratified():
    assert irs.POLICY_STATUS == "RATIFIED"
    assert irs.policy_record()["status"] == "RATIFIED"


def test_policy_record_canonical_json_sha256_is_pinned():
    payload = to_canonical_json(irs.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


def test_policy_record_names_erratum_and_rules():
    record = irs.policy_record()
    assert record["policy_id"] == "image-region-snap.v0"
    assert record["erratum"] == "docs/rfc/RFC004-ERRATA-011.md"
    assert record["rules"] == list(irs.RULES)
    assert record["scope"] == {"node_types": ["floating_image", "inline_image"],
                               "alignment_status": "region"}


# --- snapping ----------------------------------------------------------------


def test_shifted_box_snaps_onto_the_logo():
    # The model's box has the right size but sits 30 % of the width to the right
    # and 25 % of the height down -- exactly the measured failure mode.
    shifted = (LOGO[0] + 120, LOGO[1] + 60, LOGO[2] + 120, LOGO[3] + 60)
    page = _page([_prediction("img", "inline_image", _ppm(shifted))])
    edited, counts = irs.apply(page, raster=_png([LOGO]))
    assert _close(_box(edited, "img"), _ppm(LOGO))
    assert _counts(counts) == {"image_region_snap:snapped": 1}


def test_oversized_box_shrinks_to_the_ink():
    loose = (LOGO[0] - 100, LOGO[1] - 80, LOGO[2] + 100, LOGO[3] + 80)
    page = _page([_prediction("img", "floating_image", _ppm(loose))])
    edited, counts = irs.apply(page, raster=_png([LOGO]))
    assert _close(_box(edited, "img"), _ppm(LOGO))
    assert _counts(counts) == {"image_region_snap:snapped": 1}


def test_tight_box_is_left_alone_and_page_is_returned_unchanged():
    page = _page([_prediction("img", "inline_image", _ppm(LOGO))])
    edited, counts = irs.apply(page, raster=_png([LOGO]))
    assert edited is page
    assert _counts(counts) == {"image_region_snap:left_as_predicted": 1}


def test_box_over_blank_paper_is_not_moved():
    blank = (1500, 2000, 1900, 2240)
    page = _page([_prediction("img", "inline_image", _ppm(blank))])
    edited, counts = irs.apply(page, raster=_png([LOGO]))
    assert edited is page
    assert _counts(counts) == {"image_region_snap:no_ink": 1}


def test_ink_continuing_beyond_the_search_window_is_refused():
    # A page-wide rule runs through the predicted box: the snapped box would
    # reach the search window's edge with ink still continuing outside it, so
    # the prediction stands (a rule is not a self-contained image).
    rule = (100, 500, 2380, 540)
    small = (1100, 460, 1300, 580)
    page = _page([_prediction("img", "inline_image", _ppm(small))])
    edited, counts = irs.apply(page, raster=_png([rule]))
    assert edited is page
    assert _counts(counts) == {"image_region_snap:ink_beyond_window": 1}


def test_nearby_text_across_a_gap_is_not_absorbed():
    # Text block 80 px (full res) to the right of the logo: more than the gap
    # tolerance, so the snapped box stays on the logo alone.
    text = (LOGO[2] + 80, LOGO[1], LOGO[2] + 900, LOGO[1] + 40)
    shifted = (LOGO[0] + 60, LOGO[1], LOGO[2] + 60, LOGO[3])
    page = _page([_prediction("img", "inline_image", _ppm(shifted))])
    edited, counts = irs.apply(page, raster=_png([LOGO, text]))
    assert _close(_box(edited, "img"), _ppm(LOGO))
    assert _counts(counts) == {"image_region_snap:snapped": 1}


# --- scope -------------------------------------------------------------------


def test_non_image_nodes_and_abstained_images_are_not_touched():
    para = _prediction("p", "paragraph", _ppm((LOGO[0] + 120, LOGO[1], LOGO[2] + 120, LOGO[3])))
    abstained = _prediction("img2", "floating_image", None, status="abstain_not_visible")
    page = _page([para, abstained])
    edited, counts = irs.apply(page, raster=_png([LOGO]))
    assert edited is page
    assert _counts(counts) == {"image_region_snap:skipped_abstain": 1}


def test_page_without_node_states_is_returned_as_is():
    page = PageDecodeResult(document_bundle_id="doc", outcome="decode_failed")
    edited, counts = irs.apply(page, raster=_png([LOGO]))
    assert edited is page
    assert _counts(counts) == {}


# --- refusals ------------------------------------------------------------------


def test_no_raster_is_a_counted_refusal():
    page = _page([_prediction("img", "inline_image", _ppm(LOGO))])
    edited, counts = irs.apply(page, raster=None)
    assert edited is page
    assert _counts(counts) == {"image_region_snap:no_verified_raster": 1}


def test_unverified_dpi_is_a_counted_refusal():
    page = _page([_prediction("img", "inline_image", _ppm(LOGO))])
    edited, counts = irs.apply(page, raster=_png([LOGO], dpi=(96.0, 96.0)))
    assert edited is page
    assert _counts(counts) == {"image_region_snap:no_verified_raster": 1}


def test_apply_is_idempotent():
    shifted = (LOGO[0] + 120, LOGO[1] + 60, LOGO[2] + 120, LOGO[3] + 60)
    page = _page([_prediction("img", "inline_image", _ppm(shifted))])
    raster = _png([LOGO])
    once, _ = irs.apply(page, raster=raster)
    twice, counts = irs.apply(once, raster=raster)
    assert _box(once, "img") == _box(twice, "img")
    assert _counts(counts) == {"image_region_snap:left_as_predicted": 1}
