"""`eval.builder_chain.run` (design §2.6, plan P7): the gold and model arm
row-producing chain, `assemble -> build_strict -> promote ->
build_review_candidate`."""

from __future__ import annotations

import dataclasses
import io
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image

from unflatten.assembly import hypothesis as hy
from unflatten.assembly.assemble import AssembledNode
from unflatten.assembly.hypothesis import PageStreamInvalid
from unflatten.eval.builder_chain import gold, run
from unflatten.eval.builder_chain import table_repair as trp
from unflatten.eval import sealed_pages as sealed
from unflatten.model import derivations as dv
from unflatten.model import promotion
from unflatten.model import resource_binder as rb


def test_run_gold_arm_over_all_25_fixtures_has_21_strict_valid_and_named_failures() -> None:
    """21, not 20 (DEC-043 §1, v15 rebuild): `hyperlinks_internal_and_
    external.json` used to fail `BROKEN_INTERNAL_ANCHOR` under DEC-037
    §2's now-superseded "exclude" plan -- `derive_event_streams` flattens
    hyperlinks instead, so `gold_page` never asks the builder to
    reconstruct one, and the fixture builds strict_valid like any other
    (`test_ast_builder.test_build_strict_hyperlink_flattens_and_builds_
    against_projected_gold`)."""
    rows = run.run_gold_arm()

    assert len(rows) == 25
    strict_valid = [
        r for r in rows if r.envelope is not None and r.envelope.axes.ast_status == "strict_valid"
    ]
    assert len(strict_valid) == 21

    failed = [
        r for r in rows if r.envelope is not None and r.envelope.axes.ast_status == "failed"
    ]
    assert len(failed) == 4
    codes = {
        issue["details"].get("builder_code") or issue["code"]
        for r in failed
        for issue in r.envelope.ast.failure_report["issues"]
    }
    assert "RESOURCE_SLOT_UNRESOLVED" in codes
    assert "CANONICALIZATION_REFUSED" in codes


def test_run_gold_arm_fixture_ids_equal_gold_fixtures() -> None:
    rows = run.run_gold_arm()
    assert [r.item_id for r in rows] == list(gold.GOLD_FIXTURES)


def test_process_gold_fixture_strict_valid_row_carries_a_review_candidate() -> None:
    row = run.process_gold_fixture("valid/minimal_paragraph.json")
    assert row.page_outcome == "parsed"
    assert isinstance(row.envelope, promotion.PromotionEnvelope)
    assert row.review is not None
    assert row.envelope.axes.ast_status == "strict_valid"


def test_process_gold_fixture_image_fixture_fails_named() -> None:
    row = run.process_gold_fixture("valid/inline_image_with_resource.json")
    assert row.envelope.axes.ast_status == "failed"


def test_empty_derivation_registry_gives_zero_derivations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dv, "DERIVATIONS", ())
    row = run.process_gold_fixture("valid/two_section_two_column.json")
    assert row.envelope.ast.builder_report["derivations"] == []


def test_process_model_page_named_page_stream_invalid_is_a_named_outcome() -> None:
    """U21: `PageStreamInvalid` from `sealed_adapter.page_hypothesis` is a
    named page outcome, never a propagated crash of the whole run."""
    from unflatten.eval import sealed_pages as sealed

    page = sealed.PageDecodeResult(
        document_bundle_id="bundle_bad",
        outcome="terminated",
        accepted_tokens=(),
        node_states=(),
        typed_predictions=(
            {
                "local_node_id": "n999",
                "node_type": "run",
                "pointer": "/style/bold",
                "head_id": "h",
                "value": True,
            },
        ),
    )
    row = run.process_model_page(page, vocabulary=None, tokenizer=None)

    assert row.item_id == "bundle_bad"
    assert row.page_outcome == PageStreamInvalid.__name__
    assert row.envelope is None
    assert row.review is None


def test_process_model_page_non_terminated_outcome_is_named_from_the_artefact() -> None:
    page = sealed.PageDecodeResult(document_bundle_id="bundle_ms", outcome="max_steps_exceeded")
    row = run.process_model_page(page, vocabulary=None, tokenizer=None)

    assert row.page_outcome == "max_steps_exceeded"
    assert row.envelope is None


class _RasterSource:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def read(self, bundle_id: str, page_index: int) -> bytes:
        assert (bundle_id, page_index) == ("bundle_image", 0)
        return self.data


def _inked_png() -> bytes:
    image = Image.new("RGB", (100, 100), "white")
    for x in range(25, 75):
        for y in range(25, 75):
            image.putpixel((x, y), (0, 0, 0))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _image_document() -> SimpleNamespace:
    image = AssembledNode("a_image", "inline_image", (), None, {}, ((0, "p_image"),))
    return SimpleNamespace(sections=(image,), notes=(), stories=())


def _foreign_document() -> SimpleNamespace:
    foreign = AssembledNode("a_text", "paragraph", (), None, {}, ((0, "p_image"),))
    return SimpleNamespace(sections=(foreign,), notes=(), stories=())


def _region_prediction(status: str = "region") -> dict:
    return {
        "local_node_id": "d_image",
        "node_type": "inline_image",
        "alignment_status": status,
        "regions": (
            [{"page_ordinal": 0, "bbox_ppm": [100_000, 100_000, 900_000, 900_000],
              "continuation": "complete", "confidence_ppm": 900_000}]
            if status == "region" else []
        ),
        "confidence_ppm": 900_000,
    }


def _sealed_page(prediction: dict) -> sealed.PageDecodeResult:
    return sealed.page_from_dict(
        {
            "document_bundle_id": "bundle_image",
            "outcome": "terminated",
            "region_predictions": [prediction],
        }
    )


def test_recovered_raster_binds_to_image_by_source_owner_not_prediction_order() -> None:
    page = _sealed_page(_region_prediction())
    page = replace(
        page,
        node_states=(
            sealed.NodeStateProjection("d_image", "opened_node", "inline_image", None, 8),
        ),
    )

    recovered = run._recover_resources(
        page, _image_document(), _inked_png(), {"d_image": "p_image"}
    )
    binding = rb.bind(tuple(recovered.values()))

    assert recovered["a_image"].status == "resolved"
    assert binding.refs["a_image"].startswith("res_")
    assert next(iter(binding.assets)).startswith("assets/")


def test_abstention_and_foreign_source_owner_do_not_materialize_a_resource() -> None:
    page = _sealed_page(_region_prediction("abstain_not_visible"))
    page = replace(
        page,
        node_states=(
            sealed.NodeStateProjection("d_image", "opened_node", "inline_image", None, 8),
        ),
    )
    recovered = run._recover_resources(
        page, _image_document(), _inked_png(), {"d_image": "p_image"}
    )
    assert recovered["a_image"].error_code == rb.RESOURCE_SLOT_UNRESOLVED

    with pytest.raises(ValueError, match="foreign source owner"):
        run._recover_resources(
            page, _foreign_document(), _inked_png(), {"d_image": "p_image"}
        )


def _story_image_document() -> SimpleNamespace:
    """A header image, structurally identical to `_image_document`'s body
    image except it hangs off `stories` instead of `sections` -- the shape
    `run._assembled_source_owners` walks for header/footer content."""
    image = AssembledNode("a_image", "inline_image", (), None, {}, ((0, "p_image"),))
    header = SimpleNamespace(node=image)
    return SimpleNamespace(sections=(), notes=(), stories=(header,))


def test_w0_7_story_image_resolves_through_recover_resources_like_a_body_image() -> None:
    """W0-7 repro (docs/plans/spec-visual-chain-metrics-design.md ~:84-88):
    isolates whether `run._recover_resources` treats a story (header/footer)
    image any differently from a body image when it gets a `region`
    alignment status. It does not -- `_assembled_source_owners` walks
    `story.node` exactly like `sections`/`notes`, so a story image with a
    resolvable region joins and resolves just like a body image. This is
    NOT the xfail case; it demonstrates the join mechanism is symmetric,
    which rules out `_recover_resources`/`_assembled_source_owners` as the
    cause of "23 of 24 header/footer images keep their srcRect" and points
    the cause at what `alignment_status` the model actually emits for story
    images (see the abstain-status variant of this test below)."""
    page = _sealed_page(_region_prediction("region"))
    page = replace(
        page,
        node_states=(
            sealed.NodeStateProjection("d_image", "opened_node", "inline_image", None, 8),
        ),
    )

    recovered = run._recover_resources(
        page, _story_image_document(), _inked_png(), {"d_image": "p_image"}
    )

    assert recovered["a_image"].status == "resolved"
    assert recovered["a_image"].fidelity == "render_recovered"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "W0-7 (RFC004-ERRATA-004 E1 diagnosis, not a fix): a story image whose "
        "region prediction abstains ('abstain_container', the status a repeated "
        "per-page header/footer image plausibly gets from the grounding head) "
        "never becomes a resolved RecoveredResource, so "
        "recovered-image-materialization.v0 has nothing to materialize and the "
        "original predicted crop survives untouched. The join code "
        "(_recover_resources/_assembled_source_owners) is not at fault -- see "
        "test_w0_7_story_image_resolves_through_recover_resources_like_a_body_image "
        "above, which resolves a story image fine under alignment_status='region'. "
        "Confirming this is the *actual* status the model emits for header/footer "
        "images needs the real sealed artefact of a real run; this only proves the "
        "mechanism by which an abstained story image keeps its crop."
    ),
)
def test_w0_7_story_image_abstained_region_keeps_the_crop_it_should_lose() -> None:
    page = _sealed_page(_region_prediction("abstain_container"))
    page = replace(
        page,
        node_states=(
            sealed.NodeStateProjection("d_image", "opened_node", "inline_image", None, 8),
        ),
    )

    recovered = run._recover_resources(
        page, _story_image_document(), _inked_png(), {"d_image": "p_image"}
    )

    # This is the behaviour the design note observed as a defect: expected
    # (wrongly) that even an abstained story image resolves. It does not.
    assert recovered["a_image"].status == "resolved"


def test_builder_refuses_unvalidated_region_prediction() -> None:
    prediction = _region_prediction()
    page = sealed.PageDecodeResult(
        document_bundle_id="bundle_image",
        outcome="terminated",
        node_states=(
            sealed.NodeStateProjection("d_image", "opened_node", "inline_image", None, 8),
        ),
        region_predictions=(prediction,),
    )

    with pytest.raises(ValueError, match="sealed, validated"):
        run._recover_resources(
            page, _image_document(), _inked_png(), {"d_image": "p_image"}
        )


def test_process_model_page_headless_defaults_counts_its_edits_on_the_row() -> None:
    """The opt-in chain policy runs before the page is parsed and every edit
    is counted on the row -- here the page still fails to parse (a typed
    prediction names an unknown node), and the counts are kept anyway."""
    page = sealed.PageDecodeResult(
        document_bundle_id="bundle_p",
        outcome="terminated",
        accepted_tokens=(),
        node_states=(
            sealed.NodeStateProjection("n1", "opened_node", "run", None, open_event_index=1),
        ),
        typed_predictions=(
            {"local_node_id": "n999", "node_type": "run", "pointer": "/style/bold",
             "head_id": "h", "value": True},
        ),
    )
    plain = run.process_model_page(page, vocabulary=None, tokenizer=None)
    with_policy = run.process_model_page(
        page, vocabulary=None, tokenizer=None, headless_defaults=True
    )
    assert plain.policy_counts is None
    assert with_policy.policy_counts == {
        "default:run:/language": 1, "default:run:/style/font_family": 1,
    }
    assert with_policy.page_outcome == PageStreamInvalid.__name__


# ---------------------------------------------------------------------------
# RFC004-ERRATA-004 (PROPOSED): the two opt-in chain policies that follow
# `headless-defaults.v0` -- `table-geometry.v0` (right after it, before the
# page is parsed) and `recovered-image-materialization.v0` (after resource
# recovery, before the strict build). Default off; every edit counted on the
# row in its own field, never mixed into `policy_counts`.
# ---------------------------------------------------------------------------


def test_process_model_page_table_geometry_requires_headless_defaults() -> None:
    """`table-geometry.v0` consumes the grid `headless-defaults.v0` derives
    (grid_column/col_span) and its clamped integers; alone it would read
    unprojected predictions. Refused by name, never silently degraded."""
    page = sealed.PageDecodeResult(document_bundle_id="bundle_t", outcome="terminated")
    with pytest.raises(ValueError, match="table-geometry.v0 requires headless_defaults"):
        run.process_model_page(page, vocabulary=None, tokenizer=None, table_geometry=True)


def _table_page() -> sealed.PageDecodeResult:
    """One absolute-width table whose preferred width contradicts its grid
    (the reported shape: tblW far below the column sum); the page fails to
    parse later, exactly like the headless-defaults counting test above."""
    def st(node_id, node_type, parent, event):
        return sealed.NodeStateProjection(node_id, "opened_node", node_type, parent,
                                          open_event_index=event)

    def pred(node_id, node_type, pointer, value):
        return {"local_node_id": node_id, "node_type": node_type, "pointer": pointer,
                "head_id": "h", "value": value}

    return sealed.PageDecodeResult(
        document_bundle_id="bundle_t",
        outcome="terminated",
        accepted_tokens=(),
        node_states=(
            st("n0", "section", None, 1), st("n1", "table", "n0", 2), st("n2", "row", "n1", 3),
            st("n3", "cell", "n2", 4), st("n4", "cell", "n2", 5),
        ),
        typed_predictions=(
            pred("n0", "section", "/page/width_mpt", 595_350),
            pred("n0", "section", "/margins/left_mpt", 70_900),
            pred("n0", "section", "/margins/right_mpt", 70_900),
            pred("n1", "table", "/layout/width/mode", "absolute"),
            pred("n1", "table", "/layout/width/value_mpt", 100_000),
            pred("n1", "table", "/layout/autofit", True),
            pred("n1", "table", "/layout/indent_mpt", 0),
            pred("n1", "table", "/columns/0/width_mpt", 200_000),
            pred("n1", "table", "/columns/1/width_mpt", 200_000),
            pred("n3", "cell", "/grid_column", 0), pred("n3", "cell", "/col_span", 1),
            pred("n3", "cell", "/row_span", 1), pred("n3", "cell", "/layout/width_mpt", 50_000),
            pred("n4", "cell", "/grid_column", 1), pred("n4", "cell", "/col_span", 1),
            pred("n4", "cell", "/row_span", 1), pred("n4", "cell", "/layout/width_mpt", 50_000),
            pred("n999", "run", "/style/bold", True),  # unknown node -> PageStreamInvalid
        ),
    )


def test_process_model_page_table_geometry_counts_its_edits_in_their_own_field() -> None:
    page = _table_page()
    plain = run.process_model_page(page, vocabulary=None, tokenizer=None, headless_defaults=True)
    with_geometry = run.process_model_page(
        page, vocabulary=None, tokenizer=None, headless_defaults=True, table_geometry=True,
        table_geometry_column_source="grid",
    )
    assert plain.geometry_counts is None
    assert with_geometry.policy_counts == plain.policy_counts  # hd's own audit unchanged
    assert with_geometry.geometry_counts["table_geometry:tblw_from_grid"] == 1
    assert with_geometry.geometry_counts["table_geometry:cell_width_from_grid"] == 2
    assert with_geometry.geometry_counts["table_geometry:autofit_forced_fixed"] == 1
    assert with_geometry.page_outcome == PageStreamInvalid.__name__


def _phys_png(dpi: tuple[float, float] | None) -> bytes:
    image = Image.new("RGB", (100, 100), "white")
    for x in range(20, 80):
        for y in range(20, 80):
            image.putpixel((x, y), (0, 0, 0))
    output = io.BytesIO()
    if dpi is None:
        image.save(output, format="PNG")
    else:
        image.save(output, format="PNG", dpi=dpi)
    return output.getvalue()


def _gold_image_document_with_predicted_crop():
    """The corpus image fixture assembled the way the model arm assembles a
    page, with the image's typed values overwritten by the sealed Seeing
    Double predictions: a large mixed-sign crop and a display size unrelated
    to the pixels."""
    from unflatten.assembly import policy as pol
    from unflatten.assembly.assemble import assemble

    canonical = gold.load("valid/inline_image_with_resource.json")
    document = assemble([gold.gold_page(canonical)], pol.POLICY_B0, profile=canonical["profile"])

    def rewrite(node):
        if node.node_type == "inline_image":
            typed = dict(node.typed)
            typed.update({"/crop/left_ppm": 79_507, "/crop/top_ppm": 711_170,
                          "/crop/right_ppm": 267_380, "/crop/bottom_ppm": 229_404,
                          "/size/width_mpt": 243_386, "/size/height_mpt": 153_158})
            return replace(node, typed=typed)
        return replace(node, children=tuple(rewrite(c) for c in node.children))

    return replace(document, sections=tuple(rewrite(s) for s in document.sections))


def _run_image_page(monkeypatch, tmp_path, *, raster: bytes, **flags):
    """Drive `process_model_page` over the hand-assembled image document:
    the sealed adapter and the assembler are replaced (no tokenizer here),
    everything from resource recovery on is the real chain."""
    from unflatten.eval.builder_chain import sealed_adapter as sa

    document = _gold_image_document_with_predicted_crop()
    monkeypatch.setattr(sa, "page_hypothesis", lambda page, **kw: object())
    monkeypatch.setattr(sa, "parser_local_ids_by_model_id", lambda page, **kw: {"d_image": "n3"})
    monkeypatch.setattr(run, "assemble", lambda pages, policy, profile: document)
    page = _sealed_page(_region_prediction())
    page = replace(
        page,
        node_states=(
            sealed.NodeStateProjection("d_image", "opened_node", "inline_image", None, 8),
        ),
    )
    render_dir = tmp_path / "render"
    render_dir.mkdir()
    row = run.process_model_page(
        page, vocabulary=None, tokenizer=None, raster_source=_RasterSource(raster),
        render_dir=render_dir, **flags,
    )
    return row, render_dir / "bundle_image.docx"


def _drawing_xml(docx_path) -> str:
    import zipfile

    with zipfile.ZipFile(docx_path) as z:
        return z.read("word/document.xml").decode("utf-8")


def test_process_model_page_recovered_image_is_not_double_cropped_end_to_end(
    monkeypatch, tmp_path
) -> None:
    """Handoff §10 regression 2: region -> exact_crop -> policy -> build_strict
    -> DOCX. The recovered bitmap is the visible 80x80 px region of a 300 DPI
    raster, so Word shows it uncropped at 80*240 = 19 200 mpt a side."""
    from unflatten.renderer.units import mpt_to_emu

    row, docx_path = _run_image_page(
        monkeypatch, tmp_path, raster=_phys_png((300, 300)),
        recovered_image_materialization=True,
    )
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert row.recovered_image_counts == {
        "recovered_image:crop_zeroed": 1, "recovered_image:size_set": 1,
    }
    xml = _drawing_xml(docx_path)
    assert "srcRect" not in xml
    assert f'cx="{mpt_to_emu(19_200)}" cy="{mpt_to_emu(19_200)}"' in xml


def test_process_model_page_without_opt_in_keeps_the_predicted_crop_and_size(
    monkeypatch, tmp_path
) -> None:
    from unflatten.renderer.units import mpt_to_emu

    row, docx_path = _run_image_page(monkeypatch, tmp_path, raster=_phys_png((300, 300)))
    assert row.recovered_image_counts is None
    xml = _drawing_xml(docx_path)
    assert '<a:srcRect l="7951" t="71117" r="26738" b="22940"/>' in xml
    assert f'cx="{mpt_to_emu(243_386)}" cy="{mpt_to_emu(153_158)}"' in xml


def test_process_model_page_recovered_image_policy_refuses_a_raster_without_dpi(
    monkeypatch, tmp_path
) -> None:
    """No pHYs -> the pinned 300 DPI cannot be verified -> nothing is
    materialized and the refusal is counted; the predicted crop stays."""
    row, docx_path = _run_image_page(
        monkeypatch, tmp_path, raster=_phys_png(None), recovered_image_materialization=True,
    )
    assert row.recovered_image_counts == {"recovered_image:raster_dpi_unverified": 1}
    assert "srcRect" in _drawing_xml(docx_path)


def test_process_gold_fixture_never_materializes_recovered_images() -> None:
    """The gold arm has no policy path at all: the image fixture still fails
    named (no recovery) and its review keeps the fixture's own crop."""
    row = run.process_gold_fixture("valid/inline_image_with_resource.json")
    assert row.envelope.axes.ast_status == "failed"
    assert row.recovered_image_counts is None and row.geometry_counts is None


def test_process_model_page_recovered_image_counts_is_empty_when_on_but_unreached() -> None:
    """Row contract: `None` means the policy was off; a page that never
    reaches resource recovery (here: fails to parse) carries `{}` when on."""
    page = _table_page()
    off = run.process_model_page(page, vocabulary=None, tokenizer=None, headless_defaults=True)
    on = run.process_model_page(
        page, vocabulary=None, tokenizer=None, headless_defaults=True,
        recovered_image_materialization=True,
    )
    assert off.recovered_image_counts is None
    assert on.recovered_image_counts == {}
    assert on.page_outcome == PageStreamInvalid.__name__


# ---------------------------------------------------------------------------
# Model-arm profile: derived from the node types the page emitted, never a
# fixed pin (26.9.: the `word-core-v0` pin refused every page with a header,
# footer, floating image or field as V1_FEATURE_IN_V0_PROFILE -- 9 pages at
# step 27 915, 27 at step 80 000 once the model had learnt to emit stories).
# ---------------------------------------------------------------------------


def _states(*specs):
    return tuple(
        sealed.NodeStateProjection(node_id, "opened_node", node_type, parent, open_event_index=i)
        for i, (node_id, node_type, parent) in enumerate(specs, start=1)
    )


@pytest.mark.parametrize(
    ("specs", "expected"),
    [
        ((("n0", "section", None), ("n1", "paragraph", "n0"), ("n2", "run", "n1"),
          ("n3", "table", "n0"), ("n4", "row", "n3"), ("n5", "cell", "n4"),
          ("n6", "inline_image", "n1")), "word-core-v0"),
        ((("n0", "section", None), ("n1", "header", "n0")), "word-visual-v1"),
        ((("n0", "section", None), ("n1", "footer", "n0")), "word-visual-v1"),
        ((("n0", "section", None), ("n1", "paragraph", "n0"), ("n2", "floating_image", "n1")),
         "word-visual-v1"),
        ((("n0", "section", None), ("n1", "paragraph", "n0"), ("n2", "field", "n1")),
         "word-visual-v1"),
        # a table inside a cell is a nested table: forbidden in v0, allowed in v1
        ((("n0", "section", None), ("n1", "table", "n0"), ("n2", "row", "n1"), ("n3", "cell", "n2"),
          ("n4", "table", "n3")), "word-visual-v1"),
        ((("n0", "section", None), ("n1", "text_frame", "n0"), ("n2", "header", "n0")),
         "word-visual-v1.1"),
    ],
)
def test_model_profile_for_is_the_smallest_profile_admitting_the_emitted_node_types(
    specs, expected
) -> None:
    page = sealed.PageDecodeResult(
        document_bundle_id="b", outcome="terminated", node_states=_states(*specs)
    )
    assert run.model_profile_for(page) == expected


def test_model_profile_for_without_node_states_is_the_base_profile() -> None:
    page = sealed.PageDecodeResult(document_bundle_id="b", outcome="terminated")
    assert run.model_profile_for(page) == "word-core-v0"


def test_process_model_page_builds_a_story_page_under_the_visual_profile(monkeypatch, tmp_path):
    """A page whose stream opens a footer is assembled and built under
    `word-visual-v1`, so the strict build no longer refuses it by profile;
    the row records the profile it used."""
    from unflatten.eval.builder_chain import sealed_adapter as sa

    seen: dict = {}

    def fake_assemble(pages, policy, profile):
        seen["profile"] = profile
        raise PageStreamInvalid("stop here")

    monkeypatch.setattr(sa, "page_hypothesis", lambda page, **kw: object())
    monkeypatch.setattr(sa, "parser_local_ids_by_model_id", lambda page, **kw: {})
    monkeypatch.setattr(run, "assemble", fake_assemble)
    page = sealed.PageDecodeResult(
        document_bundle_id="b", outcome="terminated", accepted_tokens=(),
        node_states=_states(("n0", "section", None), ("n1", "footer", "n0")),
    )
    row = run.process_model_page(page, vocabulary=None, tokenizer=None)
    assert seen["profile"] == "word-visual-v1"
    assert row.profile == "word-visual-v1"
    assert row.page_outcome == PageStreamInvalid.__name__


def test_model_profile_v1_node_types_mirror_the_semantic_validator() -> None:
    from unflatten.ast import semantic_validator as sv

    assert run._V1_NODE_TYPES == frozenset(sv._V1_NODE_TYPES)


def _two_footer_page() -> sealed.PageDecodeResult:
    """A section with two `default` footers: DUPLICATE_STORY_KIND at the
    semantic validator (5/100 pages at step 80 000); the page then fails to
    parse here, like the other counting tests."""
    def st(node_id, node_type, parent, event):
        return sealed.NodeStateProjection(node_id, "opened_node", node_type, parent,
                                          open_event_index=event)

    def pred(node_id, node_type, pointer, value):
        return {"local_node_id": node_id, "node_type": node_type, "pointer": pointer,
                "head_id": "h", "value": value}

    return sealed.PageDecodeResult(
        document_bundle_id="bundle_f", outcome="terminated", accepted_tokens=(),
        node_states=(st("n0", "section", None, 1), st("n1", "footer", "n0", 2),
                     st("n2", "footer", "n0", 3)),
        typed_predictions=(pred("n1", "footer", "/kind", "default"),
                           pred("n2", "footer", "/kind", "default"),
                           pred("n999", "run", "/style/bold", True)),
    )


def test_process_model_page_story_dedup_requires_headless_defaults() -> None:
    page = _two_footer_page()
    with pytest.raises(ValueError, match="story-kind-dedup.v0 requires headless_defaults"):
        run.process_model_page(page, vocabulary=None, tokenizer=None, story_dedup=True)


def test_process_model_page_story_dedup_merges_duplicate_stories_after_assembly(
    monkeypatch, tmp_path
) -> None:
    """The real shape (step 80 000, 5/100 pages): two footers on one page are
    one derived story for the assembler, which writes `default` onto both
    roots -> DUPLICATE_STORY_KIND. With the policy the page builds strict."""
    from unflatten.assembly import policy as pol
    from unflatten.assembly import stories as st
    from unflatten.assembly.assemble import PageStory, assemble
    from unflatten.eval.builder_chain import sealed_adapter as sa

    canonical = gold.load("visual_v1/valid/header_footer_default.json")
    document = assemble([gold.gold_page(canonical)], pol.POLICY_B0, profile=canonical["profile"])
    footer = next(s for s in document.stories if s.node.node_type == "footer")

    def renumber(node, suffix):
        return replace(node, assembled_id=node.assembled_id + suffix,
                       sources=tuple((p, i + suffix) for p, i in node.sources),
                       children=tuple(renumber(c, suffix) for c in node.children))

    extra = PageStory(footer.page_ordinal, footer.section_id, renumber(footer.node, "x"))
    stories = (*document.stories, extra)
    duplicated = replace(document, stories=stories,
                         story_sets=st.derive_story_sets(document.sections, stories))
    monkeypatch.setattr(sa, "page_hypothesis", lambda page, **kw: object())
    monkeypatch.setattr(sa, "parser_local_ids_by_model_id", lambda page, **kw: {})
    monkeypatch.setattr(run, "assemble", lambda pages, policy, profile: duplicated)
    monkeypatch.setattr(run, "model_profile_for", lambda page: "word-visual-v1")
    page = sealed.PageDecodeResult(document_bundle_id="bundle_f", outcome="terminated",
                                   accepted_tokens=(), node_states=())
    plain = run.process_model_page(page, vocabulary=None, tokenizer=None, headless_defaults=True)
    merged = run.process_model_page(
        page, vocabulary=None, tokenizer=None, headless_defaults=True, story_dedup=True,
    )
    assert plain.envelope.axes.ast_status == "failed"
    assert "DUPLICATE_STORY_KIND" in json.dumps(plain.envelope.ast.failure_report)
    assert merged.envelope.axes.ast_status == "strict_valid", merged.envelope.ast.failure_report
    assert merged.story_dedup_counts["story_dedup:stories_merged"] == 1
    assert plain.story_dedup_counts is None


# ---------------------------------------------------------------------------
# RFC004-ERRATA-007 (PROPOSED): `language-detect.v0` runs on the parsed page
# hypothesis, after headless-defaults set every run's `/language` to `null`
# and before assembly.
# ---------------------------------------------------------------------------



def test_process_model_page_language_detect_requires_headless_defaults() -> None:
    page = sealed.PageDecodeResult(document_bundle_id="bundle_l", outcome="terminated")
    with pytest.raises(ValueError, match="language-detect.v0 requires headless_defaults"):
        run.process_model_page(page, vocabulary=None, tokenizer=None, language_detect=True)


def test_process_model_page_language_detect_fills_null_language_and_counts(monkeypatch) -> None:
    from unflatten.assembly import hypothesis as hy
    from unflatten.assembly.assemble import AssemblyInvariantViolation
    from unflatten.eval.builder_chain import sealed_adapter as sa

    sk_text = (
        "Tento dokument je príkladom slovenského textu, ktorý obsahuje niekoľko viet."
    )
    run_node = hy.PageNode(
        local_id="r1", node_type="run", children=(), text=sk_text, typed={"/language": None}
    )
    paragraph = hy.PageNode(
        local_id="p1", node_type="paragraph", children=(run_node,), text=None, typed={}
    )
    section = hy.PageNode(
        local_id="s1", node_type="section", children=(paragraph,), text=None, typed={}
    )
    hypothesis = hy.PageHypothesis(
        input=hy.PageInput(page_ordinal=0, width_px=2480, height_px=3508),
        sections=(section,), notes=(),
    )
    monkeypatch.setattr(sa, "page_hypothesis", lambda page, **kw: hypothesis)
    monkeypatch.setattr(sa, "parser_local_ids_by_model_id", lambda page, **kw: {})

    def stop_after_language_detect(pages, policy, profile):
        raise AssemblyInvariantViolation("test", "stop for the test, after language_detect ran")

    monkeypatch.setattr(run, "assemble", stop_after_language_detect)
    monkeypatch.setattr(run, "model_profile_for", lambda page: "word-core-v0")
    page = sealed.PageDecodeResult(
        document_bundle_id="bundle_l", outcome="terminated", accepted_tokens=(), node_states=()
    )
    plain = run.process_model_page(page, vocabulary=None, tokenizer=None, headless_defaults=True)
    detected = run.process_model_page(
        page, vocabulary=None, tokenizer=None, headless_defaults=True, language_detect=True,
    )
    assert plain.language_detect_counts is None
    assert detected.language_detect_counts == {
        "language_detect:lang:sk-SK": 1, "language_detect:runs_set": 1,
    }
    assert detected.page_outcome == AssemblyInvariantViolation.__name__


def test_process_model_page_language_detect_end_to_end_writes_w_lang(monkeypatch, tmp_path):
    """The full real chain (`assemble` -> `build_strict` -> `promote`, no
    mocking past `sa.page_hypothesis`): a run with a long, unambiguous
    English text and a null gold `/language` ends up with `w:lang="en-US"`
    in the rendered DOCX."""
    import json as jsonlib

    from unflatten.ast.canonicalizer import canonicalize
    from unflatten.eval.builder_chain import sealed_adapter as sa

    en_text = "This document is an example of English text with several words."
    raw = jsonlib.loads((gold.CORPUS / "valid/minimal_paragraph.json").read_text())
    run_node = raw["sections"][0]["children"][0]["children"][0]
    run_node["text"], run_node["language"] = en_text, None
    canonical = canonicalize(raw)
    hypothesis = gold.gold_page(canonical)

    monkeypatch.setattr(sa, "page_hypothesis", lambda page, **kw: hypothesis)
    monkeypatch.setattr(sa, "parser_local_ids_by_model_id", lambda page, **kw: {})
    monkeypatch.setattr(run, "model_profile_for", lambda page: canonical["profile"])
    page = sealed.PageDecodeResult(
        document_bundle_id="bundle_lang", outcome="terminated", accepted_tokens=()
    )
    render_dir = tmp_path / "render"
    render_dir.mkdir()

    off = run.process_model_page(
        page, vocabulary=None, tokenizer=None, headless_defaults=True, render_dir=render_dir,
    )
    assert off.envelope.axes.ast_status == "strict_valid", off.envelope.ast.failure_report
    assert 'w:lang' not in _drawing_xml(render_dir / "bundle_lang.docx")

    on = run.process_model_page(
        page, vocabulary=None, tokenizer=None, headless_defaults=True, language_detect=True,
        render_dir=render_dir,
    )
    assert on.envelope.axes.ast_status == "strict_valid", on.envelope.ast.failure_report
    assert on.language_detect_counts["language_detect:lang:en-US"] == 1
    assert 'w:lang w:val="en-US"' in _drawing_xml(render_dir / "bundle_lang.docx")


# ---------------------------------------------------------------------------
# RFC004-ERRATA-008 (PROPOSED): `page-geometry-from-raster.v0` and
# `runaway-row-repair.v0`, wired the same way as the RFC004-ERRATA-004
# policies above -- default off, counted in their own row field.
# ---------------------------------------------------------------------------


def test_process_model_page_runaway_row_repair_requires_headless_defaults() -> None:
    page = sealed.PageDecodeResult(document_bundle_id="bundle_rr", outcome="terminated")
    with pytest.raises(ValueError, match="runaway-row-repair.v0 requires headless_defaults"):
        run.process_model_page(page, vocabulary=None, tokenizer=None, runaway_row_repair=True)


# ---------------------------------------------------------------------------
# RFC004-ERRATA-011 (PROPOSED, 2026-10-16): image-region-snap.v0,
# run-typography-snap.v0, tab-stops-from-regions.v0, leader-fill.v1 -- default
# off, each counted in its own row field, leader-fill.v1 never with v0.
# ---------------------------------------------------------------------------


def test_process_model_page_leader_fill_v1_refuses_together_with_v0() -> None:
    page = sealed.PageDecodeResult(document_bundle_id="bundle_lf", outcome="terminated")
    with pytest.raises(ValueError, match="leader-fill.v1 is an alternative to leader-fill.v0"):
        run.process_model_page(
            page, vocabulary=None, tokenizer=None, leader_fill=True, leader_fill_v1=True,
        )


def test_process_model_page_errata_011_policies_are_off_by_default_and_counted_when_on() -> None:
    # A page that never reaches assembly: "on" must still read as `{}`, never `None`.
    page = sealed.PageDecodeResult(document_bundle_id="bundle_e11", outcome="decode_failed")
    off = run.process_model_page(page, vocabulary=None, tokenizer=None)
    assert off.image_region_snap_counts is None
    assert off.run_typography_snap_counts is None
    assert off.tab_stops_counts is None
    assert off.leader_fill_v1_counts is None
    on = run.process_model_page(
        page, vocabulary=None, tokenizer=None, image_region_snap=True, run_typography_snap=True,
        tab_stops_from_regions=True, leader_fill_v1=True,
    )
    assert on.image_region_snap_counts == {}
    assert on.run_typography_snap_counts == {}
    assert on.tab_stops_counts == {}
    assert on.leader_fill_v1_counts == {}


def test_process_model_page_runaway_row_repair_counts_in_its_own_field() -> None:
    page = _table_page()
    plain = run.process_model_page(page, vocabulary=None, tokenizer=None, headless_defaults=True)
    with_repair = run.process_model_page(
        page, vocabulary=None, tokenizer=None, headless_defaults=True, runaway_row_repair=True,
    )
    assert plain.runaway_row_repair_counts is None
    # `_table_page` has exactly one row: no "other rows" to compute a modal
    # count from, so the table is refused outright (still counted, not `None`).
    assert with_repair.runaway_row_repair_counts == {"runaway_row_repair:refused_no_modal": 1}
    assert with_repair.policy_counts == plain.policy_counts


def test_process_model_page_page_geometry_from_raster_counts_in_its_own_field() -> None:
    page = _table_page()
    plain = run.process_model_page(page, vocabulary=None, tokenizer=None)
    with_geometry = run.process_model_page(
        page, vocabulary=None, tokenizer=None, page_geometry_from_raster=True,
    )
    assert plain.page_geometry_counts is None
    # No raster_source at all: the policy still runs and counts its refusal.
    assert with_geometry.page_geometry_counts == {"page_geometry:no_verified_raster": 1}


@pytest.mark.parametrize(
    ("flag", "count_field"),
    [
        ("image_region_snap", "image_region_snap_counts"),
        ("run_typography_snap", "run_typography_snap_counts"),
        ("tab_stops_from_regions", "tab_stops_counts"),
        ("leader_fill_v1", "leader_fill_v1_counts"),
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
def test_run_model_arm_accepts_cli_policy_flags_and_preserves_activation(
    flag: str, count_field: str, enabled: bool,
) -> None:
    # The CLI always supplies these flags, including False. The cohort arm must
    # accept them and deliver the same policy activation to every real page.
    page = sealed.PageDecodeResult(document_bundle_id="bundle_cli_e11", outcome="decode_failed")
    artefact = SimpleNamespace(pages=(page,))
    rows = run.run_model_arm(
        artefact, vocabulary=None, tokenizer=None, **{flag: enabled},
    )
    assert len(rows) == 1 and rows[0].page_outcome == "decode_failed"
    assert getattr(rows[0], count_field) == ({} if enabled else None)


# ---------------------------------------------------------------------------
# RFC004-ERRATA-013 (PROPOSED, 2026-12-16): `table-grid-from-geometry.v0` --
# default off, runs FIRST (headless-defaults derives grid_column from its
# spans), counted in its own row field.
# ---------------------------------------------------------------------------


def test_process_model_page_table_grid_from_geometry_requires_headless_defaults() -> None:
    page = sealed.PageDecodeResult(document_bundle_id="bundle_tgg", outcome="terminated")
    with pytest.raises(ValueError, match="table-grid-from-geometry.v0 requires headless_defaults"):
        run.process_model_page(
            page, vocabulary=None, tokenizer=None, table_grid_from_geometry=True
        )


def test_process_model_page_table_grid_from_geometry_counts_in_its_own_field() -> None:
    page = _table_page()
    plain = run.process_model_page(page, vocabulary=None, tokenizer=None, headless_defaults=True)
    on = run.process_model_page(
        page, vocabulary=None, tokenizer=None, headless_defaults=True,
        table_grid_from_geometry=True,
    )
    assert plain.table_grid_geometry_counts is None
    assert on.table_grid_geometry_counts == {"table_grid_from_geometry:tables_regridded": 1}
    assert on.policy_counts == plain.policy_counts


def test_process_model_page_table_grid_from_geometry_is_on_even_without_a_parse() -> None:
    page = sealed.PageDecodeResult(document_bundle_id="bundle_tgg", outcome="decode_failed")
    on = run.process_model_page(
        page, vocabulary=None, tokenizer=None, headless_defaults=True,
        table_grid_from_geometry=True,
    )
    assert on.table_grid_geometry_counts == {}


# ---------------------------------------------------------------------------
# table-reader-replace.v0 (PROPOSED): `table_readings=None` is off and changes
# nothing; a sequence is on and runs after the page hypothesis, before assembly.
# ---------------------------------------------------------------------------

_READER_HTML = (
    "<table><tr><td>A1</td><td>B1</td></tr><tr><td>A2</td><td>B2</td></tr>"
    "<tr><td>A</td><td></td></tr></table>"
)


def _patch_gold_table_chain(monkeypatch) -> dict:
    from unflatten.eval.builder_chain import gold as gold_module

    canonical = gold_module.load("valid/simple_table_2x2.json")
    monkeypatch.setattr(
        run.sa, "page_hypothesis", lambda page, **kw: gold_module.gold_page(canonical)
    )
    monkeypatch.setattr(run.sa, "parser_local_ids_by_model_id", lambda page, **kw: {"d1": "n1"})
    spy: dict = {}
    real_build = run.ab.build_strict

    def build_spy(document, **kwargs):
        spy["document"] = document
        return real_build(document, **kwargs)

    monkeypatch.setattr(run.ab, "build_strict", build_spy)
    return spy


def _terminated_table_gold_page() -> sealed.PageDecodeResult:
    return sealed.PageDecodeResult(document_bundle_id="bundle_trr", outcome="terminated")


def _first_table_rows(document) -> int:
    def walk(node):
        yield node
        for child in node.children:
            yield from walk(child)

    for section in document.sections:
        for node in walk(section):
            if node.node_type == "table":
                return sum(1 for child in node.children if child.node_type == "row")
    raise AssertionError("no table in the assembled document")


def _reader_reading():
    from unflatten.table_reader import TableReading
    from unflatten.table_reader.crop import TableCrop

    crop = TableCrop("d1", (0, 0, 100, 100), "moe", ())
    return TableReading("d1", crop, _READER_HTML, False, None)


def test_process_model_page_table_readings_none_is_byte_identical(monkeypatch) -> None:
    _patch_gold_table_chain(monkeypatch)
    page = _terminated_table_gold_page()
    plain = run.process_model_page(page, vocabulary=None, tokenizer=None)
    off = run.process_model_page(page, vocabulary=None, tokenizer=None, table_readings=None)
    assert plain.table_reader_counts is None and off.table_reader_counts is None
    assert off.envelope.ast.ast_hash == plain.envelope.ast.ast_hash


def test_process_model_page_applies_reader_before_assembly(monkeypatch) -> None:
    spy = _patch_gold_table_chain(monkeypatch)
    page = _terminated_table_gold_page()
    on = run.process_model_page(
        page, vocabulary=None, tokenizer=None, table_readings=[_reader_reading()]
    )
    assert on.table_reader_counts["table_reader:replaced"] == 1
    assert _first_table_rows(spy["document"]) == 3
    assert on.envelope.axes.ast_status == "strict_valid"


def test_process_model_page_empty_table_readings_is_on_with_empty_counts(monkeypatch) -> None:
    _patch_gold_table_chain(monkeypatch)
    row = run.process_model_page(
        _terminated_table_gold_page(), vocabulary=None, tokenizer=None, table_readings=[]
    )
    assert row.table_reader_counts == {}


def test_process_model_page_table_readings_on_even_without_a_parse() -> None:
    page = sealed.PageDecodeResult(document_bundle_id="bundle_trr", outcome="decode_failed")
    row = run.process_model_page(page, vocabulary=None, tokenizer=None, table_readings=[])
    assert row.table_reader_counts == {}


def test_run_model_arm_reads_each_page_with_the_reader_and_its_raster() -> None:
    class _Source:
        def require_decoded_input_provenance(self, expected):
            pass

        def read(self, bundle, index):
            return b"png-" + bundle.encode()

    class _Reader:
        def __init__(self):
            self.calls = []

        def read_page(self, page, png):
            self.calls.append((page.document_bundle_id, png))
            return ()

    pages = tuple(
        sealed.PageDecodeResult(document_bundle_id=b, outcome="decode_failed") for b in ("a", "b")
    )
    reader = _Reader()
    rows = run.run_model_arm(
        SimpleNamespace(pages=pages, eval_cache_identity={"dataset_release_root_hash": "x"}),
        vocabulary=None, tokenizer=None,
        raster_source=_Source(), table_reader=reader,
    )
    assert reader.calls == [("a", b"png-a"), ("b", b"png-b")]
    assert [r.table_reader_counts for r in rows] == [{}, {}]
    assert run.run_model_arm(
        SimpleNamespace(pages=pages), vocabulary=None, tokenizer=None
    )[0].table_reader_counts is None


# ---------------------------------------------------------------------------
# table-reader-replace.v0 with a raster and region predictions inside the table: the
# rows, cells, paragraphs and runs the policy replaced lose their owner, so the
# chain drops exactly their region predictions (counted), nothing else.
# ---------------------------------------------------------------------------

_TABLE_REGION_IDS = {  # decoder id -> (parser id, node type) of the gold 2 x 2 table
    "d1": ("n1", "table"), "d2": ("n2", "row"), "d3": ("n3", "cell"),
    "d4": ("n4", "paragraph"), "d5": ("n5", "run"),
}


def _table_region(local_id: str, node_type: str) -> dict:
    return {
        "local_node_id": local_id, "node_type": node_type, "alignment_status": "region",
        "regions": [{"page_ordinal": 0, "bbox_ppm": [100_000, 100_000, 900_000, 900_000],
                     "continuation": "complete", "confidence_ppm": 900_000}],
        "confidence_ppm": 900_000,
    }


def _table_region_page(extra: tuple[tuple[str, str, str], ...] = ()) -> sealed.PageDecodeResult:
    """A terminated page with a region prediction for the table and for a row, cell,
    paragraph and run inside it; `extra` = (decoder id, parser id, node type) more regions."""
    specs = [(d, t) for d, (_, t) in _TABLE_REGION_IDS.items()] + [(d, t) for d, _, t in extra]
    page = sealed.page_from_dict({
        "document_bundle_id": "bundle_image", "outcome": "terminated",
        "region_predictions": [_table_region(d, t) for d, t in specs],
    })
    return replace(
        page,
        node_states=tuple(
            sealed.NodeStateProjection(d, "opened_node", t, None, i)
            for i, (d, t) in enumerate(specs)
        ),
    )


def _patch_gold_table_chain_with_regions(monkeypatch, extra=()) -> dict:
    spy = _patch_gold_table_chain(monkeypatch)
    ids = {d: p for d, (p, _) in _TABLE_REGION_IDS.items()}
    ids.update({d: p for d, p, _ in extra})
    monkeypatch.setattr(run.sa, "parser_local_ids_by_model_id", lambda page, **kw: ids)
    return spy


def test_process_model_page_replaced_table_with_inner_regions_builds_and_drops_them(
    monkeypatch,
) -> None:
    spy = _patch_gold_table_chain_with_regions(monkeypatch)
    row = run.process_model_page(
        _table_region_page(), vocabulary=None, tokenizer=None,
        raster_source=_RasterSource(_inked_png()), table_readings=[_reader_reading()],
    )
    assert row.table_reader_counts["table_reader:replaced"] == 1
    assert row.table_reader_counts["table_reader:regions_dropped"] == 4  # row, cell, paragraph, run
    assert row.envelope.axes.ast_status == "strict_valid"
    assert _first_table_rows(spy["document"]) == 3


def test_process_model_page_refused_table_keeps_its_inner_regions(monkeypatch) -> None:
    _patch_gold_table_chain_with_regions(monkeypatch)
    refused = dataclasses.replace(_reader_reading(), error="OutOfMemoryError")
    row = run.process_model_page(
        _table_region_page(), vocabulary=None, tokenizer=None,
        raster_source=_RasterSource(_inked_png()), table_readings=[refused],
    )
    assert row.table_reader_counts == {"table_reader:refused_read_error": 1}
    assert row.envelope.axes.ast_status == "strict_valid"


def test_process_model_page_ownerless_region_the_policy_did_not_remove_still_raises(
    monkeypatch,
) -> None:
    extra = (("d9", "n99", "paragraph"),)  # a parser id no assembled node owns
    _patch_gold_table_chain_with_regions(monkeypatch, extra)
    with pytest.raises(ValueError, match="has no assembled source owner"):
        run.process_model_page(
            _table_region_page(extra), vocabulary=None, tokenizer=None,
            raster_source=_RasterSource(_inked_png()), table_readings=[_reader_reading()],
        )


# ---------------------------------------------------------------------------
# layout-expert-merge.v0 in the single-page chain (RFC004-ERRATA-016 E2): `layout_expert=None`
# is off and changes nothing; a `MergeInput` runs after `table-reader-replace.v0` and before
# `assemble`, and its removed nodes lose their region predictions BEFORE `_recover_resources`.
# The page tree and the parser ids are patched in (no tokenizer); everything from the merge
# on is the real chain. Fixtures are the pages of `test_layout_expert_merge`.
# ---------------------------------------------------------------------------

from tests.eval.builder_chain import test_layout_expert_merge as tl  # noqa: E402
from unflatten.eval.builder_chain import layout_expert_merge as lem  # noqa: E402

_LE_BUNDLE = "bundle_image"  # `_RasterSource` serves only this bundle
#: `ast_hash` of the four-paragraph page through the chain at HEAD 8f7b124b, before this change.
_LE_OFF_AST_HASH = "sha256:2b0f2511df41146edf74c7d5b6425addbee63786d7ddb82df64153e6534169d7"


def _le_page(hypothesis, boxes) -> tuple[sealed.PageDecodeResult, dict[str, str]]:
    """A terminated sealed page with one node state per tree node and one region prediction per
    id in `boxes` (parser id -> ppm box); the decoder id of node `nX` is `dnX`."""
    types = {n.local_id: n.node_type for s in hypothesis.sections for n in tl._walk(s)}
    ids = {f"d{p}": p for p in types}
    regions = [
        {
            "local_node_id": f"d{p}", "node_type": types[p], "alignment_status": "region",
            "regions": [{"page_ordinal": 0, "bbox_ppm": list(box), "continuation": "complete",
                         "confidence_ppm": 900_000}],
            "confidence_ppm": 900_000,
        }
        for p, box in boxes.items()
    ]
    page = sealed.page_from_dict({
        "document_bundle_id": _LE_BUNDLE, "outcome": "terminated", "region_predictions": regions,
    })
    page = replace(
        page,
        node_states=tuple(
            sealed.NodeStateProjection(f"d{p}", "opened_node", t, None, i)
            for i, (p, t) in enumerate(types.items())
        ),
    )
    return page, ids


def _le_chain(monkeypatch, hypothesis, boxes, *, raster, render_dir=None, **kwargs):
    """`process_model_page` over `hypothesis`; returns (row, recovered resources, document)."""
    page, ids = _le_page(hypothesis, boxes)
    monkeypatch.setattr(run.sa, "page_hypothesis", lambda page, **kw: hypothesis)
    monkeypatch.setattr(run.sa, "parser_local_ids_by_model_id", lambda page, **kw: ids)
    seen: dict = {}
    real_build = run.ab.build_strict

    def build_spy(document, **kw):
        seen["document"], seen["recovered"] = document, kw.get("recovered")
        return real_build(document, **kw)

    monkeypatch.setattr(run.ab, "build_strict", build_spy)
    row = run.process_model_page(
        page, vocabulary=None, tokenizer=None, raster_source=_RasterSource(raster),
        render_dir=render_dir, **kwargs,
    )
    return row, seen.get("recovered"), seen.get("document")


def _le_runs(page, boxes):
    """`BOXES` of the four paragraphs, plus the same box on each paragraph's run (n2, n4, ...)."""
    out = dict(boxes)
    for paragraph in [n for n in tl._body(page) if n.node_type == "paragraph"]:
        if paragraph.local_id in boxes:
            out[paragraph.children[0].local_id] = boxes[paragraph.local_id]
    return out


_LE_PAGE_BOXES = _le_runs(tl.PAGE, tl.BOXES)


def _le_off_row(monkeypatch, **kwargs):
    return _le_chain(monkeypatch, tl.PAGE, _LE_PAGE_BOXES, raster=tl.PNG_300DPI, **kwargs)[0]


def test_layout_expert_off_leaves_the_row_exactly_as_before(monkeypatch) -> None:
    default = _le_off_row(monkeypatch)
    explicit = _le_off_row(monkeypatch, layout_expert=None)
    assert default == explicit
    assert default.layout_expert_counts is None
    # the value before the change (HEAD 8f7b124b), pinned as literals
    assert default.page_outcome == "terminated" and default.profile == "word-core-v0"
    assert default.envelope.ast.ast_hash == _LE_OFF_AST_HASH
    assert {f.name: getattr(default, f.name) for f in dataclasses.fields(run.ChainRow)
            if f.name.endswith("_counts") and f.name != "layout_expert_counts"} == {
        f.name: None for f in dataclasses.fields(run.ChainRow)
        if f.name.endswith("_counts") and f.name != "layout_expert_counts"
    }


def test_layout_expert_on_without_boxes_reports_empty_counts_and_the_same_ast_hash(
    monkeypatch,
) -> None:
    off = _le_off_row(monkeypatch)
    on = _le_off_row(monkeypatch, layout_expert=tl._merge([], boxes=()))
    assert on.layout_expert_counts == {}
    assert on.envelope.ast.ast_hash == off.envelope.ast.ast_hash == _LE_OFF_AST_HASH


def test_layout_expert_on_even_without_a_parse_reports_empty_counts() -> None:
    page = sealed.PageDecodeResult(document_bundle_id="bundle_le", outcome="decode_failed")
    row = run.process_model_page(
        page, vocabulary=None, tokenizer=None, layout_expert=tl._merge([], boxes=()),
    )
    assert row.layout_expert_counts == {}


def test_new_table_page_builds_because_the_replaced_paragraph_regions_are_dropped(
    monkeypatch,
) -> None:  # Review Focus 1: the same defect once dropped 23 of 29 G2 pages
    row, _, _ = _le_chain(
        monkeypatch, tl.PAGE, _LE_PAGE_BOXES, raster=tl.PNG_300DPI,
        layout_expert=tl._merge([tl._reading()]),
    )
    assert row.page_outcome == "terminated", row
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert row.layout_expert_counts["layout_expert:table_new_inserted"] == 1
    # n3 and n5 (paragraphs) and their runs n4 and n6 left the tree
    assert row.layout_expert_counts["layout_expert:regions_dropped"] == 4
    assert list(row.layout_expert_counts) == sorted(row.layout_expert_counts)


def _image_page_chain(monkeypatch, expert_box, *, moe_box=tl.MOE_IMG_BOX, ink=None, **kwargs):
    raster = tl._raster(*(ink or (moe_box,)))
    return _le_chain(
        monkeypatch, tl.PAGE_IMG, {tl.IMG: moe_box}, raster=raster,
        layout_expert=tl._merge([], boxes=(), pictures=(expert_box,)), **kwargs,
    )


def test_replaced_image_region_is_what_recovery_cuts(monkeypatch) -> None:
    row, recovered, _ = _image_page_chain(monkeypatch, tl.JUST_BELOW_HALF)
    assert row.layout_expert_counts == {"layout_expert:picture_region_replaced": 1}
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    (resource,) = recovered.values()
    assert (resource.pixel_width, resource.pixel_height) == (800, 147)  # the expert's box
    _, kept, _ = _image_page_chain(monkeypatch, tl.HALF)  # agrees: the MoE box stays
    (resource,) = kept.values()
    assert (resource.pixel_width, resource.pixel_height) == (800, 300)


def test_replaced_image_region_is_applied_after_image_region_snap(monkeypatch) -> None:
    ink = (250_000, 250_000, 750_000, 450_000)  # what the snap would tighten the MoE box onto
    wide = (250_000, 250_000, 750_000, 700_000)  # the expert: IoU 0.44 with the snapped box
    row, recovered, _ = _image_page_chain(
        monkeypatch, wide, moe_box=(100_000, 100_000, 900_000, 900_000), ink=(ink,),
        image_region_snap=True,
    )
    assert row.image_region_snap_counts and row.layout_expert_counts == {
        "layout_expert:picture_region_replaced": 1,
    }
    (resource,) = recovered.values()
    assert (resource.pixel_width, resource.pixel_height) == (1000, 1350)  # not the snapped 600


def test_new_picture_reaches_the_word_document_as_a_resource(monkeypatch, tmp_path) -> None:
    import zipfile

    render_dir = tmp_path / "render"
    render_dir.mkdir()
    row, recovered, _ = _le_chain(
        monkeypatch, tl.PAGE, _LE_PAGE_BOXES, raster=tl._raster(tl.NEW_PICTURE),
        render_dir=render_dir, layout_expert=tl._merge([], boxes=(), pictures=(tl.NEW_PICTURE,)),
    )
    assert row.layout_expert_counts == {"layout_expert:picture_new_inserted": 1}
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    # the paragraph and run predictions are in `recovered` too (unresolved); the picture is the
    # one resolved resource
    ((assembled_id, resource),) = [
        (k, v) for k, v in recovered.items() if v.status == "resolved"
    ]
    assert resource.slot == assembled_id and (resource.pixel_width, resource.pixel_height) == (
        1000, 600,
    )
    with zipfile.ZipFile(render_dir / f"{_LE_BUNDLE}.docx") as z:
        assert [n for n in z.namelist() if n.startswith("word/media/")]
        assert z.read("word/document.xml").count(b"<w:drawing") == 1


def test_own_policy_images_keys_by_the_assembled_owner_and_a_missing_owner_raises() -> None:
    resource = rb.RecoveredResource.unresolved("le.i0", "X")
    found = run._own_policy_images(_image_document(), {"p_image": resource}, ordinal=0)
    assert list(found) == ["a_image"] and found["a_image"].slot == "a_image"
    with pytest.raises(ValueError, match="no assembled source owner"):
        run._own_policy_images(_image_document(), {"le.i0": resource}, ordinal=0)
    with pytest.raises(ValueError, match="no assembled source owner"):
        run._own_policy_images(_image_document(), {"p_image": resource}, ordinal=1)


def test_expert_error_is_counted_so_it_never_passes_for_found_nothing(monkeypatch) -> None:
    errored = _le_off_row(monkeypatch, layout_expert=tl._merge([], boxes=(), error="OOM"))
    assert errored.layout_expert_counts == {"layout_expert:expert_error": 1}
    assert errored.envelope.ast.ast_hash == _LE_OFF_AST_HASH  # and the page is untouched
    found_nothing = _le_off_row(monkeypatch, layout_expert=tl._merge([], boxes=()))
    assert found_nothing.layout_expert_counts == {} != errored.layout_expert_counts


_TABLE_HTML = "<table><tr><td>A1</td><td>B1</td></tr><tr><td>A2</td><td>B2</td></tr></table>"
_TABLE_ROW_BOX = (200_000, 400_000, 800_000, 600_000)
_PICTURE_IN_TABLE = (300_000, 450_000, 500_000, 550_000)  # centre in the table's row


def _table_page_chain(monkeypatch, *, assigned=0, **kwargs):
    """The 2 x 2 table page (`n1`) read by the table reader with an expert crop (source
    "expert"); the table has regions only on its row and a paragraph (no table region), all of
    which `table-reader-replace.v0` removes."""
    from unflatten.table_reader import TableReading
    from unflatten.table_reader.crop import TableCrop

    _, page = tl._page_with_a_table()
    boxes = {"n2": _TABLE_ROW_BOX, "n4": _TABLE_ROW_BOX}
    reading = TableReading("dn1", TableCrop("dn1", (0, 0, 100, 100), "expert", ()), _TABLE_HTML,
                           False, None)
    return _le_chain(
        monkeypatch, page, boxes, raster=tl._raster(_PICTURE_IN_TABLE),
        table_readings=[reading], **kwargs,
    )


def test_picture_in_a_table_replaced_by_the_table_reader_is_refused_in_table(monkeypatch) -> None:
    merge = tl._merge([], boxes=(tl.CROP,), pictures=(_PICTURE_IN_TABLE,))
    row, recovered, _ = _table_page_chain(monkeypatch, layout_expert=merge)
    assert row.table_reader_counts["table_reader:replaced"] == 1
    assert row.layout_expert_counts["layout_expert:picture_refused_in_table"] == 1
    assert "layout_expert:picture_new_inserted" not in row.layout_expert_counts
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report


def test_tables_assigned_is_the_number_of_readings_cut_from_an_expert_box(monkeypatch) -> None:
    merge = tl._merge([], boxes=(tl.CROP,), assigned=0)  # the caller's 0 is not believed
    row, _, _ = _table_page_chain(monkeypatch, layout_expert=merge)
    assert "layout_expert:table_skipped_overlap" not in row.layout_expert_counts
    assert row.layout_expert_counts["layout_expert:table_crop_from_expert"] == 1
    assert row.layout_expert_counts["layout_expert:tables_seen"] == 1


def test_layout_expert_without_expert_crops_counts_no_table_crop_from_expert(monkeypatch) -> None:
    row = _le_off_row(monkeypatch, layout_expert=tl._merge([], boxes=()))
    assert "layout_expert:table_crop_from_expert" not in row.layout_expert_counts


def test_merge_input_for_the_service_asks_the_story_guard_for_the_classes(monkeypatch) -> None:
    new = tl._reading()
    moe = dataclasses.replace(tl._reading(k=1), local_node_id="dn1")
    moe = dataclasses.replace(moe, crop=dataclasses.replace(moe.crop, source="expert"))
    kept = dataclasses.replace(tl._reading(k=2), local_node_id="dn9")
    kept = dataclasses.replace(kept, crop=dataclasses.replace(kept.crop, source="moe"))
    expert = tl._expert(tl.CROP)
    monkeypatch.setattr(lem, "STORY_RULE_STATUS", "PROPOSED")
    merge, readings = run.merge_input_for_service(expert, [new, moe, kept])
    assert merge.story_classes == () and merge.tables_assigned == 1
    assert merge.new_table_readings == (new,) and readings == (moe, kept)
    monkeypatch.setattr(lem, "STORY_RULE_STATUS", "RATIFIED")
    # shipped list is empty: pin a non-empty one, so "returns STORY_CLASSES" != "always ()"
    monkeypatch.setattr(lem, "STORY_CLASSES", ("page_footer",))
    merge, _ = run.merge_input_for_service(expert, [])
    assert merge.story_classes == ("page_footer",)
    # a measurement names its classes through a separate argument, never through the status
    monkeypatch.setattr(lem, "STORY_RULE_STATUS", "PROPOSED")
    merge, _ = run.merge_input_for_service(expert, [], story_classes_override=("page_footer",))
    assert merge.story_classes == ("page_footer",)


def test_story_made_by_the_merge_lifts_the_page_to_the_visual_profile(monkeypatch) -> None:
    """The page emitted no header or footer, so its profile was `word-core-v0`; a footer the merge
    makes is a `word-visual-v1` feature, and the strict build refuses it under the core one."""
    merge = tl._merge([], boxes=(), footers=[tl.FOOTER_BOX], story_classes=("page_footer",))
    row, _, document = _le_chain(
        monkeypatch, tl.S_PAGE, tl.STORY_BOXES, raster=tl.PNG_300DPI, layout_expert=merge
    )
    assert row.layout_expert_counts["layout_expert:story_created_footer"] == 1
    assert row.profile == "word-visual-v1"
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert [s.node.node_type for s in document.stories] == ["footer"]


def test_merge_input_for_the_service_reads_a_cut_failure_from_the_marker_reading() -> None:
    from unflatten.layout_expert import CROPS_FAILED_ID
    from unflatten.table_reader import TableReading

    moe = TableReading("dn1", None, None, False, "ValueError")
    marker = TableReading(CROPS_FAILED_ID, None, None, False, "ValueError")
    merge, rest = run.merge_input_for_service(tl._expert(tl.CROP), [moe, marker])
    assert merge.table_crops_failed is True
    assert rest == (moe,)  # the marker never reaches table-reader-replace.v0
    merge, rest = run.merge_input_for_service(tl._expert(tl.CROP), [moe])
    assert merge.table_crops_failed is False and rest == (moe,)


# --- an exception in the merge never costs the page (RFC004-ERRATA-016 E2 rule 4) ----------


def _boom(*args, **kwargs):
    raise RuntimeError("the merge broke")


def test_exception_in_the_merge_gives_the_tree_without_the_expert_and_counts_merge_error(
    monkeypatch,
) -> None:
    monkeypatch.setattr(lem, "apply", _boom)
    row = _le_off_row(monkeypatch, layout_expert=tl._merge([tl._reading()]))
    assert row.page_outcome == "terminated", row
    assert row.layout_expert_counts == {"layout_expert:merge_error": 1}
    assert row.envelope.ast.ast_hash == _LE_OFF_AST_HASH  # the tree without any expert box


def test_new_image_without_an_owner_builds_the_page_again_without_the_expert(monkeypatch) -> None:
    real = run._assembled_source_owners
    monkeypatch.setattr(
        run, "_assembled_source_owners",
        lambda document: {k: v for k, v in real(document).items() if k[1] != "le.i0"},
    )
    row, _, _ = _le_chain(
        monkeypatch, tl.PAGE, _LE_PAGE_BOXES, raster=tl._raster(tl.NEW_PICTURE),
        layout_expert=tl._merge([], boxes=(), pictures=(tl.NEW_PICTURE,)),
    )
    assert row.page_outcome == "terminated", row
    assert row.layout_expert_counts == {"layout_expert:merge_error": 1}
    assert row.envelope.ast.ast_hash == _LE_OFF_AST_HASH


# oversized-story-to-body.v0 in the single-page chain (RFC004-ERRATA-021, RATIFIED): off by
# default; on it runs after `layout-expert-merge.v0` and before assembly, and a build with a
# moved block that is not strictly built falls back to the off row. Invented words only.

from tests.eval.builder_chain import story_pages as sp  # noqa: E402

_OSB = "oversized_story:"


def _oversized_page():
    """A page whose header holds two of its three paragraphs."""
    return sp.edge_page(
        0, header=[("Amber lantern.", 20_000), ("Birch ledger.", 70_000)],
        body=[("Delta orchard.", 400_000)],
    )


def _osb_chain(monkeypatch, page=None, raster=tl.PNG_300DPI, **kwargs):
    """(row, the hypothesis that reached the assembler or `None`)."""
    hypothesis, boxes = page or _oversized_page()
    seen: list = []
    real = run.assemble

    def spy(hypotheses, *args, **kw):
        seen.append(hypotheses[0])
        return real(hypotheses, *args, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(run, "assemble", spy)
        row = _le_chain(patch, hypothesis, boxes, raster=raster, **kwargs)[0]
    return row, seen[-1] if seen else None


def _story_nodes(hypothesis) -> list[str]:
    return [
        c.node_type for s in hypothesis.sections for c in s.children
        if c.node_type in ("header", "footer")
    ]


def _without_osb_counts(row):
    return replace(row, oversized_story_counts=None)


def test_process_model_page_oversized_off_runs_nothing_new_and_counts_are_none(
    monkeypatch,
) -> None:
    sp.tokens_per_run(monkeypatch, 200)
    called: list[str] = []
    for owner, name in (
        (run.osb, "apply"), (run.sfr, "apply"), (run.sb, "run_token_counts"),
        (run.sb, "PageRaster"), (run, "_story_source"),
    ):
        monkeypatch.setattr(owner, name, lambda *a, _n=name, **k: called.append(_n))
    default, assembled = _osb_chain(monkeypatch)
    explicit, _ = _osb_chain(monkeypatch, oversized_story_to_body=False)

    assert called == []
    assert default == explicit
    assert default.oversized_story_counts is None and default.story_repetition_counts is None
    assert _story_nodes(assembled) == ["header"]


def test_process_model_page_oversized_header_builds_with_the_text_in_the_body(
    monkeypatch,
) -> None:
    sp.tokens_per_run(monkeypatch, 200)
    off, _ = _osb_chain(monkeypatch)
    on, assembled = _osb_chain(monkeypatch, oversized_story_to_body=True)

    assert on.envelope.axes.ast_status == "strict_valid", on.envelope.ast.failure_report
    assert _story_nodes(assembled) == []
    assert [
        r.text for s in assembled.sections for p in s.children for r in p.children
    ] == ["Amber lantern.", "Birch ledger.", "Delta orchard."]
    assert on.oversized_story_counts[_OSB + "moved_header"] == 1
    assert on.oversized_story_counts[_OSB + "blocks_moved_header"] == 2
    assert not any("fallback" in k or "rule_error" in k for k in on.oversized_story_counts)
    assert on.story_repetition_counts is None
    assert on.envelope.ast.ast_hash != off.envelope.ast.ast_hash


@pytest.mark.parametrize(("tokens", "outcome"), [(130, "kept_small"), (131, "moved")])
def test_process_model_page_oversized_token_threshold_decides_the_header(
    monkeypatch, tokens, outcome
) -> None:
    sp.tokens_per_run(monkeypatch, tokens)
    page = sp.edge_page(
        0, header=[("Amber lantern.", 20_000)], body=[("Delta orchard.", 400_000)]
    )
    row, assembled = _osb_chain(monkeypatch, page, oversized_story_to_body=True)

    assert row.oversized_story_counts[f"{_OSB}{outcome}_header"] == 1
    assert _story_nodes(assembled) == (["header"] if outcome == "kept_small" else [])


@pytest.mark.parametrize(
    ("inject", "name"),
    [
        (lambda m: sp.fail_builds(m, calls_to_fail={1}), "fallback_strict_failed"),
        (sp.assembly_violation_once, "fallback_assembly_invariant"),
    ],
)
def test_process_model_page_oversized_failed_build_gives_the_off_row_and_counts_it(
    monkeypatch, inject, name
) -> None:
    sp.tokens_per_run(monkeypatch, 200)
    off, _ = _osb_chain(monkeypatch)
    builds: list[int] = []
    real = run._process_model_page

    def spy(page, **chain):
        builds.append(1)
        return real(page, **chain)

    monkeypatch.setattr(run, "_process_model_page", spy)
    injected = inject(monkeypatch)
    on, _ = _osb_chain(monkeypatch, oversized_story_to_body=True)

    assert len(builds) == 2 and injected  # the injection fired
    assert _without_osb_counts(on) == off
    assert on.oversized_story_counts[_OSB + "moved_header"] == 1
    assert on.oversized_story_counts[_OSB + name] == 1
    assert [k for k in on.oversized_story_counts if "fallback" in k] == [_OSB + name]


def test_process_model_page_oversized_failed_build_without_a_move_is_not_rebuilt(
    monkeypatch,
) -> None:
    sp.tokens_per_run(monkeypatch, 5)
    builds = sp.fail_builds(monkeypatch, calls_to_fail={1, 2})
    row, _ = _osb_chain(monkeypatch, oversized_story_to_body=True)

    assert len(builds) == 1
    assert row.envelope.axes.ast_status == "failed"
    assert row.oversized_story_counts == {_OSB + "kept_small_header": 1}


def test_process_model_page_oversized_on_without_a_parse_reports_empty_counts() -> None:
    page = sealed.PageDecodeResult(document_bundle_id="bundle_le", outcome="decode_failed")
    row = run.process_model_page(
        page, vocabulary=None, tokenizer=None, oversized_story_to_body=True
    )
    assert row.oversized_story_counts == {} and row.story_repetition_counts is None


def test_process_model_page_oversized_on_with_an_invalid_stream_reports_empty_counts(
    monkeypatch,
) -> None:
    def invalid(page, **kw):
        raise PageStreamInvalid("tree", "invented")

    monkeypatch.setattr(run.sa, "page_hypothesis", invalid)
    page = sealed.page_from_dict({"document_bundle_id": "bundle_le", "outcome": "terminated"})
    row = run.process_model_page(
        page, vocabulary=None, tokenizer=None, oversized_story_to_body=True
    )
    assert row.page_outcome == "PageStreamInvalid"
    assert row.oversized_story_counts == {}


@pytest.mark.parametrize("broken", ["rule", "source"])
def test_process_model_page_oversized_error_leaves_the_page_and_counts_rule_error(
    monkeypatch, caplog, broken
) -> None:
    sp.tokens_per_run(monkeypatch, 200)
    off, _ = _osb_chain(monkeypatch)

    def boom(*args, **kwargs):
        raise RuntimeError("Amber lantern.")

    if broken == "rule":
        monkeypatch.setattr(run.osb, "apply", boom)
    else:
        monkeypatch.setattr(run.sb, "run_token_counts", boom)
    on, assembled = _osb_chain(monkeypatch, oversized_story_to_body=True)

    assert on.oversized_story_counts == {_OSB + "rule_error": 1}
    assert _without_osb_counts(on) == off
    assert _story_nodes(assembled) == ["header"]
    assert "RuntimeError" in caplog.text and "Amber" not in caplog.text


def test_process_model_page_oversized_source_reads_the_expert_picture_and_the_raster(
    monkeypatch,
) -> None:
    sp.tokens_per_run(monkeypatch, 5)
    seen: list = []
    real = run.osb.apply

    def spy(hypotheses, sources, **kw):
        seen.extend(sources)
        return real(hypotheses, sources, **kw)

    monkeypatch.setattr(run.osb, "apply", spy)
    row, _, _ = _le_chain(
        monkeypatch, tl.PAGE, _LE_PAGE_BOXES, raster=tl._raster(tl.NEW_PICTURE),
        layout_expert=tl._merge([], boxes=(), pictures=(tl.NEW_PICTURE,)),
        oversized_story_to_body=True,
    )

    assert row.page_outcome == "terminated", row
    [source] = seen
    assert source.boxes["le.i0"] == tl.NEW_PICTURE
    assert source.raster is not None


@pytest.mark.parametrize("side", ["header", "footer"])
def test_process_model_page_oversized_drops_the_region_of_the_emptied_story_and_builds(
    monkeypatch, side
) -> None:
    """The model's header or footer node has a region of its own; the rule removes that node."""
    sp.tokens_per_run(monkeypatch, 200)
    if side == "header":  # with a picture, whose moved node must keep its region
        page = sp.edge_page(
            0, header=[("Amber lantern.", 70_000)], header_image_top=20_000,
            body=[("Delta orchard.", 400_000)],
        )
        texts = ["See figure: ", "Amber lantern.", "Delta orchard."]
    else:
        page = sp.edge_page(
            0, footer=[("Amber lantern.", 920_000)], body=[("Delta orchard.", 400_000)]
        )
        texts = ["Delta orchard.", "Amber lantern."]
    hypothesis, boxes = page
    [root] = [c for s in hypothesis.sections for c in s.children if c.node_type == side]
    assert root.local_id in boxes
    seen: list = []
    real = run.assemble

    def spy(hypotheses, *args, **kw):
        seen.append(hypotheses[0])
        return real(hypotheses, *args, **kw)

    monkeypatch.setattr(run, "assemble", spy)
    row, recovered, document = _le_chain(
        monkeypatch, hypothesis, boxes, raster=tl._raster(sp.box(20_000)),
        oversized_story_to_body=True,
    )

    assert row.page_outcome == "terminated", row
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert _story_nodes(seen[0]) == [] and document.stories == ()
    assert [
        r.text for s in seen[0].sections for p in s.children for r in p.children
        if r.node_type == "run"
    ] == texts
    if side == "header":
        [picture] = [r for r in recovered.values() if r.status == "resolved"]
        assert picture.data
    assert row.oversized_story_counts[_OSB + "regions_dropped"] == 1  # moved nodes keep theirs
    assert list(row.oversized_story_counts) == sorted(row.oversized_story_counts)


def test_process_model_page_oversized_fallback_with_the_expert_dropped_in_both_passes(
    monkeypatch,
) -> None:
    """The expert picture has no owner in either pass, and the pass with the rule does not
    build: four builds, and the row is the off row except for the rule's counts."""
    sp.tokens_per_run(monkeypatch, 200)
    real_owners = run._assembled_source_owners
    monkeypatch.setattr(
        run, "_assembled_source_owners",
        lambda document: {k: v for k, v in real_owners(document).items() if k[1] != "le.i0"},
    )
    merge = tl._merge([], boxes=(), pictures=(tl.NEW_PICTURE,))
    raster = tl._raster(tl.NEW_PICTURE)  # inked, so the expert inserts the picture
    off, _ = _osb_chain(monkeypatch, raster=raster, layout_expert=merge)
    builds: list[tuple[bool, bool]] = []  # (expert on, rule on)
    real = run._process_model_page

    def spy(page, **chain):
        builds.append(
            (chain["layout_expert"] is not None, bool(chain.get("oversized_story_to_body")))
        )
        return real(page, **chain)

    monkeypatch.setattr(run, "_process_model_page", spy)
    failed = sp.fail_builds(monkeypatch, calls_to_fail={1})
    on, _ = _osb_chain(
        monkeypatch, raster=raster, layout_expert=merge, oversized_story_to_body=True
    )

    assert builds == [(True, True), (False, True), (True, False), (False, False)]
    assert len(failed) == 2  # the builds with the expert stop before the builder
    assert off.layout_expert_counts == {"layout_expert:merge_error": 1}
    assert _without_osb_counts(on) == off
    assert on.oversized_story_counts[_OSB + "moved_header"] == 1
    assert on.oversized_story_counts[_OSB + "fallback_strict_failed"] == 1


def test_process_model_page_oversized_value_error_gives_the_off_row_and_counts_rule_error(
    monkeypatch, caplog
) -> None:
    sp.tokens_per_run(monkeypatch, 200)
    off, _ = _osb_chain(monkeypatch)
    calls = sp.raise_value_error_on_build(monkeypatch, calls_to_fail={1})
    on, assembled = _osb_chain(monkeypatch, oversized_story_to_body=True)

    assert len(calls) == 2
    assert _without_osb_counts(on) == off
    assert on.oversized_story_counts == {_OSB + "rule_error": 1}
    assert _story_nodes(assembled) == ["header"]
    assert "ValueError" in caplog.text and "Amber" not in caplog.text


def test_process_model_page_value_error_with_the_rule_off_is_not_caught(monkeypatch) -> None:
    calls = sp.raise_value_error_on_build(monkeypatch, calls_to_fail={1})
    with pytest.raises(ValueError, match="Amber lantern 1"):
        _osb_chain(monkeypatch)
    assert len(calls) == 1


def test_process_model_page_oversized_value_error_in_both_passes_goes_out(monkeypatch) -> None:
    sp.tokens_per_run(monkeypatch, 200)
    calls = sp.raise_value_error_on_build(monkeypatch, calls_to_fail={1, 2})
    with pytest.raises(ValueError, match="Amber lantern 2") as raised:
        _osb_chain(monkeypatch, oversized_story_to_body=True)
    assert len(calls) == 2
    assert raised.value.__context__ is None  # as without the rule


def test_process_model_page_oversized_drops_only_story_regions_so_a_lost_paragraph_raises(
    monkeypatch, caplog
) -> None:
    """A rule that lost a paragraph by a bug: its region keeps no owner, the pass with the rule
    fails and the page comes back without it."""
    sp.tokens_per_run(monkeypatch, 200)
    page = sp.edge_page(
        0, header=[("Amber lantern.", 20_000), ("Birch ledger.", 70_000)],
        body=[("Delta orchard.", 400_000), ("Quiet harbour.", 470_000)],
    )
    hypothesis, _ = page
    [header] = [c for s in hypothesis.sections for c in s.children if c.node_type == "header"]
    off, _ = _osb_chain(monkeypatch, page)
    real_apply = run.osb.apply

    def lossy(hypotheses, sources, **kw):
        (moved,), counts = real_apply(hypotheses, sources, **kw)
        [section] = moved.sections
        short = dataclasses.replace(section, children=section.children[:-1])
        return (dataclasses.replace(moved, sections=(short,)),), counts

    dropped: list[set[str]] = []
    real_drop = run._drop_removed_regions

    def drop_spy(sealed_page, parser_ids, removed):
        dropped.append(set(removed))
        return real_drop(sealed_page, parser_ids, removed)

    monkeypatch.setattr(run.osb, "apply", lossy)
    monkeypatch.setattr(run, "_drop_removed_regions", drop_spy)
    on, assembled = _osb_chain(monkeypatch, page, oversized_story_to_body=True)

    assert dropped == [{header.local_id}]
    assert on.oversized_story_counts == {_OSB + "rule_error": 1}
    assert _without_osb_counts(on) == off
    assert _story_nodes(assembled) == ["header"]
    assert "ValueError" in caplog.text


# --- table-repair.v0 in the single-page chain: `MergeInput.table_repair` is its only carrier ---


def _repair_on(merge):
    return dataclasses.replace(merge, table_repair=True)


def test_process_model_page_repair_off_report_has_no_policy(monkeypatch) -> None:
    assert _le_off_row(monkeypatch).table_repair_policy is None
    off = _le_off_row(monkeypatch, layout_expert=tl._merge([], boxes=()))
    assert off.table_repair_policy is None


def test_process_model_page_repair_on_report_has_the_policy(monkeypatch) -> None:
    row = _le_off_row(monkeypatch, layout_expert=_repair_on(tl._merge([], boxes=())))
    assert row.table_repair_policy == trp.policy_record()
    assert row.layout_expert_counts == {} and row.envelope.ast.ast_hash == _LE_OFF_AST_HASH
    page = sealed.PageDecodeResult(document_bundle_id="bundle_le", outcome="decode_failed")
    failed = run.process_model_page(
        page, vocabulary=None, tokenizer=None,
        layout_expert=_repair_on(tl._merge([], boxes=())),
    )
    assert failed.table_repair_policy == trp.policy_record()


def test_process_model_page_repair_policy_survives_the_merge_error_rebuild(monkeypatch) -> None:
    def no_owner(*args, **kwargs):
        raise run._ExpertImageOwnerError("no owner")

    monkeypatch.setattr(run, "_own_policy_images", no_owner)
    row = _le_off_row(monkeypatch, layout_expert=_repair_on(tl._merge([], boxes=())))
    assert row.layout_expert_counts == {"layout_expert:merge_error": 1}
    assert row.table_repair_policy == trp.policy_record()


def _with_tab(page, paragraph_id):
    def walk(node):
        if node.local_id == paragraph_id:
            tab = hy.PageNode(f"{paragraph_id}.tab", "tab", (), None, {})
            return dataclasses.replace(node, children=(*node.children, tab))
        return dataclasses.replace(node, children=tuple(walk(c) for c in node.children))

    return dataclasses.replace(page, sections=tuple(walk(s) for s in page.sections))


def test_process_model_page_repair_on_new_table_with_tabs_still_refused(monkeypatch) -> None:
    row, _, _ = _le_chain(
        monkeypatch, _with_tab(tl.PAGE, "n3"), _LE_PAGE_BOXES, raster=tl.PNG_300DPI,
        layout_expert=_repair_on(tl._merge([tl._reading()])),
    )
    assert row.layout_expert_counts["layout_expert:table_new_refused_nested"] == 1
    assert "layout_expert:table_new_inserted" not in row.layout_expert_counts


@pytest.mark.parametrize(
    ("repair", "boxes", "error", "key"),
    [
        (False, (tl.CROP,), None, "table_reader:refused_nested"),
        (True, (tl.CROP,), None, "table_reader:replaced"),
        (True, (), None, "table_reader:refused_nested"),  # the expert found no table
        (True, (tl.CROP,), "RuntimeError", "table_reader:refused_nested"),
    ],
    ids=["off", "on", "no_expert_table", "expert_error"],
)
def test_process_model_page_tab_in_a_model_table_follows_the_merge_input(
    monkeypatch, repair, boxes, error, key
) -> None:
    from unflatten.table_reader import TableReading
    from unflatten.table_reader.crop import TableCrop

    _, page = tl._page_with_a_table()
    reading = TableReading(
        "dn1", TableCrop("dn1", (0, 0, 100, 100), "expert", ()), _TABLE_HTML, False, None
    )
    merge = dataclasses.replace(tl._merge([], boxes=boxes, error=error), table_repair=repair)
    row, _, _ = _le_chain(
        monkeypatch, _with_tab(page, "n4"), {"n2": _TABLE_ROW_BOX}, raster=tl.PNG_300DPI,
        table_readings=[reading], layout_expert=merge,
    )
    assert row.table_reader_counts[key] == 1


def test_merge_input_for_the_service_carries_table_repair() -> None:
    merge, _ = run.merge_input_for_service(tl._expert(tl.CROP), [])
    assert merge.table_repair is False
    merge, _ = run.merge_input_for_service(tl._expert(tl.CROP), [], table_repair=True)
    assert merge.table_repair is True
