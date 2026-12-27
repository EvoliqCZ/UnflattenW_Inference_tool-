from __future__ import annotations

import dataclasses
import io
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from unflatten.assembly import hypothesis as hy
from unflatten.assembly.assemble import AssembledNode
from unflatten.ast.canonicalizer import canonicalize
from unflatten.eval.builder_chain import gold, run
from unflatten.eval.builder_chain import sealed_adapter as sa
from unflatten.eval.builder_chain import table_repair as trp
from unflatten.eval import sealed_pages as sealed
from unflatten.layout_expert import ExpertBox, ExpertPage
from unflatten.table_reader import TableReading
from unflatten.table_reader.crop import table_crops


def _terminated_page(document_bundle_id: str) -> sealed.PageDecodeResult:
    return sealed.PageDecodeResult(
        document_bundle_id=document_bundle_id, outcome="terminated", accepted_tokens=(),
        node_states=(sealed.NodeStateProjection("n0", "opened_node", "section", None, 0),),
    )


def test_process_model_pages_requires_at_least_one_page() -> None:
    with pytest.raises(ValueError, match="at least one page"):
        run.process_model_pages([], vocabulary=None, tokenizer=None, document_id="doc")


def test_process_model_pages_never_drops_a_failed_page_and_merges_the_rest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """3 pages: terminated, a decode that never terminated (max_steps_exceeded),
    terminated again -- the merged document must still build and render, and
    every INPUT page's own outcome must survive on the row, in order."""
    canonical = gold.load("valid/minimal_paragraph.json")

    def fake(page, **kw):
        return gold.gold_page(canonical, ordinal=kw["page_input"].page_ordinal)

    monkeypatch.setattr(sa, "page_hypothesis", fake)
    pages = [
        _terminated_page("bundle#0"),
        sealed.PageDecodeResult(document_bundle_id="bundle#1", outcome="max_steps_exceeded"),
        _terminated_page("bundle#2"),
    ]
    render_dir = tmp_path / "render"
    render_dir.mkdir()

    row = run.process_model_pages(
        pages, vocabulary=None, tokenizer=None, document_id="job_multi", render_dir=render_dir,
    )

    assert row.page_outcome == "terminated"
    assert row.page_outcomes == ("terminated", "max_steps_exceeded", "terminated")
    assert row.envelope is not None
    assert row.envelope.axes.ast_status == "strict_valid"
    assert (render_dir / "job_multi.docx").is_file()
    assert row.assembler_summary is not None
    assert row.assembler_summary["joins_accepted"] + row.assembler_summary["joins_refused"] > 0


def test_process_model_pages_page_stream_invalid_becomes_a_placeholder_not_a_drop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A page that fails to PARSE (real code path, no mocking): an unknown
    typed-prediction node id makes `sa.page_hypothesis` raise
    `PageStreamInvalid`; the row still merges every page, with that one
    outcome named after the exception, never aborting the whole document."""
    canonical = gold.load("valid/minimal_paragraph.json")
    original = sa.page_hypothesis

    def fake(page, **kw):
        if page.document_bundle_id == "bundle#0":
            return gold.gold_page(canonical, ordinal=kw["page_input"].page_ordinal)
        return original(page, **kw)

    monkeypatch.setattr(run.sa, "page_hypothesis", fake)
    good = _terminated_page("bundle#0")
    bad = sealed.PageDecodeResult(
        document_bundle_id="bundle#1", outcome="terminated", accepted_tokens=(),
        node_states=(sealed.NodeStateProjection("n1", "opened_node", "run", None, 1),),
        typed_predictions=(
            {"local_node_id": "n999", "node_type": "run", "pointer": "/style/bold",
             "head_id": "h", "value": True},
        ),
    )
    render_dir = tmp_path / "render"
    render_dir.mkdir()

    row = run.process_model_pages(
        [good, bad], vocabulary=None, tokenizer=None, document_id="job_bad",
        render_dir=render_dir,
    )

    assert row.page_outcomes[0] == "terminated"
    assert row.page_outcomes[1] == "PageStreamInvalid"
    assert row.page_outcome == "terminated"
    assert row.envelope is not None


def test_process_model_pages_table_grid_from_geometry_requires_headless_defaults() -> None:
    with pytest.raises(ValueError, match="table-grid-from-geometry.v0 requires headless_defaults"):
        run.process_model_pages(
            [_terminated_page("bundle#0")], vocabulary=None, tokenizer=None, document_id="doc",
            headless_defaults=False, table_grid_from_geometry=True,
        )


def test_process_model_pages_table_grid_from_geometry_counts_every_page() -> None:
    """RFC004-ERRATA-013 (DEC-088): the policy needs no raster, so the multi-page
    chain runs it on each page, first, and merges the counts; off stays `None`."""
    from tests.eval.builder_chain.test_run import _table_page

    pages = [_table_page(), _table_page()]
    off = run.process_model_pages(pages, vocabulary=None, tokenizer=None, document_id="doc")
    on = run.process_model_pages(
        pages, vocabulary=None, tokenizer=None, document_id="doc", table_grid_from_geometry=True,
    )
    assert off.table_grid_geometry_counts is None
    assert on.table_grid_geometry_counts == {"table_grid_from_geometry:tables_regridded": 2}


def test_recover_resources_ordinal_one_binds_owner_of_page_one() -> None:
    """Two images share parser id `n3` on different pages; `ordinal` picks the owner."""
    image = Image.new("RGB", (100, 100), "white")
    for x in range(25, 75):
        for y in range(25, 75):
            image.putpixel((x, y), (0, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    raster = buffer.getvalue()

    page0_image = AssembledNode("a_p0", "inline_image", (), None, {}, ((0, "n3"),))
    page1_image = AssembledNode("a_p1", "inline_image", (), None, {}, ((1, "n3"),))
    document = SimpleNamespace(sections=(page0_image, page1_image), notes=(), stories=())
    page = sealed.page_from_dict(
        {
            "document_bundle_id": "bundle_image",
            "outcome": "terminated",
            "region_predictions": [
                {
                    "local_node_id": "d_image",
                    "node_type": "inline_image",
                    "alignment_status": "region",
                    "regions": [
                        {"page_ordinal": 0, "bbox_ppm": [100_000, 100_000, 900_000, 900_000],
                         "continuation": "complete", "confidence_ppm": 900_000}
                    ],
                    "confidence_ppm": 900_000,
                }
            ],
        }
    )
    page = replace(
        page,
        node_states=(
            sealed.NodeStateProjection("d_image", "opened_node", "inline_image", None, 8),
        ),
    )

    recovered = run._recover_resources(page, document, raster, {"d_image": "n3"}, ordinal=1)

    assert set(recovered) == {"a_p1"}
    assert recovered["a_p1"].slot == "a_p1"


# ---------------------------------------------------------------------------
# A2: rasters, image-only resource recovery, `irs`, `rim` on the multi-page row
# ---------------------------------------------------------------------------

_BBOX = [100_000, 100_000, 900_000, 900_000]


def _solid_png(color: tuple[int, int, int], dpi: float | None = 300.0) -> bytes:
    output = io.BytesIO()
    kwargs = {} if dpi is None else {"dpi": (dpi, dpi)}
    Image.new("RGB", (100, 100), color).save(output, format="PNG", **kwargs)
    return output.getvalue()


def _region(local_id: str, node_type: str) -> dict:
    return {
        "local_node_id": local_id, "node_type": node_type, "alignment_status": "region",
        "regions": [{"page_ordinal": 0, "bbox_ppm": _BBOX, "continuation": "complete",
                     "confidence_ppm": 900_000}],
        "confidence_ppm": 900_000,
    }


def _page_with(
    bundle: str, regions: list[dict], states: list[tuple[str, str]], outcome: str = "terminated",
) -> sealed.PageDecodeResult:
    page = sealed.page_from_dict(
        {"document_bundle_id": bundle, "outcome": outcome, "region_predictions": regions}
    )
    return replace(
        page,
        accepted_tokens=(),
        node_states=tuple(
            sealed.NodeStateProjection(local_id, "opened_node", node_type, None, i)
            for i, (local_id, node_type) in enumerate(states)
        ),
    )


def _image_page(bundle: str) -> sealed.PageDecodeResult:
    return _page_with(bundle, [_region("d_image", "inline_image")], [("d_image", "inline_image")])


def _spy_build(monkeypatch: pytest.MonkeyPatch) -> dict:
    spy: dict = {}
    real_build = run.ab.build_strict

    def build_spy(document, **kwargs):
        spy["document"], spy["recovered"] = document, kwargs["recovered"]
        return real_build(document, **kwargs)

    monkeypatch.setattr(run.ab, "build_strict", build_spy)
    return spy


def _patch_image_chain(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Every page parses to the corpus image paragraph (parser id `n3` is its
    image); the REAL assembler, the real recovery and the real builder run."""
    canonical = gold.load("valid/inline_image_with_resource.json")
    monkeypatch.setattr(
        run.sa, "page_hypothesis",
        lambda page, **kw: gold.gold_page(canonical, ordinal=kw["page_input"].page_ordinal),
    )
    monkeypatch.setattr(
        run.sa, "parser_local_ids_by_model_id", lambda page, **kw: {"d_image": "n3"}
    )
    return _spy_build(monkeypatch)


def _centre_rgb(resource) -> tuple[int, int, int]:
    return Image.open(io.BytesIO(resource.data)).convert("RGB").getpixel((5, 5))


def test_process_model_pages_same_parser_id_on_two_pages_each_image_gets_own_page_crop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _patch_image_chain(monkeypatch)
    red, blue = _solid_png((120, 0, 0)), _solid_png((0, 0, 120))
    row = run.process_model_pages(
        [_image_page("b#0"), _image_page("b#1")], vocabulary=None, tokenizer=None,
        document_id="doc", rasters=[red, blue], recovered_image_materialization=True,
    )
    owners = run._assembled_source_owners(spy["document"])
    assert set(spy["recovered"]) == {owners[(0, "n3")][0], owners[(1, "n3")][0]}
    assert _centre_rgb(spy["recovered"][owners[(0, "n3")][0]]) == (120, 0, 0)
    assert _centre_rgb(spy["recovered"][owners[(1, "n3")][0]]) == (0, 0, 120)
    assert row.recovered_image_counts is not None
    assert "recovered_image:page_recovery_refused" not in row.recovered_image_counts


def test_process_model_pages_non_image_region_prediction_without_owner_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _patch_image_chain(monkeypatch)
    page = _page_with(
        "b#0", [_region("d_image", "inline_image"), _region("d_text", "paragraph")],
        [("d_image", "inline_image"), ("d_text", "paragraph")],
    )
    row = run.process_model_pages(
        [page], vocabulary=None, tokenizer=None, document_id="doc",
        rasters=[_solid_png((120, 0, 0))], recovered_image_materialization=True,
    )
    assert len(spy["recovered"]) == 1
    assert row.envelope.axes.ast_status == "strict_valid"


def test_process_model_pages_page_without_image_predictions_skips_parser_id_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    canonical = gold.load("valid/minimal_paragraph.json")
    monkeypatch.setattr(
        run.sa, "page_hypothesis",
        lambda page, **kw: gold.gold_page(canonical, ordinal=kw["page_input"].page_ordinal),
    )

    def never(page, **kw):
        raise AssertionError("parser id map must not be computed without image predictions")

    monkeypatch.setattr(run.sa, "parser_local_ids_by_model_id", never)
    row = run.process_model_pages(
        [_terminated_page("b#0")], vocabulary=None, tokenizer=None, document_id="doc",
        rasters=[_solid_png((0, 0, 0))], recovered_image_materialization=True,
    )
    assert row.envelope.axes.ast_status == "strict_valid"
    assert row.recovered_image_counts == {}


def test_image_node_types_equal_resource_recovery_image_node_types() -> None:
    from unflatten.model import resource_recovery

    assert run._IMAGE_NODE_TYPES == frozenset(resource_recovery._IMAGE_NODE_TYPES)


def test_process_model_pages_without_rasters_builds_with_empty_recovered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _patch_image_chain(monkeypatch)
    row = run.process_model_pages(
        [_image_page("b#0")], vocabulary=None, tokenizer=None, document_id="doc",
    )
    assert spy["recovered"] == {}
    assert row.image_region_snap_counts is None
    assert row.recovered_image_counts is None


def test_process_model_pages_rasters_length_mismatch_raises_value_error() -> None:
    with pytest.raises(ValueError, match="rasters"):
        run.process_model_pages(
            [_terminated_page("b#0"), _terminated_page("b#1")], vocabulary=None, tokenizer=None,
            document_id="doc", rasters=[None],
        )


def test_process_model_pages_terminated_page_without_raster_leaves_image_unresolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _patch_image_chain(monkeypatch)
    row = run.process_model_pages(
        [_image_page("b#0")], vocabulary=None, tokenizer=None, document_id="doc",
        rasters=[None], image_region_snap=True, recovered_image_materialization=True,
    )
    assert spy["recovered"] == {}
    assert row.image_region_snap_counts == {"image_region_snap:no_verified_raster": 1}
    assert row.recovered_image_counts == {}
    assert row.envelope.axes.ast_status == "failed"


def test_process_model_pages_placeholder_page_skips_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_image_chain(monkeypatch)
    ordinals: list[int] = []
    real = run._recover_resources

    def spy(*args, **kwargs):
        ordinals.append(kwargs["ordinal"])
        return real(*args, **kwargs)

    monkeypatch.setattr(run, "_recover_resources", spy)
    dead = _page_with(
        "b#1", [_region("d_image", "inline_image")], [("d_image", "inline_image")],
        outcome="max_steps_exceeded",
    )
    run.process_model_pages(
        [_image_page("b#0"), dead], vocabulary=None, tokenizer=None, document_id="doc",
        rasters=[_solid_png((120, 0, 0)), _solid_png((0, 0, 120))],
        recovered_image_materialization=True,
    )
    assert ordinals == [0]


def _refuse_page_one(monkeypatch: pytest.MonkeyPatch) -> None:
    real = run._recover_resources

    def refusing(page, document, raster, parser_ids, *, ordinal=0):
        if ordinal == 1:
            raise ValueError("region prediction 'd_image' has no assembled source owner")
        return real(page, document, raster, parser_ids, ordinal=ordinal)

    monkeypatch.setattr(run, "_recover_resources", refusing)


def test_process_model_pages_recovery_value_error_counts_refusal_logs_ordinal_and_keeps_other_pages(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    spy = _patch_image_chain(monkeypatch)
    _refuse_page_one(monkeypatch)
    with caplog.at_level("WARNING", logger=run.__name__):
        row = run.process_model_pages(
            [_image_page("b#0"), _image_page("b#1")], vocabulary=None, tokenizer=None,
            document_id="doc", rasters=[_solid_png((120, 0, 0)), _solid_png((0, 0, 120))],
            recovered_image_materialization=True,
        )
    assert row.recovered_image_counts["recovered_image:page_recovery_refused"] == 1
    assert len(spy["recovered"]) == 1  # page 0 still recovered
    messages = [r.getMessage() for r in caplog.records if r.name == run.__name__]
    assert len(messages) == 1
    assert "1" in messages[0] and "has no assembled source owner" in messages[0]


def test_process_model_pages_recovery_value_error_without_rim_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_image_chain(monkeypatch)
    _refuse_page_one(monkeypatch)
    with pytest.raises(ValueError, match="no assembled source owner"):
        run.process_model_pages(
            [_image_page("b#0"), _image_page("b#1")], vocabulary=None, tokenizer=None,
            document_id="doc", rasters=[_solid_png((120, 0, 0)), _solid_png((0, 0, 120))],
        )


def test_process_model_pages_parser_id_value_error_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_image_chain(monkeypatch)

    def broken(page, **kw):
        raise ValueError("sealed anchors do not match parsed anchors")

    monkeypatch.setattr(run.sa, "parser_local_ids_by_model_id", broken)
    with pytest.raises(ValueError, match="sealed anchors"):
        run.process_model_pages(
            [_image_page("b#0")], vocabulary=None, tokenizer=None, document_id="doc",
            rasters=[_solid_png((120, 0, 0))], recovered_image_materialization=True,
        )


def test_process_model_pages_mixed_raster_dpi_refuses_materialization_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_image_chain(monkeypatch)
    row = run.process_model_pages(
        [_image_page("b#0"), _image_page("b#1")], vocabulary=None, tokenizer=None,
        document_id="doc",
        rasters=[_solid_png((120, 0, 0), 300.0), _solid_png((0, 0, 120), 150.0)],
        recovered_image_materialization=True,
    )
    assert row.recovered_image_counts == {"recovered_image:raster_dpi_unverified": 1}


def test_process_model_pages_image_region_snap_counts_sum_over_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unflatten.eval.builder_chain import image_region_snap as irs

    _patch_image_chain(monkeypatch)
    pages = [_image_page("b#0"), _image_page("b#1")]
    rasters = [_solid_png((120, 0, 0)), _solid_png((0, 0, 120))]
    expected: dict[str, int] = {}
    for page, raster in zip(pages, rasters, strict=True):
        for key, value in irs.apply(page, raster=raster)[1].items():
            expected[key] = expected.get(key, 0) + value
    row = run.process_model_pages(
        pages, vocabulary=None, tokenizer=None, document_id="doc", rasters=rasters,
        image_region_snap=True,
    )
    assert sum(expected.values()) == 2
    assert row.image_region_snap_counts == dict(sorted(expected.items()))
    assert row.recovered_image_counts is None


def test_process_model_pages_assembly_violation_row_carries_image_counts_when_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unflatten.assembly.assemble import AssemblyInvariantViolation

    _patch_image_chain(monkeypatch)

    def violating(*args, **kwargs):
        raise AssemblyInvariantViolation("ownership", "forced")

    monkeypatch.setattr(run, "assemble", violating)
    on = run.process_model_pages(
        [_image_page("b#0")], vocabulary=None, tokenizer=None, document_id="doc",
        rasters=[_solid_png((120, 0, 0))], image_region_snap=True,
        recovered_image_materialization=True,
    )
    off = run.process_model_pages(
        [_image_page("b#0")], vocabulary=None, tokenizer=None, document_id="doc",
    )
    assert on.page_outcome == "AssemblyInvariantViolation"
    assert on.recovered_image_counts == {}
    assert on.image_region_snap_counts is not None
    assert sum(on.image_region_snap_counts.values()) == 1
    assert off.recovered_image_counts is None and off.image_region_snap_counts is None


def test_process_model_pages_assembler_owner_conflict_propagates_outside_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_image_chain(monkeypatch)
    twin_a = AssembledNode("a1", "inline_image", (), None, {}, ((0, "n3"),))
    twin_b = AssembledNode("a2", "inline_image", (), None, {}, ((0, "n3"),))
    broken = SimpleNamespace(sections=(twin_a, twin_b), notes=(), stories=(), seam_decisions=())
    monkeypatch.setattr(run, "assemble", lambda *args, **kwargs: broken)
    with pytest.raises(ValueError, match="multiple assembled owners"):
        run.process_model_pages(
            [_image_page("b#0")], vocabulary=None, tokenizer=None, document_id="doc",
            rasters=[_solid_png((120, 0, 0))], recovered_image_materialization=True,
        )


def _joined_canonical(order: tuple[str, str]) -> dict:
    image = json.loads((gold.CORPUS / "valid/inline_image_with_resource.json").read_text())
    table = json.loads((gold.CORPUS / "valid/simple_table_2x2.json").read_text())
    parts = {
        "image": image["sections"][0]["children"][0],
        "table": table["sections"][0]["children"][0],
    }
    canonical = {**image, "sections": [dict(image["sections"][0])]}
    canonical["sections"][0]["children"] = [parts[order[0]], parts[order[1]]]
    return canonicalize(canonical)


def _walk_nodes(node):
    yield node
    for child in node.children:
        yield from _walk_nodes(child)


def test_process_model_pages_joined_section_and_table_with_image_on_each_page_recovers_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D10: a section and a table joined across the seam own sources of BOTH
    pages. Predicting regions for them (as the model does for every node) must
    not collide: only image predictions are recovered, so both images resolve."""
    canonicals = [_joined_canonical(("image", "table")), _joined_canonical(("table", "image"))]
    hypotheses = [gold.gold_page(c, ordinal=k) for k, c in enumerate(canonicals)]
    parser_ids: dict[str, dict[str, str]] = {}
    for k, hypothesis in enumerate(hypotheses):
        nodes = [n for s in hypothesis.sections for n in _walk_nodes(s)]
        parser_ids[f"b#{k}"] = {
            "d_sec": nodes[0].local_id,
            **{f"d_{n.node_type}": n.local_id for n in nodes if n.node_type in {"table"}},
            "d_image": next(n.local_id for n in nodes if n.node_type == "inline_image"),
        }
    monkeypatch.setattr(
        run.sa, "page_hypothesis", lambda page, **kw: hypotheses[kw["page_input"].page_ordinal],
    )
    monkeypatch.setattr(
        run.sa, "parser_local_ids_by_model_id",
        lambda page, **kw: parser_ids[page.document_bundle_id],
    )
    seen: dict = {}
    spy = _spy_build(monkeypatch)
    real_assemble = run.assemble

    def capturing(*args, **kwargs):
        seen["document"] = real_assemble(*args, **kwargs)
        return seen["document"]

    monkeypatch.setattr(run, "assemble", capturing)

    def page(k: int) -> sealed.PageDecodeResult:
        return _page_with(
            f"b#{k}",
            [_region("d_sec", "section"), _region("d_table", "table"),
             _region("d_image", "inline_image")],
            [("d_sec", "section"), ("d_table", "table"), ("d_image", "inline_image")],
        )

    row = run.process_model_pages(
        [page(0), page(1)], vocabulary=None, tokenizer=None, document_id="doc",
        headless_defaults=False, table_geometry=False,
        rasters=[_solid_png((120, 0, 0)), _solid_png((0, 0, 120))],
        recovered_image_materialization=True,
    )

    joined = {d.rule for d in seen["document"].seam_decisions if d.joined}
    assert {"SEC", "TABLE"} <= joined, row.assembler_summary  # the premise of this test
    # Both images are recovered and bound. The AST is not strict only because
    # the assembler withdraws `/layout/repeat_header` from the rows of a joined
    # table's continuation piece (DEC-033 §10) -- nothing to do with images.
    assert len(spy["recovered"]) == 2
    assert {r.status for r in spy["recovered"].values()} == {"resolved"}
    issues = row.envelope.ast.failure_report["issues"]
    assert {i["node_property_pointer"] for i in issues} == {"/layout/repeat_header"}
    assert not any("RESOURCE" in i["code"] for i in issues)
    assert "recovered_image:page_recovery_refused" not in row.recovered_image_counts
    assert row.recovered_image_counts["recovered_image:size_set"] == 2


# --- section-geometry-snap.v0 (RFC004-ERRATA-014, DEC-089), opt-in in `process_model_pages` ---

_SEC_BASE = {
    "/page/orientation": "portrait",
    "/page/width_mpt": 595_276,
    "/page/height_mpt": 841_890,
    "/columns/count": 1,
    "/columns/equal_width": True,
    "/margins/top_mpt": 72_000,
    "/margins/bottom_mpt": 72_000,
    "/margins/left_mpt": 72_000,
    "/margins/right_mpt": 72_000,
    "/margins/header_mpt": 35_000,
    "/margins/footer_mpt": 35_000,
    "/margins/gutter_mpt": 0,
}
_SEC_CANONICAL_POINTERS = {
    "/page/orientation": ("page", "orientation"),
    "/page/width_mpt": ("page", "width_mpt"),
    "/page/height_mpt": ("page", "height_mpt"),
    "/columns/count": ("columns", "count"),
    "/columns/equal_width": ("columns", "equal_width"),
    "/margins/top_mpt": ("margins", "top_mpt"),
    "/margins/bottom_mpt": ("margins", "bottom_mpt"),
    "/margins/left_mpt": ("margins", "left_mpt"),
    "/margins/right_mpt": ("margins", "right_mpt"),
    "/margins/gutter_mpt": ("margins", "gutter_mpt"),
}


def _sec_page(bundle: str, **delta: int) -> sealed.PageDecodeResult:
    values = {**_SEC_BASE, **{"/" + k.replace("__", "/"): v for k, v in delta.items()}}
    return replace(
        _terminated_page(bundle),
        accepted_tokens=(1,),
        typed_predictions=tuple(
            {"local_node_id": "n0", "node_type": "section", "pointer": p,
             "head_id": "h", "value": v}
            for p, v in values.items()
        ),
    )


def _patch_section_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each page parses to the corpus paragraph whose single section carries the
    page's own typed geometry (what the real parser would project); the REAL
    assembler decides the seam."""
    base = gold.load("valid/minimal_paragraph.json")

    def fake(page, **kw):
        canonical = json.loads(json.dumps(base))
        section = canonical["sections"][0]
        for prediction in page.typed_predictions:
            path = _SEC_CANONICAL_POINTERS.get(prediction["pointer"])
            if path is not None:
                section[path[0]][path[1]] = prediction["value"]
        return gold.gold_page(canonicalize(canonical), ordinal=kw["page_input"].page_ordinal)

    monkeypatch.setattr(run.sa, "page_hypothesis", fake)


def _sec_pages(margin_delta_mpt: int = 5_000) -> list[sealed.PageDecodeResult]:
    return [
        _sec_page("b#0"),
        _sec_page("b#1", margins__left_mpt=72_000 + margin_delta_mpt),
    ]


def _run_sec(pages, **kwargs):
    kwargs.setdefault("headless_defaults", False)
    kwargs.setdefault("table_geometry", False)
    return run.process_model_pages(
        pages, vocabulary=None, tokenizer=None, document_id="doc", **kwargs
    )


def test_process_model_pages_section_geometry_snap_off_never_calls_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_section_chain(monkeypatch)

    def boom(pages):
        raise AssertionError("section_geometry_snap.apply must not run when the flag is off")

    monkeypatch.setattr(run.sgs, "apply", boom)
    row = _run_sec(_sec_pages())
    assert row.section_geometry_snap_counts is None


def test_process_model_pages_section_geometry_snap_joins_sections_differing_by_5pt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_section_chain(monkeypatch)
    off = _run_sec(_sec_pages())
    on = _run_sec(_sec_pages(), section_geometry_snap=True)

    assert off.assembler_summary["refusal_codes"]["SEC"] == 1
    assert on.assembler_summary["joins_accepted"] >= 1
    assert "SEC" not in on.assembler_summary["refusal_codes"]
    assert on.envelope.axes.ast_status == "strict_valid", on.envelope.ast.failure_report
    counts = on.section_geometry_snap_counts
    assert counts["section_geometry_snap:applied"] == 1
    assert counts.get("section_geometry_snap:fallback_strict_failed", 0) == 0
    assert counts.get("section_geometry_snap:fallback_assembly_invariant", 0) == 0


def test_process_model_pages_snap_strict_build_fails_rebuilds_without_snap_and_counts_fallback_strict_failed(  # noqa: E501
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_section_chain(monkeypatch)
    calls = fail_builds(monkeypatch, calls_to_fail={1})
    row = _run_sec(_sec_pages(), section_geometry_snap=True)

    assert len(calls) == 2
    assert row.section_geometry_snap_counts["section_geometry_snap:fallback_strict_failed"] == 1
    assert row.section_geometry_snap_counts["section_geometry_snap:applied"] == 1
    # the row carries the unsnapped (second) attempt: the seam is refused again
    assert row.assembler_summary["refusal_codes"]["SEC"] == 1
    assert row.envelope.axes.ast_status == "strict_valid"


def test_process_model_pages_snap_assembly_violation_rebuilds_and_counts_fallback_assembly_invariant(  # noqa: E501
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_section_chain(monkeypatch)
    real_assemble = run.assemble
    calls: list[int] = []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise run.AssemblyInvariantViolation("text", "snapped build lost text")
        return real_assemble(*args, **kwargs)

    monkeypatch.setattr(run, "assemble", flaky)
    row = _run_sec(_sec_pages(), section_geometry_snap=True)

    assert len(calls) == 2
    counts = row.section_geometry_snap_counts
    assert counts["section_geometry_snap:fallback_assembly_invariant"] == 1
    assert counts.get("section_geometry_snap:fallback_strict_failed", 0) == 0
    assert row.page_outcome == "terminated"
    assert row.envelope.axes.ast_status == "strict_valid"


def test_process_model_pages_snap_fallback_ast_hash_equals_snap_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_section_chain(monkeypatch)
    off = _run_sec(_sec_pages())
    fail_builds(monkeypatch, calls_to_fail={1})
    on = _run_sec(_sec_pages(), section_geometry_snap=True)

    assert on.envelope.ast.ast_hash is not None
    assert on.envelope.ast.ast_hash == off.envelope.ast.ast_hash


def test_process_model_pages_snap_document_failing_without_snap_too_counts_fallback_and_stays_failed(  # noqa: E501
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_section_chain(monkeypatch)
    calls = fail_builds(monkeypatch, calls_to_fail={1, 2})
    row = _run_sec(_sec_pages(), section_geometry_snap=True)

    assert len(calls) == 2
    assert row.section_geometry_snap_counts["section_geometry_snap:fallback_strict_failed"] == 1
    assert row.envelope.axes.ast_status == "failed"


def test_process_model_pages_snap_nothing_applied_builds_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_section_chain(monkeypatch)
    calls = fail_builds(monkeypatch, calls_to_fail={1})
    row = _run_sec(_sec_pages(margin_delta_mpt=20_000), section_geometry_snap=True)

    assert len(calls) == 1  # refused_margin: no edit, so a failed build has no snap to blame
    counts = row.section_geometry_snap_counts
    assert counts["section_geometry_snap:refused_margin"] == 1
    assert not any(k.startswith("section_geometry_snap:fallback") for k in counts)
    assert row.envelope.axes.ast_status == "failed"


# ---------------------------------------------------------------------------
# table-reader-replace.v0 (PROPOSED), multi-page: per page, after its hypothesis.
# ---------------------------------------------------------------------------


def _patch_gold_table_pages(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Page 0 parses to the gold 2 x 2 table (parser id `n1`), page 1 to a plain paragraph."""
    canonicals = [
        gold.load("valid/simple_table_2x2.json"), gold.load("valid/minimal_paragraph.json")
    ]
    monkeypatch.setattr(
        run.sa, "page_hypothesis",
        lambda page, **kw: gold.gold_page(
            canonicals[kw["page_input"].page_ordinal], ordinal=kw["page_input"].page_ordinal
        ),
    )
    monkeypatch.setattr(run.sa, "parser_local_ids_by_model_id", lambda page, **kw: {"d1": "n1"})
    return _spy_build(monkeypatch)


def _table_reading(html: str, *, crop: bool = True):
    from unflatten.table_reader import TableReading
    from unflatten.table_reader.crop import TableCrop

    return TableReading(
        "d1", TableCrop("d1", (0, 0, 100, 100), "moe", ()) if crop else None, html, False, None
    )


_THREE_ROWS = (
    "<table><tr><td>A1</td><td>B1</td></tr><tr><td>A2</td><td>B2</td></tr>"
    "<tr><td>A</td><td></td></tr></table>"
)


def test_process_model_pages_table_readings_none_counts_none(monkeypatch) -> None:
    _patch_gold_table_pages(monkeypatch)
    row = run.process_model_pages(
        [_terminated_page("b#0")], vocabulary=None, tokenizer=None, document_id="doc"
    )
    assert row.table_reader_counts is None


def test_process_model_pages_table_readings_misaligned_raises(monkeypatch) -> None:
    with pytest.raises(ValueError, match="table_readings must align with pages"):
        run.process_model_pages(
            [_terminated_page("b#0")], vocabulary=None, tokenizer=None, document_id="doc",
            table_readings=[None, None],
        )


def test_process_model_pages_reads_each_page_with_its_own_readings(monkeypatch) -> None:
    spy = _patch_gold_table_pages(monkeypatch)
    row = run.process_model_pages(
        [_terminated_page("b#0"), _terminated_page("b#1")], vocabulary=None, tokenizer=None,
        document_id="doc", table_readings=[[_table_reading(_THREE_ROWS)], None],
    )
    assert row.table_reader_counts["table_reader:replaced"] == 1
    assert row.envelope.axes.ast_status == "strict_valid"
    assert spy["document"] is not None


def test_process_model_pages_page_without_raster_counts_no_crop(monkeypatch) -> None:
    """Review Focus 4: a page without a raster has readings with no crop; the chain counts
    the refusal and the Word still builds."""
    _patch_gold_table_pages(monkeypatch)
    row = run.process_model_pages(
        [_terminated_page("b#0"), _terminated_page("b#1")], vocabulary=None, tokenizer=None,
        document_id="doc", rasters=[None, None],
        table_readings=[[_table_reading(_THREE_ROWS, crop=False)], []],
    )
    assert row.table_reader_counts == {"table_reader:refused_no_crop": 1}
    assert row.page_outcome == "terminated"
    assert row.envelope.axes.ast_status == "strict_valid"


def test_reader_without_png_feeds_the_chain_a_no_crop_refusal(monkeypatch) -> None:
    """Task 5 end to end (fake model, no GPU): `read_page(page, None)` gives readings with
    `crop=None`; the chain counts `refused_no_crop` and the Word still builds."""
    from unflatten.table_reader.runtime import TableReader

    _patch_gold_table_pages(monkeypatch)
    page = _terminated_page("b#0")
    monkeypatch.setattr(
        "unflatten.table_reader.runtime._table_boxes_ppm",
        lambda p: [("d1", (0, 0, 1, 1))],
    )
    reader = TableReader(Path("unused.pt"), load=lambda **kw: pytest.fail("must not load"))
    readings = reader.read_page(page, None)
    assert [r.crop for r in readings] == [None]
    row = run.process_model_pages(
        [page, _terminated_page("b#1")], vocabulary=None, tokenizer=None, document_id="doc",
        table_readings=[list(readings), []],
    )
    assert row.table_reader_counts == {"table_reader:refused_no_crop": 1}
    assert row.envelope.axes.ast_status == "strict_valid"


def _table_region_page(bundle: str) -> sealed.PageDecodeResult:
    """Regions for the gold table (`n1`) and a row, cell, paragraph and run inside it."""
    specs = [("d1", "table"), ("d2", "row"), ("d3", "cell"), ("d4", "paragraph"), ("d5", "run")]
    return _page_with(bundle, [_region(d, t) for d, t in specs], specs)


def test_process_model_pages_replaced_table_drops_the_regions_of_its_old_descendants(
    monkeypatch,
) -> None:
    """Page 0's table is replaced; the row, cell, paragraph and run it had are gone, so their
    region predictions are dropped and counted. (Multi-page recovery reads image regions only,
    so this never crashed; the count is the contract the single-page chain shares.)"""
    _patch_gold_table_pages(monkeypatch)
    ids = {"d1": "n1", "d2": "n2", "d3": "n3", "d4": "n4", "d5": "n5"}
    monkeypatch.setattr(run.sa, "parser_local_ids_by_model_id", lambda page, **kw: ids)
    row = run.process_model_pages(
        [_table_region_page("b#0"), _terminated_page("b#1")], vocabulary=None, tokenizer=None,
        document_id="doc", rasters=[_solid_png((9, 9, 9)), _solid_png((9, 9, 9))],
        table_readings=[[_table_reading(_THREE_ROWS)], []],
    )
    assert row.table_reader_counts["table_reader:replaced"] == 1
    assert row.table_reader_counts["table_reader:regions_dropped"] == 4
    assert row.envelope.axes.ast_status == "strict_valid"


# ---------------------------------------------------------------------------
# layout-expert-merge.v0 (RFC004-ERRATA-016/-018), multi-page: per page, with the page's own
# parser ids and raster; a story that breaks the build is rescued once, counted (OPEN 6 a).
# The page trees and parser ids are patched in; everything from the merge on is the real chain.
# ---------------------------------------------------------------------------

from tests.eval.builder_chain import test_layout_expert_merge as tl  # noqa: E402
from tests.eval.builder_chain.story_pages import (  # noqa: E402
    assembly_violation_once,
    box,
    edge_page,
    fail_builds,
    raise_value_error_on_build,
    tokens_per_run,
)
from tests.eval.builder_chain.test_run import _le_page  # noqa: E402
from tests.table_reader import test_crop as tc  # noqa: E402
from unflatten.eval.builder_chain import layout_expert_merge as lem  # noqa: E402

_SNAP = "section_geometry_snap:"
_FALLBACK = "layout_expert:story_fallback"


def _le_multi(
    monkeypatch, hypotheses, boxes, rasters, merges, *, edit_page=None, hypothesis_for=None,
    tokenizer=None, **kwargs,
):
    """`process_model_pages` over one page per hypothesis (`boxes[k]`: parser id -> ppm box of
    page `k`); returns (row, build_strict calls, the last build's recovered, document and result).
    `edit_page(k, page)` changes the sealed page; `hypothesis_for(page, ordinal)` replaces the
    parse (it sees the page the build parses, e.g. after a snap)."""
    pairs = [_le_page(h, b) for h, b in zip(hypotheses, boxes, strict=True)]
    if edit_page is not None:
        pairs = [(edit_page(k, page), ids) for k, (page, ids) in enumerate(pairs)]
    ids: dict[str, str] = {}
    for _, page_ids in pairs:
        ids.update(page_ids)
    monkeypatch.setattr(
        run.sa, "page_hypothesis",
        lambda page, **kw: (
            hypotheses[kw["page_input"].page_ordinal] if hypothesis_for is None
            else hypothesis_for(page, kw["page_input"].page_ordinal)
        ),
    )
    monkeypatch.setattr(run.sa, "parser_local_ids_by_model_id", lambda page, **kw: ids)
    seen: dict = {"calls": 0}
    real_build = run.ab.build_strict

    def build_spy(document, **kw):
        seen["calls"] += 1
        seen["document"], seen["recovered"] = document, kw.get("recovered")
        seen["result"] = real_build(document, **kw)
        return seen["result"]

    monkeypatch.setattr(run.ab, "build_strict", build_spy)
    kwargs.setdefault("headless_defaults", False)
    kwargs.setdefault("table_geometry", False)
    row = run.process_model_pages(
        [page for page, _ in pairs], vocabulary=None, tokenizer=tokenizer, document_id="doc",
        rasters=rasters, layout_expert=merges, **kwargs,
    )
    return row, seen["calls"], seen.get("recovered"), seen.get("document"), seen.get("result")


def _two_four_paragraph_pages():
    return [gold.gold_page(tl.CANONICAL, ordinal=k) for k in range(2)]


def test_layout_expert_inputs_must_align_with_pages() -> None:
    with pytest.raises(ValueError, match="layout_expert must align with pages"):
        run.process_model_pages(
            [_terminated_page("b#0")], vocabulary=None, tokenizer=None, document_id="doc",
            layout_expert=[None, None],
        )


def test_new_picture_on_the_second_page_is_recovered_under_its_page_ordinal(monkeypatch) -> None:
    pictures = tl._merge([], boxes=(), pictures=(tl.NEW_PICTURE,))
    row, _, recovered, document, _ = _le_multi(
        monkeypatch, _two_four_paragraph_pages(), [tl.BOXES, tl.BOXES],
        [tl._raster(), tl._raster(tl.NEW_PICTURE)], [None, pictures],
    )
    assert row.page_outcome == "terminated"
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert row.layout_expert_counts == {"layout_expert:picture_new_inserted": 1}
    ((assembled_id, resource),) = [(k, v) for k, v in recovered.items() if v.status == "resolved"]
    assert run._assembled_source_owners(document)[(1, "le.i0")][0] == assembled_id
    assert resource.slot == assembled_id
    assert Image.open(io.BytesIO(resource.data)).convert("RGB").getpixel((5, 5)) == tl.INK


def test_imprecise_moe_image_on_the_second_page_is_cut_with_the_expert_box_of_that_page(
    monkeypatch,
) -> None:
    """Region edits are per page: page 1's MoE image (parser id `n3`) takes page 1's expert box
    (IoU 0.49 with the MoE box), and recovery cuts it from page 1's raster under ordinal 1."""
    merge = tl._merge([], boxes=(), pictures=(tl.JUST_BELOW_HALF,))
    hypotheses = [
        gold.gold_page(tl.CANONICAL, ordinal=0), gold.gold_page(tl.CANONICAL_IMG, ordinal=1)
    ]
    row, _, recovered, document, _ = _le_multi(
        monkeypatch, hypotheses, [tl.BOXES, {tl.IMG: tl.MOE_IMG_BOX}],
        [tl._raster(), tl._raster(tl.MOE_IMG_BOX)], [None, merge],
    )
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert row.layout_expert_counts == {"layout_expert:picture_region_replaced": 1}
    ((assembled_id, resource),) = [(k, v) for k, v in recovered.items() if v.status == "resolved"]
    assert run._assembled_source_owners(document)[(1, tl.IMG)][0] == assembled_id
    assert (resource.pixel_width, resource.pixel_height) == (800, 147)  # the expert's box
    assert Image.open(io.BytesIO(resource.data)).convert("RGB").getpixel((5, 5)) == tl.INK


def test_new_picture_page_counts_its_raster_for_the_materialization_dpi(monkeypatch) -> None:
    pictures = tl._merge([], boxes=(), pictures=(tl.NEW_PICTURE,))
    row, *_ = _le_multi(
        monkeypatch, _two_four_paragraph_pages(), [tl.BOXES, tl.BOXES],
        [tl._raster(), tl._raster(tl.NEW_PICTURE)], [None, pictures],
        recovered_image_materialization=True,
    )
    assert "recovered_image:raster_dpi_unverified" not in row.recovered_image_counts


def test_layout_expert_counts_sum_over_pages_and_none_pages_add_nothing(monkeypatch) -> None:
    pictures = tl._merge([], boxes=(), pictures=(tl.NEW_PICTURE,))
    row, *_ = _le_multi(
        monkeypatch, _two_four_paragraph_pages(), [tl.BOXES, tl.BOXES],
        [tl._raster(tl.NEW_PICTURE), tl._raster(tl.NEW_PICTURE)], [pictures, pictures],
    )
    assert row.layout_expert_counts == {"layout_expert:picture_new_inserted": 2}


def test_expert_error_on_one_page_is_counted_and_the_page_is_untouched(monkeypatch) -> None:
    errored = tl._merge([], boxes=(), error="OOM")
    nothing = tl._merge([], boxes=())
    row, *_ = _le_multi(
        monkeypatch, _two_four_paragraph_pages(), [tl.BOXES, tl.BOXES],
        [tl._raster(), tl._raster()], [nothing, errored],
    )
    assert row.layout_expert_counts == {"layout_expert:expert_error": 1}
    clean, *_ = _le_multi(
        monkeypatch, _two_four_paragraph_pages(), [tl.BOXES, tl.BOXES],
        [tl._raster(), tl._raster()], [nothing, nothing],
    )
    assert clean.layout_expert_counts == {}
    assert clean.envelope.ast.ast_hash == row.envelope.ast.ast_hash


def test_new_table_on_the_second_page_drops_the_regions_of_the_paragraphs_it_replaced(
    monkeypatch,
) -> None:  # Review Focus 1, multi-page: the region drop happens before recovery on THAT page
    merge = tl._merge([tl._reading()])
    row, *_ = _le_multi(
        monkeypatch, _two_four_paragraph_pages(), [tl.BOXES, tl.BOXES],
        [tl._raster(), tl._raster()], [None, merge],
    )
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert row.layout_expert_counts["layout_expert:table_new_inserted"] == 1
    assert row.layout_expert_counts["layout_expert:regions_dropped"] == 2  # n5 and its run n6


# --- story rescue ---------------------------------------------------------------------------

_FOOTER_MERGE = tl._merge([], boxes=(), footers=[tl.FOOTER_BOX], story_classes=("page_footer",))


def _story_pages(*words):
    """One six-paragraph `word-visual-v1` page per word; the paragraphs read `<word> a` ...,
    so pages of different words get different footers (digits would be normalised away)."""
    pages = []
    for ordinal, word in enumerate(words):
        raw = tl._raw("visual_v1/valid/header_footer_default.json")
        template = raw["sections"][0]["children"][0]
        raw["sections"][0]["headers"] = []
        raw["sections"][0]["footers"] = []
        kids = [
            tl._paragraph(f"p{i + 1}", f"r{i + 1}", f"{word} {letter}", template)
            for i, letter in enumerate("abcdef")
        ]
        canonical, _ = tl._page_from(raw, [], replace_children=kids)
        pages.append(gold.gold_page(canonical, ordinal=ordinal))
    return pages


def _story_run(monkeypatch, words, merges, **kwargs):
    return _le_multi(
        monkeypatch, _story_pages(*words), [tl.STORY_BOXES] * len(words),
        [tl._raster()] * len(words), merges, **kwargs,
    )


def _footers(result) -> list[list[str]]:
    return [
        [p["children"][0]["text"] for p in footer["children"]]
        for section in result.ast["sections"] for footer in section.get("footers", [])
    ]


def test_story_move_that_builds_is_kept_and_not_counted_as_a_fallback(monkeypatch) -> None:
    row, calls, _, _, result = _story_run(monkeypatch, ("Same",) * 3, [_FOOTER_MERGE] * 3)
    assert calls == 1
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert row.layout_expert_counts["layout_expert:story_created_footer"] == 3
    assert _FALLBACK not in row.layout_expert_counts
    assert row.profile == "word-visual-v1"  # a story the merge made lifts the profile
    assert _footers(result) == [["Same e", "Same f"]]


def test_story_move_that_breaks_the_strict_build_is_rebuilt_without_it_and_counted(
    monkeypatch,
) -> None:
    # four different footers: no first / odd-even pattern fits, STORY_UNRESOLVED (three pages
    # would still fit "even_first")
    words = ("Aaa", "Bbb", "Ccc", "Ddd")
    moved, calls, _, _, result = _story_run(monkeypatch, words, [_FOOTER_MERGE] * 4)
    assert calls == 2
    assert moved.envelope.axes.ast_status == "strict_valid", moved.envelope.ast.failure_report
    assert moved.layout_expert_counts[_FALLBACK] == 1
    assert not any(k.startswith("layout_expert:story_created") for k in moved.layout_expert_counts)
    assert _footers(result) == []
    no_classes = [lem.MergeInput(_FOOTER_MERGE.expert, (), 0, ())] * 4
    plain, plain_calls, *_ = _story_run(monkeypatch, words, no_classes)
    assert plain_calls == 1 and _FALLBACK not in plain.layout_expert_counts
    assert moved.envelope.ast.ast_hash == plain.envelope.ast.ast_hash


def test_story_rescue_needs_a_story_that_was_created(monkeypatch) -> None:
    """A failing build without a story move is not the story's fault: no second build."""
    calls = fail_builds(monkeypatch, calls_to_fail={1})
    nothing = tl._merge([], boxes=())
    row, *_ = _le_multi(
        monkeypatch, _two_four_paragraph_pages(), [tl.BOXES, tl.BOXES],
        [tl._raster(), tl._raster()], [nothing, nothing],
    )
    assert len(calls) == 1
    assert row.envelope.axes.ast_status == "failed"
    assert _FALLBACK not in row.layout_expert_counts


def test_story_move_that_breaks_the_assembly_is_rebuilt_without_it_and_counted(
    monkeypatch,
) -> None:
    assembles = assembly_violation_once(monkeypatch)
    row, calls, *_ = _story_run(monkeypatch, ("Same",) * 3, [_FOOTER_MERGE] * 3)
    assert len(assembles) == 2 and calls == 1  # the raising build never reached the builder
    assert row.page_outcome == "terminated"
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert row.layout_expert_counts[_FALLBACK] == 1
    assert "layout_expert:story_created_footer" not in row.layout_expert_counts


def test_assembly_violation_without_a_story_move_is_not_rescued(monkeypatch) -> None:
    assembles = assembly_violation_once(monkeypatch)
    nothing = tl._merge([], boxes=())
    row, calls, *_ = _le_multi(
        monkeypatch, _two_four_paragraph_pages(), [tl.BOXES, tl.BOXES],
        [tl._raster(), tl._raster()], [nothing, nothing],
    )
    assert len(assembles) == 1 and calls == 0
    assert row.page_outcome == "AssemblyInvariantViolation"
    assert row.layout_expert_counts == {}


def _story_canonicals(*words):
    out = []
    for word in words:
        raw = tl._raw("visual_v1/valid/header_footer_default.json")
        template = raw["sections"][0]["children"][0]
        raw["sections"][0]["headers"] = []
        raw["sections"][0]["footers"] = []
        kids = [
            tl._paragraph(f"p{i + 1}", f"r{i + 1}", f"{word} {letter}", template)
            for i, letter in enumerate("abcdef")
        ]
        out.append(tl._page_from(raw, [], replace_children=kids)[0])
    return out


def test_story_fallback_then_snap_fallback_builds_at_most_three_times_and_keeps_both_counts(
    monkeypatch,
) -> None:  # Review Focus 6
    words = ("Aaa", "Bbb", "Ccc", "Ddd")  # build 1: STORY_UNRESOLVED
    canonicals = _story_canonicals(*words)
    margin = [72_000, 77_000, 72_000, 77_000]  # every seam is 5 pt off: the snap edits all three

    def edit_page(k, page):
        values = {**_SEC_BASE, "/margins/left_mpt": margin[k]}
        return replace(page, accepted_tokens=(1,), typed_predictions=tuple(
            {"local_node_id": "dn0", "node_type": "section", "pointer": p, "head_id": "h",
             "value": v} for p, v in values.items()
        ))

    def hypothesis_for(page, ordinal):
        canonical = json.loads(json.dumps(canonicals[ordinal]))
        for prediction in page.typed_predictions:
            path = _SEC_CANONICAL_POINTERS.get(prediction["pointer"])
            if path is not None:
                canonical["sections"][0][path[0]][path[1]] = prediction["value"]
        return gold.gold_page(canonicalize(canonical), ordinal=ordinal)

    fail_builds(monkeypatch, calls_to_fail={2})  # build 2 (snapped, no stories) fails as well
    row, calls, _, _, result = _le_multi(
        monkeypatch, [gold.gold_page(c, ordinal=k) for k, c in enumerate(canonicals)],
        [tl.STORY_BOXES] * 4, [tl._raster()] * 4, [_FOOTER_MERGE] * 4,
        edit_page=edit_page, hypothesis_for=hypothesis_for, section_geometry_snap=True,
    )
    assert calls == 3  # snapped + stories, snapped, neither: no more
    assert row.page_outcome == "terminated"
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert row.section_geometry_snap_counts[_SNAP + "applied"] == 3
    assert row.section_geometry_snap_counts[_SNAP + "fallback_strict_failed"] == 1
    # the row is the LAST attempt (unsnapped, no stories): it still says the stories were rescued
    assert row.layout_expert_counts[_FALLBACK] == 1
    assert not any(k.startswith("layout_expert:story_created") for k in row.layout_expert_counts)
    assert _footers(result) == []
    assert row.assembler_summary["refusal_codes"]["SEC"] == 3  # no snap in the last build


def test_snap_fallback_without_a_story_move_builds_twice_and_counts_no_story_fallback(
    monkeypatch,
) -> None:
    """The two rescues are independent: a failure with no story made is the snap's alone."""
    pages = [gold.gold_page(c, ordinal=k) for k, c in enumerate(_story_canonicals("Aaa", "Aaa"))]
    nothing = lem.MergeInput(_FOOTER_MERGE.expert, (), 0, ())
    margin = [72_000, 77_000]

    def edit_page(k, page):
        values = {**_SEC_BASE, "/margins/left_mpt": margin[k]}
        return replace(page, accepted_tokens=(1,), typed_predictions=tuple(
            {"local_node_id": "dn0", "node_type": "section", "pointer": p, "head_id": "h",
             "value": v} for p, v in values.items()
        ))

    fail_builds(monkeypatch, calls_to_fail={1})
    row, calls, *_ = _le_multi(
        monkeypatch, pages, [tl.STORY_BOXES] * 2, [tl._raster()] * 2, [nothing, nothing],
        edit_page=edit_page, section_geometry_snap=True,
    )
    assert calls == 2
    assert row.section_geometry_snap_counts[_SNAP + "fallback_strict_failed"] == 1
    assert _FALLBACK not in row.layout_expert_counts


def _off_scenario(monkeypatch, **kwargs):
    """A four-paragraph page and an image page, rasters, materialization and the snap on."""
    hypotheses = [
        gold.gold_page(tl.CANONICAL, ordinal=0), gold.gold_page(tl.CANONICAL_IMG, ordinal=1)
    ]
    boxes = [tl.BOXES, {tl.IMG: tl.MOE_IMG_BOX}]
    row, *_ = _le_multi_plain(
        monkeypatch, hypotheses, boxes, [tl._raster(), tl._raster(tl.MOE_IMG_BOX)],
        recovered_image_materialization=True, image_region_snap=True, section_geometry_snap=True,
        **kwargs,
    )
    return row


def _le_multi_plain(monkeypatch, hypotheses, boxes, rasters, **kwargs):
    """`_le_multi` without the `layout_expert` argument at all (what the code did before)."""
    pairs = [_le_page(h, b) for h, b in zip(hypotheses, boxes, strict=True)]
    ids: dict[str, str] = {}
    for _, page_ids in pairs:
        ids.update(page_ids)
    monkeypatch.setattr(
        run.sa, "page_hypothesis", lambda page, **kw: hypotheses[kw["page_input"].page_ordinal]
    )
    monkeypatch.setattr(run.sa, "parser_local_ids_by_model_id", lambda page, **kw: ids)
    row = run.process_model_pages(
        [page for page, _ in pairs], vocabulary=None, tokenizer=None, document_id="doc",
        rasters=rasters, headless_defaults=False, table_geometry=False, **kwargs,
    )
    return (row,)


def test_layout_expert_none_leaves_the_multi_page_row_exactly_as_before(monkeypatch) -> None:
    default = _off_scenario(monkeypatch)
    explicit = _off_scenario(monkeypatch, layout_expert=None)
    assert default == explicit
    assert default.layout_expert_counts is None
    # the values on the code before this change (HEAD e4cec6c1), pinned as literals
    assert default.page_outcome == "terminated" and default.profile == "word-core-v0"
    assert default.envelope.ast.ast_hash == (
        "sha256:9d8bed4b9bbf0988a685576c8739f9cc9f18895dda1ebdda90f228a064bcb301"
    )
    assert default.page_outcomes == ("terminated", "terminated")
    assert default.assembler_summary == {
        "joins_accepted": 1, "joins_refused": 1, "refusal_codes": {"PARA": 1},
    }
    assert {f.name: getattr(default, f.name) for f in dataclasses.fields(run.ChainRow)
            if f.name.endswith("_counts") and f.name != "layout_expert_counts"} == {
        "policy_counts": None, "geometry_counts": None,
        "recovered_image_counts": {"recovered_image:size_set": 1},
        "story_dedup_counts": {}, "page_geometry_counts": None,
        "runaway_row_repair_counts": None, "language_detect_counts": None,
        "page_number_fields_counts": None, "autolink_counts": None, "leader_fill_counts": None,
        "image_region_snap_counts": {"image_region_snap:left_as_predicted": 1},
        "run_typography_snap_counts": None, "tab_stops_counts": None,
        "leader_fill_v1_counts": None, "table_grid_geometry_counts": None,
        "table_reader_counts": None,
        "section_geometry_snap_counts": {"section_geometry_snap:refused_unknown": 1},
        "oversized_story_counts": None, "story_repetition_counts": None,
    }


# --- an exception in the merge never costs the document (RFC004-ERRATA-016 E2 rule 4) -------


def _no_expert_hash(monkeypatch):
    row, *_ = _le_multi(
        monkeypatch, _two_four_paragraph_pages(), [tl.BOXES, tl.BOXES],
        [tl._raster(), tl._raster()], None,
    )
    return row.envelope.ast.ast_hash


def test_exception_in_the_merge_of_one_page_leaves_that_page_as_without_the_expert(
    monkeypatch,
) -> None:
    expected = _no_expert_hash(monkeypatch)
    real = lem.apply

    def boom_on_the_second_page(hypothesis, merge, **kwargs):
        if merge.new_table_readings:
            raise RuntimeError("the merge broke")
        return real(hypothesis, merge, **kwargs)

    first, second = tl._merge([], boxes=()), tl._merge([tl._reading()])
    monkeypatch.setattr(lem, "apply", boom_on_the_second_page)
    row, *_ = _le_multi(
        monkeypatch, _two_four_paragraph_pages(), [tl.BOXES, tl.BOXES],
        [tl._raster(), tl._raster()], [first, second],
    )
    assert row.page_outcome == "terminated", row
    assert row.layout_expert_counts == {"layout_expert:merge_error": 1}
    assert row.envelope.ast.ast_hash == expected


def test_new_image_without_an_owner_rebuilds_the_document_without_the_expert(monkeypatch) -> None:
    expected = _no_expert_hash(monkeypatch)
    real = run._assembled_source_owners
    monkeypatch.setattr(
        run, "_assembled_source_owners",
        lambda document: {k: v for k, v in real(document).items() if k[1] != "le.i0"},
    )
    pictures = tl._merge([], boxes=(), pictures=(tl.NEW_PICTURE,))
    row, *_ = _le_multi(
        monkeypatch, _two_four_paragraph_pages(), [tl.BOXES, tl.BOXES],
        [tl._raster(), tl._raster(tl.NEW_PICTURE)], [None, pictures],
    )
    assert row.page_outcome == "terminated", row
    assert row.layout_expert_counts == {"layout_expert:merge_error": 1}
    assert row.envelope.ast.ast_hash == expected


# --- oversized-story-to-body.v0 and story-from-repetition.v0 (RFC004-ERRATA-021, RATIFIED) ---
# Trees are corpus pages with invented words; the token counts are patched in (the fake sealed
# pages have no token stream). Everything from the rules on is the real chain.

from unflatten.eval.builder_chain import oversized_story_to_body as osb  # noqa: E402
from unflatten.eval.builder_chain import story_from_repetition as sfr  # noqa: E402

_OSB, _SFR = "oversized_story:", "story_repetition:"
_RULES_ON = {"oversized_story_to_body": True, "story_from_repetition": True}
_HEAD_TOP, _SECOND_TOP, _MID_TOP, _FOOT_TOP = 20_000, 70_000, 400_000, 920_000


def _rules_run(monkeypatch, pages, *, rasters=None, merges=None, **kwargs):
    """`_le_multi` over `edge_page` results, the expert off."""
    return _le_multi(
        monkeypatch, [h for h, _ in pages], [b for _, b in pages],
        [tl._raster()] * len(pages) if rasters is None else rasters, merges, **kwargs,
    )


def _repeated_top_pages():
    """A top paragraph in the header on page 0 and in the body on pages 1 and 2."""
    top = ("Amber lantern.", _HEAD_TOP)
    return [
        edge_page(0, header=[top], body=[("Delta orchard.", _MID_TOP)]),
        edge_page(1, body=[top, ("Quiet harbour.", _MID_TOP)]),
        edge_page(2, body=[top, ("Copper meadow.", _MID_TOP)]),
    ]


def _both_rules_pages():
    """Page 0: an oversized header (part 1 moves it); every page: the same bottom paragraph in
    the body (part 2 moves it into a footer)."""
    foot = ("Shared colophon.", _FOOT_TOP)
    return [
        edge_page(
            0, header=[("Amber lantern.", _HEAD_TOP), ("Birch ledger.", _SECOND_TOP)],
            body=[("Delta orchard.", _MID_TOP), foot],
        ),
        edge_page(1, body=[("Quiet harbour.", _MID_TOP), foot]),
        edge_page(2, body=[("Copper meadow.", _MID_TOP), foot]),
    ]


def _plain_pages():
    return [
        edge_page(0, body=[("Delta orchard.", _MID_TOP)]),
        edge_page(1, body=[("Quiet harbour.", _MID_TOP)]),
    ]


def _story_texts(result, key: str) -> list[list[str]]:
    return [
        [p["children"][0]["text"] for p in story["children"]]
        for section in result.ast["sections"] for story in section.get(key, [])
    ]


def _body_text(result) -> str:
    return " ".join(
        child.get("text") or ""
        for section in result.ast["sections"]
        for paragraph in section["children"]
        for child in paragraph["children"]
    )


def _without_story_counts(row):
    return replace(row, oversized_story_counts=None, story_repetition_counts=None)


def test_process_model_pages_story_rules_off_runs_nothing_new_and_counts_are_none(
    monkeypatch,
) -> None:
    called: list[str] = []
    monkeypatch.setattr(run.osb, "apply", lambda *a, **k: called.append("osb"))
    monkeypatch.setattr(run.sfr, "apply", lambda *a, **k: called.append("sfr"))
    monkeypatch.setattr(run.sb, "run_token_counts", lambda *a, **k: called.append("tokens"))
    monkeypatch.setattr(run.sb, "PageRaster", lambda *a, **k: called.append("raster"))

    default, calls, *_ = _rules_run(monkeypatch, _repeated_top_pages())
    explicit, *_ = _rules_run(
        monkeypatch, _repeated_top_pages(), oversized_story_to_body=False,
        story_from_repetition=False,
    )

    assert called == [] and calls == 1
    assert default == explicit
    assert default.oversized_story_counts is None and default.story_repetition_counts is None


def test_process_model_pages_story_from_repetition_without_oversized_raises_value_error() -> None:
    with pytest.raises(ValueError, match="story-from-repetition.v0 requires"):
        run.process_model_pages(
            [_terminated_page("b#0")], vocabulary=None, tokenizer=None, document_id="doc",
            story_from_repetition=True,
        )


def test_process_model_pages_story_rules_nothing_to_move_builds_once_with_the_off_hash(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 5)
    off, *_ = _rules_run(monkeypatch, _plain_pages())
    on, calls, *_ = _rules_run(monkeypatch, _plain_pages(), **_RULES_ON)

    assert calls == 1
    assert on.oversized_story_counts == {} and on.story_repetition_counts == {}
    assert on.envelope.ast.ast_hash is not None
    assert on.envelope.ast.ast_hash == off.envelope.ast.ast_hash


def test_process_model_pages_oversized_alone_leaves_repetition_counts_none(monkeypatch) -> None:
    tokens_per_run(monkeypatch, 200)
    row, *_ = _rules_run(monkeypatch, _repeated_top_pages(), oversized_story_to_body=True)

    assert row.oversized_story_counts[_OSB + "moved_header"] == 1
    assert row.story_repetition_counts is None


def test_process_model_pages_oversized_header_goes_into_the_body_and_keeps_its_image(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 200)
    pages = lambda: [edge_page(  # noqa: E731
        0, header=[("Birch ledger.", _SECOND_TOP)], body=[("Delta orchard.", _MID_TOP)],
        header_image_top=_HEAD_TOP,
    )]
    rasters = [tl._raster(box(_HEAD_TOP))]
    off, _, off_recovered, _, off_result = _rules_run(monkeypatch, pages(), rasters=rasters)
    on, calls, recovered, _, result = _rules_run(
        monkeypatch, pages(), rasters=rasters, oversized_story_to_body=True,
    )

    assert calls == 1
    assert _story_texts(off_result, "headers") != []
    assert on.envelope.axes.ast_status == "strict_valid", on.envelope.ast.failure_report
    assert _story_texts(result, "headers") == []
    body = _body_text(result)
    assert "Birch ledger." in body and "See figure: " in body and "Delta orchard." in body
    assert len(recovered) == len(off_recovered) == 1
    assert [r.status for r in recovered.values()] == ["resolved"]
    assert on.oversized_story_counts[_OSB + "moved_header"] == 1
    assert on.oversized_story_counts[_OSB + "blocks_moved_header"] == 2


def test_process_model_pages_repeated_top_paragraph_becomes_one_header(monkeypatch) -> None:
    tokens_per_run(monkeypatch, 5)
    row, calls, _, _, result = _rules_run(monkeypatch, _repeated_top_pages(), **_RULES_ON)

    assert calls == 1
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert row.profile == "word-visual-v1"
    assert _story_texts(result, "headers") == [["Amber lantern."]]
    assert "Amber lantern." not in _body_text(result)
    assert row.story_repetition_counts[_SFR + "story_created_header"] == 2


def test_process_model_pages_story_made_by_repetition_lifts_the_profile(monkeypatch) -> None:
    """No page emitted a story, so only the rule's own count can lift the profile."""
    tokens_per_run(monkeypatch, 5)
    pages = lambda: [  # noqa: E731
        edge_page(k, body=[("Amber lantern.", _HEAD_TOP), (text, _MID_TOP)])
        for k, text in enumerate(("Delta orchard.", "Quiet harbour.", "Copper meadow."))
    ]
    off, *_ = _rules_run(monkeypatch, pages())
    on, calls, _, _, result = _rules_run(monkeypatch, pages(), **_RULES_ON)

    assert off.profile == "word-core-v0"
    assert on.profile == "word-visual-v1"
    assert calls == 1
    assert on.envelope.axes.ast_status == "strict_valid", on.envelope.ast.failure_report
    assert _story_texts(result, "headers") == [["Amber lantern."]]


def test_process_model_pages_oversized_header_does_not_anchor_repetition(monkeypatch) -> None:
    """Part 1 runs first: the header it emptied is no anchor for page 1. The control (part 1
    doing nothing) shows that the same header would have moved page 1's paragraph."""
    tokens_per_run(monkeypatch, 200)
    top = ("Amber lantern.", _HEAD_TOP)
    pages = lambda: [  # noqa: E731
        edge_page(0, header=[top], body=[("Delta orchard.", _MID_TOP)]),
        edge_page(1, body=[top, ("Quiet harbour.", _MID_TOP)]),
    ]
    row, *_ = _rules_run(monkeypatch, pages(), **_RULES_ON)
    monkeypatch.setattr(
        run.osb, "apply", lambda hypotheses, sources, *, tokenizer: (tuple(hypotheses), {})
    )
    control, *_ = _rules_run(monkeypatch, pages(), **_RULES_ON)

    assert row.oversized_story_counts[_OSB + "moved_header"] == 1
    assert row.story_repetition_counts == {}
    assert control.story_repetition_counts[_SFR + "story_created_header"] == 1


def test_process_model_pages_story_rules_strict_failure_returns_the_off_row_and_counts(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 200)
    off, *_ = _rules_run(monkeypatch, _both_rules_pages())
    calls = fail_builds(monkeypatch, calls_to_fail={1})
    on, *_ = _rules_run(monkeypatch, _both_rules_pages(), **_RULES_ON)

    assert len(calls) == 2
    assert _without_story_counts(on) == off
    assert on.oversized_story_counts[_OSB + "moved_header"] == 1
    assert on.oversized_story_counts[_OSB + "fallback_strict_failed"] == 1
    assert on.story_repetition_counts[_SFR + "story_created_footer"] == 3
    assert on.story_repetition_counts[_SFR + "fallback_strict_failed"] == 1
    assert not any("fallback_assembly_invariant" in k for k in on.oversized_story_counts)


def test_process_model_pages_story_rules_fallback_counts_only_the_policy_that_moved(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 5)
    off, *_ = _rules_run(monkeypatch, _repeated_top_pages())
    calls = fail_builds(monkeypatch, calls_to_fail={1})
    on, *_ = _rules_run(monkeypatch, _repeated_top_pages(), **_RULES_ON)

    assert len(calls) == 2
    assert _without_story_counts(on) == off
    assert on.oversized_story_counts == {_OSB + "kept_small_header": 1}
    assert on.story_repetition_counts[_SFR + "fallback_strict_failed"] == 1


def test_process_model_pages_story_rules_assembly_violation_returns_the_off_row_and_counts(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 200)
    off, *_ = _rules_run(monkeypatch, _both_rules_pages())
    assembles = assembly_violation_once(monkeypatch)
    on, calls, *_ = _rules_run(monkeypatch, _both_rules_pages(), **_RULES_ON)

    assert len(assembles) == 2 and calls == 1  # the raising build never reached the builder
    assert _without_story_counts(on) == off
    assert on.oversized_story_counts[_OSB + "fallback_assembly_invariant"] == 1
    assert on.story_repetition_counts[_SFR + "fallback_assembly_invariant"] == 1
    assert not any("fallback_strict_failed" in k for k in on.story_repetition_counts)


def test_process_model_pages_story_rules_no_move_failing_build_is_not_rebuilt(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 5)
    calls = fail_builds(monkeypatch, calls_to_fail={1})
    row, *_ = _rules_run(monkeypatch, _plain_pages(), **_RULES_ON)

    assert len(calls) == 1
    assert row.envelope.axes.ast_status == "failed"
    assert row.oversized_story_counts == {} and row.story_repetition_counts == {}


def _both_rescues_run(monkeypatch):
    """Four pages on which the story rescue and the snap rescue fire if the builds fail; returns
    a function that runs them with the rules on."""
    tokens_per_run(monkeypatch, 5)
    words = ("Aaa", "Bbb", "Ccc", "Ddd")
    canonicals = []
    for canonical in _story_canonicals(*words):
        canonical = json.loads(json.dumps(canonical))
        canonical["sections"][0]["children"][0]["children"][0]["text"] = "Masthead"
        canonicals.append(canonicalize(canonical))
    margin = [72_000, 77_000, 72_000, 77_000]

    def edit_page(k, page):
        values = {**_SEC_BASE, "/margins/left_mpt": margin[k]}
        return replace(page, accepted_tokens=(1,), typed_predictions=tuple(
            {"local_node_id": "dn0", "node_type": "section", "pointer": p, "head_id": "h",
             "value": v} for p, v in values.items()
        ))

    def hypothesis_for(page, ordinal):
        canonical = json.loads(json.dumps(canonicals[ordinal]))
        for prediction in page.typed_predictions:
            path = _SEC_CANONICAL_POINTERS.get(prediction["pointer"])
            if path is not None:
                canonical["sections"][0][path[0]][path[1]] = prediction["value"]
        return gold.gold_page(canonicalize(canonical), ordinal=ordinal)

    return lambda: _le_multi(
        monkeypatch, [gold.gold_page(c, ordinal=k) for k, c in enumerate(canonicals)],
        [tl.STORY_BOXES] * 4, [tl._raster()] * 4, [_FOOTER_MERGE] * 4,
        edit_page=edit_page, hypothesis_for=hypothesis_for, section_geometry_snap=True,
        **_RULES_ON,
    )


def test_process_model_pages_story_rules_with_both_rescues_failing_build_at_most_six_times(
    monkeypatch,
) -> None:
    """Every build fails: stories + snap, snap, neither -- once with the rules and once
    without them."""
    run_pages = _both_rescues_run(monkeypatch)
    calls = fail_builds(monkeypatch, calls_to_fail=set(range(1, 20)))
    row, *_ = run_pages()

    assert len(calls) == 6
    assert row.envelope.axes.ast_status == "failed"
    assert row.story_repetition_counts[_SFR + "story_created_header"] == 4
    assert row.story_repetition_counts[_SFR + "fallback_strict_failed"] == 1
    assert row.section_geometry_snap_counts[_SNAP + "fallback_strict_failed"] == 1
    assert row.layout_expert_counts[_FALLBACK] == 1
    assert not any("fallback" in k for k in row.oversized_story_counts)


@pytest.mark.parametrize(("module", "prefix"), [(osb, _OSB), (sfr, _SFR)])
def test_process_model_pages_story_rule_that_raises_is_counted_and_the_pages_stay(
    monkeypatch, caplog: pytest.LogCaptureFixture, module, prefix,
) -> None:
    tokens_per_run(monkeypatch, 5)
    off, *_ = _rules_run(monkeypatch, _plain_pages())
    raised: list[int] = []

    def broken(*args, **kwargs):
        raised.append(1)
        raise RuntimeError("amber lantern")

    monkeypatch.setattr(module, "apply", broken)
    with caplog.at_level("WARNING", logger=run.__name__):
        row, calls, *_ = _rules_run(monkeypatch, _plain_pages(), **_RULES_ON)

    assert raised == [1] and calls == 1
    counts = {_OSB: row.oversized_story_counts, _SFR: row.story_repetition_counts}[prefix]
    assert counts == {prefix + "rule_error": 1}
    assert row.envelope.ast.ast_hash == off.envelope.ast.ast_hash
    (record,) = [r for r in caplog.records if r.name == run.__name__]
    assert "RuntimeError" in record.getMessage() and module.POLICY_ID in record.getMessage()
    assert "amber" not in record.getMessage() and record.exc_info is None


@pytest.mark.parametrize(
    ("rule", "outcome", "moved"),
    [
        (osb, "moved_header", True), (osb, "moved_footer", True),
        (sfr, "story_created_header", True), (sfr, "story_extended_footer", True),
        (osb, "kept_small_header", False), (sfr, "refused_whole_body_footer", False),
    ],
)
def test_rules_that_moved_names_a_rule_only_for_a_move(rule, outcome, moved) -> None:
    counts = {rule.COUNT_PREFIX + outcome: 1}
    pair = (counts, None) if rule is osb else (None, counts)

    assert run._rules_that_moved(*pair) == ({rule.POLICY_ID} if moved else set())


class _WordTokenizer:
    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))


def _capture_sources(monkeypatch) -> list:
    seen: list = []
    real = run.osb.apply

    def capture(hypotheses, sources, *, tokenizer):
        seen.extend(sources)
        return real(hypotheses, sources, tokenizer=tokenizer)

    monkeypatch.setattr(run.osb, "apply", capture)
    return seen


def test_process_model_pages_story_sources_hold_the_boxes_after_the_expert(monkeypatch) -> None:
    """A new expert picture has a box, the paragraphs a new expert table replaced have none."""
    tokens_per_run(monkeypatch, 5)
    sources = _capture_sources(monkeypatch)
    merge = tl._merge([tl._reading()], pictures=(tl.NEW_PICTURE,))
    row, *_ = _le_multi(
        monkeypatch, _two_four_paragraph_pages(), [tl.BOXES, tl.BOXES],
        [tl._raster(), tl._raster(tl.NEW_PICTURE)], [None, merge],
        tokenizer=_WordTokenizer(), **_RULES_ON,
    )

    # the new table's runs are in no token stream: the rules encode them
    assert row.oversized_story_counts == {} and row.story_repetition_counts == {}

    assert len(sources) == 2
    assert sources[0].boxes == tl.BOXES
    assert sources[1].boxes == {
        "n1": tl.BOXES["n1"], "n7": tl.BOXES["n7"], "le.i0": tl.NEW_PICTURE,
        "le.t0": tl.CROP_PPM,
    }
    assert set(sources[1].run_tokens.values()) == {5}


def test_process_model_pages_story_sources_take_the_expert_box_of_a_moe_image(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 5)
    sources = _capture_sources(monkeypatch)
    merge = tl._merge([], boxes=(), pictures=(tl.JUST_BELOW_HALF,))
    _le_multi(
        monkeypatch, [gold.gold_page(tl.CANONICAL_IMG, ordinal=0)], [{tl.IMG: tl.MOE_IMG_BOX}],
        [tl._raster(tl.MOE_IMG_BOX)], [merge], **_RULES_ON,
    )

    assert sources[0].boxes == {tl.IMG: tl.JUST_BELOW_HALF}


def test_process_model_pages_page_that_did_not_parse_has_no_story_source(monkeypatch) -> None:
    tokens_per_run(monkeypatch, 5)
    sources = _capture_sources(monkeypatch)
    canonical = gold.load("valid/minimal_paragraph.json")

    def fake(page, **kw):
        if page.document_bundle_id == "b#1":
            raise run.PageStreamInvalid("forced")
        return gold.gold_page(canonical, ordinal=kw["page_input"].page_ordinal)

    monkeypatch.setattr(run.sa, "page_hypothesis", fake)
    monkeypatch.setattr(run.sa, "parser_local_ids_by_model_id", lambda page, **kw: {})
    row = run.process_model_pages(
        [
            _terminated_page("b#0"), _terminated_page("b#1"),
            sealed.PageDecodeResult(document_bundle_id="b#2", outcome="max_steps_exceeded"),
        ],
        vocabulary=None, tokenizer=None, document_id="doc", **_RULES_ON,
    )

    assert row.page_outcomes == ("terminated", "PageStreamInvalid", "max_steps_exceeded")
    assert sources[0] is not None and sources[1:] == [None, None]


# --- pictures: the pages' rasters (the repetition rule matches pictures only if they look alike)


def _picture_pages():
    return [
        edge_page(k, body=[(word, _MID_TOP)], body_image_top=_HEAD_TOP)
        for k, word in enumerate(("Delta orchard.", "Quiet harbour.", "Copper meadow."))
    ]


def _same_pictures():
    return [tl._raster(box(_HEAD_TOP))] * 3


def _different_pictures():
    """Page k inks its own third of the box the three pictures share."""
    return [
        tl._raster((tl.X0 + k * 200_000, _HEAD_TOP, tl.X0 + k * 200_000 + 150_000, 60_000))
        for k in range(3)
    ]


def _story_images(document) -> int:
    return sum(
        node.node_type == "inline_image"
        for story in document.stories for node in _walk_nodes(story.node)
    )


def test_process_model_pages_same_picture_on_every_page_becomes_one_header(monkeypatch) -> None:
    tokens_per_run(monkeypatch, 5)
    row, calls, recovered, document, result = _rules_run(
        monkeypatch, _picture_pages(), rasters=_same_pictures(), **_RULES_ON
    )

    assert calls == 1
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert row.story_repetition_counts[_SFR + "story_created_header"] == 3
    (section,) = result.ast["sections"]
    (header,) = section["headers"]
    assert [c["type"] for c in header["children"][0]["children"]] == ["inline_image"]
    assert [r.status for r in recovered.values()] == ["resolved"] * 3
    assert _story_images(document) == 3


def test_process_model_pages_different_pictures_at_one_place_stay_in_the_body(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 5)
    row, calls, recovered, document, _ = _rules_run(
        monkeypatch, _picture_pages(), rasters=_different_pictures(), **_RULES_ON
    )

    assert calls == 1
    assert row.story_repetition_counts == {}
    assert document.stories == ()
    assert [r.status for r in recovered.values()] == ["resolved"] * 3


def test_process_model_pages_pictures_without_rasters_do_not_move(monkeypatch) -> None:
    tokens_per_run(monkeypatch, 5)
    sources = _capture_sources(monkeypatch)
    row, _, _, document, _ = _rules_run(
        monkeypatch, _picture_pages(), rasters=[None] * 3, **_RULES_ON
    )

    assert [s.raster for s in sources] == [None] * 3
    assert row.story_repetition_counts == {}
    assert document.stories == ()


def test_process_model_pages_picture_in_a_moved_header_of_page_2_is_cut_from_page_2(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 200)
    pages = [
        edge_page(0, body=[("Delta orchard.", _MID_TOP)]),
        edge_page(
            1, header=[("Birch ledger.", _SECOND_TOP)], body=[("Quiet harbour.", _MID_TOP)],
            header_image_top=_HEAD_TOP,
        ),
    ]
    rasters = [tl._raster(), tl._raster(box(_HEAD_TOP))]
    row, calls, recovered, document, _ = _rules_run(
        monkeypatch, pages, rasters=rasters, oversized_story_to_body=True
    )

    assert calls == 1
    assert row.oversized_story_counts[_OSB + "moved_header"] == 1
    assert document.stories == ()
    ((assembled_id, resource),) = recovered.items()
    (image_id,) = [
        n.local_id for s in pages[1][0].sections for n in tl._walk(s)
        if n.node_type == "inline_image"
    ]
    assert run._assembled_source_owners(document)[(1, image_id)] == (assembled_id, "inline_image")
    assert resource.status == "resolved"
    assert Image.open(io.BytesIO(resource.data)).convert("RGB").getpixel((5, 5)) == tl.INK


# --- the rules never cost another rescue (plan D3) ------------------------------------------


def _capture_sources_per_build(monkeypatch) -> list[list]:
    """The page sources of every build that ran the rules."""
    seen: list[list] = []
    real = run.osb.apply

    def capture(hypotheses, sources, *, tokenizer):
        seen.append(list(sources))
        return real(hypotheses, sources, tokenizer=tokenizer)

    monkeypatch.setattr(run.osb, "apply", capture)
    return seen


def _snapped_run(monkeypatch, pages, **kwargs):
    """`pages` (hypothesis, boxes) with section margins 5 pt off at every seam and the snap on."""
    margin = [72_000, 77_000]

    def edit_page(k, page):
        values = {**_SEC_BASE, "/margins/left_mpt": margin[k % 2]}
        return replace(page, accepted_tokens=(1,), typed_predictions=tuple(
            {"local_node_id": "dn0", "node_type": "section", "pointer": p, "head_id": "h",
             "value": v} for p, v in values.items()
        ))

    def hypothesis_for(page, ordinal):
        hypothesis = pages[ordinal][0]
        typed = {p["pointer"]: p["value"] for p in page.typed_predictions}
        section = hypothesis.sections[0]
        section = dataclasses.replace(
            section, typed={**section.typed, "/margins/left_mpt": typed["/margins/left_mpt"]}
        )
        return dataclasses.replace(hypothesis, sections=(section,))

    return _rules_run(
        monkeypatch, pages, edit_page=edit_page, hypothesis_for=hypothesis_for,
        section_geometry_snap=True, **kwargs,
    )


def _same_top_other_spacing_pages():
    words = ("Delta orchard.", "Quiet harbour.", "Copper meadow.", "Silver birch.")
    return [
        edge_page(
            k, body=[("Amber lantern.", _HEAD_TOP), (word, _MID_TOP)],
            after_mpt={"Amber lantern.": 1_000 * k},
        )
        for k, word in enumerate(words)
    ]


def test_process_model_pages_rules_that_cost_the_snap_give_the_off_row_and_count_it(
    monkeypatch,
) -> None:
    """Four headers that differ in spacing only: the snapped build fails with them, and the snap
    rescue would keep the headers at the price of the three joins."""
    tokens_per_run(monkeypatch, 5)
    sources = _capture_sources_per_build(monkeypatch)
    off, off_calls, *_ = _snapped_run(monkeypatch, _same_top_other_spacing_pages())
    on, calls, *_ = _snapped_run(monkeypatch, _same_top_other_spacing_pages(), **_RULES_ON)

    assert off_calls == 1 and off.assembler_summary["joins_accepted"] >= 3
    assert calls == 3  # snapped + headers, unsnapped + headers, then without the rules
    assert _without_story_counts(on) == off
    assert on.story_repetition_counts[_SFR + "story_created_header"] == 4
    assert on.story_repetition_counts[_SFR + "fallback_other_rescue"] == 1
    assert not any("fallback_strict" in k for k in on.story_repetition_counts)
    assert on.oversized_story_counts == {}
    first, second = sources  # the two builds of the snap rescue share each page's raster
    assert [s.raster for s in first] != [None] * 4
    assert all(a.raster is b.raster for a, b in zip(first, second, strict=True))


def _masthead_footer_run(monkeypatch, **kwargs):
    """Four pages whose expert footers differ (the story rescue fires with or without the rules)
    and whose first paragraph repeats (the repetition rule moves it)."""
    canonicals = []
    for canonical in _story_canonicals("Aaa", "Bbb", "Ccc", "Ddd"):
        canonical = json.loads(json.dumps(canonical))
        canonical["sections"][0]["children"][0]["children"][0]["text"] = "Masthead"
        canonicals.append(canonicalize(canonical))
    return _le_multi(
        monkeypatch, [gold.gold_page(c, ordinal=k) for k, c in enumerate(canonicals)],
        [tl.STORY_BOXES] * 4, [tl._raster()] * 4, [_FOOTER_MERGE] * 4, **kwargs,
    )


def test_process_model_pages_same_rescues_with_and_without_the_rules_keep_the_rules_result(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 5)
    sources = _capture_sources_per_build(monkeypatch)
    row, calls, _, _, result = _masthead_footer_run(monkeypatch, **_RULES_ON)

    assert calls == 4  # two builds with the rules, two without
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert row.story_repetition_counts[_SFR + "story_created_header"] == 4
    assert not any("fallback" in k for k in row.story_repetition_counts)
    assert row.layout_expert_counts[_FALLBACK] == 1
    assert _story_texts(result, "headers") == []  # the row is the off build here ...
    first, second = sources  # ... so look at what both rules builds read
    assert [s.raster for s in first] != [None] * 4
    assert all(a.raster is b.raster for a, b in zip(first, second, strict=True))
    off, *_ = _masthead_footer_run(monkeypatch)
    assert off.envelope.ast.ast_hash != row.envelope.ast.ast_hash


def test_process_model_pages_a_move_in_an_earlier_build_counts_for_the_rescue(
    monkeypatch,
) -> None:
    """The rules move in the first build only: they used the expert's footer on page 1 as the
    anchor, and the story rescue then drops that footer."""
    tokens_per_run(monkeypatch, 5)
    footed = [
        edge_page(
            k, body=[(word, _MID_TOP), ("Colophon.", _FOOT_TOP)],
            after_mpt={"Colophon.": 1_000 * k},
        )
        for k, word in enumerate(
            ("Delta orchard.", "Quiet harbour.", "Copper meadow.", "Silver birch.")
        )
    ]
    pages = [*footed, edge_page(4, body=[("Cedar grove.", _MID_TOP)])]
    merges = [_FOOTER_MERGE, None, None, None, None]
    off, off_calls, *_ = _rules_run(monkeypatch, pages, merges=merges)
    on, calls, *_ = _rules_run(monkeypatch, pages, merges=merges, **_RULES_ON)

    assert off_calls == 1
    assert off.layout_expert_counts["layout_expert:story_created_footer"] == 1
    assert calls == 3
    assert _without_story_counts(on) == off
    assert on.story_repetition_counts == {_SFR + "fallback_other_rescue": 1}


# --- tables without a box of their own still end the walk -----------------------------------


def _reader_table_pages():
    """Each page: the corpus 2 x 2 table with boxes on its rows only, a repeated line under it."""
    pages, readings = [], []
    template = tl._raw("valid/minimal_paragraph.json")["sections"][0]["children"][0]
    words = ("Delta orchard.", "Quiet harbour.", "Copper meadow.")
    for k, word in enumerate(words):
        raw = tl._raw("valid/simple_table_2x2.json")
        cells = [c for row in raw["sections"][0]["children"][0]["rows"] for c in row["cells"]]
        texts = [f"{word[:-1]} {letter}" for letter in ("north", "east", "south", "west")]
        for cell, text in zip(cells, texts, strict=True):
            cell["children"][0]["children"][0]["text"] = text
        canonical, _ = tl._page_from(
            raw,
            [
                tl._paragraph("xa", "xar", "Amber lantern.", template),
                tl._paragraph("xb", "xbr", word, template),
            ],
        )
        hypothesis = gold.gold_page(canonical, ordinal=k)
        boxes = {}
        for node in tl._walk(hypothesis.sections[0]):
            text = "".join(r.text or "" for r in node.children if r.node_type == "run")
            if node.node_type == "row":
                boxes[node.local_id] = box(_HEAD_TOP)
            elif text == "Amber lantern.":
                boxes[node.local_id] = box(100_000)
            elif text == word:
                boxes[node.local_id] = box(_MID_TOP)
        pages.append((hypothesis, boxes))
        (table,) = [n for n in tl._walk(hypothesis.sections[0]) if n.node_type == "table"]
        reading = _table_reading(
            "<table><tr><td>{}</td><td>{}</td></tr><tr><td>{}</td><td>{}</td></tr></table>".format(
                *texts
            )
        )
        node = f"d{table.local_id}"
        readings.append([dataclasses.replace(
            reading, local_node_id=node,
            crop=dataclasses.replace(reading.crop, local_node_id=node),
        )])
    return pages, readings


def test_process_model_pages_table_replaced_by_the_reader_keeps_its_box_and_ends_the_walk(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 5)
    pages, readings = _reader_table_pages()
    row, *_ = _rules_run(
        monkeypatch, pages, table_readings=readings, tokenizer=_WordTokenizer(), **_RULES_ON
    )

    assert row.table_reader_counts["table_reader:replaced"] == 3
    assert row.story_repetition_counts == {}
    assert row.oversized_story_counts == {}


def test_process_model_pages_table_inserted_by_the_expert_has_a_box_and_ends_the_walk(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 5)
    crop = tl._px((250_000, 10_000, 900_000, 70_000))
    pages, merges = [], []
    for k, word in enumerate(("Delta", "Quiet", "Copper")):
        pages.append(edge_page(k, body=[
            (f"{word} cell", _HEAD_TOP), ("Amber lantern.", 100_000), (f"{word} body.", _MID_TOP),
        ]))
        html = f"<table><tr><td>{word} cell</td></tr></table>"
        merges.append(tl._merge([tl._reading(html, box=crop)], boxes=(crop,)))
    row, *_ = _rules_run(
        monkeypatch, pages, merges=merges, tokenizer=_WordTokenizer(), **_RULES_ON
    )

    assert row.layout_expert_counts["layout_expert:table_new_inserted"] == 3
    assert row.story_repetition_counts == {}


# --- building what the rules read is guarded too --------------------------------------------


def _break_tokens(monkeypatch) -> None:
    def broken(*args, **kwargs):
        raise RuntimeError("amber lantern")

    monkeypatch.setattr(run.sb, "run_token_counts", broken)


def _break_parser_ids(monkeypatch) -> None:
    """Only the rules need the parser ids here (no expert, no reader, no raster)."""
    def broken(*args, **kwargs):
        raise ValueError("amber lantern")

    monkeypatch.setattr(run.sa, "parser_local_ids_by_model_id", broken)


@pytest.mark.parametrize(
    ("break_it", "error"), [(_break_tokens, "RuntimeError"), (_break_parser_ids, "ValueError")]
)
def test_process_model_pages_story_source_that_raises_skips_both_rules_and_is_counted(
    monkeypatch, caplog: pytest.LogCaptureFixture, break_it, error,
) -> None:
    canonicals = [
        gold.load("valid/minimal_paragraph.json"), gold.load("valid/minimal_paragraph.json")
    ]
    monkeypatch.setattr(
        run.sa, "page_hypothesis",
        lambda page, **kw: gold.gold_page(canonicals[0], ordinal=kw["page_input"].page_ordinal),
    )
    monkeypatch.setattr(run.sa, "parser_local_ids_by_model_id", lambda page, **kw: {})
    pages = [_terminated_page("b#0"), _terminated_page("b#1")]

    def go(**flags):
        return run.process_model_pages(
            pages, vocabulary=None, tokenizer=None, document_id="doc", **flags
        )

    off = go()
    break_it(monkeypatch)
    with caplog.at_level("WARNING", logger=run.__name__):
        on = go(**_RULES_ON)

    assert on.oversized_story_counts == {_OSB + "rule_error": 1}
    assert on.story_repetition_counts == {_SFR + "rule_error": 1}
    assert _without_story_counts(on) == off
    messages = [r for r in caplog.records if r.name == run.__name__]
    assert messages and all(error in r.getMessage() for r in messages)
    assert all("amber" not in r.getMessage() and r.exc_info is None for r in messages)
    alone = go(oversized_story_to_body=True)
    assert alone.oversized_story_counts == {_OSB + "rule_error": 1}
    assert alone.story_repetition_counts is None


def test_process_model_pages_one_failing_story_source_leaves_every_page_unchanged(
    monkeypatch,
) -> None:
    calls: list[int] = []

    def third_fails(page, parser_ids, vocabulary):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("forced")
        return dict.fromkeys(parser_ids.values(), 5)

    monkeypatch.setattr(run.sb, "run_token_counts", third_fails)
    row, builds, _, document, _ = _rules_run(monkeypatch, _repeated_top_pages(), **_RULES_ON)

    assert len(calls) == 3 and builds == 1
    assert row.story_repetition_counts == {_SFR + "rule_error": 1}
    assert [s.page_ordinal for s in document.stories] == [0]  # page 0's own header, unchanged


def test_process_model_pages_story_rules_value_error_gives_the_off_row_and_counts_rule_error(
    monkeypatch, caplog
) -> None:
    tokens_per_run(monkeypatch, 200)
    off, *_ = _rules_run(monkeypatch, _both_rules_pages())
    calls = raise_value_error_on_build(monkeypatch, calls_to_fail={1})
    on, *_ = _rules_run(monkeypatch, _both_rules_pages(), **_RULES_ON)

    assert len(calls) == 2
    assert _without_story_counts(on) == off
    assert on.oversized_story_counts == {_OSB + "rule_error": 1}
    assert on.story_repetition_counts == {_SFR + "rule_error": 1}
    assert "ValueError" in caplog.text and "Amber" not in caplog.text


def test_process_model_pages_oversized_alone_value_error_counts_only_that_rule(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 200)
    raise_value_error_on_build(monkeypatch, calls_to_fail={1})
    row, *_ = _rules_run(monkeypatch, _both_rules_pages(), oversized_story_to_body=True)

    assert row.oversized_story_counts == {_OSB + "rule_error": 1}
    assert row.story_repetition_counts is None


def test_process_model_pages_value_error_with_the_rules_off_is_not_caught(monkeypatch) -> None:
    calls = raise_value_error_on_build(monkeypatch, calls_to_fail={1})
    with pytest.raises(ValueError, match="Amber lantern 1"):
        _rules_run(monkeypatch, _both_rules_pages())
    assert len(calls) == 1


def test_process_model_pages_story_rules_value_error_in_both_passes_goes_out(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 200)
    calls = raise_value_error_on_build(monkeypatch, calls_to_fail={1, 2})
    with pytest.raises(ValueError, match="Amber lantern 2") as raised:
        _rules_run(monkeypatch, _both_rules_pages(), **_RULES_ON)
    assert len(calls) == 2
    assert raised.value.__context__ is None


# --- table-repair.v0, multi-page: each page's `MergeInput.table_repair` ----------------------


def _tabbed_table_pages(monkeypatch) -> None:
    """The gold table pages with a tab node in the first cell of page 0's table."""
    _patch_gold_table_pages(monkeypatch)
    parse = run.sa.page_hypothesis

    def with_tab(page, **kw):
        hypothesis = parse(page, **kw)
        tab = hy.PageNode("n99", "tab", (), None, {})

        def walk(node):
            if node.local_id == "n4":
                return dataclasses.replace(node, children=(*node.children, tab))
            return dataclasses.replace(node, children=tuple(walk(c) for c in node.children))

        return dataclasses.replace(hypothesis, sections=tuple(map(walk, hypothesis.sections)))

    monkeypatch.setattr(run.sa, "page_hypothesis", with_tab)


@pytest.mark.parametrize(
    ("repair", "boxes", "error", "replaced"),
    [
        (False, (tl.CROP,), None, False),
        (True, (tl.CROP,), None, True),
        (True, (), None, False),  # the expert found no table
        (True, (tl.CROP,), "RuntimeError", False),
    ],
    ids=["off", "on", "no_expert_table", "expert_error"],
)
def test_process_model_pages_tab_and_policy_follow_the_pages_merge_input(
    monkeypatch, repair, boxes, error, replaced
) -> None:
    _tabbed_table_pages(monkeypatch)
    merge = dataclasses.replace(tl._merge([], boxes=boxes, error=error), table_repair=repair)
    row = run.process_model_pages(
        [_terminated_page("b#0"), _terminated_page("b#1")], vocabulary=None, tokenizer=None,
        document_id="doc", rasters=[None, None],
        table_readings=[[_table_reading(_THREE_ROWS)], []], layout_expert=[merge, None],
    )
    if replaced:
        assert row.table_reader_counts["table_reader:replaced"] == 1
    else:
        assert row.table_reader_counts == {"table_reader:refused_nested": 1}
    assert row.table_repair_policy == (trp.policy_record() if repair else None)


def _model_table_of_lines(monkeypatch):
    """Page 0: a one-column table of five rows (the gold table's typed values, a tab in the first
    cell) whose own box covers the first row only; page 1: a plain paragraph. Returns the pages,
    the raster of page 0, the expert page and the line boxes."""
    lines = [(100, 100 + 50 * i, 600, 140 + 50 * i) for i in range(5)]
    canonical, gold_page = tl._page_with_a_table()
    table = tl._body(gold_page)[0]
    row = table.children[0]
    cell = row.children[0]
    paragraph = cell.children[0]
    text = paragraph.children[0]

    def table_row(i):
        children = (dataclasses.replace(text, local_id=f"at{i}", text=f"w{i}a w{i}b"),)
        if i == 0:
            children += (hy.PageNode("atab", "tab", (), None, {}),)
        held = dataclasses.replace(paragraph, local_id=f"ap{i}", children=children)
        one = dataclasses.replace(cell, local_id=f"ac{i}", children=(held,))
        return dataclasses.replace(row, local_id=f"ar{i}", children=(one,))

    typed = {k: v for k, v in table.typed.items() if k != "/columns/1/width_mpt"}
    table = dataclasses.replace(
        table, local_id="a", typed={**typed, "/columns": 1},
        children=tuple(map(table_row, range(5))),
    )
    section = dataclasses.replace(gold_page.sections[0], children=(table,))
    first = dataclasses.replace(gold_page, sections=(section,))
    second = gold.gold_page(gold.load("valid/minimal_paragraph.json"), ordinal=1)
    pages = [tc.rows_page(("a", lines[0], lines)), _terminated_page("b#1")]
    monkeypatch.setattr(
        run.sa, "page_hypothesis",
        lambda page, **kw: (first, second)[kw["page_input"].page_ordinal],
    )
    monkeypatch.setattr(
        run.sa, "parser_local_ids_by_model_id",
        lambda page, **kw: {s.local_node_id: s.local_node_id for s in page.node_states},
    )
    buf = io.BytesIO()
    tc.blank().save(buf, "PNG", dpi=(300, 300))
    expert = ExpertPage((ExpertBox("table", 900_000, (100, 145, 600, 345)),), 1000, 1400, None)
    return pages, buf.getvalue(), expert, lines


@pytest.mark.parametrize("repair", [False, True], ids=["off", "on"])
def test_process_model_pages_c1_crop_and_tab_in_a_cell_through_the_chain(
    monkeypatch, repair
) -> None:
    """C1 makes the crop the model table's own and R1 lets its tab cell be replaced: from
    `table_crops` to the built document, on page 0 of two."""
    pages, png, expert, lines = _model_table_of_lines(monkeypatch)
    crops = table_crops(pages[0], png, [b.box_px for b in expert.of("table")], repair=repair)
    readings = []
    for one in crops:
        read = [
            i for i, box in enumerate(lines)
            if one.box_px[1] <= (box[1] + box[3]) // 2 <= one.box_px[3]
        ]
        html = "".join(f"<tr><td>w{i}a w{i}b</td></tr>" for i in read)
        readings.append(
            TableReading(one.local_node_id, one, f"<table>{html}</table>", False, None)
        )
    merge, rest = run.merge_input_for_service(expert, readings, table_repair=repair)
    row = run.process_model_pages(
        pages, vocabulary=None, tokenizer=None, document_id="doc", rasters=[png, None],
        table_readings=[rest, []], layout_expert=[merge, None],
    )
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    replaced = (row.table_reader_counts or {}).get("table_reader:replaced", 0)
    assert replaced == int(repair)
    assert [c.local_node_id for c in crops] == (["a"] if repair else ["a", "le.t0"])
