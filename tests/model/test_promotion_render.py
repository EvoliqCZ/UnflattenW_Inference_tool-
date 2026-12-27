"""`PromotionEnvelope`'s S1 re-run and renderer mapping (RFC004 §34, design
§2.2, T5b of `spec-ast-builder-t5-promotion` P6)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.model.test_ast_builder import ROUND_TRIP, _build, _image_ids, _load, gold_page
from tests.model.test_resource_binder import _png
from unflatten.assembly import policy as pol
from unflatten.assembly.assemble import assemble
from unflatten.ast.issues import Issue
from unflatten.model import ast_builder as ab
from unflatten.model import promotion as pm
from unflatten.model import resource_binder as rb
from unflatten.renderer.api import RendererOptions, RendererResult

# --- R5: promote() always re-runs S1, through two real refusal doors -----


_SINGLE_RUN_FIXTURE = "valid/minimal_paragraph.json"


def _split_into_two_mergeable_runs(canonical: dict) -> dict:
    """`valid/minimal_paragraph.json`'s single run, split into two runs with
    identical language+style -- schema-valid, but not canonical: RFC001
    §18.2/§35 merges these back into one on the next `canonicalize` pass."""
    doc = json.loads(json.dumps(canonical))
    para = doc["sections"][0]["children"][0]
    run = para["children"][0]
    text = run["text"]
    mid = len(text) // 2
    run_a = dict(run, id="r1a", text=text[:mid])
    run_b = dict(run, id="r1b", text=text[mid:])
    para["children"] = [run_a, run_b]
    return doc


def _with_dangling_internal_anchor(canonical: dict) -> dict:
    """A hyperlink whose `internal_anchor` target does not resolve to any
    node id -- `canonicalize` raises `CanonicalizationError` with
    `BROKEN_INTERNAL_ANCHOR` (`canonicalizer.py:326`)."""
    doc = json.loads(json.dumps(canonical))
    para = doc["sections"][0]["children"][0]
    run = para["children"][0]
    hyperlink = {
        "id": "hlink1",
        "type": "hyperlink",
        "target": {"kind": "internal_anchor", "uri": "#does_not_exist"},
        "children": [dict(run, id="rin")],
    }
    para["children"].append(hyperlink)
    return doc


def test_promote_flags_a_non_canonical_ast_as_consistency_mismatch() -> None:
    """R5, door 1: a `BuildResult` whose `ast` is schema-valid but not
    canonical (two mergeable adjacent runs). No render is requested here --
    the S1 re-run still runs and still catches it."""
    non_canonical = _split_into_two_mergeable_runs(_load(_SINGLE_RUN_FIXTURE))
    result = ab.BuildResult(status="built", ast=non_canonical, issues=())

    envelope = pm.promote(result)

    assert envelope.ast.status == "failed"
    assert envelope.ast.canonical_ast is None
    assert envelope.ast.ast_hash is None
    assert envelope.ast.failure_report["primary_code"] == "VALIDATOR_CONSISTENCY_MISMATCH"
    assert envelope.renderer.status == "not_run"
    assert envelope.renderer.reason == "ast_not_strict"


def test_promote_flags_a_dangling_anchor_as_consistency_mismatch() -> None:
    """R5, door 2: `canonicalize` refuses outright (`CanonicalizationError`),
    not merely a hash drift."""
    dangling = _with_dangling_internal_anchor(_load(_SINGLE_RUN_FIXTURE))
    result = ab.BuildResult(status="built", ast=dangling, issues=())

    envelope = pm.promote(result)

    assert envelope.ast.status == "failed"
    assert envelope.ast.failure_report["primary_code"] == "VALIDATOR_CONSISTENCY_MISMATCH"
    assert envelope.renderer.reason == "ast_not_strict"


def test_promote_s1_rerun_runs_even_when_no_render_is_requested() -> None:
    """Design §2.2 D6: "aj bez requestu, S1 re-run beží". Both mismatch
    tests above already call `promote()` with `render=None`; this test
    names that requirement explicitly rather than leaving it implicit."""
    non_canonical = _split_into_two_mergeable_runs(_load(_SINGLE_RUN_FIXTURE))
    result = ab.BuildResult(status="built", ast=non_canonical, issues=())

    envelope = pm.promote(result, render=None)

    assert envelope.ast.status == "failed"


def test_promote_strict_valid_canonical_ast_is_the_reconfirmed_tree_not_the_input() -> None:
    """should_fix (verify FAIL): `ast_hash` excludes `metadata`
    (ERRATA-001 E1, `ast/hashing.py:54`), so a tree differing from its own
    re-canonicalized form ONLY in `metadata` passes `_reconfirm_s1`'s hash
    check even though `canonicalize` rewrites it -- here, NFC-normalizing a
    NFD `metadata.title` (`canonicalizer.py:112-117`). Before the fix,
    `promote()` promoted `result.ast` (the stale NFD form) as
    `canonical_ast` instead of the freshly reconfirmed NFC tree, so the
    envelope's own `ast_file_hash` did not match `ast_file_hash(to_
    canonical_json(envelope.ast.canonical_ast))`."""
    import unicodedata

    from unflatten.ast.canonical_json import to_canonical_json
    from unflatten.ast.hashing import ast_file_hash

    nfd_title = unicodedata.normalize("NFD", "café")
    assert nfd_title != unicodedata.normalize("NFC", nfd_title)
    doc = _load(_SINGLE_RUN_FIXTURE)
    doc["metadata"]["title"] = nfd_title
    result = ab.BuildResult(status="built", ast=doc, issues=())

    envelope = pm.promote(result, render=None)

    assert envelope.ast.status == "strict_valid"
    assert envelope.ast.canonical_ast["metadata"]["title"] == unicodedata.normalize(
        "NFC", nfd_title
    )
    assert envelope.ast.ast_file_hash == ast_file_hash(
        to_canonical_json(envelope.ast.canonical_ast)
    )


# --- render_ready / approximation_required over real fixtures ------------


def test_promote_empty_visual_paragraph_is_render_ready(tmp_path: Path) -> None:
    result = _build(_load("valid/empty_visual_paragraph.json"))
    request = pm.RenderRequest(output_path=tmp_path / "out.docx")

    envelope = pm.promote(result, render=request)

    assert envelope.renderer.status == "render_ready"
    assert envelope.renderer.reason is None
    assert envelope.renderer.docx_path == request.output_path
    assert envelope.renderer.renderer_result is not None
    assert envelope.renderer.failure_report is None
    assert request.output_path.exists()


def test_promote_minimal_paragraph_is_approximation_required_without_docx_path(
    tmp_path: Path,
) -> None:
    """24/25 fixtures request Arial, which `DEFAULT_FALLBACK_MAP` substitutes
    with `FONT_FALLBACK` (design §2.2 MEASURED)."""
    result = _build(_load("valid/minimal_paragraph.json"))
    request = pm.RenderRequest(output_path=tmp_path / "out.docx")

    envelope = pm.promote(result, render=request)

    assert envelope.renderer.status == "approximation_required"
    assert envelope.renderer.reason == "capability_approximation"
    assert envelope.renderer.docx_path is None
    assert envelope.renderer.renderer_result is None
    assert envelope.renderer.renderer_gate_report is not None
    # The DOCX is still physically written (§2.1/RFC004:2978) -- the
    # envelope alone drops it.
    assert request.output_path.exists()


# --- R4: a limit failure is a renderer error, never an S1 mismatch -------


def test_promote_node_limit_is_renderer_error_and_ast_stays_strict_valid(tmp_path: Path) -> None:
    result = _build(_load("valid/minimal_paragraph.json"))
    request = pm.RenderRequest(
        output_path=tmp_path / "out.docx", options=RendererOptions(max_nodes=1)
    )

    envelope = pm.promote(result, render=request)

    assert envelope.ast.status == "strict_valid"
    assert envelope.ast.ast_hash is not None
    assert envelope.renderer.status == "failed"
    assert envelope.renderer.reason == "renderer_error"
    report = envelope.renderer.failure_report
    assert report["primary_code"] == "RENDERER_GATE_FAILED"
    assert "LIMIT_EXCEEDED_NODES" in report["issues"][0]["details"]["renderer_codes"]


# --- direct calls to map_renderer_result ---------------------------------


def _renderer_result(**overrides) -> RendererResult:
    defaults = dict(
        status="failed",
        output_path=None,
        ast_hash=None,
        package_hash=None,
        renderer_version="renderer-test/v0",
        profile="word-core-v0",
        issues=[],
        approximations=[],
        unsupported=[],
    )
    defaults.update(overrides)
    return RendererResult(**defaults)


def test_map_renderer_result_s1_rejection_is_consistency_mismatch() -> None:
    """R15: `compile_docx`'s own S1 (`canonicalize` inside it, `compiler.py:87-89`)
    refused the AST -- `ast_hash is None` and no `LIMIT_EXCEEDED_*` code.
    This is the AST axis's problem, never a renderer failure."""
    rr = _renderer_result(
        issues=[
            Issue(
                code="BROKEN_INTERNAL_ANCHOR",
                severity="error",
                node_id=None,
                path="/x",
                message="m",
            )
        ],
    )

    mapped = pm.map_renderer_result(rr)

    assert isinstance(mapped, pm.ConsistencyMismatch)
    assert mapped.inner_codes == ("BROKEN_INTERNAL_ANCHOR",)


def test_map_renderer_result_limit_exceeded_is_renderer_failed_not_mismatch() -> None:
    rr = _renderer_result(
        issues=[
            Issue(
                code="LIMIT_EXCEEDED_NODES", severity="error", node_id=None, path="/", message="m"
            )
        ],
    )

    mapped = pm.map_renderer_result(rr)

    assert isinstance(mapped, pm.RendererBranch)
    assert mapped.status == "failed"
    assert mapped.reason == "renderer_error"


def test_map_renderer_result_unsupported_is_capability_unsupported() -> None:
    unsupported_issue = Issue(
        code="UNSUPPORTED_NODE_TYPE", severity="error", node_id=None, path="/x", message="m"
    )
    rr = _renderer_result(
        ast_hash="sha256:" + "a" * 64,
        issues=[unsupported_issue],
        unsupported=[unsupported_issue],
    )

    mapped = pm.map_renderer_result(rr)

    assert isinstance(mapped, pm.RendererBranch)
    assert mapped.status == "failed"
    assert mapped.reason == "capability_unsupported"


def test_map_renderer_result_unregistered_warning_is_approximation_required() -> None:
    """R7: `EXACT_SAFE_WARNING_CODES` is empty, so any warning code the
    renderer emits that is not `FONT_FALLBACK` still blocks `render_ready`."""
    warning = Issue(
        code="APPROXIMATED_ANCHOR_TARGET_NOT_BOOKMARKABLE",
        severity="warning",
        node_id=None,
        path="/x",
        message="m",
    )
    rr = _renderer_result(
        status="success_with_warnings",
        ast_hash="sha256:" + "a" * 64,
        package_hash="sha256:" + "b" * 64,
        issues=[warning],
    )

    mapped = pm.map_renderer_result(rr)

    assert isinstance(mapped, pm.RendererBranch)
    assert mapped.status == "approximation_required"
    assert mapped.reason == "capability_approximation"


def test_exact_safe_warning_codes_is_empty() -> None:
    assert pm.EXACT_SAFE_WARNING_CODES == frozenset()


def test_map_renderer_result_error_severity_issue_blocks_render_ready() -> None:
    """R16 (must_fix, verify FAIL): RFC004 §35.4 render_ready literally
    requires "no RendererResult/PackageManifest issue has severity error or
    fatal". `RendererOptions(strict=False)` lets `compile_docx` write a DOCX
    and report `success_with_warnings` even with an error-severity issue
    present (`compiler.py:107-124`) -- `_has_only_safe_warnings` only
    inspects `severity == "warning"` issues, so this reached `render_ready`
    before the fix."""
    rr = _renderer_result(
        status="success_with_warnings",
        output_path=Path("/tmp/does-not-matter.docx"),
        ast_hash="sha256:" + "a" * 64,
        package_hash="sha256:" + "b" * 64,
        issues=[
            Issue(
                code="XSD_VALIDATION_ERROR",
                severity="error",
                node_id=None,
                path="/",
                message="m",
            )
        ],
    )

    mapped = pm.map_renderer_result(rr)

    assert isinstance(mapped, pm.RendererBranch)
    assert mapped.status != "render_ready"
    assert mapped.status == "approximation_required"
    assert mapped.reason == "capability_approximation"


def test_map_renderer_result_renderer_gate_failed_carries_renderer_codes() -> None:
    rr = _renderer_result(
        status="failed",
        ast_hash="sha256:" + "a" * 64,
        issues=[
            Issue(code="PACKAGE_INVALID", severity="fatal", node_id=None, path="/", message="m")
        ],
    )

    mapped = pm.map_renderer_result(rr)

    assert mapped.failure_report["primary_code"] == "RENDERER_GATE_FAILED"
    assert mapped.failure_report["issues"][0]["details"]["renderer_codes"] == ["PACKAGE_INVALID"]


# --- U16: an in-memory ResourceProvider over BuildResult.assets ----------


def test_promote_renders_an_inline_image_from_bound_assets(tmp_path: Path) -> None:
    canonical = _load("valid/inline_image_with_resource.json")
    document = assemble([gold_page(canonical)], pol.POLICY_B0, profile=canonical["profile"])
    (image_id,) = _image_ids(document.sections)
    data = _png(4, 3)
    recovered = {
        image_id: rb.RecoveredResource.resolved(
            "unused", mime_type="image/png", data=data, pixel_width=4, pixel_height=3
        )
    }
    result = ab.build_strict(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
        recovered=recovered,
    )
    assert result.status == "built"
    request = pm.RenderRequest(output_path=tmp_path / "out.docx")

    envelope = pm.promote(result, render=request)

    assert envelope.renderer.status in ("render_ready", "approximation_required")
    assert request.output_path.exists()
    codes = set()
    if envelope.renderer.failure_report is not None:
        codes = {i["code"] for i in envelope.renderer.failure_report["issues"]}
    assert "RESOURCE_SLOT_UNRESOLVED" not in codes


# --- renderer_options_hash -------------------------------------------------


def test_promote_renderer_options_hash_is_none_without_a_render_request() -> None:
    result = _build(_load(_SINGLE_RUN_FIXTURE))

    envelope = pm.promote(result)

    assert envelope.renderer_options_hash is None


def test_promote_renderer_options_hash_is_stable_for_equal_options(tmp_path: Path) -> None:
    result = _build(_load(_SINGLE_RUN_FIXTURE))

    envelope_a = pm.promote(result, render=pm.RenderRequest(output_path=tmp_path / "a.docx"))
    envelope_b = pm.promote(result, render=pm.RenderRequest(output_path=tmp_path / "b.docx"))

    assert envelope_a.renderer_options_hash is not None
    assert envelope_a.renderer_options_hash == envelope_b.renderer_options_hash


def test_promote_renderer_options_hash_changes_with_options(tmp_path: Path) -> None:
    result = _build(_load(_SINGLE_RUN_FIXTURE))

    default_envelope = pm.promote(result, render=pm.RenderRequest(output_path=tmp_path / "a.docx"))
    custom_envelope = pm.promote(
        result,
        render=pm.RenderRequest(
            output_path=tmp_path / "b.docx", options=RendererOptions(max_nodes=5)
        ),
    )

    assert default_envelope.renderer_options_hash != custom_envelope.renderer_options_hash


@pytest.mark.parametrize("relative", ROUND_TRIP)
def test_promote_render_request_never_mutates_caller_options(relative: str, tmp_path: Path) -> None:
    """`RendererOptions` the caller passes in must reach `compile_docx`
    unchanged (design §2.1 U17: "RendererOptions volajúceho sa neprepisujú")."""
    result = _build(_load(relative))
    options = RendererOptions()
    request = pm.RenderRequest(
        output_path=tmp_path / f"{relative.replace('/', '_')}.docx", options=options
    )

    pm.promote(result, render=request)

    assert request.options is options
