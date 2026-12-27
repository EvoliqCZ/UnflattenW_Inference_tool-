"""`PromotionEnvelope` (RFC004 §6.6/§35.3/§35.4, design §2.1/§2.2, T5a of
`spec-ast-builder-t5-promotion` P5)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tests.model.test_ast_builder import ROUND_TRIP, _build, _load
from unflatten.ast.canonical_json import to_canonical_json
from unflatten.ast.hashing import ast_file_hash, ast_hash
from unflatten.model import promotion as pm
from unflatten.model import review_candidate as rc

_FAILING_RESOURCE_FIXTURES = [
    "valid/inline_image_with_resource.json",
    "visual_v1/valid/floating_image_anchored.json",
    "visual_v1/valid/header_with_image_and_table.json",
]
_FAILING_NAMED_FIXTURES = [
    "visual_v1/valid/title_page_and_even_headers.json",
]


def test_promote_hyperlink_fixture_is_strict_after_dec043_flattening() -> None:
    """DEC-043 §1 projects hyperlinks to ordinary runs before building."""
    result = _build(_load("visual_v1/valid/hyperlinks_internal_and_external.json"))

    envelope = pm.promote(result)

    assert result.status == "built"
    assert envelope.ast.status == "strict_valid"
    assert envelope.ast.ast_hash == ast_hash(result.ast)
    assert envelope.ast.failure_report is None
    assert envelope.renderer.reason == "not_requested"


# --- strict_valid envelope over the 20 gold fixtures -------------------


@pytest.mark.parametrize("relative", ROUND_TRIP)
def test_promote_gold_fixture_is_strict_valid_with_the_fixture_hash(relative: str) -> None:
    canonical = _load(relative)
    result = _build(canonical)

    envelope = pm.promote(result)

    assert envelope.ast.status == "strict_valid"
    assert envelope.ast.ast_hash == ast_hash(canonical)
    assert envelope.ast.failure_report is None
    assert envelope.axes.ast_status == "strict_valid"


@pytest.mark.parametrize("relative", ROUND_TRIP)
def test_promote_ast_file_hash_is_over_canonical_json(relative: str) -> None:
    result = _build(_load(relative))

    envelope = pm.promote(result)

    assert envelope.ast.ast_file_hash == ast_file_hash(
        to_canonical_json(envelope.ast.canonical_ast)
    )


@pytest.mark.parametrize("relative", ROUND_TRIP)
def test_promote_no_render_request_is_not_run_not_requested(relative: str) -> None:
    result = _build(_load(relative))

    envelope = pm.promote(result)

    assert envelope.renderer.status == "not_run"
    assert envelope.renderer.reason == "not_requested"


# --- failed envelope: resource + named failures -------------------------


@pytest.mark.parametrize("relative", _FAILING_RESOURCE_FIXTURES)
def test_promote_resource_failure_primary_code_is_resource_slot_unresolved(relative: str) -> None:
    result = _build(_load(relative))
    assert result.status == "failed"

    envelope = pm.promote(result)

    assert envelope.ast.status == "failed"
    assert envelope.ast.failure_report["primary_code"] == "RESOURCE_SLOT_UNRESOLVED"


@pytest.mark.parametrize("relative", _FAILING_NAMED_FIXTURES)
def test_promote_named_failure_primary_code_is_ast_semantic_invalid(relative: str) -> None:
    result = _build(_load(relative))
    assert result.status == "failed"

    envelope = pm.promote(result)

    assert envelope.ast.status == "failed"
    assert envelope.ast.failure_report["primary_code"] == "AST_SEMANTIC_INVALID"


@pytest.mark.parametrize("relative", _FAILING_RESOURCE_FIXTURES + _FAILING_NAMED_FIXTURES)
def test_promote_failed_build_renderer_is_not_run_ast_not_strict(relative: str) -> None:
    result = _build(_load(relative))

    envelope = pm.promote(result)

    assert envelope.renderer.status == "not_run"
    assert envelope.renderer.reason == "ast_not_strict"


@pytest.mark.parametrize("relative", _FAILING_RESOURCE_FIXTURES + _FAILING_NAMED_FIXTURES)
def test_promote_failed_build_ast_branch_nulls_the_ast_fields(relative: str) -> None:
    result = _build(_load(relative))

    envelope = pm.promote(result)

    assert envelope.ast.canonical_ast is None
    assert envelope.ast.ast_hash is None
    assert envelope.ast.ast_file_hash is None
    assert envelope.ast.resources == ()


# --- R10: promote() refuses a non-BuildResult ---------------------------


def test_promote_refuses_a_review_candidate_result() -> None:
    document = {
        "review_candidate_schema_version": "0.1.0",
        "profile": "word-core-v0",
        "ast_version": "0.1.0",
        "document_id": "d1",
        "authoritative": False,
        "candidate": {},
        "imputations": [],
        "unresolved": [],
        "builder_report_hash": "sha256:" + "0" * 64,
    }
    candidate = rc.ReviewCandidateResult(document=document)

    with pytest.raises(TypeError):
        pm.promote(candidate)  # type: ignore[arg-type]


def test_promote_refuses_a_plain_dict() -> None:
    with pytest.raises(TypeError):
        pm.promote({"status": "built"})  # type: ignore[arg-type]


# --- validate(): every promoted fixture is self-consistent --------------


@pytest.mark.parametrize(
    "relative", ROUND_TRIP + _FAILING_RESOURCE_FIXTURES + _FAILING_NAMED_FIXTURES
)
def test_validate_accepts_every_promoted_fixture(relative: str) -> None:
    result = _build(_load(relative))
    envelope = pm.promote(result)

    assert envelope.validate() == []


# --- validate(): one hand-broken envelope per nullability rule ----------


def _valid_strict_ast() -> pm.AstBranch:
    canonical = _load(ROUND_TRIP[0])
    return pm.AstBranch(
        status="strict_valid",
        canonical_ast=dict(canonical),
        ast_hash=ast_hash(canonical),
        ast_file_hash="sha256:" + "0" * 64,
        resources=(),
        assets={},
        builder_report={},
        failure_report=None,
    )


def _valid_failed_ast() -> pm.AstBranch:
    return pm.AstBranch(
        status="failed",
        canonical_ast=None,
        ast_hash=None,
        ast_file_hash=None,
        resources=(),
        assets={},
        builder_report={},
        failure_report={
            "failure_report_schema_version": "0.1.0",
            "axis": "ast",
            "terminal_status": "failed",
            "primary_code": "AST_SEMANTIC_INVALID",
            "retry_count": 0,
            "attempts": [],
            "issues": [{"code": "AST_SEMANTIC_INVALID", "severity": "error", "stage": "ast_build"}],
        },
    )


def _valid_not_run() -> pm.RendererBranch:
    return pm.RendererBranch(
        status="not_run",
        reason="not_requested",
        renderer_gate_report=None,
        renderer_result=None,
        docx_path=None,
        failure_report=None,
    )


def _valid_render_ready() -> pm.RendererBranch:
    return pm.RendererBranch(
        status="render_ready",
        reason=None,
        renderer_gate_report={"s1": "passed"},
        renderer_result={"status": "success"},
        docx_path=Path("/tmp/x.docx"),
        failure_report=None,
    )


def _valid_approximation_required() -> pm.RendererBranch:
    return pm.RendererBranch(
        status="approximation_required",
        reason="capability_approximation",
        renderer_gate_report={"s1": "passed"},
        renderer_result=None,
        docx_path=None,
        failure_report=None,
    )


def _valid_renderer_failed() -> pm.RendererBranch:
    return pm.RendererBranch(
        status="failed",
        reason="renderer_error",
        renderer_gate_report={"s1": "passed"},
        renderer_result=None,
        docx_path=None,
        failure_report={
            "failure_report_schema_version": "0.1.0",
            "axis": "renderer",
            "terminal_status": "failed",
            "primary_code": "RENDERER_GATE_FAILED",
            "retry_count": 0,
            "attempts": [],
            "issues": [
                {"code": "RENDERER_GATE_FAILED", "severity": "error", "stage": "renderer_gate"}
            ],
        },
    )


def _envelope(ast: pm.AstBranch, renderer: pm.RendererBranch) -> pm.PromotionEnvelope:
    from unflatten.model.result_axes import ResultAxes

    return pm.PromotionEnvelope(
        axes=ResultAxes(
            ast_status=ast.status,
            renderer_status=renderer.status,
            acceptance_status="not_evaluated",
        ),
        ast=ast,
        renderer=renderer,
        renderer_options_hash=None,
    )


def test_validate_flags_strict_valid_without_canonical_ast() -> None:
    ast = dataclasses.replace(_valid_strict_ast(), canonical_ast=None)
    envelope = _envelope(ast, _valid_not_run())
    assert envelope.validate()


def test_validate_flags_strict_valid_carrying_a_failure_report() -> None:
    ast = dataclasses.replace(_valid_strict_ast(), failure_report={"x": 1})
    envelope = _envelope(ast, _valid_not_run())
    assert envelope.validate()


def test_validate_flags_failed_with_a_canonical_ast() -> None:
    canonical = _load(ROUND_TRIP[0])
    ast = dataclasses.replace(_valid_failed_ast(), canonical_ast=dict(canonical))
    envelope = _envelope(ast, _valid_not_run())
    assert envelope.validate()


def test_validate_flags_failed_without_a_failure_report() -> None:
    ast = dataclasses.replace(_valid_failed_ast(), failure_report=None)
    envelope = _envelope(ast, _valid_not_run())
    assert envelope.validate()


def test_validate_flags_not_run_with_an_unknown_reason() -> None:
    renderer = dataclasses.replace(_valid_not_run(), reason="capability_approximation")
    envelope = _envelope(_valid_strict_ast(), renderer)
    assert envelope.validate()


def test_validate_flags_not_run_carrying_a_renderer_gate_report() -> None:
    renderer = dataclasses.replace(_valid_not_run(), renderer_gate_report={"s1": "passed"})
    envelope = _envelope(_valid_strict_ast(), renderer)
    assert envelope.validate()


def test_validate_flags_render_ready_with_a_reason() -> None:
    renderer = dataclasses.replace(_valid_render_ready(), reason="not_requested")
    envelope = _envelope(_valid_strict_ast(), renderer)
    assert envelope.validate()


def test_validate_flags_render_ready_missing_the_docx_path() -> None:
    renderer = dataclasses.replace(_valid_render_ready(), docx_path=None)
    envelope = _envelope(_valid_strict_ast(), renderer)
    assert envelope.validate()


def test_validate_flags_approximation_required_with_the_wrong_reason() -> None:
    renderer = dataclasses.replace(_valid_approximation_required(), reason="renderer_error")
    envelope = _envelope(_valid_strict_ast(), renderer)
    assert envelope.validate()


def test_validate_flags_approximation_required_missing_the_gate_report() -> None:
    renderer = dataclasses.replace(_valid_approximation_required(), renderer_gate_report=None)
    envelope = _envelope(_valid_strict_ast(), renderer)
    assert envelope.validate()


def test_validate_flags_approximation_required_carrying_a_docx_path() -> None:
    """R14 (design §2.1/RFC004:2978): the DOCX was physically written but
    the envelope must never carry it at `approximation_required`."""
    renderer = dataclasses.replace(_valid_approximation_required(), docx_path=Path("/tmp/x.docx"))
    envelope = _envelope(_valid_strict_ast(), renderer)
    assert envelope.validate()


def test_validate_flags_approximation_required_carrying_a_renderer_result() -> None:
    renderer = dataclasses.replace(
        _valid_approximation_required(), renderer_result={"status": "success_with_warnings"}
    )
    envelope = _envelope(_valid_strict_ast(), renderer)
    assert envelope.validate()


def test_validate_flags_renderer_failed_with_the_wrong_reason() -> None:
    renderer = dataclasses.replace(_valid_renderer_failed(), reason="not_requested")
    envelope = _envelope(_valid_strict_ast(), renderer)
    assert envelope.validate()


def test_validate_flags_renderer_failed_without_a_failure_report() -> None:
    renderer = dataclasses.replace(_valid_renderer_failed(), failure_report=None)
    envelope = _envelope(_valid_strict_ast(), renderer)
    assert envelope.validate()


def test_validate_flags_renderer_failed_carrying_a_docx_path() -> None:
    renderer = dataclasses.replace(_valid_renderer_failed(), docx_path=Path("/tmp/x.docx"))
    envelope = _envelope(_valid_strict_ast(), renderer)
    assert envelope.validate()


def test_validate_accepts_a_well_formed_render_ready_envelope() -> None:
    envelope = _envelope(_valid_strict_ast(), _valid_render_ready())
    assert envelope.validate() == []


def test_validate_accepts_a_well_formed_approximation_required_envelope() -> None:
    envelope = _envelope(_valid_strict_ast(), _valid_approximation_required())
    assert envelope.validate() == []


def test_validate_accepts_a_well_formed_renderer_failed_envelope() -> None:
    envelope = _envelope(_valid_strict_ast(), _valid_renderer_failed())
    assert envelope.validate() == []


# --- failure_report details validate against the registry ---------------


@pytest.mark.parametrize("relative", _FAILING_RESOURCE_FIXTURES + _FAILING_NAMED_FIXTURES)
def test_failure_report_details_validate_against_the_registry(relative: str) -> None:
    from unflatten.model import model_issue_registry as mir

    result = _build(_load(relative))
    envelope = pm.promote(result)

    for row in envelope.ast.failure_report["issues"]:
        mir.validate_details(row["code"], row["details"])
