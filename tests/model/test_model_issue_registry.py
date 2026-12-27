"""Minimal ModelIssue registry (RFC004 §42.1/§42.4/§42.7, design §2.7, T5a of
`spec-ast-builder-t5-promotion` P5).

`model_issue_registry.py` maps every `BuilderIssue` a strict build can
produce onto RFC004's closed ModelIssue shape and error-code vocabulary --
the "translation layer" `promotion.py` needs before it can assemble a
`failure_report` (§42.7)."""

from __future__ import annotations

import ast as pyast
import inspect
from pathlib import Path

import pytest

from unflatten.ast import semantic_validator as sv
from unflatten.model import ast_builder as ab
from unflatten.model import model_issue_registry as mir
from unflatten.model import resource_binder as rb


def _semantic_validator_own_codes() -> frozenset[str]:
    """Every `Issue(code=...)` string literal `semantic_validator.py`
    itself raises, derived by parsing its own source rather than
    hand-copying a second list (should_fix, verify FAIL): the mirror
    `mir._SEMANTIC_VALIDATOR_CODES` has no test tying it to the module it
    mirrors, so a new validator code can silently fall through
    `to_model_issue`'s `CANONICALIZATION_REFUSED` branch to
    `AST_CANONICALIZATION_FAILED` instead of the correct
    `AST_SEMANTIC_INVALID`."""
    tree = pyast.parse(Path(inspect.getfile(sv)).read_text())
    codes: set[str] = set()
    for node in pyast.walk(tree):
        if not (isinstance(node, pyast.Call) and isinstance(node.func, pyast.Name)):
            continue
        if node.func.id != "Issue":
            continue
        for kw in node.keywords:
            if kw.arg == "code" and isinstance(kw.value, pyast.Constant):
                codes.add(kw.value.value)
    return frozenset(codes)


def _issue(code, node_type=None, pointer=None, source=None, detail="", node_id=None):
    return ab.BuilderIssue(code, node_type, pointer, source, detail, node_id)


# --- registry shape ---------------------------------------------------


#: The full §42.4 closed code list (W2-4), plus the three envelope-level
#: codes design §2.7 adds alongside it.
SECTION_42_4_CODES = frozenset(
    {
        "MODEL_INPUT_SCHEMA_INVALID",
        "MODEL_INPUT_MIME_UNSUPPORTED",
        "MODEL_INPUT_PIXELS_INVALID",
        "MODEL_INPUT_FORBIDDEN_CHANNEL",
        "MODEL_INPUT_LIMIT_EXCEEDED",
        "PREPROCESS_TRANSFORM_INVALID",
        "TOKEN_BUDGET_EXCEEDED",
        "MODEL_COMPONENT_LOCK_MISMATCH",
        "MODEL_PROFILE_UNSUPPORTED",
        "BACKBONE_ENCODE_FAILED",
        "VISUAL_MEMORY_INVALID",
        "COMPRESSOR_OUTPUT_INVALID",
        "ALIGNMENT_FAILED",
        "MOE_ROUTER_INVALID_EXPERT",
        "MOE_ROUTER_CAPACITY_EXCEEDED",
        "DECODER_INVALID_EVENT",
        "DECODER_GRAMMAR_DEAD_END",
        "DECODER_UNBALANCED_TREE",
        "DECODER_EVENT_LIMIT",
        "DECODER_INCOMPLETE",
        "DECODER_NON_TERMINATION",
        "TEXT_INVALID_UNICODE",
        "TEXT_TOKENIZER_ROUNDTRIP_FAILED",
        "TYPED_HEAD_UNKNOWN_POINTER",
        "TYPED_HEAD_NODE_TYPE_MISMATCH",
        "TYPED_HEAD_VALUE_INVALID",
        "TYPED_HEAD_DUPLICATE_PROPERTY",
        "TYPED_HEAD_REQUIRED_ABSTAINED",
        "TABLE_GRID_INVALID",
        "TABLE_SPAN_CONFLICT",
        "RESOURCE_SLOT_DUPLICATE",
        "RESOURCE_SLOT_UNRESOLVED",
        "RESOURCE_BYTES_INVALID",
        "FRAGMENT_SEQUENCE_GAP",
        "FRAGMENT_SEQUENCE_DUPLICATE",
        "FRAGMENT_BOUNDARY_CONFLICT",
        "FRAGMENT_CONTINUATION_AMBIGUOUS",
        "FRAGMENT_OVERLAP_CONFLICT",
        "ASSEMBLER_TEXT_CONFLICT",
        "ASSEMBLER_STRUCTURE_CONFLICT",
        "ASSEMBLER_PROPERTY_CONFLICT",
        "ASSEMBLER_NONDETERMINISTIC",
        "AST_CANONICALIZATION_FAILED",
        "AST_SCHEMA_INVALID",
        "AST_SEMANTIC_INVALID",
        "AST_PROFILE_INVALID",
        "RENDERER_PREFLIGHT_FAILED",
        "RENDERER_GATE_FAILED",
        "RENDERER_OPEN_PROBE_FAILED",
        "VALIDATOR_CONSISTENCY_MISMATCH",
        "RESULT_ENVELOPE_INVALID",
        "RESULT_ID_MISMATCH",
        "ACCEPTANCE_POLICY_MISMATCH",
        # design §2.7-only additions not in the internal builder path, still
        # part of the RFC004 §42.4 Resource/crop-review family:
        "RESOURCE_CROP_LOW_CONFIDENCE",
        "RESOURCE_CROP_TOO_SMALL",
        "RESOURCE_CROP_BLANK",
    }
)


def test_registry_codes_are_the_pinned_set_from_section_42_4():
    """Full §42.4 closed code list (W2-4) + the three envelope-level codes
    design §2.7 adds alongside it (`VALIDATOR_CONSISTENCY_MISMATCH`,
    `RESULT_ENVELOPE_INVALID`, `RENDERER_GATE_FAILED`) + the resource
    crop-review family (§42.4 "Resource" doesn't list them by name, design
    §2.7 does)."""
    assert set(mir.MODEL_ISSUE_REGISTRY) == SECTION_42_4_CODES


def test_semantic_validator_codes_mirror_matches_the_validators_own_codes():
    """should_fix (verify FAIL): `_SEMANTIC_VALIDATOR_CODES` is a
    hand-copied mirror with no test tying it to `semantic_validator.py`
    itself."""
    assert mir._SEMANTIC_VALIDATOR_CODES == _semantic_validator_own_codes()


@pytest.mark.parametrize("code", list(mir.MODEL_ISSUE_REGISTRY))
def test_every_registry_record_has_a_closed_details_schema(code):
    schema = mir.MODEL_ISSUE_REGISTRY[code].details_schema
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False


def test_stage_order_is_the_section_42_1_total_order():
    assert mir.STAGE_ORDER == (
        "input",
        "preprocess",
        "component_load",
        "backbone",
        "visual_memory",
        "compress",
        "context_encode",
        "decode",
        "align",
        "typed_property",
        "table",
        "resource",
        "fragment",
        "assemble",
        "ast_build",
        "canonicalize",
        "ast_validate",
        "renderer_gate",
        "render",
        "calibrate",
        "accept",
        "package_result",
    )
    assert len(mir.STAGE_ORDER) == 22
    assert mir.STAGE_ORDINAL["input"] == 0
    assert mir.STAGE_ORDINAL["package_result"] == 21


@pytest.mark.parametrize("code", list(mir.MODEL_ISSUE_REGISTRY))
def test_every_registry_record_stage_is_a_known_stage(code):
    assert mir.MODEL_ISSUE_REGISTRY[code].stage in mir.STAGE_ORDINAL


# --- to_model_issue mapping (design §2.7 table) ------------------------


def test_unresolved_required_property_excluded_pointer_is_interim_ast_semantic_invalid():
    """`hyperlink /target/uri` is in `EXCLUDED_PROPERTY_POINTERS`, not
    `_HEAD_ASSIGNMENTS` -- no head can abstain from a pointer it was never
    assigned."""
    issue = _issue(
        ab.UNRESOLVED_REQUIRED_PROPERTY, "hyperlink", "/target/uri", source="a1", node_id="b1"
    )
    model_issue = mir.to_model_issue(issue)
    assert model_issue["code"] == "AST_SEMANTIC_INVALID"
    assert model_issue["details"]["interim"] is True
    assert model_issue["details"]["builder_code"] == ab.UNRESOLVED_REQUIRED_PROPERTY


def test_unresolved_required_property_container_pointer_is_interim():
    """A whole missing container (`paragraph /layout/tabs`) has no typed
    head at all -- interim, never `TYPED_HEAD_REQUIRED_ABSTAINED`."""
    issue = _issue(
        ab.UNRESOLVED_REQUIRED_PROPERTY, "paragraph", "/layout/tabs", source="a2", node_id="b2"
    )
    model_issue = mir.to_model_issue(issue)
    assert model_issue["code"] == "AST_SEMANTIC_INVALID"
    assert model_issue["details"]["interim"] is True


def test_unresolved_required_property_indexed_head_pointer_is_typed_head_abstained():
    issue = _issue(
        ab.UNRESOLVED_REQUIRED_PROPERTY,
        "section",
        "/columns/widths_mpt/0",
        source="a3",
        node_id="b3",
    )
    model_issue = mir.to_model_issue(issue)
    assert model_issue["code"] == "TYPED_HEAD_REQUIRED_ABSTAINED"
    assert model_issue["details"]["interim"] is False


def test_unresolved_required_property_scalar_head_pointer_is_typed_head_abstained():
    issue = _issue(ab.UNRESOLVED_REQUIRED_PROPERTY, "run", "/style/bold", source="a4", node_id="b4")
    model_issue = mir.to_model_issue(issue)
    assert model_issue["code"] == "TYPED_HEAD_REQUIRED_ABSTAINED"


def test_unresolved_required_property_builder_pointer_is_never_head_abstained():
    """`/resource_ref` and `/note_id` are builder-supplied; a synthetic
    issue naming them must never be mistaken for a typed head abstention."""
    issue = _issue(
        ab.UNRESOLVED_REQUIRED_PROPERTY,
        "inline_image",
        "/resource_ref",
        source="a5",
        node_id="b5",
    )
    model_issue = mir.to_model_issue(issue)
    assert model_issue["code"] != "TYPED_HEAD_REQUIRED_ABSTAINED"
    assert model_issue["code"] == "AST_SEMANTIC_INVALID"
    assert model_issue["details"]["interim"] is True


@pytest.mark.parametrize(
    "code", [ab.NOTE_REF_UNBOUND, ab.STORY_UNRESOLVED, ab.REPEATED_INDEX_OUT_OF_RANGE]
)
def test_interim_builder_codes_map_to_interim_ast_semantic_invalid(code):
    issue = _issue(code, "note_ref", "/note_id", source="a6", node_id="b6")
    model_issue = mir.to_model_issue(issue)
    assert model_issue["code"] == "AST_SEMANTIC_INVALID"
    assert model_issue["details"]["interim"] is True
    assert model_issue["details"]["builder_code"] == code


def test_canonicalization_refused_schema_validation_error_maps_to_ast_schema_invalid():
    issue = _issue(
        ab.CANONICALIZATION_REFUSED,
        None,
        "/sections/0",
        detail="SCHEMA_VALIDATION_ERROR: bad shape",
    )
    model_issue = mir.to_model_issue(issue)
    assert model_issue["code"] == "AST_SCHEMA_INVALID"
    assert model_issue["details"]["interim"] is False
    assert model_issue["details"]["inner_code"] == "SCHEMA_VALIDATION_ERROR"


def test_canonicalization_refused_semantic_validator_code_maps_to_ast_semantic_invalid():
    issue = _issue(
        ab.CANONICALIZATION_REFUSED,
        None,
        "/sections/0/target/uri",
        detail="BROKEN_INTERNAL_ANCHOR: dangling",
    )
    model_issue = mir.to_model_issue(issue)
    assert model_issue["code"] == "AST_SEMANTIC_INVALID"
    assert model_issue["details"]["interim"] is False
    assert model_issue["details"]["inner_code"] == "BROKEN_INTERNAL_ANCHOR"


def test_canonicalization_refused_unknown_inner_code_maps_to_ast_canonicalization_failed():
    issue = _issue(
        ab.CANONICALIZATION_REFUSED,
        None,
        "/sections/0",
        detail="SOME_NEW_CODE: whatever",
    )
    model_issue = mir.to_model_issue(issue)
    assert model_issue["code"] == "AST_CANONICALIZATION_FAILED"
    assert model_issue["details"]["inner_code"] == "SOME_NEW_CODE"


@pytest.mark.parametrize(
    "code",
    [
        rb.RESOURCE_SLOT_UNRESOLVED,
        rb.RESOURCE_SLOT_DUPLICATE,
        rb.RESOURCE_BYTES_INVALID,
        rb.RESOURCE_CROP_LOW_CONFIDENCE,
        rb.RESOURCE_CROP_TOO_SMALL,
        rb.RESOURCE_CROP_BLANK,
    ],
)
def test_resource_codes_pass_through_unchanged(code):
    issue = _issue(code, "inline_image", "/resource_ref", source="a7", node_id="b7")
    model_issue = mir.to_model_issue(issue)
    assert model_issue["code"] == code


@pytest.mark.parametrize(
    "code",
    [rb.RESOURCE_CROP_LOW_CONFIDENCE, rb.RESOURCE_CROP_TOO_SMALL, rb.RESOURCE_CROP_BLANK],
)
def test_crop_refusal_codes_are_resource_review_errors(code):
    record = mir.MODEL_ISSUE_REGISTRY[code]

    assert (record.category, record.stage, record.severity) == ("RESOURCE", "resource", "error")
    assert (record.recoverability, record.policy_action) == (
        "human_review",
        "return_review_candidate",
    )


def test_assembler_property_conflict_passes_through_unchanged():
    issue = _issue(ab.ASSEMBLER_PROPERTY_CONFLICT, None, "/layout/alignment", source="a8")
    model_issue = mir.to_model_issue(issue)
    assert model_issue["code"] == ab.ASSEMBLER_PROPERTY_CONFLICT


def test_unknown_builder_code_maps_to_result_envelope_invalid():
    issue = _issue("SOME_UNKNOWN_BUILDER_CODE", "run", "/style/bold", source="a9")
    model_issue = mir.to_model_issue(issue)
    assert model_issue["code"] == "RESULT_ENVELOPE_INVALID"


def test_to_model_issue_sets_node_property_pointer_and_nulls_other_ids():
    issue = _issue(ab.UNRESOLVED_REQUIRED_PROPERTY, "run", "/style/bold", source="a1", node_id="b1")
    model_issue = mir.to_model_issue(issue)
    assert model_issue["node_property_pointer"] == "/style/bold"
    assert model_issue["page_ordinal"] is None
    assert model_issue["fragment_sequence_index"] is None
    assert model_issue["local_node_id"] is None
    assert model_issue["node_id"] is None
    assert model_issue["ast_pointer"] is None


def test_to_model_issue_writes_source_into_details():
    issue = _issue(ab.UNRESOLVED_REQUIRED_PROPERTY, "run", "/style/bold", source="a1", node_id="b1")
    model_issue = mir.to_model_issue(issue)
    assert model_issue["details"]["source"] == "a1"


def test_to_model_issue_severity_bucket_for_ast_codes():
    issue = _issue(ab.UNRESOLVED_REQUIRED_PROPERTY, "run", "/style/bold", source="a1", node_id="b1")
    model_issue = mir.to_model_issue(issue)
    assert model_issue["severity"] == "error"
    assert model_issue["recoverability"] == "human_review"
    assert model_issue["policy_action"] == "return_review_candidate"


def test_to_model_issue_details_validate_against_the_registry_on_every_mapping():
    issues = [
        _issue(ab.UNRESOLVED_REQUIRED_PROPERTY, "run", "/style/bold", source="a1", node_id="b1"),
        _issue(ab.UNRESOLVED_REQUIRED_PROPERTY, "paragraph", "/layout/tabs", source="a2"),
        _issue(ab.NOTE_REF_UNBOUND, "note_ref", "/note_id", source="a3"),
        _issue(rb.RESOURCE_SLOT_UNRESOLVED, "inline_image", "/resource_ref", source="a4"),
        _issue(ab.CANONICALIZATION_REFUSED, None, "/x", detail="SCHEMA_VALIDATION_ERROR: bad"),
    ]
    for issue in issues:
        model_issue = mir.to_model_issue(issue)
        mir.validate_details(model_issue["code"], model_issue["details"])


# --- primary_code (§42.7) ----------------------------------------------


def test_primary_code_orders_by_severity_first():
    fatal = {"code": "RESULT_ENVELOPE_INVALID", "severity": "fatal", "stage": "package_result"}
    error = {"code": "AST_SEMANTIC_INVALID", "severity": "error", "stage": "ast_build"}
    assert mir.primary_code([error, fatal]) == "RESULT_ENVELOPE_INVALID"


def test_primary_code_then_orders_by_stage_ordinal():
    early = {
        "code": "TYPED_HEAD_REQUIRED_ABSTAINED",
        "severity": "error",
        "stage": "typed_property",
    }
    late = {"code": "AST_SEMANTIC_INVALID", "severity": "error", "stage": "ast_build"}
    assert mir.primary_code([late, early]) == "TYPED_HEAD_REQUIRED_ABSTAINED"


def test_primary_code_then_orders_by_code_byte_order():
    a = {"code": "AST_SCHEMA_INVALID", "severity": "error", "stage": "canonicalize"}
    b = {"code": "AST_SEMANTIC_INVALID", "severity": "error", "stage": "canonicalize"}
    assert mir.primary_code([a, b]) == "AST_SCHEMA_INVALID"


def test_primary_code_requires_at_least_one_issue():
    with pytest.raises(ValueError):
        mir.primary_code([])


# --- failure_report (§42.7 shape) --------------------------------------


def test_failure_report_shape_matches_section_42_7():
    issue = mir.to_model_issue(
        _issue(ab.UNRESOLVED_REQUIRED_PROPERTY, "run", "/style/bold", source="a1", node_id="b1")
    )
    report = mir.failure_report("ast", [issue])
    assert report["failure_report_schema_version"] == "0.1.0"
    assert report["axis"] == "ast"
    assert report["terminal_status"] == "failed"
    assert report["primary_code"] == issue["code"]
    assert report["retry_count"] == 0
    assert report["attempts"] == []
    assert report["issues"] == [issue]


def test_failure_report_rejects_unknown_axis():
    issue = mir.to_model_issue(
        _issue(ab.UNRESOLVED_REQUIRED_PROPERTY, "run", "/style/bold", source="a1", node_id="b1")
    )
    with pytest.raises(ValueError):
        mir.failure_report("nonsense", [issue])


def test_failure_report_details_validate_against_the_registry():
    issue = mir.to_model_issue(
        _issue(ab.CANONICALIZATION_REFUSED, None, "/x", detail="DUPLICATE_STORY_KIND: dup")
    )
    report = mir.failure_report("ast", [issue])
    for row in report["issues"]:
        mir.validate_details(row["code"], row["details"])


# --- W2-4: §42.6 retry safety ------------------------------------------


@pytest.mark.parametrize("code", list(mir.MODEL_ISSUE_REGISTRY))
def test_every_record_recoverability_is_in_the_closed_enum(code):
    assert mir.MODEL_ISSUE_REGISTRY[code].recoverability in mir.RECOVERABILITY_VALUES


@pytest.mark.parametrize("code", list(mir.MODEL_ISSUE_REGISTRY))
def test_every_record_policy_action_is_in_the_closed_enum(code):
    assert mir.MODEL_ISSUE_REGISTRY[code].policy_action in mir.POLICY_ACTION_VALUES


@pytest.mark.parametrize("code", list(mir.MODEL_ISSUE_REGISTRY))
def test_every_record_category_is_in_the_closed_enum(code):
    assert mir.MODEL_ISSUE_REGISTRY[code].category in mir.CATEGORY_VALUES


@pytest.mark.parametrize(
    "code", [c for c, r in mir.MODEL_ISSUE_REGISTRY.items() if r.severity == "fatal"]
)
def test_fatal_severity_requires_fail_request_policy_action(code):
    """§42.6: `severity = fatal` vyžaduje `policy_action = fail_request`."""
    assert mir.MODEL_ISSUE_REGISTRY[code].policy_action == "fail_request"


def test_no_record_pairs_fail_request_with_a_non_fatal_severity_by_accident():
    """Not an RFC004 requirement in the other direction, but pins today's
    table so a future edit that quietly downgrades a fatal code's severity
    without revisiting its policy_action is caught."""
    for code, record in mir.MODEL_ISSUE_REGISTRY.items():
        if record.policy_action == "fail_request":
            assert record.severity == "fatal", code


# --- W2-4: registry-closure test ----------------------------------------


def _codes_emitted_by_builder_issue_constants() -> frozenset[str]:
    """Every builder/binder code constant `ast_builder.py`/`resource_binder.py`
    define (grep-based over their own source, not a hand-copied list) --
    each one must round-trip through `to_model_issue`/`MODEL_ISSUE_REGISTRY`
    without raising, whatever RFC004 code it maps onto."""
    codes: set[str] = set()
    for module in (ab, rb):
        tree = pyast.parse(Path(inspect.getfile(module)).read_text())
        for node in pyast.walk(tree):
            if (
                isinstance(node, pyast.Assign)
                and isinstance(node.value, pyast.Constant)
                and isinstance(node.value.value, str)
                and node.value.value.isupper()
                and node.value.value == node.value.value.replace(" ", "_")
                and all(
                    isinstance(target, pyast.Name) and target.id.isupper()
                    for target in node.targets
                )
            ):
                codes.add(node.value.value)
    return frozenset(codes)


def test_every_builder_issue_constant_resolves_through_the_registry():
    """Registry-closure (W2-4): every builder/binder issue code the model
    layer can actually raise maps onto a registered RFC004 code -- a code
    that fell through `to_model_issue` unmapped would KeyError inside
    `MODEL_ISSUE_REGISTRY[code]`, not silently pass."""
    for code in _codes_emitted_by_builder_issue_constants():
        issue = _issue(code, "run", "/style/bold", source="a1", node_id="b1")
        model_issue = mir.to_model_issue(issue)
        assert model_issue["code"] in mir.MODEL_ISSUE_REGISTRY


def test_registry_closure_every_registered_code_is_its_own_key():
    """Every `ModelIssueRecord.code` matches the dict key it is stored
    under -- a copy/paste row under the wrong key would otherwise be
    invisible to every other test in this file, which all iterate the
    dict's keys rather than its values."""
    for key, record in mir.MODEL_ISSUE_REGISTRY.items():
        assert record.code == key
