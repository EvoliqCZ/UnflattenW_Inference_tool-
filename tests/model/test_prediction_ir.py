"""M3 exit criterion: seal/assemble into a schema-valid Prediction IR
(design §5.8 D8, §8 M3 exit)."""

from __future__ import annotations

import pytest

from unflatten.model.node_lifecycle import NodeState
from unflatten.model.prediction_ir import (
    InferenceScope,
    PredictionIrInvalid,
    RawDocumentHypothesis,
    assemble,
    prediction_ir_hash,
    prediction_ir_projection,
    seal_fragment,
    validate_model_prediction_ir,
)


def _raw(*, node_count: int = 1) -> RawDocumentHypothesis:
    nodes = tuple(
        NodeState(
            local_node_id=f"n{i}",
            slot_kind="opened_node",
            node_type="document" if i == 0 else "section",
            parent_local_node_id=None if i == 0 else "n0",
            open_event_index=i,
        )
        for i in range(node_count)
    )
    return RawDocumentHypothesis(accepted_tokens=(0, 1, 2), node_states=nodes, terminated=True)


def test_seal_fragment_wraps_raw_with_scope():
    raw = _raw()
    fragment = seal_fragment(raw, InferenceScope())
    assert fragment.raw is raw
    assert fragment.scope.kind == "single_page"


def test_seal_fragment_rejects_empty_node_states():
    empty = RawDocumentHypothesis(accepted_tokens=(), node_states=(), terminated=True)
    with pytest.raises(PredictionIrInvalid):
        seal_fragment(empty, InferenceScope())


def test_seal_fragment_rejects_a_non_terminated_hypothesis():
    """A truncated-but-nonempty hypothesis (`terminated=False`, the
    default) must be rejected regardless of node_states -- the gap review
    item 3 named: node_states non-empty alone used to be treated as
    sealable."""
    from unflatten.model.node_lifecycle import NodeState

    not_terminated = RawDocumentHypothesis(
        accepted_tokens=(0, 1, 2),
        node_states=(
            NodeState(
                local_node_id="n0",
                slot_kind="opened_node",
                node_type="document",
                parent_local_node_id=None,
            ),
        ),
        # terminated left at its default (False) -- this hypothesis never
        # reached a valid mode terminator.
    )
    with pytest.raises(PredictionIrInvalid, match="terminated"):
        seal_fragment(not_terminated, InferenceScope())


def test_assemble_produces_one_document_hypothesis_at_assembled_phase():
    fragment = seal_fragment(_raw(), InferenceScope())
    ir = assemble([fragment])
    assert ir.phase == "assembled"
    assert len(ir.document_hypotheses) == 1
    assert ir.document_hypotheses[0].fragments == (fragment,)


def test_assemble_rejects_empty_fragment_list():
    with pytest.raises(PredictionIrInvalid):
        assemble([])


def test_single_page_hypothesis_is_schema_valid():
    """The M3 exit criterion, quoted in the module docstring: a
    grammar-complete RawDocumentHypothesis seals/assembles into a
    schema-valid Prediction IR."""
    fragment = seal_fragment(_raw(node_count=3), InferenceScope())
    ir = assemble([fragment])
    payload = prediction_ir_projection(ir)
    validate_model_prediction_ir(payload)  # must not raise


def test_projection_omits_runtime_tensor_fields():
    fragment = seal_fragment(_raw(), InferenceScope())
    ir = assemble([fragment])
    payload = prediction_ir_projection(ir)
    node = payload["document_hypotheses"][0]["fragments"][0]["node_states"][0]
    assert "anchor" not in node
    assert "content_summary" not in node


def test_schema_rejects_unknown_slot_kind():
    fragment = seal_fragment(_raw(), InferenceScope())
    ir = assemble([fragment])
    payload = prediction_ir_projection(ir)
    payload["document_hypotheses"][0]["fragments"][0]["node_states"][0]["slot_kind"] = "bogus"
    with pytest.raises(PredictionIrInvalid):
        validate_model_prediction_ir(payload)


def test_schema_rejects_additional_properties():
    fragment = seal_fragment(_raw(), InferenceScope())
    ir = assemble([fragment])
    payload = prediction_ir_projection(ir)
    payload["unexpected_field"] = True
    with pytest.raises(PredictionIrInvalid):
        validate_model_prediction_ir(payload)


def test_hash_is_deterministic_for_equal_payloads():
    fragment = seal_fragment(_raw(), InferenceScope())
    ir = assemble([fragment])
    payload_a = prediction_ir_projection(ir)
    payload_b = prediction_ir_projection(assemble([seal_fragment(_raw(), InferenceScope())]))
    assert prediction_ir_hash(payload_a) == prediction_ir_hash(payload_b)


# --- typed predictions (AST Builder design §2, T1) -------------------------


def _typed_payload(value):
    from dataclasses import replace

    from unflatten.model.typed_decode import TypedPrediction

    raw = replace(
        _raw(node_count=2),
        typed_predictions=(
            TypedPrediction("n1", "section", "/columns/count", "expert_adapter.dense", value),
        ),
    )
    return prediction_ir_projection(assemble([seal_fragment(raw, InferenceScope())]))


def test_typed_prediction_is_projected_as_a_closed_record():
    payload = _typed_payload(2)
    validate_model_prediction_ir(payload)
    assert payload["model_prediction_ir_schema_version"] == "0.4.0"
    assert payload["document_hypotheses"][0]["fragments"][0]["typed_predictions"] == [
        {
            "local_node_id": "n1",
            "node_type": "section",
            "pointer": "/columns/count",
            "head_id": "expert_adapter.dense",
            "value": 2,
        }
    ]


def test_schema_rejects_a_float_typed_value():
    """RFC004 §25.3: no floating-point value is emitted."""
    with pytest.raises(PredictionIrInvalid):
        validate_model_prediction_ir(_typed_payload(2.5))


def test_schema_rejects_a_typed_record_missing_its_head():
    payload = _typed_payload(2)
    del payload["document_hypotheses"][0]["fragments"][0]["typed_predictions"][0]["head_id"]
    with pytest.raises(PredictionIrInvalid):
        validate_model_prediction_ir(payload)


def test_schema_accepts_a_null_typed_value():
    """Follow-up to T5: a JSON `null` typed value (palette "no colour"
    class, or a `borders_is_null` container -- RFC004-ERRATA-003 E1) is
    schema-valid, not merely tolerated by the projection."""
    payload = _typed_payload(None)
    validate_model_prediction_ir(payload)  # must not raise
    assert payload["document_hypotheses"][0]["fragments"][0]["typed_predictions"][0][
        "value"
    ] is None


def test_hash_of_a_null_typed_value_is_stable_and_differs_from_no_prediction():
    """(2) `prediction_ir_hash` over a payload with a null typed value is
    deterministic, and differs from the same payload without that
    prediction -- JSON `null` is not silently collapsed to "no value"."""
    with_null = _typed_payload(None)
    hash_a = prediction_ir_hash(with_null)
    hash_b = prediction_ir_hash(_typed_payload(None))
    assert hash_a == hash_b

    without_prediction = prediction_ir_projection(
        assemble([seal_fragment(_raw(node_count=2), InferenceScope())])
    )
    assert prediction_ir_hash(without_prediction) != hash_a


def test_old_prediction_ir_schema_is_rejected_not_treated_as_no_regions():
    payload = prediction_ir_projection(assemble([seal_fragment(_raw(), InferenceScope())]))
    payload["model_prediction_ir_schema_version"] = "0.2.0"
    with pytest.raises(PredictionIrInvalid, match="0.4.0"):
        validate_model_prediction_ir(payload)


def test_region_prediction_is_closed_and_degenerate_geometry_is_refused():
    from dataclasses import replace

    from unflatten.model.region_codec import Region
    from unflatten.model.region_decode import RegionHypothesis

    region = Region(0, (1, 2, 3, 4), "complete", 800_000)
    raw = replace(
        _raw(),
        region_predictions=(
            RegionHypothesis("n0", "document", "region", (region,), 800_000),
        ),
    )
    payload = prediction_ir_projection(assemble([seal_fragment(raw, InferenceScope())]))
    assert payload["document_hypotheses"][0]["fragments"][0]["region_predictions"] == [
        {
            "local_node_id": "n0",
            "node_type": "document",
            "alignment_status": "region",
            "regions": [
                {
                    "page_ordinal": 0,
                    "bbox_ppm": [1, 2, 3, 4],
                    "continuation": "complete",
                    "confidence_ppm": 800_000,
                }
            ],
            "confidence_ppm": 800_000,
        }
    ]
    payload["document_hypotheses"][0]["fragments"][0]["region_predictions"][0]["regions"][0][
        "bbox_ppm"
    ] = [0, 0, 0, 1]
    with pytest.raises(PredictionIrInvalid, match="positive area"):
        validate_model_prediction_ir(payload)
