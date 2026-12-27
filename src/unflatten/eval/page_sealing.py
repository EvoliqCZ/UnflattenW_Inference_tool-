from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from typing import Any

import torch

from unflatten.eval import sealed_pages as sealed
from unflatten.eval.sealed_pages import NodeStateProjection, PageDecodeResult
from unflatten.model.hashing import domain_hash
from unflatten.model.prediction_ir import (
    FragmentHypothesis,
    InferenceScope,
    RawDocumentHypothesis,
    assemble,
    prediction_ir_projection,
    region_prediction_projection,
    seal_fragment,
    typed_prediction_projection,
)
from unflatten.model.prediction_ir import (
    prediction_ir_hash as compute_prediction_ir_hash,
)


#: `RawDocumentHypothesis.terminated == True` reaches this scope kind only
#: (design §6, "Reference text"; §36.1:2398 licenses `single_page`). Under
#: DEC-033 every page is a standalone document, so this holds for every
#: cohort page regardless of slice (`s2_gate.cohort`'s `single_page_docs`
#: and `multi_page_pages` slices alike) -- not only pages from a
#: single-page document. MUST equal `sealed._SCOPE_KIND` -- both name the
#: one V0 `InferenceScope.kind` value.
_SCOPE_KIND = "single_page"

#: RFC004 inference-mode literal §36.1 makes mandatory on every prediction
#: manifest. MUST equal `sealed.INFERENCE_MODE`.
_INFERENCE_MODE = sealed.INFERENCE_MODE

_INPUT_PARITY_DOMAIN = "rfc005.s2-gate.input-parity-proof/v1"


def _tensor_sha256(t: torch.Tensor) -> str:
    """Hash `t`'s exact bytes, dtype included in the hashed payload so two
    runs that fed the model different dtypes over identical values (e.g.
    bfloat16 zeros vs float32 zeros) never collide (must_fix 2, code
    review). `Tensor.numpy()` raises `TypeError` on bfloat16 --
    `build_gate13_decode_kwargs` produces visual features in bfloat16 by
    default (`s1_runner.py:2539,2549`), so every terminated page crashed
    here. bfloat16 is reinterpreted as `uint16` (same 2-byte width, exact
    bit pattern preserved) before going to numpy; every other dtype numpy
    already supports natively. Never upcast to float32: that would hash a
    value that was never actually fed to the model."""
    t = t.detach().to("cpu").contiguous()
    if t.dtype == torch.bfloat16:
        raw_bytes = t.view(torch.uint16).numpy().tobytes()
    else:
        raw_bytes = t.numpy().tobytes()
    payload = f"{t.dtype}:".encode() + raw_bytes
    return hashlib.sha256(payload).hexdigest()


def compute_input_parity_proof_hash(
    *,
    document_bundle_id: str,
    eval_cache_identity: Mapping[str, Any],
    visual_features: torch.Tensor,
    component_lock_hash: str,
    selection_policy_hash: str,
) -> str:
    """RFC005 §36.1:2400's mandatory `input_parity_proof_hash`, binding all
    four things InputParityProof names: the page identity, the production-
    preprocessor **Component Lock** (`component_lock_hash` -- required, not
    folded optionally into `eval_cache_identity`: an optional binding a
    caller may forget to supply is the same failure as not having one), the
    window/page-selection algorithm (`selection_policy_hash` -- for this
    cohort, the cohort manifest's own `policy_hash`), and the resulting
    input hashes (a hash of the exact visual-features tensor decoded).
    `eval_cache_identity` (`split` excluded -- it is expected to differ
    across arms of the same run measured against the same page) is folded
    in too, so a caller cannot silently substitute another page's features
    under the same `document_bundle_id`, another Component Lock, or another
    selection rule without this hash moving."""
    identity_without_split = {k: v for k, v in eval_cache_identity.items() if k != "split"}
    payload = {
        "document_bundle_id": document_bundle_id,
        "eval_cache_identity": identity_without_split,
        "component_lock_hash": component_lock_hash,
        "selection_policy_hash": selection_policy_hash,
        "visual_features_sha256": _tensor_sha256(visual_features),
    }
    return domain_hash(_INPUT_PARITY_DOMAIN, payload)


def _project_node_states(node_states: Iterable[Any]) -> tuple[NodeStateProjection, ...]:
    """Real `node_lifecycle.NodeState` objects (which carry torch tensor
    fields `anchor`/`content_summary`) projected into the torch-free
    `sealed.NodeStateProjection` shape -- exactly the fields `prediction_ir.
    _node_state_projection` keeps, nothing else, so phase B (which never
    imports torch) can carry and rehash them."""
    return tuple(
        NodeStateProjection(
            local_node_id=node.local_node_id,
            slot_kind=node.slot_kind,
            node_type=node.node_type,
            parent_local_node_id=node.parent_local_node_id,
            open_event_index=node.open_event_index,
            leaf_event_index=node.leaf_event_index,
            resume_event_index=node.resume_event_index,
            close_event_index=node.close_event_index,
        )
        for node in node_states
    )


def _node_state_projections(
    hypothesis: RawDocumentHypothesis,
) -> tuple[NodeStateProjection, ...]:
    """`hypothesis.node_states` projected via `_project_node_states` -- see
    that function for what is kept and why."""
    return _project_node_states(hypothesis.node_states)


def seal_page(
    *,
    document_bundle_id: str,
    hypothesis: RawDocumentHypothesis,
    eval_cache_identity: Mapping[str, Any],
    visual_features: torch.Tensor,
    component_lock_hash: str,
    selection_policy_hash: str,
    decode_fn_identity: str | None = None,
    max_steps: int | None = None,
    decode_fn_inner_identity: str | None = None,
    detail: str | None = None,
) -> PageDecodeResult:
    """Seal a `"terminated"` hypothesis into a `PageDecodeResult` carrying
    all three §36.1-mandatory fields (M4), PLUS the hypothesis fields
    `prediction_ir_hash` was computed over (`accepted_tokens`/
    `node_states`/`typed_predictions`/`resource_predictions`/`issues`) --
    without them phase B has a hash but nothing to recompute it from,
    which defeats the seal (M4 follow-up).

    `decode_fn_identity`/`max_steps`/`decode_fn_inner_identity` (code
    review follow-up, "carry gate 13's decode_fn identity through to the
    artefact", two rounds): `decode_page`'s `wiring` return value -- which
    callee actually ran the decode, both the wrapper (`decode_fn_identity`)
    and, distinguishingly, what it wraps (`decode_fn_inner_identity`).
    Optional here only because `seal_page` is also exercised directly
    against a hand-built hypothesis in tests that predate this evidence;
    `decode_cohort` always supplies all three.

    `detail` (DEC-031 task 2): `_loop_guard_detail`'s JSON string, or
    `None` when the guard was off -- see that function."""
    fragment: FragmentHypothesis = seal_fragment(hypothesis, InferenceScope(kind=_SCOPE_KIND))
    ir = assemble((fragment,))
    ir_hash = compute_prediction_ir_hash(prediction_ir_projection(ir))
    parity_hash = compute_input_parity_proof_hash(
        document_bundle_id=document_bundle_id,
        eval_cache_identity=eval_cache_identity,
        visual_features=visual_features,
        component_lock_hash=component_lock_hash,
        selection_policy_hash=selection_policy_hash,
    )
    return PageDecodeResult(
        document_bundle_id=document_bundle_id,
        outcome="terminated",
        prediction_ir_hash=ir_hash,
        inference_mode=_INFERENCE_MODE,
        input_parity_proof_hash=parity_hash,
        scope=_SCOPE_KIND,
        accepted_tokens=tuple(hypothesis.accepted_tokens),
        node_states=_node_state_projections(hypothesis),
        typed_predictions=tuple(
            typed_prediction_projection(t) for t in hypothesis.typed_predictions
        ),
        region_predictions=sealed._sealed_region_predictions(
            [region_prediction_projection(r) for r in hypothesis.region_predictions]
        ),
        resource_predictions=tuple(hypothesis.resource_predictions),
        issues=tuple(hypothesis.issues),
        decode_fn_identity=decode_fn_identity,
        max_steps=max_steps,
        decode_fn_inner_identity=decode_fn_inner_identity,
        detail=detail,
    )
