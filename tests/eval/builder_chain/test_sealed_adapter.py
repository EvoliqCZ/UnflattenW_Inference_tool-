"""`eval.builder_chain.sealed_adapter` (design §2.6 U19, plan P7).

Torch-free at import time (module docstring pin, mirrors `sealed.py`'s own
promise): `page_hypothesis` never imports `prediction_ir`/`node_lifecycle`,
it mirrors `hypothesis.from_model_hypothesis`'s own anchor rule directly
over the sealed `PageDecodeResult` shape. This test proves the two paths
agree on one real page by building BOTH a `RawDocumentHypothesis` (the
model side) and its sealed-artefact projection, and checking they parse to
the identical `PageHypothesis`."""

from __future__ import annotations

import dataclasses

import pytest

from tests.assembly.test_hypothesis import PAGE, TOKENIZER, TWO_SECTION_PAGE, VOCABULARY, _raw
from unflatten.assembly import hypothesis as hy
from unflatten.eval.builder_chain import sealed_adapter as sa
from unflatten.eval import sealed_pages as sealed
from unflatten.model.typed_decode import TypedPrediction


def _page_decode_result(raw) -> sealed.PageDecodeResult:
    """The sealed projection of `raw` -- exactly what `decode.seal_page`
    would have written for a `"terminated"` page (module docstring)."""
    node_states = tuple(
        sealed.NodeStateProjection(
            local_node_id=s.local_node_id,
            slot_kind=s.slot_kind,
            node_type=s.node_type,
            parent_local_node_id=s.parent_local_node_id,
            open_event_index=s.open_event_index,
            leaf_event_index=s.leaf_event_index,
            resume_event_index=s.resume_event_index,
            close_event_index=s.close_event_index,
        )
        for s in raw.node_states
    )
    typed_predictions = tuple(
        {
            "local_node_id": t.local_node_id,
            "node_type": t.node_type,
            "pointer": t.pointer,
            "head_id": t.head_id,
            "value": t.value,
        }
        for t in raw.typed_predictions
    )
    return sealed.PageDecodeResult(
        document_bundle_id="bundle_test",
        outcome="terminated",
        accepted_tokens=tuple(raw.accepted_tokens),
        node_states=node_states,
        typed_predictions=typed_predictions,
    )


def test_page_hypothesis_equals_from_model_hypothesis_on_one_page() -> None:
    bare = _raw(TWO_SECTION_PAGE)
    run_id = next(
        s.local_node_id for s in bare.node_states if 7 in (s.open_event_index, s.leaf_event_index)
    )
    typed = (TypedPrediction(run_id, "run", "/style/bold", "h.run", True),)
    raw = _raw(TWO_SECTION_PAGE, typed)
    page = _page_decode_result(raw)

    from_sealed = sa.page_hypothesis(
        page, vocabulary=VOCABULARY, tokenizer=TOKENIZER, page_input=PAGE
    )
    from_model = hy.from_model_hypothesis(
        raw, vocabulary=VOCABULARY, tokenizer=TOKENIZER, page_input=PAGE
    )

    assert from_sealed == from_model


def test_page_hypothesis_refuses_a_non_terminated_page() -> None:
    page = sealed.PageDecodeResult(document_bundle_id="b", outcome="max_steps_exceeded")
    with pytest.raises(ValueError, match="terminated"):
        sa.page_hypothesis(page, vocabulary=VOCABULARY, tokenizer=TOKENIZER, page_input=PAGE)


def test_page_hypothesis_unknown_node_id_raises_page_stream_invalid() -> None:
    raw = _raw(TWO_SECTION_PAGE)
    page = dataclasses.replace(
        _page_decode_result(raw),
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
    with pytest.raises(hy.PageStreamInvalid, match="n999"):
        sa.page_hypothesis(page, vocabulary=VOCABULARY, tokenizer=TOKENIZER, page_input=PAGE)


# ---------------------------------------------------------------------------
# R12 -- DEC-038, S2 is retired
# ---------------------------------------------------------------------------


def _artefact(checkpoint_id: str) -> sealed.SealedCohortArtefact:
    return sealed.SealedCohortArtefact(
        role="s2_exit_iid_provisional",
        arm="trained",
        eval_cache_identity={"checkpoint_id": checkpoint_id},
        cohort_manifest_sha256="sha256:" + "00" * 32,
        accounting=sealed.CohortAccounting(
            eligible=0,
            withdrawn_text_coverage_floor=0,
            attempted=0,
            decoded=0,
            capability_excluded=0,
            grammar_refused=0,
            text_encoding_failed=0,
            over_length=0,
        ),
        pages=(),
    )


def test_refuse_unless_checkpoint_ok_accepts_a_matching_non_retired_id() -> None:
    artefact = _artefact("ckpt_abc")
    sa.refuse_unless_checkpoint_ok(artefact, "ckpt_abc")  # no raise


def test_refuse_unless_checkpoint_ok_rejects_a_mismatched_id() -> None:
    artefact = _artefact("ckpt_abc")
    with pytest.raises(sa.SealedArtefactRefused, match="ckpt_abc"):
        sa.refuse_unless_checkpoint_ok(artefact, "ckpt_xyz")


def test_refuse_unless_checkpoint_ok_rejects_the_retired_s2_id_even_when_ids_match() -> None:
    """R12: the S2 `s2-discovery-v13` checkpoint is refused even though the
    caller's `--checkpoint-id` and the artefact's own agree -- DEC-038, S2
    is retired, not merely superseded."""
    retired = next(iter(sa.RETIRED_CHECKPOINT_IDS))
    artefact = _artefact(retired)
    with pytest.raises(sa.SealedArtefactRefused, match="retired"):
        sa.refuse_unless_checkpoint_ok(artefact, retired)


def test_retired_checkpoint_ids_pins_the_s2_v13_checkpoint() -> None:
    assert sa.RETIRED_CHECKPOINT_IDS == frozenset(
        {"ckpt_3561da0944cb07f62d522e3f83afbe9f90e6d7577b7b3f5f39aaf40cae0afb4c"}
    )


# ---------------------------------------------------------------------------
# U19 -- vocabulary refusal
# ---------------------------------------------------------------------------


def test_refuse_unless_vocabulary_matches_accepts_the_equal_hash() -> None:
    from unflatten.model import composite_vocab as cv

    allowlist = cv.build_qwen_text_allowlist(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32,
        native_vocab_size=8,
        classify=lambda native_id: None,
    )
    vocabulary = cv.make_composite_vocabulary(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32, allowlist_payload=allowlist
    )
    artefact = dataclasses.replace(
        _artefact("ckpt_abc"),
        eval_cache_identity={
            "checkpoint_id": "ckpt_abc",
            "composite_vocabulary_hash": vocabulary.artifact_hash,
        },
    )
    sa.refuse_unless_vocabulary_matches(vocabulary, artefact)  # no raise


def test_refuse_unless_vocabulary_matches_rejects_a_different_hash() -> None:
    from unflatten.model import composite_vocab as cv

    allowlist = cv.build_qwen_text_allowlist(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32,
        native_vocab_size=8,
        classify=lambda native_id: None,
    )
    vocabulary = cv.make_composite_vocabulary(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32, allowlist_payload=allowlist
    )
    artefact = dataclasses.replace(
        _artefact("ckpt_abc"),
        eval_cache_identity={
            "checkpoint_id": "ckpt_abc",
            "composite_vocabulary_hash": "sha256:" + "ff" * 32,
        },
    )
    with pytest.raises(sa.SealedArtefactRefused, match="composite_vocabulary_hash"):
        sa.refuse_unless_vocabulary_matches(vocabulary, artefact)


def test_page_input_is_pinned_and_a_single_page_never_reads_page_ordinal() -> None:
    """U20: `PAGE_INPUT.page_ordinal` is pinned to 0 with a comment that a
    single standalone page never reads it -- `assemble([page], ...)` with
    one page never compares ordinals against a neighbour."""
    assert sa.PAGE_INPUT == hy.PageInput(page_ordinal=0, width_px=2480, height_px=3508)
