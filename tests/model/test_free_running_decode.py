"""M3 exit criterion (design §8 M3): synthetic single-page pixels produce a
grammar-complete `RawDocumentHypothesis` -- no gold prefix -- that
seals/assembles into a schema-valid Prediction IR.

Uses a scripted stub in place of `QwenDenseCandidateModel`: `decode_free_running`
only calls `model.encode_hidden(batch)` and `model.composite_head(hidden)`
(a narrow duck-typed surface, mirroring `candidate_loader.DecoderLike`'s own
reasoning), so this test can drive EXACTLY the token sequence it wants to
prove the mechanics against -- node lifecycle, stop semantics, Prediction IR
-- fully decoupled from whether an actual trained model would choose that
sequence (a quality question, explicitly out of M3 scope, design §8 M3
exit: "bez quality claimu").
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import composite_grammar as cg  # noqa: E402
from unflatten.model import composite_vocab as cv  # noqa: E402
from unflatten.model import events_vocab as ev  # noqa: E402
from unflatten.model.free_running_decode import (  # noqa: E402
    DecodeConfig,
    DecodeMaxStepsExceeded,
    decode_free_running,
)
from unflatten.model.prediction_ir import (  # noqa: E402
    InferenceScope,
    assemble,
    prediction_ir_projection,
    seal_fragment,
    validate_model_prediction_ir,
)

CAPABILITY_PROFILE_ID = "dense-v0-s1-exact-text-v1"
STRUCTURAL_PROFILE = "word-visual-v1.1"


def _make_vocabulary(*, native_vocab_size: int = 8) -> cv.CompositeVocabulary:
    def classify(native_id: int) -> tuple[str, ...] | None:
        return None

    allowlist_payload = cv.build_qwen_text_allowlist(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32,
        native_vocab_size=native_vocab_size,
        classify=classify,
    )
    return cv.make_composite_vocabulary(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32,
        allowlist_payload=allowlist_payload,
    )


def _controller(vocabulary: cv.CompositeVocabulary) -> cg.CompositeGrammarController:
    return cg.CompositeGrammarController(
        vocabulary=vocabulary,
        capability_profile_id=CAPABILITY_PROFILE_ID,
        structural_profile=STRUCTURAL_PROFILE,
    )


#: A minimal complete document (matches `test_composite_grammar.py`'s own
#: structural-only fixture): DOCUMENT_OPEN, SECTION_OPEN, SECTION_CLOSE,
#: DOCUMENT_CLOSE, END_DOCUMENT -- five structural tokens, no text/byte mode.
_MINIMAL_DOCUMENT = [
    "DOCUMENT_OPEN",
    "SECTION_OPEN",
    "SECTION_CLOSE",
    "DOCUMENT_CLOSE",
    "END_DOCUMENT",
]


class _ScriptedModel:
    """Duck-typed `encode_hidden`/`composite_head` stand-in that always
    scores `target_tokens[step]` highest, where `step` is read off the
    growing composite sequence's length (visual placeholder block excluded).
    Ignores tensor content entirely -- this proves `decode_free_running`'s
    control flow, not a trained model's quality.

    Also implements `encode_prefix`/`encode_step` (design §20's KV-cache
    surface, `decode_free_running`'s default path since that design) --
    the SAME `self._next_step` bookkeeping `encode_hidden` used, just split
    across the two calls the cache path actually makes. `state` is `None`
    throughout: this scripted stub has no real cache to carry, only the
    step counter it already keeps as an attribute.
    """

    def __init__(self, *, ranges: cv.PackedRanges, visual_tokens: int, target_tokens: list[int]):
        self.ranges = ranges
        self.visual_tokens = visual_tokens
        self.target_tokens = target_tokens
        self._next_step: int | None = None

    def encode_hidden(self, batch):
        composite_len = batch.composite_input_ids.shape[1]
        self._next_step = composite_len - self.visual_tokens - 1  # prefix ends with BOS
        hidden = torch.zeros(1, composite_len, 1)
        return hidden, 0

    def encode_prefix(self, batch):
        composite_len = batch.composite_input_ids.shape[1]
        self._next_step = composite_len - self.visual_tokens - 1  # prefix ends with BOS
        return None, torch.zeros(1, 1)

    def encode_step(self, state, new_token_id):
        del new_token_id
        self._next_step += 1
        return state, torch.zeros(1, 1)

    def composite_head(self, hidden):
        del hidden
        logits = torch.full((1, self.ranges.total_count), -100.0)
        logits[0, self.target_tokens[self._next_step]] = 100.0
        return logits


def _packed_minimal_document(vocabulary: cv.CompositeVocabulary) -> list[int]:
    return [
        vocabulary.pack(cv.StructuralRef(local_id=ev.TOKEN_IDS[name])) for name in _MINIMAL_DOCUMENT
    ]


def test_decode_free_running_reaches_grammar_complete_without_gold_prefix():
    vocabulary = _make_vocabulary()
    controller = _controller(vocabulary)
    target_tokens = _packed_minimal_document(vocabulary)
    model = _ScriptedModel(ranges=vocabulary.ranges, visual_tokens=3, target_tokens=target_tokens)
    visual_features = torch.zeros(1, 3, 1)
    image_grid_thw = torch.tensor([[1, 1, 3]])
    config = DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10)

    raw = decode_free_running(
        model=model,
        controller=controller,
        vocabulary=vocabulary,
        visual_features=visual_features,
        image_grid_thw=image_grid_thw,
        image_token_id=0,
        config=config,
    )

    assert raw.accepted_tokens == tuple(target_tokens)
    assert raw.terminated is True


def test_node_lifecycle_matches_the_decoded_document_section_structure():
    vocabulary = _make_vocabulary()
    controller = _controller(vocabulary)
    target_tokens = _packed_minimal_document(vocabulary)
    model = _ScriptedModel(ranges=vocabulary.ranges, visual_tokens=2, target_tokens=target_tokens)
    config = DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10)

    raw = decode_free_running(
        model=model,
        controller=controller,
        vocabulary=vocabulary,
        visual_features=torch.zeros(1, 2, 1),
        image_grid_thw=torch.tensor([[1, 1, 2]]),
        image_token_id=0,
        config=config,
    )

    assert [n.node_type for n in raw.node_states] == ["document", "section"]
    document, section = raw.node_states
    assert document.parent_local_node_id is None
    assert section.parent_local_node_id == document.local_node_id
    assert document.open_event_index == 0 and document.close_event_index == 3
    assert section.open_event_index == 1 and section.close_event_index == 2


def test_decoded_hypothesis_seals_and_assembles_into_schema_valid_prediction_ir():
    """The M3 exit criterion itself."""
    vocabulary = _make_vocabulary()
    controller = _controller(vocabulary)
    target_tokens = _packed_minimal_document(vocabulary)
    model = _ScriptedModel(ranges=vocabulary.ranges, visual_tokens=1, target_tokens=target_tokens)
    config = DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10)

    raw = decode_free_running(
        model=model,
        controller=controller,
        vocabulary=vocabulary,
        visual_features=torch.zeros(1, 1, 1),
        image_grid_thw=torch.tensor([[1, 1, 1]]),
        image_token_id=0,
        config=config,
    )
    fragment = seal_fragment(raw, InferenceScope())
    ir = assemble([fragment])
    payload = prediction_ir_projection(ir)
    validate_model_prediction_ir(payload)  # must not raise


def test_max_steps_exceeded_raises_typed_failure_never_truncates():
    vocabulary = _make_vocabulary()
    controller = _controller(vocabulary)
    target_tokens = _packed_minimal_document(vocabulary)  # needs 5 steps
    model = _ScriptedModel(ranges=vocabulary.ranges, visual_tokens=1, target_tokens=target_tokens)
    config = DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=3)

    with pytest.raises(DecodeMaxStepsExceeded):
        decode_free_running(
            model=model,
            controller=controller,
            vocabulary=vocabulary,
            visual_features=torch.zeros(1, 1, 1),
            image_grid_thw=torch.tensor([[1, 1, 1]]),
            image_token_id=0,
            config=config,
        )


def test_max_steps_exceeded_carries_the_accepted_tokens_and_node_states():
    """Bug `max-steps-discards-the-evidence`: the exception must expose what
    the loop had accumulated at the cap, not just a message -- a stub that
    never terminates lets `accepted_tokens`/`node_states` be checked
    against `max_steps` exactly."""
    vocabulary = _make_vocabulary()
    controller = _controller(vocabulary)
    target_tokens = _packed_minimal_document(vocabulary)  # needs 5 steps
    model = _ScriptedModel(ranges=vocabulary.ranges, visual_tokens=1, target_tokens=target_tokens)
    max_steps = 3
    config = DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=max_steps)

    with pytest.raises(DecodeMaxStepsExceeded) as excinfo:
        decode_free_running(
            model=model,
            controller=controller,
            vocabulary=vocabulary,
            visual_features=torch.zeros(1, 1, 1),
            image_grid_thw=torch.tensor([[1, 1, 1]]),
            image_token_id=0,
            config=config,
        )

    exc = excinfo.value
    assert exc.accepted_tokens == tuple(target_tokens[:max_steps])
    assert len(exc.accepted_tokens) == max_steps
    assert len(exc.node_states) >= 1
    assert [n.node_type for n in exc.node_states][:2] == ["document", "section"]


#: The real training-cache shape (measured 2026-09-07 on
#: `cache-exact-text-300dpi-ab-1176-c5`, 80/80 pages): every target starts
#: `FRAGMENT_BEGIN, RESUME_NODE(document)`, ends `..., SUSPEND_NODE(document),
#: END_FRAGMENT`, and never contains `END_DOCUMENT`.
_FRAGMENT_SHAPED_STREAM = [
    "FRAGMENT_BEGIN",
    "RESUME_NODE(document)",
    "SECTION_OPEN",
    "SECTION_CLOSE",
    "SUSPEND_NODE(document)",
    "END_FRAGMENT",
]


def test_decode_free_running_completes_the_fragment_protocol_shape():
    """Decode-level regression at the real training-cache shape: the
    grammar's fragment protocol (`grammar.py` §18.8) reaches `terminated`
    via `SUSPEND_NODE(document)` + `END_FRAGMENT`, never `END_DOCUMENT` --
    and the resulting hypothesis must seal, not raise and not hit the step
    cap. Before the `node_lifecycle` fix this went RED with
    `UnsupportedResumeInV0` raised on `RESUME_NODE(document)`."""
    vocabulary = _make_vocabulary()
    controller = _controller(vocabulary)
    target_tokens = [
        vocabulary.pack(cv.StructuralRef(local_id=ev.TOKEN_IDS[name]))
        for name in _FRAGMENT_SHAPED_STREAM
    ]
    model = _ScriptedModel(ranges=vocabulary.ranges, visual_tokens=1, target_tokens=target_tokens)
    config = DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10)

    raw = decode_free_running(
        model=model,
        controller=controller,
        vocabulary=vocabulary,
        visual_features=torch.zeros(1, 1, 1),
        image_grid_thw=torch.tensor([[1, 1, 1]]),
        image_token_id=0,
        config=config,
    )

    assert raw.accepted_tokens == tuple(target_tokens)
    assert raw.terminated is True

    fragment = seal_fragment(raw, InferenceScope())
    ir = assemble([fragment])
    payload = prediction_ir_projection(ir)
    validate_model_prediction_ir(payload)  # must not raise

    document_state, = (n for n in raw.node_states if n.node_type == "document")
    assert document_state.slot_kind == "continuation_proxy"
    assert document_state.resume_event_index == 1  # RESUME_NODE(document) is accepted_tokens[1]
    assert document_state.open_event_index is None
    assert sum(1 for n in raw.node_states if n.node_type == "document") == 1


def test_determinism_same_scripted_model_gives_identical_hypothesis():
    vocabulary = _make_vocabulary()
    target_tokens = _packed_minimal_document(vocabulary)

    def _run():
        controller = _controller(vocabulary)
        model = _ScriptedModel(
            ranges=vocabulary.ranges, visual_tokens=2, target_tokens=target_tokens
        )
        config = DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10)
        return decode_free_running(
            model=model,
            controller=controller,
            vocabulary=vocabulary,
            visual_features=torch.zeros(1, 2, 1),
            image_grid_thw=torch.tensor([[1, 1, 2]]),
            image_token_id=0,
            config=config,
        )

    raw_a, raw_b = _run(), _run()
    assert raw_a.accepted_tokens == raw_b.accepted_tokens
    assert [n.node_type for n in raw_a.node_states] == [n.node_type for n in raw_b.node_states]


def test_tie_break_policy_is_pinned_not_configurable():
    with pytest.raises(ValueError, match="tie_break"):
        DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, tie_break="highest_packed_id")


def test_max_steps_must_be_positive():
    with pytest.raises(ValueError, match="max_steps"):
        DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=0)


def test_structural_anchor_does_not_retain_the_full_step_hidden_tensor():
    """Regression for the H200 OOM: `hidden` from `model.encode_hidden` spans
    the WHOLE growing composite sequence (visual placeholder block + accepted
    tokens so far -- ~8,580 visual tokens alone at 300 DPI). Before the fix,
    `tracker.apply_structural_token` was handed `hidden[:, -1, :][0]`, a VIEW
    that keeps that entire base tensor alive for as long as the resulting
    `NodeState` lives -- and `RawDocumentHypothesis.node_states` lives for the
    whole decode and beyond. This test uses a stub `encode_hidden` whose
    hidden tensor is deliberately large (simulating the visual-token-heavy
    sequence) and proves the base tensor is collectable once its step ends,
    i.e. nothing downstream is still holding a view into it.

    Without the fix this goes RED as: every `weakref.ref` in `step_hidden_refs`
    stays alive (`wr() is not None`) after `gc.collect()`, because each
    accepted structural token's `NodeState.anchor` is a view rooted in that
    step's `hidden`, and `raw.node_states` (held by this test) keeps that
    chain alive.
    """
    import gc
    import weakref

    vocabulary = _make_vocabulary()
    controller = _controller(vocabulary)
    target_tokens = _packed_minimal_document(vocabulary)  # 5 structural tokens
    visual_tokens = 64
    d_model = 512  # small on purpose; only the RATIO to seq_len matters here
    step_hidden_refs: list[weakref.ReferenceType] = []

    class _RetentionProbeModel:
        """Like `_ScriptedModel`, but its hidden tensor is deliberately
        large (visual-token-sized) and every step's tensor is weakly
        tracked so the test can prove it becomes collectable."""

        def __init__(self) -> None:
            self._next_step: int | None = None

        def encode_hidden(self, batch):
            composite_len = batch.composite_input_ids.shape[1]
            self._next_step = composite_len - visual_tokens - 1  # prefix ends with BOS
            hidden = torch.zeros(1, composite_len, d_model)
            step_hidden_refs.append(weakref.ref(hidden))
            return hidden, 0

        def encode_prefix(self, batch):
            composite_len = batch.composite_input_ids.shape[1]
            self._next_step = composite_len - visual_tokens - 1  # prefix ends with BOS
            hidden = torch.zeros(1, composite_len, d_model)
            step_hidden_refs.append(weakref.ref(hidden))
            return None, hidden[:, -1, :]

        def encode_step(self, state, new_token_id):
            del new_token_id
            self._next_step += 1
            # A deliberately large tensor again (visual-token-sized), same
            # as `encode_prefix` -- a real KV-cache step returns a small,
            # freshly materialized `(batch, d_model)` tensor (dense_adapter
            # allocates it, never a view into the growing sequence), but
            # this scripted stub keeps the SAME large-tensor-plus-slice
            # shape as `encode_hidden` used to, so this test still exercises
            # `decode_free_running`'s own `.detach().clone()` regardless of
            # which arm supplied the view.
            hidden = torch.zeros(1, visual_tokens, d_model)
            step_hidden_refs.append(weakref.ref(hidden))
            return state, hidden[:, -1, :]

        def composite_head(self, hidden):
            del hidden
            logits = torch.full((1, vocabulary.ranges.total_count), -100.0)
            logits[0, target_tokens[self._next_step]] = 100.0
            return logits

    config = DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10)

    raw = decode_free_running(
        model=_RetentionProbeModel(),
        controller=controller,
        vocabulary=vocabulary,
        visual_features=torch.zeros(1, visual_tokens, 1),
        image_grid_thw=torch.tensor([[1, 1, visual_tokens]]),
        image_token_id=0,
        config=config,
    )

    assert raw.terminated is True
    assert len(step_hidden_refs) == len(target_tokens)

    gc.collect()
    assert all(ref() is None for ref in step_hidden_refs), (
        "a per-step hidden tensor outlived its step -- an anchor (or other "
        "tensor handed to the tracker) is still a view into it"
    )

    # Secondary check: each anchor's OWN storage is exactly one row
    # (d_model elements), never the whole per-step sequence.
    anchors = [n.anchor for n in raw.node_states if n.anchor is not None]
    assert anchors, "expected at least one structural NodeState with an anchor"
    itemsize = anchors[0].element_size()
    total_anchor_bytes = sum(a.untyped_storage().nbytes() for a in anchors)
    assert total_anchor_bytes == len(anchors) * d_model * itemsize


def test_rejects_batched_visual_features():
    vocabulary = _make_vocabulary()
    controller = _controller(vocabulary)
    model = _ScriptedModel(ranges=vocabulary.ranges, visual_tokens=1, target_tokens=[0])
    config = DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID)
    with pytest.raises(ValueError, match="batch=1"):
        decode_free_running(
            model=model,
            controller=controller,
            vocabulary=vocabulary,
            visual_features=torch.zeros(2, 1, 1),
            image_grid_thw=torch.tensor([[1, 1, 1]]),
            image_token_id=0,
            config=config,
        )


def test_select_greedy_ties_pick_lowest_id_whatever_the_input_order():
    """PINNED_TIE_BREAK does not depend on the order of `legal_ids` (the
    2026-09-28 speedup stopped sorting a ~148k-entry list per step)."""
    from unflatten.model.free_running_decode import _select_greedy

    logits = torch.zeros(20)
    logits[[3, 11, 17]] = 5.0
    logits[4] = 9.0
    assert _select_greedy(logits, [17, 11, 3, 0, 1]) == 3
    assert _select_greedy(logits, [11, 17, 3]) == 3
    assert _select_greedy(logits, [17, 4, 3]) == 4
    assert _select_greedy(logits, [19, 18, 17]) == 17


def test_select_greedy_does_not_sort_or_build_a_python_tensor_per_step(monkeypatch):
    """Profile 2026-09-28: `torch.tensor(sorted(legal_ids))` over the ~148k
    text allowlist cost ~6 ms of CPU per decoded token."""
    import builtins

    from unflatten.model import free_running_decode as frd

    real_sorted = builtins.sorted

    def no_sorted(*args, **kwargs):
        raise AssertionError("_select_greedy must not sort legal_ids")

    monkeypatch.setattr(frd, "sorted", no_sorted, raising=False)
    logits = torch.zeros(10)
    logits[7] = 1.0
    assert frd._select_greedy(logits, list(range(10))) == 7
    assert real_sorted([2, 1]) == [1, 2]
