"""Training-free drafting under the composite grammar (2026-09-28):
forced tokens, legality filter, masked argmax, the n-gram indices and the
grammar-walk / hybrid drafters -- against the REAL `CompositeGrammarController`
over the small stub vocabulary `test_decode_integration.py` uses."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from unflatten.model import composite_grammar as cg  # noqa: E402
from unflatten.model import composite_vocab as cv  # noqa: E402
from unflatten.model import events_vocab as ev  # noqa: E402
from unflatten.model.speculative.drafter import DecoderSnapshot  # noqa: E402
from unflatten.model.speculative.grammar_draft import (  # noqa: E402
    GrammarWalkDrafter,
    HybridDrafter,
    forced_token,
    masked_argmax,
    ngram_drafter_target_compatibility_hash,
    step_if_legal,
)
from unflatten.model.speculative.ngram_index import (  # noqa: E402
    CorpusNgramIndex,
    PageNgramIndex,
    build_corpus_ngram_index,
)

PROFILE = "dense-v0-s1-exact-text-v1"


def _vocabulary() -> cv.CompositeVocabulary:
    allowlist = cv.build_qwen_text_allowlist(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32,
        native_vocab_size=8,
        classify=lambda _native_id: None,
    )
    return cv.make_composite_vocabulary(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32, allowlist_payload=allowlist
    )


VOCAB = _vocabulary()
CONTROLLER = cg.CompositeGrammarController(
    vocabulary=VOCAB, capability_profile_id=PROFILE, structural_profile="word-visual-v1.1"
)


def s(name: str) -> int:
    return VOCAB.pack(cv.StructuralRef(local_id=ev.TOKEN_IDS[name]))


def q(native_id: int) -> int:
    return VOCAB.pack(cv.QwenRef(native_id))


def state_after(tokens: list[int]) -> cg.CompositeGrammarState:
    state = CONTROLLER.fresh(PROFILE)
    for token in tokens:
        state = CONTROLLER.step(state, VOCAB.unpack(token))
    return state


#: A legal page with one paragraph of text: DOCUMENT_OPEN .. END_DOCUMENT.
DOC_OPEN = [s("DOCUMENT_OPEN"), s("SECTION_OPEN"), s("PARAGRAPH_OPEN"), s("RUN_OPEN"),
            s("TEXT_BEGIN")]
DOC_CLOSE = [s("TEXT_END"), s("RUN_CLOSE"), s("PARAGRAPH_CLOSE"), s("SECTION_CLOSE"),
             s("DOCUMENT_CLOSE"), s("END_DOCUMENT")]


class TestForcedToken:
    def test_single_legal_structural_id_is_forced(self) -> None:
        after_close = state_after([s("DOCUMENT_OPEN"), s("SECTION_OPEN"), s("SECTION_CLOSE"),
                                   s("DOCUMENT_CLOSE")])
        assert forced_token(CONTROLLER, after_close, VOCAB) == s("END_DOCUMENT")

    def test_several_legal_ids_are_not_forced(self) -> None:
        assert forced_token(CONTROLLER, CONTROLLER.fresh(PROFILE), VOCAB) is None

    def test_text_mode_and_terminated_are_never_forced(self) -> None:
        assert forced_token(CONTROLLER, state_after(DOC_OPEN), VOCAB) is None
        assert forced_token(CONTROLLER, state_after(DOC_OPEN + DOC_CLOSE), VOCAB) is None


class TestStepIfLegal:
    def test_legal_token_steps(self) -> None:
        nxt = step_if_legal(CONTROLLER, CONTROLLER.fresh(PROFILE), VOCAB, s("DOCUMENT_OPEN"))
        assert nxt is not None and nxt.mode == "structure"

    def test_illegal_or_out_of_range_token_is_none(self) -> None:
        fresh = CONTROLLER.fresh(PROFILE)
        assert step_if_legal(CONTROLLER, fresh, VOCAB, s("SECTION_OPEN")) is None
        assert step_if_legal(CONTROLLER, fresh, VOCAB, q(3)) is None
        assert step_if_legal(CONTROLLER, fresh, VOCAB, VOCAB.ranges.total_count) is None
        assert step_if_legal(CONTROLLER, fresh, VOCAB, -1) is None


class TestMaskedArgmax:
    def test_structure_mode_ignores_a_higher_illegal_logit(self) -> None:
        logits = torch.zeros(VOCAB.ranges.total_count)
        logits[s("SECTION_OPEN")] = 9.0  # illegal at the start
        logits[q(2)] = 8.0  # text, illegal in structure mode
        logits[s("FRAGMENT_BEGIN")] = 1.0
        assert masked_argmax(logits, CONTROLLER, CONTROLLER.fresh(PROFILE), VOCAB) == s(
            "FRAGMENT_BEGIN"
        )

    def test_text_mode_masks_structural_and_byte_values(self) -> None:
        logits = torch.zeros(VOCAB.ranges.total_count)
        logits[s("PARAGRAPH_CLOSE")] = 9.0
        logits[VOCAB.pack(cv.ByteValueRef(65))] = 8.0
        logits[q(5)] = 2.0
        assert masked_argmax(logits, CONTROLLER, state_after(DOC_OPEN), VOCAB) == q(5)
        logits[s("TEXT_END")] = 3.0  # legal in text mode
        assert masked_argmax(logits, CONTROLLER, state_after(DOC_OPEN), VOCAB) == s("TEXT_END")

    def test_tie_breaks_to_the_lowest_legal_id(self) -> None:
        logits = torch.zeros(VOCAB.ranges.total_count)
        assert masked_argmax(logits, CONTROLLER, state_after(DOC_OPEN), VOCAB) == s("TEXT_END")

    def test_terminated_is_none(self) -> None:
        logits = torch.zeros(VOCAB.ranges.total_count)
        assert masked_argmax(logits, CONTROLLER, state_after(DOC_OPEN + DOC_CLOSE), VOCAB) is None


class TestPageNgramIndex:
    def test_longest_most_recent_match(self) -> None:
        index = PageNgramIndex(min_len=2, max_len=4)
        index.extend_to((1, 2, 3, 9, 1, 2, 3, 7, 5, 2, 3))
        # suffix (2, 3) most recently continued by 7; (1, 2, 3) by 7 as well
        assert index.predict((0, 5, 2, 3)) == (7, 2)
        assert index.predict((8, 1, 2, 3)) == (7, 3)
        assert index.predict((9, 1, 2, 3)) == (7, 4)
        assert index.predict((4, 4)) is None

    def test_incremental_extension_equals_one_shot(self) -> None:
        tokens = (1, 2, 1, 2, 3, 1, 2, 3, 4)
        a, b = PageNgramIndex(min_len=2, max_len=3), PageNgramIndex(min_len=2, max_len=3)
        a.extend_to(tokens)
        for n in range(len(tokens) + 1):
            b.extend_to(tokens[:n])
        for ctx in [(1, 2), (2, 3), (1, 2, 3), (2, 1, 2)]:
            assert a.predict(ctx) == b.predict(ctx)

    def test_context_shorter_than_min_len_has_no_match(self) -> None:
        index = PageNgramIndex(min_len=2, max_len=3)
        index.extend_to((1, 2, 1))
        assert index.predict((1,)) is None


def test_page_ngram_truncate_to_equals_fresh_index_over_kept_prefix() -> None:
    tokens = (1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 9, 8, 7, 6, 5, 4, 3, 2)
    index = PageNgramIndex(min_len=2, max_len=4)
    index.extend_to(tokens)
    index.truncate_to(8)
    fresh = PageNgramIndex(min_len=2, max_len=4)
    fresh.extend_to(tokens[:8])
    assert index._tokens == fresh._tokens
    assert index._tables == fresh._tables
    # context seen only in the dropped tail is gone
    assert index.predict((9, 8)) is None
    # a context overwritten by the tail goes back to the older continuation
    full = PageNgramIndex(min_len=2, max_len=4)
    full.extend_to((1, 2, 3, 1, 2, 9))
    assert full.predict((1, 2)) == (9, 2)
    full.truncate_to(5)
    assert full.predict((1, 2)) == (3, 2)


def test_page_ngram_extend_to_still_refuses_a_shrunk_prefix_without_truncate() -> None:
    index = PageNgramIndex(min_len=2, max_len=3)
    index.extend_to((1, 2, 3, 4))
    with pytest.raises(ValueError):
        index.extend_to((1, 2))


def test_page_ngram_truncate_to_refuses_a_length_past_the_index() -> None:
    index = PageNgramIndex(min_len=2, max_len=3)
    index.extend_to((1, 2, 3))
    with pytest.raises(ValueError):
        index.truncate_to(4)
    with pytest.raises(ValueError):
        index.truncate_to(-1)


def test_grammar_walk_drafter_proposes_nothing_when_the_seed_is_not_a_token() -> None:
    primary = _StreamPrimary(STREAM)
    primary.next_token = lambda prefix: object()
    drafter = GrammarWalkDrafter(primary=primary, max_draft=4)
    assert drafter.draft(DecoderSnapshot(tuple(STREAM[:9]))) == ()
    assert drafter.draft_with_match(DecoderSnapshot(tuple(STREAM[:9]))) == ((), 0)


def test_grammar_walk_drafter_rewind_to_drops_ngrams_of_the_rewound_tail() -> None:
    kwargs = dict(max_draft=2, use_forced=False, min_len=2, max_len=3)
    drafter = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), **kwargs)
    drafter.draft(DecoderSnapshot(tuple(STREAM[:12])))  # index grows over the tail
    drafter.rewind_to(9)
    fresh = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), **kwargs)
    snap = DecoderSnapshot(tuple(STREAM[:9]))
    assert drafter.draft_with_match(snap) == fresh.draft_with_match(snap)
    assert drafter._page._tables == fresh._page._tables
    # no page index: nothing to do
    GrammarWalkDrafter(primary=_StreamPrimary(STREAM), page_ngram=False).rewind_to(3)


def test_grammar_walk_drafter_rewind_to_a_position_past_the_index_keeps_the_index() -> None:
    """The index is fed once per drafted round, so it can trail the committed
    prefix; a rewind to a position it never reached has nothing to drop."""
    kwargs = dict(max_draft=2, use_forced=False, min_len=2, max_len=3)
    drafter = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), **kwargs)
    drafter.draft(DecoderSnapshot(tuple(STREAM[:5])))
    drafter.rewind_to(9)
    fresh = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), **kwargs)
    fresh.draft(DecoderSnapshot(tuple(STREAM[:5])))
    assert len(drafter._page) == 5
    assert drafter._page._tables == fresh._page._tables
    # and it still follows the prefix afterwards
    snap = DecoderSnapshot(tuple(STREAM[:9]))
    assert drafter.draft_with_match(snap) == (
        GrammarWalkDrafter(primary=_StreamPrimary(STREAM), **kwargs).draft_with_match(snap)
    )


class TestCorpusNgramIndex:
    def test_mode_continuation_and_backoff(self) -> None:
        streams = [(1, 2, 3), (1, 2, 3), (1, 2, 4), (7, 2, 4)]
        index = build_corpus_ngram_index(streams, min_len=1, max_len=2, min_count=1)
        assert index.predict((1, 2)) == (3, 2)  # 2 x (1,2)->3 vs 1 x (1,2)->4
        assert index.predict((7, 2)) == (4, 2)
        assert index.predict((9, 2)) == (3, 1)  # backs off to (2,) -> 3 (2:2 tie -> lower id)
        assert index.predict((9, 9)) is None

    def test_context_never_crosses_a_stream_boundary(self) -> None:
        index = build_corpus_ngram_index([(1, 2), (3, 4)], min_len=2, max_len=2, min_count=1)
        assert index.predict((2, 3)) is None
        assert index.predict((1, 2)) is None  # no continuation after the stream end

    def test_min_count_drops_singletons(self) -> None:
        index = build_corpus_ngram_index([(1, 2, 3), (5, 2, 3)], min_len=1, max_len=2,
                                         min_count=2)
        assert index.predict((1, 2)) == (3, 1)  # (1,2) seen once: dropped; (2,) twice
        assert index.predict((5, 6)) is None

    def test_save_load_roundtrip(self, tmp_path: Path) -> None:
        index = build_corpus_ngram_index(
            [(1, 2, 3, 4), (1, 2, 3, 5), (1, 2, 3, 5)], min_len=2, max_len=3, min_count=1,
            page_ids=("a", "b", "c"), meta={"composite_vocabulary_hash": "sha256:x"},
        )
        path = tmp_path / "ngram.npz"
        index.save(path)
        loaded = CorpusNgramIndex.load(path)
        assert loaded.predict((2, 3)) == (5, 2)
        assert loaded.predict((1, 2, 3)) == (5, 3)
        assert loaded.page_ids == ("a", "b", "c")
        assert loaded.meta["composite_vocabulary_hash"] == "sha256:x"


class _StreamPrimary:
    """Serves a fixed legal stream: the primary's next token is the stream's."""

    def __init__(self, stream: list[int]) -> None:
        self.stream = stream
        self.controller = CONTROLLER
        self.vocabulary = VOCAB

    def next_token(self, prefix):
        return self.stream[len(prefix)] if len(prefix) < len(self.stream) else None

    def grammar_state_at(self, prefix):
        return state_after(list(prefix))


STREAM = DOC_OPEN + [q(1), q(2), q(3), q(1), q(2)] + DOC_CLOSE


class TestGrammarWalkDrafter:
    def test_forced_only_walks_the_forced_run_after_the_seed(self) -> None:
        stream = [s("DOCUMENT_OPEN"), s("SECTION_OPEN"), s("SECTION_CLOSE"),
                  s("DOCUMENT_CLOSE"), s("END_DOCUMENT")]
        drafter = GrammarWalkDrafter(primary=_StreamPrimary(stream), max_draft=4,
                                     page_ngram=False)
        # seed DOCUMENT_CLOSE, then END_DOCUMENT is forced, then terminated
        assert drafter.draft(DecoderSnapshot(tuple(stream[:3]))) == tuple(stream[3:])

    def test_no_continuation_proposes_nothing(self) -> None:
        drafter = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), max_draft=4,
                                     page_ngram=False)
        assert drafter.draft(DecoderSnapshot(())) == ()
        assert drafter.draft(DecoderSnapshot(tuple(STREAM))) == ()

    def test_page_ngram_repeats_the_page_and_reports_match_length(self) -> None:
        drafter = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), max_draft=2,
                                     use_forced=False, min_len=2, max_len=3)
        committed = tuple(STREAM[:8])  # ... q1 q2 q3; seed = q1
        tokens, match = drafter.draft_with_match(DecoderSnapshot(committed))
        # context (q3, q1) unseen; (q1,) too short -> nothing ... ends at min_len 2
        assert tokens == () and match == 0
        committed = tuple(STREAM[:9])  # ... q1 q2 q3 q1; seed = q2; ctx (q1, q2) -> q3
        tokens, match = drafter.draft_with_match(DecoderSnapshot(committed))
        assert tokens == (q(2), q(3), q(1)) and match == 2

    def test_illegal_ngram_token_stops_the_walk(self) -> None:
        # the page saw (TEXT_BEGIN, q1) -> q2, but a fake corpus continues
        # structure-mode context with a text token: illegal, walk stops
        corpus = build_corpus_ngram_index(
            [(s("DOCUMENT_OPEN"), s("SECTION_OPEN"), q(4))], min_len=2, max_len=2, min_count=1
        )
        drafter = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), max_draft=3,
                                     use_forced=False, page_ngram=False, corpus=corpus)
        assert drafter.draft(DecoderSnapshot((s("DOCUMENT_OPEN"),))) == ()

    def test_corpus_continuation_is_used_when_legal(self) -> None:
        corpus = build_corpus_ngram_index([tuple(STREAM)], min_len=2, max_len=2, min_count=1)
        drafter = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), max_draft=3,
                                     page_ngram=False, corpus=corpus)
        assert drafter.draft(DecoderSnapshot((s("DOCUMENT_OPEN"),))) == tuple(STREAM[1:5])

    def test_corpus_min_ratio_drops_uncertain_continuations(self) -> None:
        # (DOC_OPEN, SECTION_OPEN) -> PARAGRAPH_OPEN twice, -> SECTION_CLOSE once
        streams = [tuple(STREAM), tuple(STREAM),
                   (s("DOCUMENT_OPEN"), s("SECTION_OPEN"), s("SECTION_CLOSE"))]
        corpus = build_corpus_ngram_index(streams, min_len=2, max_len=2, min_count=1)
        committed = DecoderSnapshot((s("DOCUMENT_OPEN"),))
        sure = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), max_draft=1,
                                  page_ngram=False, corpus=corpus, corpus_min_ratio=0.6)
        unsure = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), max_draft=1,
                                    page_ngram=False, corpus=corpus, corpus_min_ratio=0.7)
        assert sure.draft(committed) == tuple(STREAM[1:3])  # 2/3 >= 0.6
        assert unsure.draft(committed) == ()  # 2/3 < 0.7

    def test_max_draft_bounds_tokens_after_the_seed(self) -> None:
        corpus = build_corpus_ngram_index([tuple(STREAM)], min_len=2, max_len=2, min_count=1)
        drafter = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), max_draft=1,
                                     page_ngram=False, corpus=corpus)
        assert drafter.draft(DecoderSnapshot((s("DOCUMENT_OPEN"),))) == tuple(STREAM[1:3])


class TestHybridDrafter:
    def _fallback(self):
        calls = []

        class Fallback:
            def draft(self, snapshot):
                calls.append(snapshot.committed_tokens)
                return (99, 98)

        return Fallback(), calls

    def test_long_match_uses_ngram_else_fallback(self) -> None:
        fallback, calls = self._fallback()
        ngram = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), max_draft=2,
                                   use_forced=False, min_len=2, max_len=3)
        hybrid = HybridDrafter(ngram=ngram, fallback=fallback, min_match=2)
        assert hybrid.draft(DecoderSnapshot(tuple(STREAM[:8]))) == (99, 98)
        assert hybrid.draft(DecoderSnapshot(tuple(STREAM[:9]))) == (q(2), q(3), q(1))
        assert calls == [tuple(STREAM[:8])]
        assert (hybrid.ngram_rounds, hybrid.fallback_rounds) == (1, 1)

    def test_match_below_threshold_falls_back(self) -> None:
        fallback, _calls = self._fallback()
        ngram = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), max_draft=2,
                                   use_forced=False, min_len=2, max_len=3)
        hybrid = HybridDrafter(ngram=ngram, fallback=fallback, min_match=3)
        assert hybrid.draft(DecoderSnapshot(tuple(STREAM[:9]))) == (99, 98)


def test_hybrid_drafter_rewind_to_truncates_page_ngram_index() -> None:
    kwargs = dict(max_draft=2, use_forced=False, min_len=2, max_len=3)
    ngram = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), **kwargs)
    hybrid = HybridDrafter(ngram=ngram, fallback=SimpleNamespace(draft=lambda s: ()), min_match=2)
    ngram.draft(DecoderSnapshot(tuple(STREAM[:12])))  # index grows over the tail
    hybrid.rewind_to(9)
    fresh = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), **kwargs)
    fresh.draft(DecoderSnapshot(tuple(STREAM[:9])))
    assert len(ngram._page) == 9
    assert ngram._page._tables == fresh._page._tables


def test_hybrid_drafter_rewind_to_reaches_a_fallback_that_keeps_state() -> None:
    seen = []
    fallback = SimpleNamespace(draft=lambda s: (), rewind_to=seen.append)
    ngram = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), page_ngram=False)
    HybridDrafter(ngram=ngram, fallback=fallback, min_match=2).rewind_to(5)
    assert seen == [5]


def test_hybrid_drafter_rewind_to_fallback_without_rewind_is_ignored() -> None:
    ngram = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), page_ngram=False)
    fallback = SimpleNamespace(draft=lambda s: ())
    HybridDrafter(ngram=ngram, fallback=fallback, min_match=2).rewind_to(5)


def test_snapshot_duck_type_is_enough() -> None:
    drafter = GrammarWalkDrafter(primary=_StreamPrimary(STREAM), max_draft=2, page_ngram=False)
    assert drafter.draft(SimpleNamespace(committed_tokens=())) == ()


class TestLosslessThroughTheRealPrimary:
    """The grammar-walk and hybrid drafters driven by the REAL
    `FreeRunningPrimaryDecoder` (stub model): the speculative decode must
    commit exactly what plain decode commits, and the walk must actually
    get verify rounds (the forced END_DOCUMENT after DOCUMENT_CLOSE)."""

    def test_grammar_walk_and_hybrid_are_lossless(self) -> None:
        from tests.model.speculative.test_decode_integration import (
            VISUAL_TOKENS,
            _config,
            _model_and_inputs,
            _PositionAwareScriptedModel,
            _target_tokens,
        )
        from unflatten.model.free_running_decode import decode_free_running
        from unflatten.model.speculative.decode_integration import (
            speculative_decode_free_running,
        )

        _, controller, vocabulary, visual_features, image_grid_thw = _model_and_inputs()
        target = _target_tokens(vocabulary)

        def run(speculator):
            model = _PositionAwareScriptedModel(
                ranges=vocabulary.ranges, visual_tokens=VISUAL_TOKENS, target_tokens=target
            )
            kwargs = dict(model=model, controller=controller, vocabulary=vocabulary,
                          visual_features=visual_features, image_grid_thw=image_grid_thw,
                          image_token_id=0, config=_config())
            if speculator is None:
                return decode_free_running(**kwargs)
            return speculative_decode_free_running(**kwargs, speculator=speculator)

        plain = run(None)
        verified: list[int] = []

        def walk(primary):
            original = primary.verify_block

            def counted(prefix, candidates):
                verified.append(len(candidates))
                return original(prefix, candidates)

            primary.verify_block = counted
            return GrammarWalkDrafter(primary=primary, max_draft=3)

        assert run(walk).accepted_tokens == plain.accepted_tokens
        assert verified == [2]  # DOCUMENT_CLOSE + forced END_DOCUMENT

        class Fallback:
            def draft(self, snapshot):
                return ()

        hybrid = run(lambda primary: HybridDrafter(
            ngram=GrammarWalkDrafter(primary=primary, max_draft=3), fallback=Fallback(),
            min_match=0,
        ))
        assert hybrid.accepted_tokens == plain.accepted_tokens


_HASH_BASE = {
    "speculator_profile": "ngram-grammar-walk.v0",
    "composite_vocabulary_hash": "sha256:" + "1" * 64,
    "capability_profile_id": "profile-x",
    "drafter_params": {
        "max_draft": 7,
        "use_forced": True,
        "page_ngram": True,
        "min_len": 2,
        "max_len": 8,
    },
}


def test_ngram_compatibility_hash_pinned_literal():
    assert ngram_drafter_target_compatibility_hash(**_HASH_BASE) == (
        "sha256:90c0fd9d4ff52f98fad6c3001f1940eaa3203d19e4cd4950f7a745edba1f48b2"
    )


@pytest.mark.parametrize(
    "field",
    [
        "speculator_profile",
        "composite_vocabulary_hash",
        "capability_profile_id",
        "max_draft",
        "use_forced",
        "page_ngram",
        "min_len",
        "max_len",
        "corpus_index_sha256",
    ],
)
def test_ngram_compatibility_hash_changes_with_every_bound_field(field):
    base = ngram_drafter_target_compatibility_hash(**_HASH_BASE)
    kwargs = {**_HASH_BASE, "drafter_params": dict(_HASH_BASE["drafter_params"])}
    if field in kwargs["drafter_params"]:
        value = kwargs["drafter_params"][field]
        kwargs["drafter_params"][field] = (not value) if isinstance(value, bool) else value + 1
    elif field == "corpus_index_sha256":
        kwargs[field] = "sha256:" + "2" * 64
    else:
        kwargs[field] = kwargs[field] + "-changed"
    assert ngram_drafter_target_compatibility_hash(**kwargs) != base
