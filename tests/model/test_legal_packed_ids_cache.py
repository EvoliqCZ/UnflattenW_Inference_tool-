"""Tests for the text-mode allowlist cache in
`unflatten.model.free_running_decode`: `_packed_text_allowlist` /
`_legal_packed_ids` (bug `legal-ids-rebuilds-148k-per-step`).

`_legal_packed_ids`'s text-mode branch used to sort `vocabulary
.qwen_text_allowlist` (a `frozenset`) and pack every entry on every
single decode step -- with a real ~148k-entry allowlist this was ~22.6%
of a whole free-running decode, comparable to a model forward. The fix
computes the packed, sorted allowlist once per distinct vocabulary
(`functools.lru_cache` keyed on the frozen, hashable `CompositeVocabulary`)
and only appends the (at most two) per-step conditional ids on top.

These tests prove:
  * exact equivalence with the pre-fix logic, in all three grammar modes,
  * no aliasing -- two calls never share one mutable list,
  * the fix actually removes work (a cheap, non-gating timing sanity check).
"""

from __future__ import annotations

import time

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import composite_grammar as cg  # noqa: E402
from unflatten.model import composite_vocab as cv  # noqa: E402
from unflatten.model import events_vocab as ev  # noqa: E402
from unflatten.model.free_running_decode import (  # noqa: E402
    _legal_packed_ids,
    _packed_text_allowlist,
)

CAPABILITY_PROFILE_ID = "dense-v0-s1-exact-text-v1"
STRUCTURAL_PROFILE = "word-visual-v1.1"


def _make_vocabulary(*, native_vocab_size: int = 32) -> cv.CompositeVocabulary:
    def classify(native_id: int) -> tuple[str, ...] | None:
        return None  # every id in range is allowed text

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


def _structural(name: str) -> cv.StructuralRef:
    return cv.StructuralRef(local_id=ev.TOKEN_IDS[name])


def _enter_text_mode(controller: cg.CompositeGrammarController) -> cg.CompositeGrammarState:
    state = controller.fresh(CAPABILITY_PROFILE_ID)
    for token in (
        _structural("DOCUMENT_OPEN"),
        _structural("SECTION_OPEN"),
        _structural("PARAGRAPH_OPEN"),
        _structural("RUN_OPEN"),
        _structural("TEXT_BEGIN"),
    ):
        state = controller.step(state, token)
    assert state.mode == "text"
    return state


def _old_text_mode_ids(
    controller: cg.CompositeGrammarController,
    state: cg.CompositeGrammarState,
    vocabulary: cv.CompositeVocabulary,
) -> list[int]:
    """The pre-fix `_legal_packed_ids` text-mode branch, reimplemented
    verbatim, so the new path can be diffed against it directly rather
    than trusted by inspection."""
    domain = controller.allowed(state)
    ids: list[int] = [
        vocabulary.pack(cv.QwenRef(native_id))
        for native_id in sorted(vocabulary.qwen_text_allowlist)
    ]
    if domain.allow_text_end:
        from unflatten.model.free_running_decode import _TEXT_END_LOCAL_ID

        ids.append(vocabulary.pack(cv.StructuralRef(_TEXT_END_LOCAL_ID)))
    if domain.allow_byte_begin:
        ids.append(vocabulary.pack(cv.ByteControlRef("byte_begin")))
    return ids


class TestPackedTextAllowlistEquivalence:
    def test_packed_text_allowlist_matches_manual_pack_loop(self):
        vocabulary = _make_vocabulary()
        expected = [
            vocabulary.pack(cv.QwenRef(native_id))
            for native_id in sorted(vocabulary.qwen_text_allowlist)
        ]
        assert list(_packed_text_allowlist(vocabulary)) == expected

    def test_legal_packed_ids_text_mode_matches_old_logic(self):
        vocabulary = _make_vocabulary()
        controller = _controller(vocabulary)
        state = _enter_text_mode(controller)

        new_ids = _legal_packed_ids(controller, state, vocabulary)
        old_ids = _old_text_mode_ids(controller, state, vocabulary)

        assert new_ids == old_ids

    def test_legal_packed_ids_structure_mode_unaffected(self):
        vocabulary = _make_vocabulary()
        controller = _controller(vocabulary)
        state = controller.fresh(CAPABILITY_PROFILE_ID)

        ids = _legal_packed_ids(controller, state, vocabulary)
        domain = controller.allowed(state)
        assert domain.mode == "structure"
        expected = [
            vocabulary.pack(cv.StructuralRef(local_id))
            for local_id in domain.structural_local_ids
        ]
        assert ids == expected

    def test_legal_packed_ids_byte_mode_unaffected(self):
        vocabulary = _make_vocabulary()
        controller = _controller(vocabulary)
        state = _enter_text_mode(controller)
        state = controller.step(state, cv.ByteControlRef(kind="byte_begin"))

        ids = _legal_packed_ids(controller, state, vocabulary)
        domain = controller.allowed(state)
        assert domain.mode == "byte"
        expected: list[int] = []
        for lo, hi in domain.allowed_byte_ranges:
            expected.extend(vocabulary.pack(cv.ByteValueRef(value)) for value in range(lo, hi))
        if domain.allow_byte_end:
            expected.append(vocabulary.pack(cv.ByteControlRef("byte_end")))
        assert ids == expected


class TestNoAliasing:
    def test_two_calls_do_not_share_a_mutable_list(self):
        vocabulary = _make_vocabulary()
        controller = _controller(vocabulary)
        state = _enter_text_mode(controller)

        first = _legal_packed_ids(controller, state, vocabulary)
        second = _legal_packed_ids(controller, state, vocabulary)

        assert first == second
        assert first is not second

        first.append(-1)
        assert -1 not in second
        # The cache itself must also be unaffected by mutating a caller's list.
        third = _legal_packed_ids(controller, state, vocabulary)
        assert -1 not in third

    def test_distinct_vocabularies_never_share_a_cached_list(self):
        vocabulary_a = _make_vocabulary(native_vocab_size=16)
        vocabulary_b = _make_vocabulary(native_vocab_size=32)
        assert vocabulary_a != vocabulary_b

        cached_a = _packed_text_allowlist(vocabulary_a)
        cached_b = _packed_text_allowlist(vocabulary_b)
        assert cached_a != cached_b


class TestCacheRemovesWork:
    def test_cached_lookup_is_not_slower_than_rebuilding_from_scratch(self):
        """Non-gating sanity check: repeatedly calling the cached helper
        over a realistically sized allowlist must not cost anywhere near
        what re-sorting and re-packing the frozenset from scratch every
        time costs. No hard wall-clock threshold -- just old-vs-new on the
        same machine, same call, so it cannot be flaky on a slow CI box."""
        vocabulary = _make_vocabulary(native_vocab_size=20000)
        n_calls = 200

        def rebuild_from_scratch() -> list[int]:
            return [
                vocabulary.pack(cv.QwenRef(native_id))
                for native_id in sorted(vocabulary.qwen_text_allowlist)
            ]

        start = time.perf_counter()
        for _ in range(n_calls):
            rebuild_from_scratch()
        uncached_elapsed = time.perf_counter() - start

        _packed_text_allowlist(vocabulary)  # warm the cache
        start = time.perf_counter()
        for _ in range(n_calls):
            list(_packed_text_allowlist(vocabulary))
        cached_elapsed = time.perf_counter() - start

        assert cached_elapsed < uncached_elapsed
