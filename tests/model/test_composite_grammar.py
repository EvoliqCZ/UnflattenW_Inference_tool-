"""Tests for `unflatten.model.composite_grammar` (design §3, §5).

Covers acceptance criterion 6 of
`docs/plans/spec-dense-v0-m1-exact-text-design.md` §16: "every materialized
stream reaches a valid document/fragment terminator or a typed failure;
zero truncate-and-accept" -- plus the controller's immutability and
compact-legal-domain contract (design §3, §17).
"""

from __future__ import annotations

import dataclasses

import pytest

from unflatten.model import capability_profile as cp
from unflatten.model import composite_grammar as cg
from unflatten.model import composite_vocab as cv
from unflatten.model import events_vocab as ev
from unflatten.model import node_lifecycle as nl

CAPABILITY_PROFILE_ID = "dense-v0-s1-exact-text-v1"
STRUCTURAL_PROFILE = "word-visual-v1.1"


def _make_vocabulary(*, native_vocab_size: int = 8) -> cv.CompositeVocabulary:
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


def _controller(
    *, vocabulary: cv.CompositeVocabulary | None = None
) -> cg.CompositeGrammarController:
    return cg.CompositeGrammarController(
        vocabulary=vocabulary or _make_vocabulary(),
        capability_profile_id=CAPABILITY_PROFILE_ID,
        structural_profile=STRUCTURAL_PROFILE,
    )


def _structural(name: str) -> cv.StructuralRef:
    return cv.StructuralRef(local_id=ev.TOKEN_IDS[name])


#: A minimal complete document with one run holding one Qwen token and one
#: byte-fallback scalar ("A", a single ASCII byte -- complete after one
#: BYTE_VALUE). Mirrors the minimal fixture shape of `tests/model/test_grammar.py`.
def _valid_stream() -> list[cv.TokenRef]:
    return [
        _structural("DOCUMENT_OPEN"),
        _structural("SECTION_OPEN"),
        _structural("PARAGRAPH_OPEN"),
        _structural("RUN_OPEN"),
        _structural("TEXT_BEGIN"),
        cv.QwenRef(native_id=0),
        cv.ByteControlRef(kind="byte_begin"),
        cv.ByteValueRef(value=0x41),
        cv.ByteControlRef(kind="byte_end"),
        _structural("TEXT_END"),
        _structural("RUN_CLOSE"),
        _structural("PARAGRAPH_CLOSE"),
        _structural("SECTION_CLOSE"),
        _structural("DOCUMENT_CLOSE"),
        _structural("END_DOCUMENT"),
    ]


class TestCompleteStreamReachesTerminator:
    def test_valid_stream_reaches_terminated_mode(self):
        controller = _controller()
        final = cg.replay(controller, CAPABILITY_PROFILE_ID, _valid_stream())
        assert final.mode == "terminated"
        domain = controller.allowed(final)
        assert domain.mode == "terminated"
        assert domain.structural_local_ids == ()
        assert domain.qwen_allowlist_hash is None
        assert not (
            domain.allow_text_end
            or domain.allow_byte_begin
            or domain.allowed_byte_ranges
            or domain.allow_byte_end
        )

    def test_structural_only_stream_reaches_terminated_mode(self):
        controller = _controller()
        stream = [
            _structural("DOCUMENT_OPEN"),
            _structural("SECTION_OPEN"),
            _structural("SECTION_CLOSE"),
            _structural("DOCUMENT_CLOSE"),
            _structural("END_DOCUMENT"),
        ]
        final = cg.replay(controller, CAPABILITY_PROFILE_ID, stream)
        assert final.mode == "terminated"


class TestIncompleteStreamIsTypedFailureNeverTruncated:
    def test_truncated_stream_raises_incomplete_composite_stream(self):
        controller = _controller()
        truncated = _valid_stream()[:-1]  # drop END_DOCUMENT
        with pytest.raises(cg.IncompleteCompositeStream):
            cg.replay(controller, CAPABILITY_PROFILE_ID, truncated)

    def test_truncated_stream_never_returns_a_shorter_accepted_result(self):
        """Negative control: prove the failure path actually fires, not just
        that no exception happens to propagate."""
        controller = _controller()
        truncated = _valid_stream()[:-1]
        result = None
        try:
            result = cg.replay(controller, CAPABILITY_PROFILE_ID, truncated)
        except cg.IncompleteCompositeStream:
            pass
        assert result is None, "an incomplete stream must never be returned as a result"

    def test_empty_stream_raises_incomplete_composite_stream(self):
        controller = _controller()
        with pytest.raises(cg.IncompleteCompositeStream):
            cg.replay(controller, CAPABILITY_PROFILE_ID, [])

    def test_mid_text_truncation_raises_incomplete_composite_stream(self):
        controller = _controller()
        stream = _valid_stream()
        cut = stream.index(cv.QwenRef(native_id=0)) + 1  # stop right after the Qwen token
        with pytest.raises(cg.IncompleteCompositeStream):
            cg.replay(controller, CAPABILITY_PROFILE_ID, stream[:cut])


class TestStepDoesNotMutateReceiver:
    def test_step_returns_new_state_and_leaves_original_unchanged(self):
        controller = _controller()
        original = controller.fresh(CAPABILITY_PROFILE_ID)
        original_allowed_before = controller.allowed(original)

        stepped = controller.step(original, _structural("DOCUMENT_OPEN"))

        assert stepped is not original
        assert controller.allowed(original) == original_allowed_before
        assert original.mode == "structure"
        assert original.structural_state.phase == "start"

    def test_repeated_step_from_same_state_is_deterministic(self):
        """Immutability implies snapshot/replay safety: stepping the same
        state twice with the same token must produce equal results."""
        controller = _controller()
        state = controller.fresh(CAPABILITY_PROFILE_ID)
        a = controller.step(state, _structural("DOCUMENT_OPEN"))
        b = controller.step(state, _structural("DOCUMENT_OPEN"))
        assert a == b
        assert state.mode == "structure"  # `state` itself never advanced


class TestByteFramesLegalOnlyWhereDesignSays:
    def test_byte_begin_illegal_outside_text_mode(self):
        controller = _controller()
        state = controller.fresh(CAPABILITY_PROFILE_ID)  # structure mode
        with pytest.raises(cg.CompositeGrammarViolation):
            controller.step(state, cv.ByteControlRef(kind="byte_begin"))

    def test_byte_value_illegal_outside_byte_mode(self):
        controller = _controller()
        state = controller.fresh(CAPABILITY_PROFILE_ID)  # structure mode
        with pytest.raises(cg.CompositeGrammarViolation):
            controller.step(state, cv.ByteValueRef(value=0x41))

    def test_text_end_illegal_inside_byte_mode(self):
        controller = _controller()
        state = _enter_byte_mode(controller)
        with pytest.raises(cg.CompositeGrammarViolation):
            controller.step(state, _structural("TEXT_END"))

    def test_byte_begin_illegal_inside_byte_mode_no_nesting(self):
        controller = _controller()
        state = _enter_byte_mode(controller)
        with pytest.raises(cg.CompositeGrammarViolation):
            controller.step(state, cv.ByteControlRef(kind="byte_begin"))

    def test_overlong_encoding_rejected_incrementally(self):
        """`E0 80 ..` is a textbook overlong 3-byte encoding; the second
        byte must be rejected before a third byte is ever considered."""
        controller = _controller()
        state = _enter_byte_mode(controller)
        state = controller.step(state, cv.ByteValueRef(value=0xE0))
        with pytest.raises(cg.ByteFrameInvalid):
            controller.step(state, cv.ByteValueRef(value=0x80))

    def test_surrogate_encoding_rejected_incrementally(self):
        """`ED A0 ..` would decode to a UTF-16 surrogate half; rejected on
        the second byte."""
        controller = _controller()
        state = _enter_byte_mode(controller)
        state = controller.step(state, cv.ByteValueRef(value=0xED))
        with pytest.raises(cg.ByteFrameInvalid):
            controller.step(state, cv.ByteValueRef(value=0xA0))

    def test_byte_end_illegal_before_frame_complete(self):
        controller = _controller()
        state = _enter_byte_mode(controller)
        state = controller.step(state, cv.ByteValueRef(value=0xE1))  # expects 2 continuations
        with pytest.raises(cg.ByteFrameInvalid):
            controller.step(state, cv.ByteControlRef(kind="byte_end"))

    def test_full_four_byte_frame_round_trips_to_text_mode(self):
        controller = _controller()
        state = _enter_byte_mode(controller)
        for value in (0xF0, 0x90, 0x80, 0x80):  # U+10000, a valid 4-byte scalar
            state = controller.step(state, cv.ByteValueRef(value=value))
        state = controller.step(state, cv.ByteControlRef(kind="byte_end"))
        assert state.mode == "text"
        assert state.byte_payload == ()


class TestStructuralAndTextTokensNeverBothLegal:
    def test_structure_mode_admits_no_qwen_or_byte_domain(self):
        controller = _controller()
        state = controller.fresh(CAPABILITY_PROFILE_ID)
        domain = controller.allowed(state)
        assert domain.mode == "structure"
        assert domain.qwen_allowlist_hash is None
        assert not domain.allow_text_end
        assert not domain.allow_byte_begin
        assert domain.allowed_byte_ranges == ()
        assert not domain.allow_byte_end

    def test_text_mode_admits_no_structural_open_domain(self):
        controller = _controller()
        state = _enter_text_mode(controller)
        domain = controller.allowed(state)
        assert domain.mode == "text"
        assert domain.structural_local_ids == ()
        assert domain.qwen_allowlist_hash is not None

    def test_qwen_token_illegal_in_structure_mode(self):
        controller = _controller()
        state = controller.fresh(CAPABILITY_PROFILE_ID)
        with pytest.raises(cg.CompositeGrammarViolation):
            controller.step(state, cv.QwenRef(native_id=0))

    def test_structural_open_token_illegal_in_text_mode(self):
        controller = _controller()
        state = _enter_text_mode(controller)
        with pytest.raises(cg.CompositeGrammarViolation):
            controller.step(state, _structural("SECTION_OPEN"))

    def test_denied_qwen_id_rejected_in_text_mode(self):
        def classify(native_id: int) -> tuple[str, ...] | None:
            return ("special_token",) if native_id == 3 else None

        allowlist_payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "cd" * 32,
            native_vocab_size=8,
            classify=classify,
        )
        vocabulary = cv.make_composite_vocabulary(
            tokenizer_artifact_set_hash="sha256:" + "cd" * 32,
            allowlist_payload=allowlist_payload,
        )
        controller = _controller(vocabulary=vocabulary)
        state = _enter_text_mode(controller)
        with pytest.raises(cg.CompositeGrammarViolation):
            controller.step(state, cv.QwenRef(native_id=3))


class TestLegalDomainCompactness:
    def test_structural_domain_never_exceeds_71_ids(self):
        controller = _controller()
        state = controller.fresh(CAPABILITY_PROFILE_ID)
        domain = controller.allowed(state)
        assert len(domain.structural_local_ids) <= 71
        assert all(0 <= local_id < 71 for local_id in domain.structural_local_ids)

    def test_text_domain_is_a_hash_pointer_not_an_enumeration(self):
        """A test that would fail if someone materialized the ~152k-id
        Qwen vocabulary into the domain: the text domain must carry only a
        hash string, never a per-id collection."""
        vocabulary = _make_vocabulary(native_vocab_size=200_000)
        controller = _controller(vocabulary=vocabulary)
        state = _enter_text_mode(controller)
        domain = controller.allowed(state)
        assert isinstance(domain.qwen_allowlist_hash, str)
        assert domain.structural_local_ids == ()
        # The compact representation has a handful of scalar/tuple fields,
        # never one entry per legal Qwen id.
        assert len(dataclasses.fields(domain)) < 10

    def test_byte_domain_is_a_handful_of_ranges_not_256_enumerated_values(self):
        controller = _controller()
        state = _enter_byte_mode(controller)
        domain = controller.allowed(state)
        assert domain.mode == "byte"
        assert isinstance(domain.allowed_byte_ranges, tuple)
        assert len(domain.allowed_byte_ranges) <= 4
        assert isinstance(domain.allow_byte_end, bool)

    def test_lead_byte_ranges_never_enumerate_all_256_values_either(self):
        controller = _controller()
        state = _enter_byte_mode(controller)
        domain = controller.allowed(state)
        total = sum(hi - lo for lo, hi in domain.allowed_byte_ranges)
        assert total < 256


class TestByteFrameStatusIsPureOnLeadAndPosition:
    """Pins the precondition `TestAllowedByteRangesMatchStepExhaustively`'s
    state-space reduction depends on: `_byte_frame_status(prefix)` is a pure
    function of `(prefix[0], len(prefix))` and never inspects the concrete
    value of any continuation byte already accepted.

    That reduction is what makes the exhaustive test below tractable --
    walking one representative value per legal range instead of every
    concrete byte-value path. If a future change made `_byte_frame_status`
    branch on an earlier continuation byte's actual value, the exhaustive
    test would keep passing while silently covering only a fraction of the
    real state space, and nothing would report that the coverage claim had
    become false. THIS test is the one that must fail in that case, by
    directly comparing `_byte_frame_status` across several distinct
    concrete prefixes that share one `(lead, position)` shape.
    """

    def test_result_is_independent_of_continuation_byte_values(self):
        # Grouped by `(lead, len(prefix))` shape; each group holds several
        # concrete prefixes that vary an already-accepted continuation byte
        # while keeping the shape fixed.
        cases: list[tuple[int, ...]] = [
            # 3-byte leads: vary the first continuation byte (position 1).
            (0xE0, 0xA0), (0xE0, 0xB2), (0xE0, 0xBF),
            (0xE1, 0x80), (0xE1, 0xA5), (0xE1, 0xBF),
            (0xED, 0x80), (0xED, 0x8F), (0xED, 0x9F),
            (0xEE, 0x80), (0xEE, 0xA0), (0xEE, 0xBF),
            # 4-byte leads: vary the first continuation byte (position 1).
            (0xF0, 0x90), (0xF0, 0xA5), (0xF0, 0xBF),
            (0xF1, 0x80), (0xF1, 0xA5), (0xF1, 0xBF),
            (0xF4, 0x80), (0xF4, 0x88), (0xF4, 0x8F),
            # 4-byte leads: vary the first AND second continuation byte
            # (position 2) -- the second-continuation status must agree
            # regardless of which legal first-continuation byte preceded it.
            (0xF0, 0x90, 0x80), (0xF0, 0xA5, 0x80), (0xF0, 0xBF, 0x80),
            (0xF0, 0x90, 0x80), (0xF0, 0x90, 0xA5), (0xF0, 0x90, 0xBF),
            (0xF1, 0x80, 0x80), (0xF1, 0xA5, 0x80), (0xF1, 0xBF, 0x80),
            (0xF1, 0x80, 0x80), (0xF1, 0x80, 0xA5), (0xF1, 0x80, 0xBF),
        ]  # fmt: skip
        by_shape: dict[tuple[int, int], set[tuple[cg.ByteRanges, bool]]] = {}
        for prefix in cases:
            shape = (prefix[0], len(prefix))
            by_shape.setdefault(shape, set()).add(cg._byte_frame_status(prefix))
        for shape, results in by_shape.items():
            assert len(results) == 1, (
                f"_byte_frame_status disagreed across concrete prefixes sharing "
                f"shape (lead=0x{shape[0]:02X}, len={shape[1]}): {results}. This "
                "breaks the state-space reduction "
                "TestAllowedByteRangesMatchStepExhaustively relies on."
            )


class TestAllowedByteRangesMatchStepExhaustively:
    """Design §16 criterion 5's falsifiability requirement: `allowed()` and
    `step()` must never diverge on which byte values are legal. Exhaustive
    over the whole reachable byte-frame state space (<=4 bytes, a handful
    of lead-byte classes), so this proves agreement rather than asserting it.

    Valid only as long as `TestByteFrameStatusIsPureOnLeadAndPosition` holds
    -- see that class's docstring.
    """

    def _reachable_byte_states(self, controller: cg.CompositeGrammarController):
        """One state per distinct legality shape reachable in byte mode.

        `_byte_frame_status` is a pure function of `(prefix[0], len(prefix))`
        -- continuation-byte legality at position 2/3 never depends on the
        *value* chosen at an earlier position, only on the lead byte and how
        many bytes have been accepted. So visiting one representative value
        per legal range (the range's low end) already reaches every distinct
        shape the state machine can be in; the per-state check below then
        tests all 256 candidate values against that shape exhaustively. This
        is what makes exhaustive coverage of "<=4 bytes, limited lead bytes"
        tractable instead of walking a combinatorial Cartesian product of
        concrete byte values.
        """
        start = _enter_byte_mode(controller)
        frontier = [start]
        seen: list[cg.CompositeGrammarState] = []
        visited_shapes: set[tuple[int | None, int]] = set()
        while frontier:
            state = frontier.pop()
            shape = (
                state.byte_payload[0] if state.byte_payload else None,
                len(state.byte_payload),
            )
            if shape in visited_shapes:
                continue
            visited_shapes.add(shape)
            seen.append(state)
            domain = controller.allowed(state)
            for lo, _ in domain.allowed_byte_ranges:
                frontier.append(controller.step(state, cv.ByteValueRef(value=lo)))
        return seen

    def test_every_reachable_state_agrees_with_step_over_all_256_values(self):
        controller = _controller()
        for state in self._reachable_byte_states(controller):
            domain = controller.allowed(state)
            for value in range(256):
                token = cv.ByteValueRef(value=value)
                expected_legal = cg._value_in_ranges(value, domain.allowed_byte_ranges)
                if expected_legal:
                    controller.step(state, token)  # must not raise
                else:
                    with pytest.raises(cg.ByteFrameInvalid):
                        controller.step(state, token)

    def test_named_overlong_and_surrogate_and_out_of_range_cases(self):
        """§15's named cases: E0 rejects 80..9F, ED rejects A0..BF, F0
        rejects 80..8F, F4 rejects 90..BF, and C0/C1/F5..FF are never legal
        lead bytes."""
        controller = _controller()
        start = _enter_byte_mode(controller)

        for lead, rejected_lo, rejected_hi in (
            (0xE0, 0x80, 0xA0),
            (0xED, 0xA0, 0xC0),
            (0xF0, 0x80, 0x90),
            (0xF4, 0x90, 0xC0),
        ):
            after_lead = controller.step(start, cv.ByteValueRef(value=lead))
            for second_byte in range(rejected_lo, rejected_hi):
                with pytest.raises(cg.ByteFrameInvalid):
                    controller.step(after_lead, cv.ByteValueRef(value=second_byte))

        for never_a_lead in (0xC0, 0xC1, *range(0xF5, 0x100)):
            with pytest.raises(cg.ByteFrameInvalid):
                controller.step(start, cv.ByteValueRef(value=never_a_lead))


class TestControllerConstructionValidation:
    def test_rejects_unknown_structural_profile(self):
        with pytest.raises(cg.CompositeGrammarViolation):
            cg.CompositeGrammarController(
                vocabulary=_make_vocabulary(),
                capability_profile_id=CAPABILITY_PROFILE_ID,
                structural_profile="not-a-real-profile",
            )

    def test_rejects_empty_capability_profile_id(self):
        with pytest.raises(cg.CompositeGrammarViolation):
            cg.CompositeGrammarController(
                vocabulary=_make_vocabulary(),
                capability_profile_id="",
                structural_profile=STRUCTURAL_PROFILE,
            )

    def test_fresh_rejects_mismatched_capability_profile_id(self):
        controller = _controller()
        with pytest.raises(cg.CompositeGrammarViolation):
            controller.fresh("some-other-profile-id")


class TestCapabilityExclusion:
    def test_excluded_local_id_disappears_from_structural_domain(self):
        vocabulary = _make_vocabulary()
        section_open_id = ev.TOKEN_IDS["SECTION_OPEN"]
        controller = cg.CompositeGrammarController(
            vocabulary=vocabulary,
            capability_profile_id=CAPABILITY_PROFILE_ID,
            structural_profile=STRUCTURAL_PROFILE,
            capability_excluded_local_ids=frozenset({section_open_id}),
        )
        state = controller.step(
            controller.fresh(CAPABILITY_PROFILE_ID), _structural("DOCUMENT_OPEN")
        )
        domain = controller.allowed(state)
        assert section_open_id not in domain.structural_local_ids
        with pytest.raises(cg.CompositeGrammarViolation):
            controller.step(state, _structural("SECTION_OPEN"))


class TestCompositeGrammarPermitsResumeSuspend:
    """`RESUME_NODE`/`SUSPEND_NODE` are legal composite-grammar tokens like
    any other structural token once a stream picks `FRAGMENT_BEGIN` --
    there is no separate exclusion axis (`grammar.py`'s fragment protocol,
    §18.8; measured on the real training cache 2026-09-07: every page's
    target is fragment-shaped, `RESUME_NODE(document)` is the single most
    reliably learned token in the corpus)."""

    def test_controller_allows_resume_node_document_after_fragment_begin(self):
        controller = _controller()
        state = controller.step(
            controller.fresh(CAPABILITY_PROFILE_ID), _structural("FRAGMENT_BEGIN")
        )
        domain = controller.allowed(state)
        assert ev.TOKEN_IDS["RESUME_NODE(document)"] in domain.structural_local_ids
        controller.step(state, _structural("RESUME_NODE(document)"))  # does not raise


class TestStandalonePageProfileExcludesResumeSuspend:
    """RFC004-ERRATA-002 E1 (design §6, DEC-033): `s2-standalone-page-v1`
    excludes all 28 RESUME/SUSPEND tokens from the composite grammar's
    allowed domain -- a page decoded under this profile can never resume or
    suspend a node, unlike `TestCompositeGrammarPermitsResumeSuspend` above
    (the unrestricted `dense-v0-s1-exact-text-v1` profile)."""

    _EXCLUDED_IDS = frozenset(ev.TOKEN_IDS[name] for name in nl.RESUME_OR_SUSPEND_TOKEN_NAMES)

    def _standalone_controller(self) -> cg.CompositeGrammarController:
        return cg.CompositeGrammarController(
            vocabulary=_make_vocabulary(),
            capability_profile_id=cp.STANDALONE_V1_PROFILE_ID,
            structural_profile=STRUCTURAL_PROFILE,
            capability_excluded_local_ids=(
                cp.STANDALONE_V1_CAPABILITY_PROFILE.excluded_structural_local_ids
            ),
        )

    def test_excluded_ids_cover_all_28_resume_suspend_tokens(self):
        assert len(self._EXCLUDED_IDS) == 28

    def test_allowed_domain_never_contains_resume_or_suspend_tokens(self):
        controller = self._standalone_controller()
        state = controller.fresh(cp.STANDALONE_V1_PROFILE_ID)

        # FRAGMENT_BEGIN puts an *unrestricted* controller at the exact state
        # where RESUME_NODE(document) is legal (see
        # TestCompositeGrammarPermitsResumeSuspend above); this walk inspects
        # the domain there and at every later state of a standalone-page
        # stream.
        walk = [
            _structural("FRAGMENT_BEGIN"),
            _structural("SECTION_OPEN"),
            _structural("PARAGRAPH_OPEN"),
            _structural("RUN_OPEN"),
        ]
        for token in walk:
            domain = controller.allowed(state)
            assert domain.structural_local_ids  # some structural continuation exists
            assert not (set(domain.structural_local_ids) & self._EXCLUDED_IDS)
            state = controller.step(state, token)
        domain = controller.allowed(state)
        assert not (set(domain.structural_local_ids) & self._EXCLUDED_IDS)

    def test_resume_node_document_is_refused_after_fragment_begin(self):
        controller = self._standalone_controller()
        state = controller.step(
            controller.fresh(cp.STANDALONE_V1_PROFILE_ID), _structural("FRAGMENT_BEGIN")
        )
        assert (
            ev.TOKEN_IDS["RESUME_NODE(document)"]
            not in controller.allowed(state).structural_local_ids
        )
        with pytest.raises(cg.CompositeGrammarViolation):
            controller.step(state, _structural("RESUME_NODE(document)"))

    def test_valid_standalone_stream_is_accepted(self):
        controller = self._standalone_controller()
        stream: list[cv.TokenRef] = [
            _structural("FRAGMENT_BEGIN"),
            _structural("SECTION_OPEN"),
            _structural("PARAGRAPH_OPEN"),
            _structural("RUN_OPEN"),
            _structural("TEXT_BEGIN"),
            cv.QwenRef(native_id=0),
            _structural("TEXT_END"),
            _structural("RUN_CLOSE"),
            _structural("PARAGRAPH_CLOSE"),
            _structural("SECTION_CLOSE"),
            _structural("END_FRAGMENT"),
        ]
        final = cg.replay(controller, cp.STANDALONE_V1_PROFILE_ID, stream)
        assert final.mode == "terminated"


# ---------------------------------------------------------------------------
# Shared state-building helpers
# ---------------------------------------------------------------------------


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


def _enter_byte_mode(controller: cg.CompositeGrammarController) -> cg.CompositeGrammarState:
    state = _enter_text_mode(controller)
    state = controller.step(state, cv.ByteControlRef(kind="byte_begin"))
    assert state.mode == "byte"
    return state
