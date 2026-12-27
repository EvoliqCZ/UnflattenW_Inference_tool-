"""Tests for `unflatten.model.composite_vocab` (design §3, §4.2, §4.3).

Covers acceptance criteria 1, 3 and 4 of
`docs/plans/spec-dense-v0-m1-exact-text-design.md` §16:

1. the existing 71-token structural map is unchanged;
3. the packed vocabulary has zero collisions/gaps/ambiguous inverse and all
   256 byte values round-trip;
4. every Qwen native ID lands in exactly one of allow/deny.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from unflatten.model import composite_vocab as cv
from unflatten.model import events_vocab as ev
from unflatten.model.hashing import domain_hash

# ---------------------------------------------------------------------------
# Criterion 1 — the existing structural map is untouched by this module.
# ---------------------------------------------------------------------------


class TestStructuralMapUnchanged:
    def test_structural_count_is_71(self):
        assert cv.STRUCTURAL_COUNT == 71
        assert cv.STRUCTURAL_COUNT == len(ev.TOKEN_IDS)

    def test_events_vocab_golden_hash_unmoved(self):
        # Importing composite_vocab must not mutate events_vocab state.
        assert ev.TOKEN_MAP_VERSION == "0.3.0"
        assert ev.TOKEN_MAP_HASH == (
            "sha256:9c88116bbe822712d4856a662b3d27bd25046967ab91e6295093479005949f19"
        )


# ---------------------------------------------------------------------------
# TokenRef / packing
# ---------------------------------------------------------------------------


class TestPackedRanges:
    def test_layout_matches_design_formula(self):
        ranges = cv.packed_ranges(qwen_vocab_size=1000)
        assert ranges.structural_start == 0
        assert ranges.structural_count == 71
        assert ranges.qwen_start == 71
        assert ranges.qwen_count == 1000
        assert ranges.byte_control_start == 71 + 1000
        assert ranges.byte_control_count == 2
        assert ranges.byte_value_start == 71 + 1000 + 2
        assert ranges.byte_value_count == 256
        assert ranges.total_count == 71 + 1000 + 2 + 256

    def test_zero_qwen_vocab_is_legal(self):
        ranges = cv.packed_ranges(qwen_vocab_size=0)
        assert ranges.qwen_start == ranges.byte_control_start == 71

    def test_negative_qwen_vocab_size_raises(self):
        with pytest.raises(cv.CompositeTokenIdInvalid):
            cv.packed_ranges(qwen_vocab_size=-1)

    def test_realistic_qwen_vocab_size_ranges_stay_disjoint_and_ordered(self):
        # Algebraic proof for a vocab size too large to brute-force: each
        # range starts exactly where the previous one ends.
        ranges = cv.packed_ranges(qwen_vocab_size=151936)
        starts_and_counts = [
            (ranges.structural_start, ranges.structural_count),
            (ranges.qwen_start, ranges.qwen_count),
            (ranges.byte_control_start, ranges.byte_control_count),
            (ranges.byte_value_start, ranges.byte_value_count),
        ]
        cursor = 0
        for start, count in starts_and_counts:
            assert start == cursor
            cursor += count
        assert cursor == ranges.total_count


class TestPackUnpackBijection:
    def test_structural_pack_matches_local_id(self):
        ranges = cv.packed_ranges(qwen_vocab_size=5)
        for local_id in range(71):
            ref = cv.StructuralRef(local_id=local_id)
            assert cv.pack(ref, ranges) == local_id
            assert cv.unpack(local_id, ranges) == ref

    def test_qwen_pack_offset_by_71(self):
        ranges = cv.packed_ranges(qwen_vocab_size=5)
        for native_id in range(5):
            ref = cv.QwenRef(native_id=native_id)
            packed_id = cv.pack(ref, ranges)
            assert packed_id == 71 + native_id
            assert cv.unpack(packed_id, ranges) == ref

    def test_byte_controls_pack_after_qwen_range(self):
        ranges = cv.packed_ranges(qwen_vocab_size=5)
        begin = cv.pack(cv.ByteControlRef(kind="byte_begin"), ranges)
        end = cv.pack(cv.ByteControlRef(kind="byte_end"), ranges)
        assert begin == 71 + 5
        assert end == 71 + 5 + 1
        assert cv.unpack(begin, ranges) == cv.ByteControlRef(kind="byte_begin")
        assert cv.unpack(end, ranges) == cv.ByteControlRef(kind="byte_end")

    def test_all_256_byte_values_round_trip(self):
        ranges = cv.packed_ranges(qwen_vocab_size=5)
        for value in range(256):
            ref = cv.ByteValueRef(value=value)
            packed_id = cv.pack(ref, ranges)
            assert cv.unpack(packed_id, ranges) == ref

    def test_full_packed_space_is_exhaustive_bijection_small_vocab(self):
        """Criterion 3: zero collisions, zero gaps, no ambiguous inverse."""
        ranges = cv.packed_ranges(qwen_vocab_size=5)
        seen: set[int] = set()

        def record(ref: cv.TokenRef) -> None:
            packed_id = cv.pack(ref, ranges)
            assert packed_id not in seen, f"collision at {packed_id} for {ref!r}"
            seen.add(packed_id)
            assert cv.unpack(packed_id, ranges) == ref

        for local_id in range(ranges.structural_count):
            record(cv.StructuralRef(local_id=local_id))
        for native_id in range(ranges.qwen_count):
            record(cv.QwenRef(native_id=native_id))
        record(cv.ByteControlRef(kind="byte_begin"))
        record(cv.ByteControlRef(kind="byte_end"))
        for value in range(ranges.byte_value_count):
            record(cv.ByteValueRef(value=value))

        assert seen == set(range(ranges.total_count))

    @given(st.integers(min_value=0, max_value=333))
    def test_unpack_pack_is_identity_over_full_range(self, packed_id: int):
        ranges = cv.packed_ranges(qwen_vocab_size=5)  # total_count == 334
        ref = cv.unpack(packed_id, ranges)
        assert cv.pack(ref, ranges) == packed_id


class TestPackUnpackInvalid:
    def test_pack_structural_out_of_range_raises(self):
        ranges = cv.packed_ranges(qwen_vocab_size=5)
        with pytest.raises(cv.CompositeTokenIdInvalid):
            cv.pack(cv.StructuralRef(local_id=71), ranges)
        with pytest.raises(cv.CompositeTokenIdInvalid):
            cv.pack(cv.StructuralRef(local_id=-1), ranges)

    def test_pack_qwen_out_of_range_raises(self):
        ranges = cv.packed_ranges(qwen_vocab_size=5)
        with pytest.raises(cv.CompositeTokenIdInvalid):
            cv.pack(cv.QwenRef(native_id=5), ranges)
        with pytest.raises(cv.CompositeTokenIdInvalid):
            cv.pack(cv.QwenRef(native_id=-1), ranges)

    def test_pack_byte_value_out_of_range_raises(self):
        ranges = cv.packed_ranges(qwen_vocab_size=5)
        with pytest.raises(cv.CompositeTokenIdInvalid):
            cv.pack(cv.ByteValueRef(value=256), ranges)
        with pytest.raises(cv.CompositeTokenIdInvalid):
            cv.pack(cv.ByteValueRef(value=-1), ranges)

    def test_unpack_out_of_range_raises(self):
        ranges = cv.packed_ranges(qwen_vocab_size=5)
        with pytest.raises(cv.CompositeTokenIdInvalid):
            cv.unpack(-1, ranges)
        with pytest.raises(cv.CompositeTokenIdInvalid):
            cv.unpack(ranges.total_count, ranges)

    def test_pack_rejects_unknown_ref_type(self):
        ranges = cv.packed_ranges(qwen_vocab_size=5)
        with pytest.raises(cv.CompositeTokenIdInvalid):
            cv.pack(object(), ranges)  # type: ignore[arg-type]

    def test_no_clamping_ever_occurs(self):
        # An invalid value must never silently map to a nearby valid one.
        ranges = cv.packed_ranges(qwen_vocab_size=5)
        try:
            cv.pack(cv.ByteValueRef(value=999), ranges)
        except cv.CompositeTokenIdInvalid:
            pass
        else:
            pytest.fail("expected CompositeTokenIdInvalid, got a packed id")


# ---------------------------------------------------------------------------
# Criterion 4 — closed Qwen text-ID allowlist partition.
# ---------------------------------------------------------------------------


class TestQwenTextAllowlist:
    def test_partition_is_complete_and_disjoint(self):
        def classify(native_id: int) -> tuple[str, ...] | None:
            return None if native_id % 2 == 0 else ("special_token",)

        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "a" * 64,
            native_vocab_size=10,
            classify=classify,
        )
        allowed = set(payload["allowed_native_ids"])
        denied = {entry["native_id"] for entry in payload["denied"]}
        assert allowed | denied == set(range(10))
        assert allowed & denied == set()
        assert allowed == {0, 2, 4, 6, 8}
        assert denied == {1, 3, 5, 7, 9}

    def test_allowed_and_denied_lists_are_ascending(self):
        def classify(native_id: int) -> tuple[str, ...] | None:
            return None if native_id % 3 == 0 else ("unclassified_added_token",)

        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "b" * 64,
            native_vocab_size=9,
            classify=classify,
        )
        assert payload["allowed_native_ids"] == sorted(payload["allowed_native_ids"])
        assert [d["native_id"] for d in payload["denied"]] == sorted(
            d["native_id"] for d in payload["denied"]
        )

    def test_every_denial_reason_is_closed_vocabulary(self):
        for reason in (
            "special_token",
            "added_control",
            "chat_control",
            "vision_control",
            "tool_control",
            "pad_token",
            "unknown_token",
            "unclassified_added_token",
        ):
            def classify(native_id: int, _reason: str = reason) -> tuple[str, ...] | None:
                return (_reason,)

            payload = cv.build_qwen_text_allowlist(
                tokenizer_artifact_set_hash="sha256:" + "c" * 64,
                native_vocab_size=1,
                classify=classify,
            )
            assert payload["denied"][0]["reasons"] == [reason]

    def test_unrecognized_denial_reason_raises(self):
        def classify(native_id: int) -> tuple[str, ...] | None:
            return ("not_a_real_reason",)

        with pytest.raises(cv.TextTokenAllowlistInvalid):
            cv.build_qwen_text_allowlist(
                tokenizer_artifact_set_hash="sha256:" + "d" * 64,
                native_vocab_size=1,
                classify=classify,
            )

    def test_empty_denial_reasons_raises_ambiguous(self):
        def classify(native_id: int) -> tuple[str, ...] | None:
            return ()

        with pytest.raises(cv.TextTokenAllowlistInvalid):
            cv.build_qwen_text_allowlist(
                tokenizer_artifact_set_hash="sha256:" + "e" * 64,
                native_vocab_size=1,
                classify=classify,
            )

    def test_negative_native_vocab_size_raises(self):
        with pytest.raises(cv.TextTokenAllowlistInvalid):
            cv.build_qwen_text_allowlist(
                tokenizer_artifact_set_hash="sha256:" + "f" * 64,
                native_vocab_size=-1,
                classify=lambda native_id: None,
            )

    def test_zero_native_vocab_size_yields_empty_partition(self):
        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "0" * 64,
            native_vocab_size=0,
            classify=lambda native_id: None,
        )
        assert payload["allowed_native_ids"] == []
        assert payload["denied"] == []

    def test_all_denied_control_ids_are_absent_from_allowed(self):
        """No denied control ID may leak into the allowlist."""

        def classify(native_id: int) -> tuple[str, ...] | None:
            return ("vision_control",) if native_id in (2, 4, 6) else None

        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "1" * 64,
            native_vocab_size=8,
            classify=classify,
        )
        denied_ids = {e["native_id"] for e in payload["denied"]}
        assert denied_ids == {2, 4, 6}
        assert denied_ids.isdisjoint(payload["allowed_native_ids"])


# ---------------------------------------------------------------------------
# `control_bearing_text` denial (design §4.2, "Why `control_bearing_text`
# exists") -- the cache path has no tokenizer and cannot classify by
# metadata, so allowlist construction itself must decode each candidate id
# and deny any whose text carries U+0009/000A/000D, independent of `classify`.
# ---------------------------------------------------------------------------


class _StubTokenizer:
    """Synthetic decode-only tokenizer double (design §4.2 rationale:

    "the check needs no real Qwen vocabulary to be implemented or tested --
    a synthetic tokenizer with one merge token spelling '\\t' proves the
    denial").
    """

    _CONTROL_TEXT = {3: "\t", 4: "\n", 5: "\r"}

    def decode(self, ids: tuple[int, ...] | list[int]) -> str:
        assert len(ids) == 1, "allowlist construction decodes one id at a time"
        native_id = ids[0]
        return self._CONTROL_TEXT.get(native_id, f"tok{native_id}")


class TestControlBearingTextDenial:
    def test_control_bearing_text_is_in_the_closed_denial_reasons(self):
        assert "control_bearing_text" in cv.DENIAL_REASONS

    def test_tab_newline_cr_native_ids_are_denied(self):
        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "aa" * 32,
            native_vocab_size=6,
            classify=lambda native_id: None,
            tokenizer=_StubTokenizer(),
        )
        denied = {e["native_id"]: e["reasons"] for e in payload["denied"]}
        assert denied[3] == ["control_bearing_text"]
        assert denied[4] == ["control_bearing_text"]
        assert denied[5] == ["control_bearing_text"]

    def test_ordinary_text_token_stays_allowed(self):
        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "bb" * 32,
            native_vocab_size=6,
            classify=lambda native_id: None,
            tokenizer=_StubTokenizer(),
        )
        assert payload["allowed_native_ids"] == [0, 1, 2]

    def test_partition_stays_complete_and_disjoint_with_tokenizer(self):
        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "cc" * 32,
            native_vocab_size=6,
            classify=lambda native_id: None,
            tokenizer=_StubTokenizer(),
        )
        allowed = set(payload["allowed_native_ids"])
        denied = {e["native_id"] for e in payload["denied"]}
        assert allowed | denied == set(range(6))
        assert allowed & denied == set()

    def test_reasons_union_with_metadata_classification(self):
        """A control-bearing id that is *also* metadata-denied keeps both reasons."""

        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "dd" * 32,
            native_vocab_size=6,
            classify=lambda native_id: ("special_token",) if native_id == 3 else None,
            tokenizer=_StubTokenizer(),
        )
        denied = {e["native_id"]: e["reasons"] for e in payload["denied"]}
        assert denied[3] == ["control_bearing_text", "special_token"]

    def test_without_tokenizer_control_bearing_text_is_not_checked(self):
        """No tokenizer -- e.g. a purely metadata-driven test double -- means the
        decode-based check cannot run; this must not raise, only not deny."""

        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "ee" * 32,
            native_vocab_size=6,
            classify=lambda native_id: None,
        )
        assert payload["allowed_native_ids"] == [0, 1, 2, 3, 4, 5]

    def test_empty_denial_reasons_still_raises_ambiguous_with_tokenizer(self):
        """An explicit-but-empty classify() result stays ambiguous and aborts,
        even when the tokenizer would separately deny the same id."""

        with pytest.raises(cv.TextTokenAllowlistInvalid):
            cv.build_qwen_text_allowlist(
                tokenizer_artifact_set_hash="sha256:" + "ff" * 32,
                native_vocab_size=6,
                classify=lambda native_id: () if native_id == 3 else None,
                tokenizer=_StubTokenizer(),
            )

    def test_classification_policy_version_default_changed_from_1_0_0(self):
        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "11" * 32,
            native_vocab_size=1,
            classify=lambda native_id: None,
        )
        assert payload["classification_policy_version"] != "1.0.0"

    def test_classification_policy_version_bumped_again_for_control_text_check(self):
        """This task's own bump: 1.1.0 (control_bearing_text) -> 1.2.0
        (control_text_check declaration). Both are "not 1.0.0", so the
        weaker check above cannot tell them apart; this one names the exact
        new value the constant must carry."""
        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "12" * 32,
            native_vocab_size=1,
            classify=lambda native_id: None,
        )
        assert payload["classification_policy_version"] == "1.2.0"
        assert cv.QWEN_TEXT_ALLOWLIST_CLASSIFICATION_POLICY_VERSION == "1.2.0"

    def test_classification_policy_version_bump_changes_allowlist_hash(self):
        old = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "22" * 32,
            native_vocab_size=1,
            classify=lambda native_id: None,
            classification_policy_version="1.0.0",
        )
        new = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "22" * 32,
            native_vocab_size=1,
            classify=lambda native_id: None,
        )
        assert old["classification_policy_version"] != new["classification_policy_version"]
        assert cv.qwen_text_allowlist_hash(old) != cv.qwen_text_allowlist_hash(new)


# ---------------------------------------------------------------------------
# `control_text_check` mode declaration (design §4.2, "The check has an
# undeclared skip mode"). A `tokenizer=None` allowlist is silently weaker
# than one built with a tokenizer; the artifact must say which it is rather
# than leave the two indistinguishable except by rebuilding.
# ---------------------------------------------------------------------------


class TestControlTextCheckMode:
    def test_declares_applied_when_tokenizer_given(self):
        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "33" * 32,
            native_vocab_size=3,
            classify=lambda native_id: None,
            tokenizer=_StubTokenizer(),
        )
        assert payload["control_text_check"] == "applied"

    def test_declares_skipped_when_no_tokenizer_given(self):
        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "44" * 32,
            native_vocab_size=3,
            classify=lambda native_id: None,
        )
        assert payload["control_text_check"] == "skipped"

    def test_applied_and_skipped_are_the_only_values(self):
        assert cv.CONTROL_TEXT_CHECK_MODES == frozenset({"applied", "skipped"})

    def test_applied_vs_skipped_artifacts_have_different_hashes(self):
        """The declaration must be load-bearing, not decorative: two payloads
        that differ only in `control_text_check` must not hash identically."""

        applied = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "55" * 32,
            native_vocab_size=3,
            classify=lambda native_id: None,
            tokenizer=_StubTokenizer(),
        )
        skipped = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "55" * 32,
            native_vocab_size=3,
            classify=lambda native_id: None,
        )
        # Native ids 0,1,2 decode to ordinary text under _StubTokenizer, so
        # both partitions are identical -- only control_text_check differs.
        assert applied["allowed_native_ids"] == skipped["allowed_native_ids"]
        assert applied["denied"] == skipped["denied"]
        assert applied["control_text_check"] != skipped["control_text_check"]
        assert cv.qwen_text_allowlist_hash(applied) != cv.qwen_text_allowlist_hash(skipped)

    def test_schema_validates_both_modes(self):
        for tokenizer in (None, _StubTokenizer()):
            payload = cv.build_qwen_text_allowlist(
                tokenizer_artifact_set_hash="sha256:" + "66" * 32,
                native_vocab_size=2,
                classify=lambda native_id: None,
                tokenizer=tokenizer,
            )
            cv.validate_qwen_text_allowlist(payload)  # must not raise

    def test_schema_rejects_a_value_outside_the_closed_pair(self):
        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "77" * 32,
            native_vocab_size=1,
            classify=lambda native_id: None,
        )
        payload["control_text_check"] = "half_applied"
        with pytest.raises(cv.TextTokenAllowlistInvalid):
            cv.validate_qwen_text_allowlist(payload)


# ---------------------------------------------------------------------------
# Hashes
# ---------------------------------------------------------------------------


class TestHashes:
    def _allowlist_payload(self, native_vocab_size: int = 4) -> dict:
        return cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "2" * 64,
            native_vocab_size=native_vocab_size,
            classify=lambda native_id: None if native_id % 2 == 0 else ("special_token",),
        )

    def test_allowlist_hash_matches_domain_hash_recomputation(self):
        payload = self._allowlist_payload()
        expected = domain_hash("rfc004.qwen-text-allowlist/v1", payload)
        assert cv.qwen_text_allowlist_hash(payload) == expected

    def test_allowlist_hash_changes_with_payload(self):
        h1 = cv.qwen_text_allowlist_hash(self._allowlist_payload(native_vocab_size=4))
        h2 = cv.qwen_text_allowlist_hash(self._allowlist_payload(native_vocab_size=6))
        assert h1 != h2

    def test_composite_vocabulary_hash_matches_domain_hash_recomputation(self):
        allowlist = self._allowlist_payload()
        text_allowlist_hash = cv.qwen_text_allowlist_hash(allowlist)
        payload, _ranges = cv.build_composite_vocabulary(
            tokenizer_artifact_set_hash="sha256:" + "3" * 64,
            text_allowlist_hash=text_allowlist_hash,
            native_vocab_size=4,
        )
        expected = domain_hash("rfc004.composite-vocabulary/v1", payload)
        assert cv.composite_vocabulary_hash(payload) == expected

    def test_composite_vocabulary_hash_changes_when_qwen_hash_changes(self):
        payload_a, _ = cv.build_composite_vocabulary(
            tokenizer_artifact_set_hash="sha256:" + "4" * 64,
            text_allowlist_hash="sha256:" + "5" * 64,
            native_vocab_size=4,
        )
        payload_b, _ = cv.build_composite_vocabulary(
            tokenizer_artifact_set_hash="sha256:" + "4" * 64,
            text_allowlist_hash="sha256:" + "6" * 64,
            native_vocab_size=4,
        )
        assert cv.composite_vocabulary_hash(payload_a) != cv.composite_vocabulary_hash(payload_b)

    def test_composite_vocabulary_pins_structural_token_map(self):
        payload, _ = cv.build_composite_vocabulary(
            tokenizer_artifact_set_hash="sha256:" + "7" * 64,
            text_allowlist_hash="sha256:" + "8" * 64,
            native_vocab_size=4,
        )
        assert payload["structural"]["token_map_version"] == ev.TOKEN_MAP_VERSION
        assert payload["structural"]["token_map_hash"] == ev.TOKEN_MAP_HASH
        assert payload["structural"]["count"] == 71
        assert payload["structural"]["packed_start"] == 0


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------


class TestSchemaValidation:
    def test_valid_allowlist_payload_passes(self):
        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "9" * 64,
            native_vocab_size=3,
            classify=lambda native_id: None if native_id == 0 else ("pad_token",),
        )
        cv.validate_qwen_text_allowlist(payload)  # must not raise

    def test_allowlist_payload_missing_field_fails(self):
        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "a" * 64,
            native_vocab_size=1,
            classify=lambda native_id: None,
        )
        del payload["classification_policy_version"]
        with pytest.raises(cv.TextTokenAllowlistInvalid):
            cv.validate_qwen_text_allowlist(payload)

    def test_allowlist_payload_extra_field_fails(self):
        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "b" * 64,
            native_vocab_size=1,
            classify=lambda native_id: None,
        )
        payload["unexpected_field"] = True
        with pytest.raises(cv.TextTokenAllowlistInvalid):
            cv.validate_qwen_text_allowlist(payload)

    def test_valid_composite_vocabulary_payload_passes(self):
        payload, _ranges = cv.build_composite_vocabulary(
            tokenizer_artifact_set_hash="sha256:" + "c" * 64,
            text_allowlist_hash="sha256:" + "d" * 64,
            native_vocab_size=4,
        )
        cv.validate_composite_vocabulary(payload)  # must not raise

    def test_composite_vocabulary_payload_missing_field_fails(self):
        payload, _ranges = cv.build_composite_vocabulary(
            tokenizer_artifact_set_hash="sha256:" + "e" * 64,
            text_allowlist_hash="sha256:" + "f" * 64,
            native_vocab_size=4,
        )
        del payload["greedy_tie_break"]
        with pytest.raises(cv.CompositeVocabularyInvalid):
            cv.validate_composite_vocabulary(payload)


# ---------------------------------------------------------------------------
# CompositeVocabulary assembly (Protocol implementation)
# ---------------------------------------------------------------------------


class TestMakeCompositeVocabulary:
    def _allowlist_payload(self) -> dict:
        return cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash="sha256:" + "1" * 64,
            native_vocab_size=6,
            classify=lambda native_id: None if native_id < 4 else ("special_token",),
        )

    def test_make_composite_vocabulary_round_trips(self):
        allowlist_payload = self._allowlist_payload()
        vocab = cv.make_composite_vocabulary(
            tokenizer_artifact_set_hash="sha256:" + "1" * 64,
            allowlist_payload=allowlist_payload,
        )
        assert vocab.qwen_text_allowlist == {0, 1, 2, 3}
        assert vocab.ranges.qwen_count == 6
        for ref in (
            cv.StructuralRef(local_id=0),
            cv.QwenRef(native_id=5),
            cv.ByteControlRef(kind="byte_begin"),
            cv.ByteValueRef(value=255),
        ):
            assert vocab.unpack(vocab.pack(ref)) == ref

    def test_make_composite_vocabulary_hash_is_deterministic(self):
        allowlist_payload = self._allowlist_payload()
        v1 = cv.make_composite_vocabulary(
            tokenizer_artifact_set_hash="sha256:" + "1" * 64,
            allowlist_payload=allowlist_payload,
        )
        v2 = cv.make_composite_vocabulary(
            tokenizer_artifact_set_hash="sha256:" + "1" * 64,
            allowlist_payload=allowlist_payload,
        )
        assert v1.artifact_hash == v2.artifact_hash

    def test_denied_qwen_ids_are_still_packable_but_not_in_allowlist(self):
        """Packing spans the full native vocab; legality is a grammar concern."""
        allowlist_payload = self._allowlist_payload()
        vocab = cv.make_composite_vocabulary(
            tokenizer_artifact_set_hash="sha256:" + "1" * 64,
            allowlist_payload=allowlist_payload,
        )
        denied_ref = cv.QwenRef(native_id=4)  # denied by the fixture classify()
        packed_id = vocab.pack(denied_ref)  # does not raise
        assert vocab.unpack(packed_id) == denied_ref
        assert denied_ref.native_id not in vocab.qwen_text_allowlist
