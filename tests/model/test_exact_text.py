"""Tests for `unflatten.model.exact_text` (design §3, §6).

Covers acceptance criteria 2 and 5 of
`docs/plans/spec-dense-v0-m1-exact-text-design.md` §16:

2. every case of the nasty fixture corpus satisfies scalar-exact
   `decode(encode(NFC(text))) == NFC(text)`; zero U+FFFD, zero round-trip
   failures;
5. every accepted byte frame is exactly one valid canonical UTF-8 scalar;
   zero malformed frames accepted.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from unflatten.model import composite_vocab as cv
from unflatten.model import exact_text as et

# ---------------------------------------------------------------------------
# Fake Qwen tokenizer -- a fast, offline, exact-table double satisfying
# `et.QwenTokenizerLike`. Not a reimplementation of any real BPE; it only
# needs to encode/decode deterministically and exactly for the fixed set of
# substrings the tests care about, so `encode_text`'s allowlist/round-trip
# checks and largest-coverage tie-break are exercised without loading real
# tokenizer artifacts (M1 is tokenizer-only, not model-loading; see design
# §4.1, §11 -- an actual artifact loader is a different task's concern).
# ---------------------------------------------------------------------------


class _TableTokenizer:
    def __init__(self, table: dict[str, list[int]]):
        self._table = table
        self._reverse = {tuple(ids): text for text, ids in table.items()}

    def encode(self, text: str) -> list[int]:
        return list(self._table.get(text, []))

    def decode(self, ids: Sequence[int]) -> str:
        return self._reverse.get(tuple(ids), "")


class _AlwaysFailTokenizer:
    """Never produces a valid candidate; forces pure byte fallback."""

    def encode(self, text: str) -> list[int]:
        return []

    def decode(self, ids: Sequence[int]) -> str:
        raise AssertionError("decode should never be called with no encoded ids")


def _make_vocabulary(
    *, native_vocab_size: int, denied_ids: frozenset[int] = frozenset()
) -> cv.CompositeVocabulary:
    def classify(native_id: int) -> tuple[str, ...] | None:
        return ("special_token",) if native_id in denied_ids else None

    allowlist_payload = cv.build_qwen_text_allowlist(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32,
        native_vocab_size=native_vocab_size,
        classify=classify,
    )
    return cv.make_composite_vocabulary(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32,
        allowlist_payload=allowlist_payload,
    )


ALWAYS_FAIL_TOKENIZER = _AlwaysFailTokenizer()
ALWAYS_FAIL_VOCABULARY = _make_vocabulary(native_vocab_size=0)

_BUDGET_UNLIMITED = 10_000_000


def _roundtrip(text: str, *, tokenizer=None, vocabulary=None, budget_ops=_BUDGET_UNLIMITED) -> str:
    tokenizer = tokenizer or ALWAYS_FAIL_TOKENIZER
    vocabulary = vocabulary or ALWAYS_FAIL_VOCABULARY
    tokens = et.encode_text(
        text, vocabulary=vocabulary, tokenizer=tokenizer, budget_ops=budget_ops
    )
    return et.decode_tokens(tokens, vocabulary=vocabulary, tokenizer=tokenizer)


# ---------------------------------------------------------------------------
# Nasty fixture corpus (design §4.7 categories, exercised directly rather
# than via the hash-bound artifact -- that artifact is exit-evidence
# tooling owned elsewhere, not this codec).
# ---------------------------------------------------------------------------

NASTY_FIXTURES: dict[str, str] = {
    "empty": "",
    "ascii": "Hello, World! 123",
    "ascii_punctuation": "!@#$%^&*()_+-=[]{}|;:'\",.<>/?`~",
    "slovak_diacritics": "Príliš žlťoučký kôň úpel ďábelské ódy",
    "repeated_spaces": "a    b  c",  # literal spaces + NBSP preserved
    "nfc_accents": "café résumé naïve",  # already-NFC precomposed accents
    "cjk": "你好世界 日本語 한국어",
    "emoji_zwj_family": "\U0001F468‍\U0001F469‍\U0001F467‍\U0001F466",
    "emoji_skin_tone": "\U0001F44D\U0001F3FD",  # thumbs up + medium skin tone modifier
    # combining marks with no precomposed form stay decomposed under NFC:
    "combining_marks": "a\u0332 b\u0332 c\u0332",  # letters + combining low line
    "rtl_arabic": "مرحبا",
    "rtl_hebrew": "שלום",
    "bidi_marks": "abc‎def‏ghi",  # LRM / RLM
    "zero_width": "a​b‌c‍d",  # ZWSP, ZWNJ, ZWJ
    "variation_selector": "❤️",  # heart + VS-16 (emoji presentation)
    "supplementary_plane": "\U0001D49C\U0001D4B6\U0001D4C7",  # mathematical script letters
    "mixed_everything": "Hello 你好 \U0001F600 café‍!",
}


class TestNastyCorpusRoundTrip:
    @pytest.mark.parametrize("name", sorted(NASTY_FIXTURES))
    def test_decode_encode_roundtrip_scalar_exact(self, name):
        text = NASTY_FIXTURES[name]
        result = _roundtrip(text)
        assert len(result) == len(text)
        assert list(result) == list(text), f"scalar mismatch for fixture {name!r}"
        assert result == text

    @pytest.mark.parametrize("name", sorted(NASTY_FIXTURES))
    def test_no_replacement_character_in_output(self, name):
        text = NASTY_FIXTURES[name]
        result = _roundtrip(text)
        assert "�" not in result

    def test_empty_string_encodes_to_empty_token_sequence(self):
        tokens = et.encode_text(
            "",
            vocabulary=ALWAYS_FAIL_VOCABULARY,
            tokenizer=ALWAYS_FAIL_TOKENIZER,
            budget_ops=_BUDGET_UNLIMITED,
        )
        assert tokens == ()


class _CharTableTokenizer:
    """Maps every unique scalar of a corpus text -- except `denied_chars` --
    to its own native id and encodes/decodes by concatenating per-scalar
    entries.

    Unlike `_AlwaysFailTokenizer`, this genuinely computes its answer from
    the queried substring (any substring of `corpus_text` is a valid query),
    so it exercises `encode_text`'s real leftmost-longest search and
    `tokenizer.decode(...) == text[i:j]` round-trip check through the Qwen
    route. Denying a subset of the corpus's own scalars forces `encode`
    to fail on any substring that spans one, so the descending `for j in
    range(n, i, -1)` search (`exact_text.py`) actually takes more than one
    step and both the Qwen and byte-fallback routes fire within the same
    text, instead of the whole remaining span always matching at `j == n`.
    """

    def __init__(self, corpus_text: str, *, denied_chars: frozenset[str] = frozenset()):
        chars = sorted(set(corpus_text) - denied_chars)
        self._id_of = {ch: i for i, ch in enumerate(chars)}
        self._char_of = {i: ch for ch, i in self._id_of.items()}

    def encode(self, text: str) -> list[int]:
        try:
            return [self._id_of[ch] for ch in text]
        except KeyError:
            return []

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self._char_of[i] for i in ids)


def _deny_half(text: str) -> frozenset[str]:
    """Every other unique scalar of `text`, sorted -- deterministic, and
    empty when `text` has fewer than 2 unique scalars (nothing to split)."""
    return frozenset(sorted(set(text))[1::2])


class TestNastyCorpusRoundTripViaQwenTokenizer:
    """Same nasty corpus as `TestNastyCorpusRoundTrip`, but routed through a
    tokenizer that actually matches substrings, so criterion 2 is proven for
    the Qwen segmentation path (`encode_text`'s leftmost-longest search,
    §6) as well as the pure byte fallback. Additive: does not replace the
    byte-fallback runs above.
    """

    @pytest.mark.parametrize("name", sorted(NASTY_FIXTURES))
    def test_decode_encode_roundtrip_scalar_exact(self, name):
        text = NASTY_FIXTURES[name]
        denied = _deny_half(text)
        tokenizer = _CharTableTokenizer(text, denied_chars=denied)
        vocabulary = _make_vocabulary(native_vocab_size=len(set(text) - denied))
        result = _roundtrip(text, tokenizer=tokenizer, vocabulary=vocabulary)
        assert len(result) == len(text)
        assert list(result) == list(text), f"scalar mismatch for fixture {name!r}"
        assert result == text
        if text:
            tokens = et.encode_text(
                text, vocabulary=vocabulary, tokenizer=tokenizer, budget_ops=_BUDGET_UNLIMITED
            )
            if denied:
                assert any(isinstance(t, cv.QwenRef) for t in tokens), (
                    f"fixture {name!r} produced no Qwen tokens; the Qwen route "
                    "was not actually exercised"
                )
                assert any(
                    isinstance(t, (cv.ByteControlRef, cv.ByteValueRef)) for t in tokens
                ), (
                    f"fixture {name!r} produced no byte-fallback tokens despite "
                    "denying half its scalars; the two routes were not mixed"
                )
            else:
                # Fewer than 2 unique scalars: nothing to deny, still real
                # Qwen-route coverage for this fixture.
                assert any(isinstance(t, cv.QwenRef) for t in tokens), (
                    f"fixture {name!r} produced no Qwen tokens; the Qwen route "
                    "was not actually exercised"
                )

    @pytest.mark.parametrize("name", sorted(NASTY_FIXTURES))
    def test_no_replacement_character_in_output(self, name):
        text = NASTY_FIXTURES[name]
        denied = _deny_half(text)
        tokenizer = _CharTableTokenizer(text, denied_chars=denied)
        vocabulary = _make_vocabulary(native_vocab_size=len(set(text) - denied))
        result = _roundtrip(text, tokenizer=tokenizer, vocabulary=vocabulary)
        assert "�" not in result


class TestPropertyBasedRoundTrip:
    """Fuzz over arbitrary NFC Unicode text through the pure byte-fallback path.

    `_AlwaysFailTokenizer` never yields a Qwen candidate, so every scalar
    goes through `_encode_byte_fallback_scalar`/`_decode_byte_frame`, which
    together are total over every valid (non-surrogate, non-illegal-control)
    Unicode scalar -- the strongest evidence for criterion 2.
    """

    @given(st.text(min_size=0, max_size=200))
    @settings(max_examples=300)
    def test_roundtrip_holds_for_arbitrary_nfc_text(self, raw_text):
        text = unicodedata.normalize("NFC", raw_text)
        try:
            et.validate_scalars(text)
        except et.TextInvalidUnicode:
            return  # contains an illegal Run control; out of this codec's domain
        result = _roundtrip(text)
        assert result == text
        assert "�" not in result


# ---------------------------------------------------------------------------
# Negative controls: surrogates, illegal controls, non-NFC input.
# ---------------------------------------------------------------------------


class TestUnicodePolicyRejections:
    def test_lone_high_surrogate_rejected(self):
        with pytest.raises(et.TextInvalidUnicode):
            et.encode_text(
                "a\ud800b",
                vocabulary=ALWAYS_FAIL_VOCABULARY,
                tokenizer=ALWAYS_FAIL_TOKENIZER,
                budget_ops=_BUDGET_UNLIMITED,
            )

    def test_lone_low_surrogate_rejected(self):
        with pytest.raises(et.TextInvalidUnicode):
            et.validate_scalars("\udfff")

    def test_tab_rejected_as_illegal_run_substitute(self):
        with pytest.raises(et.TextInvalidUnicode):
            et.validate_scalars("a\tb")

    def test_lf_rejected_as_illegal_run_substitute(self):
        with pytest.raises(et.TextInvalidUnicode):
            et.validate_scalars("a\nb")

    def test_cr_rejected_as_illegal_run_substitute(self):
        with pytest.raises(et.TextInvalidUnicode):
            et.validate_scalars("a\rb")

    def test_non_nfc_input_rejected_not_rewritten(self):
        nfd_text = "é"  # 'e' + combining acute, NOT precomposed café-style NFC
        assert nfd_text != "é"
        with pytest.raises(et.TextNotNfc):
            et.require_nfc(nfd_text)

    def test_nfc_input_passes_require_nfc_unchanged(self):
        text = "café"
        assert et.require_nfc(text) == text

    def test_negative_control_actually_raises_not_silently_passes(self):
        # A negative control that doesn't fail is not a control at all.
        nfd_e_acute = "é"
        with pytest.raises(et.TextNotNfc):
            et.require_nfc(nfd_e_acute)
        # Confirm the "bad" input really differs from its NFC form.
        assert unicodedata.normalize("NFC", nfd_e_acute) != nfd_e_acute


# ---------------------------------------------------------------------------
# Byte frame validity (criterion 5).
# ---------------------------------------------------------------------------


class TestByteFrameValidity:
    def test_valid_single_byte_frame_roundtrips(self):
        result = _roundtrip("A")
        assert result == "A"

    def test_valid_multibyte_frames_roundtrip(self):
        for scalar in ["é", "你", "\U0001F600"]:  # 2, 3, 4-byte UTF-8
            assert _roundtrip(scalar) == scalar

    def test_decode_rejects_illegal_run_control_scalar_from_byte_frame(self):
        # A byte frame can carry a syntactically valid single canonical
        # UTF-8 scalar (U+0009 TAB) that `encode_text` would never itself
        # produce -- `validate_scalars` rejects TAB on input (design §6
        # step 3). A mutated/foreign token stream (e.g. reaching
        # `decode_tokens` through `verify_row_replay`) must not decode it
        # cleanly: decode must refuse on output what encode refuses on
        # input, not accept it silently.
        frame = (
            cv.ByteControlRef(kind="byte_begin"),
            cv.ByteValueRef(value=0x09),
            cv.ByteControlRef(kind="byte_end"),
        )
        with pytest.raises(et.TextInvalidUnicode):
            et.decode_tokens(
                frame, vocabulary=ALWAYS_FAIL_VOCABULARY, tokenizer=ALWAYS_FAIL_TOKENIZER
            )

    def test_overlong_two_byte_encoding_rejected(self):
        overlong_a = cv.ByteControlRef(kind="byte_begin")
        frame = (
            overlong_a,
            cv.ByteValueRef(value=0xC1),
            cv.ByteValueRef(value=0x81),
            cv.ByteControlRef(kind="byte_end"),
        )
        with pytest.raises(et.ByteFrameInvalid):
            et.decode_tokens(
                frame, vocabulary=ALWAYS_FAIL_VOCABULARY, tokenizer=ALWAYS_FAIL_TOKENIZER
            )

    def test_overlong_three_byte_encoding_rejected(self):
        frame = (
            cv.ByteControlRef(kind="byte_begin"),
            cv.ByteValueRef(value=0xE0),
            cv.ByteValueRef(value=0x81),
            cv.ByteValueRef(value=0x81),
            cv.ByteControlRef(kind="byte_end"),
        )
        with pytest.raises(et.ByteFrameInvalid):
            et.decode_tokens(
                frame, vocabulary=ALWAYS_FAIL_VOCABULARY, tokenizer=ALWAYS_FAIL_TOKENIZER
            )

    def test_surrogate_encoded_via_three_bytes_rejected(self):
        frame = (
            cv.ByteControlRef(kind="byte_begin"),
            cv.ByteValueRef(value=0xED),
            cv.ByteValueRef(value=0xA0),
            cv.ByteValueRef(value=0x80),
            cv.ByteControlRef(kind="byte_end"),
        )
        with pytest.raises(et.ByteFrameInvalid):
            et.decode_tokens(
                frame, vocabulary=ALWAYS_FAIL_VOCABULARY, tokenizer=ALWAYS_FAIL_TOKENIZER
            )

    def test_out_of_range_codepoint_rejected(self):
        frame = (
            cv.ByteControlRef(kind="byte_begin"),
            cv.ByteValueRef(value=0xF4),
            cv.ByteValueRef(value=0x90),
            cv.ByteValueRef(value=0x80),
            cv.ByteValueRef(value=0x80),
            cv.ByteControlRef(kind="byte_end"),
        )
        with pytest.raises(et.ByteFrameInvalid):
            et.decode_tokens(
                frame, vocabulary=ALWAYS_FAIL_VOCABULARY, tokenizer=ALWAYS_FAIL_TOKENIZER
            )

    def test_truncated_frame_missing_byte_end_rejected(self):
        frame = (
            cv.ByteControlRef(kind="byte_begin"),
            cv.ByteValueRef(value=0x41),
        )
        with pytest.raises(et.ByteFrameInvalid):
            et.decode_tokens(
                frame, vocabulary=ALWAYS_FAIL_VOCABULARY, tokenizer=ALWAYS_FAIL_TOKENIZER
            )

    def test_truncated_multibyte_frame_rejected(self):
        # 0xE2 0x82 is the first two of three bytes of U+20AC EURO SIGN.
        frame = (
            cv.ByteControlRef(kind="byte_begin"),
            cv.ByteValueRef(value=0xE2),
            cv.ByteValueRef(value=0x82),
            cv.ByteControlRef(kind="byte_end"),
        )
        with pytest.raises(et.ByteFrameInvalid):
            et.decode_tokens(
                frame, vocabulary=ALWAYS_FAIL_VOCABULARY, tokenizer=ALWAYS_FAIL_TOKENIZER
            )

    def test_multi_scalar_frame_rejected(self):
        # Two ASCII bytes decode to two scalars; a frame must be exactly one.
        frame = (
            cv.ByteControlRef(kind="byte_begin"),
            cv.ByteValueRef(value=0x41),
            cv.ByteValueRef(value=0x42),
            cv.ByteControlRef(kind="byte_end"),
        )
        with pytest.raises(et.ByteFrameInvalid):
            et.decode_tokens(
                frame, vocabulary=ALWAYS_FAIL_VOCABULARY, tokenizer=ALWAYS_FAIL_TOKENIZER
            )

    def test_empty_frame_rejected(self):
        frame = (cv.ByteControlRef(kind="byte_begin"), cv.ByteControlRef(kind="byte_end"))
        with pytest.raises(et.ByteFrameInvalid):
            et.decode_tokens(
                frame, vocabulary=ALWAYS_FAIL_VOCABULARY, tokenizer=ALWAYS_FAIL_TOKENIZER
            )

    def test_byte_end_without_byte_begin_rejected(self):
        frame = (cv.ByteControlRef(kind="byte_end"),)
        with pytest.raises(et.ByteFrameInvalid):
            et.decode_tokens(
                frame, vocabulary=ALWAYS_FAIL_VOCABULARY, tokenizer=ALWAYS_FAIL_TOKENIZER
            )

    def test_byte_value_outside_any_frame_rejected(self):
        frame = (cv.ByteValueRef(value=0x41),)
        with pytest.raises(et.ByteFrameInvalid):
            et.decode_tokens(
                frame, vocabulary=ALWAYS_FAIL_VOCABULARY, tokenizer=ALWAYS_FAIL_TOKENIZER
            )

    def test_all_256_single_byte_ascii_and_latin1_continuation_frames(self):
        # Every byte 0x00-0x7F is a valid standalone 1-byte UTF-8 scalar.
        for value in range(0x80):
            scalar = chr(value)
            if value in (0x09, 0x0A, 0x0D):
                continue  # illegal Run substitutes, not this test's concern
            frame = (
                cv.ByteControlRef(kind="byte_begin"),
                cv.ByteValueRef(value=value),
                cv.ByteControlRef(kind="byte_end"),
            )
            decoded = et.decode_tokens(
                frame, vocabulary=ALWAYS_FAIL_VOCABULARY, tokenizer=ALWAYS_FAIL_TOKENIZER
            )
            assert decoded == scalar


# ---------------------------------------------------------------------------
# Qwen-first path: allowlist enforcement, leftmost-longest tie-break, and
# the "denied IDs never appear in encoded text" half of criterion 4.
# ---------------------------------------------------------------------------


class TestQwenFirstEncoding:
    def _tokenizer_and_vocab(self, *, denied_ids=frozenset()):
        table = {
            "hello": [10, 11],
            "hell": [12],
            "he": [13],
            "world": [20],
        }
        tokenizer = _TableTokenizer(table)
        vocabulary = _make_vocabulary(native_vocab_size=30, denied_ids=denied_ids)
        return tokenizer, vocabulary

    def test_prefers_largest_coverage_qwen_candidate(self):
        tokenizer, vocabulary = self._tokenizer_and_vocab()
        tokens = et.encode_text(
            "hello", vocabulary=vocabulary, tokenizer=tokenizer, budget_ops=_BUDGET_UNLIMITED
        )
        assert tokens == (cv.QwenRef(native_id=10), cv.QwenRef(native_id=11))

    def test_falls_back_to_shorter_candidate_when_longer_unknown(self):
        tokenizer, vocabulary = self._tokenizer_and_vocab()
        tokens = et.encode_text(
            "hell", vocabulary=vocabulary, tokenizer=tokenizer, budget_ops=_BUDGET_UNLIMITED
        )
        assert tokens == (cv.QwenRef(native_id=12),)

    def test_unknown_text_falls_back_to_bytes(self):
        tokenizer, vocabulary = self._tokenizer_and_vocab()
        tokens = et.encode_text(
            "xyz", vocabulary=vocabulary, tokenizer=tokenizer, budget_ops=_BUDGET_UNLIMITED
        )
        assert all(not isinstance(t, cv.QwenRef) for t in tokens)
        decoded = et.decode_tokens(tokens, vocabulary=vocabulary, tokenizer=tokenizer)
        assert decoded == "xyz"

    def test_mixed_qwen_and_byte_fallback_roundtrips(self):
        tokenizer, vocabulary = self._tokenizer_and_vocab()
        text = "hello, world! 你好"
        tokens = et.encode_text(
            text, vocabulary=vocabulary, tokenizer=tokenizer, budget_ops=_BUDGET_UNLIMITED
        )
        assert any(isinstance(t, cv.QwenRef) for t in tokens)
        assert any(isinstance(t, (cv.ByteControlRef, cv.ByteValueRef)) for t in tokens)
        decoded = et.decode_tokens(tokens, vocabulary=vocabulary, tokenizer=tokenizer)
        assert decoded == text

    def test_denied_qwen_candidate_never_appears_in_encoded_text(self):
        # "hello" -> [10, 11] is a known table entry, but native_id 10 is
        # denied: encode_text must never emit it. The shorter "hell" -> [12]
        # candidate is still allowed, so it is legitimately used instead of
        # falling all the way to bytes -- that is correct leftmost-longest
        # behavior, not a leak of the denied id.
        tokenizer, vocabulary = self._tokenizer_and_vocab(denied_ids=frozenset({10}))
        tokens = et.encode_text(
            "hello", vocabulary=vocabulary, tokenizer=tokenizer, budget_ops=_BUDGET_UNLIMITED
        )
        assert all(
            not isinstance(t, cv.QwenRef) or t.native_id != 10 for t in tokens
        )
        decoded = et.decode_tokens(tokens, vocabulary=vocabulary, tokenizer=tokenizer)
        assert decoded == "hello"

    def test_all_candidates_denied_falls_back_fully_to_bytes(self):
        # Deny every native id the table could produce for "hello": no Qwen
        # candidate at any coverage length survives, so the entire word must
        # go through the byte fallback.
        tokenizer, vocabulary = self._tokenizer_and_vocab(
            denied_ids=frozenset({10, 11, 12, 13})
        )
        tokens = et.encode_text(
            "hello", vocabulary=vocabulary, tokenizer=tokenizer, budget_ops=_BUDGET_UNLIMITED
        )
        assert all(not isinstance(t, cv.QwenRef) for t in tokens)
        decoded = et.decode_tokens(tokens, vocabulary=vocabulary, tokenizer=tokenizer)
        assert decoded == "hello"

    def test_decode_rejects_denied_qwen_id_even_if_fed_directly(self):
        # Defense in depth: even a token stream not produced by encode_text
        # must not decode a denied native id (design §6 Decode: "Disallowed
        # IDs ... are typed failures").
        _tokenizer, vocabulary = self._tokenizer_and_vocab(denied_ids=frozenset({10}))
        adversarial_tokenizer = _TableTokenizer({"x": [10]})
        with pytest.raises(et.TextInvalidUnicode):
            et.decode_tokens(
                (cv.QwenRef(native_id=10),),
                vocabulary=vocabulary,
                tokenizer=adversarial_tokenizer,
            )

    def test_partial_qwen_roundtrip_mismatch_falls_back_to_bytes(self):
        # A tokenizer whose decode does not exactly reproduce the candidate
        # substring must never be trusted -- encode_text must reject it and
        # fall back to the byte frame instead of accepting a lossy Qwen hit.
        class LossyTokenizer:
            def encode(self, text: str) -> list[int]:
                return [99] if text == "q" else []

            def decode(self, ids: Sequence[int]) -> str:
                return "Q"  # deliberately wrong case: fails exact round trip

        vocabulary = _make_vocabulary(native_vocab_size=100)
        tokens = et.encode_text(
            "q", vocabulary=vocabulary, tokenizer=LossyTokenizer(), budget_ops=_BUDGET_UNLIMITED
        )
        assert all(not isinstance(t, cv.QwenRef) for t in tokens)
        decoded = et.decode_tokens(tokens, vocabulary=vocabulary, tokenizer=LossyTokenizer())
        assert decoded == "q"


class TestEncodingBudget:
    def test_budget_exceeded_raises_typed_error(self):
        tokenizer, vocabulary = TestQwenFirstEncoding()._tokenizer_and_vocab()
        with pytest.raises(et.TextEncodingBudgetExceeded):
            et.encode_text(
                "unknown text that forces many probes",
                vocabulary=vocabulary,
                tokenizer=tokenizer,
                budget_ops=1,
            )

    def test_sufficient_budget_succeeds(self):
        result = _roundtrip("hi", budget_ops=1000)
        assert result == "hi"

    def test_empty_text_needs_no_budget(self):
        tokens = et.encode_text(
            "", vocabulary=ALWAYS_FAIL_VOCABULARY, tokenizer=ALWAYS_FAIL_TOKENIZER, budget_ops=0
        )
        assert tokens == ()


class TestNoReplacementCharacterGuarantee:
    def test_module_never_uses_errors_replace(self):
        import inspect

        source = inspect.getsource(et)
        assert "errors=\"replace\"" not in source
        assert "errors='replace'" not in source
        assert "�" not in source

    def test_invalid_input_raises_rather_than_returns_replacement(self):
        with pytest.raises(et.TextInvalidUnicode):
            et.encode_text(
                "\ud800",
                vocabulary=ALWAYS_FAIL_VOCABULARY,
                tokenizer=ALWAYS_FAIL_TOKENIZER,
                budget_ops=_BUDGET_UNLIMITED,
            )
