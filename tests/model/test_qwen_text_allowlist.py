"""The pinned-tokenizer `classify` (design §4.3), the independent verifier
(§4.5, A1-A9) and the Component Lock binding (§4.7).

Two properties this file exists to prove, because a green suite that
happens to agree with the truth proves neither:

1. `classify` identifies no-entry ids by LOOKUP, not by `id >= len(tokenizer)`.
   The stub in `_interior_hole_tokenizer` has its hole in the MIDDLE and
   real entries above `len(tokenizer)`; an index rule gets both wrong.
2. A misclassification surfaces as a failing COUNT in `verify_...`, not as
   a judgement call. Every acceptance criterion below is exercised by
   mutating a correct payload and watching the verifier refuse it.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from unflatten.model import composite_vocab as cv
from unflatten.model import manifests
from unflatten.model import qwen_text_allowlist as qtal

SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64

# A miniature of the pinned tokenizer's real shape: ordinary merges below
# `vocab_size`, one contiguous metadata block, then a padding tail the
# tokenizer has no entry for.
_ORDINARY = {i: f"tok{i}" for i in range(10)}
_METADATA = {
    10: "<|endoftext|>",
    11: "<|im_start|>",
    12: "<|vision_start|>",
    13: "<|image_pad|>",
    14: "<tool_call>",
    15: "<|fim_prefix|>",
}
_SPECIAL_IDS = [10, 11, 12, 13]
_PAD_ID = 10
_LEN = 16
_NATIVE = 20


class _StubTokenizer:
    """Duck-types the surface `classify`/`verify` use. Records how many
    `convert_ids_to_tokens` calls it received so the "one batched lookup"
    claim (design §4.3) is measured rather than asserted in prose.
    """

    def __init__(
        self,
        *,
        tokens: dict[int, str],
        length: int = _LEN,
        vocab_size: int = 10,
        special_ids: Sequence[int] = tuple(_SPECIAL_IDS),
        added: dict[str, int] | None = None,
        pad_token_id: int | None = _PAD_ID,
        decoded: dict[int, str] | None = None,
    ) -> None:
        self._tokens = dict(tokens)
        self._length = length
        self.vocab_size = vocab_size
        self.all_special_ids = list(special_ids)
        self._added = added if added is not None else dict(_METADATA_ADDED)
        self.pad_token_id = pad_token_id
        self._decoded = decoded or {}
        self.lookup_calls = 0

    def __len__(self) -> int:
        return self._length

    def convert_ids_to_tokens(self, ids: Sequence[int]) -> list[str | None]:
        self.lookup_calls += 1
        return [self._tokens.get(i) for i in ids]

    def get_added_vocab(self) -> dict[str, int]:
        return dict(self._added)

    def decode(self, ids: Sequence[int]) -> str:
        (native_id,) = ids
        if native_id in self._decoded:
            return self._decoded[native_id]
        token = self._tokens.get(native_id)
        return "" if token is None else token


_METADATA_ADDED = {token: native_id for native_id, token in _METADATA.items()}
# Same six metadata ids (so the A4c block stays contiguous), but id 14 spells
# a token no rule recognizes: `tool_control` then matches nothing.
_METADATA_ADDED_WITHOUT_TOOL = {t: i for t, i in _METADATA_ADDED.items() if i != 14}
_ADDED_WITH_NO_TOOL_TOKEN = {**_METADATA_ADDED_WITHOUT_TOOL, "<|fim_middle|>": 14}


def _tokenizer(**kwargs) -> _StubTokenizer:
    tokens = {**_ORDINARY, **_METADATA}
    return _StubTokenizer(tokens=tokens, decoded={3: "line\n"}, **kwargs)


def _interior_hole_tokenizer() -> _StubTokenizer:
    """The hole is at id 5; ids 16-19 (above `len(tokenizer)`) DO have
    entries. `id >= len(tokenizer)` gets every one of those five wrong.
    """
    tokens = {**_ORDINARY, **_METADATA}
    del tokens[5]
    tokens.update({i: f"beyond{i}" for i in range(_LEN, _NATIVE)})
    return _StubTokenizer(tokens=tokens)


def _build(tokenizer: _StubTokenizer, *, native_vocab_size: int = _NATIVE) -> dict:
    return cv.build_qwen_text_allowlist(
        tokenizer_artifact_set_hash=SHA_A,
        native_vocab_size=native_vocab_size,
        classify=qtal.make_qwen_classify(tokenizer, native_vocab_size=native_vocab_size),
        tokenizer=tokenizer,
    )


def _reasons(payload: dict) -> dict[int, list[str]]:
    return {d["native_id"]: d["reasons"] for d in payload["denied"]}


class TestClassifyIdentifiesNoEntryIdsByLookup:
    def test_make_qwen_classify_no_entry_id_is_denied_unknown_token(self):
        payload = _build(_tokenizer())
        assert {i for i, r in _reasons(payload).items() if r == ["unknown_token"]} == set(
            range(_LEN, _NATIVE)
        )

    def test_make_qwen_classify_interior_hole_is_the_only_unknown_token(self):
        payload = _build(_interior_hole_tokenizer())
        unknown = {i for i, r in _reasons(payload).items() if "unknown_token" in r}
        assert unknown == {5}, (
            "no-entry ids come from the lookup; an `id >= len(tokenizer)` rule "
            "would report {16..19} and miss 5 (design §4.3)"
        )

    def test_make_qwen_classify_entries_above_len_tokenizer_stay_allowed(self):
        payload = _build(_interior_hole_tokenizer())
        assert set(range(_LEN, _NATIVE)) <= set(payload["allowed_native_ids"])

    def test_make_qwen_classify_looks_up_the_whole_range_exactly_once(self):
        tokenizer = _tokenizer()
        qtal.make_qwen_classify(tokenizer, native_vocab_size=_NATIVE)
        assert tokenizer.lookup_calls == 1


class TestClassifyContractTable:
    """Design §4.3's table, row by row."""

    def test_make_qwen_classify_ordinary_merge_is_allowed(self):
        payload = _build(_tokenizer())
        assert 0 in payload["allowed_native_ids"]
        assert 9 in payload["allowed_native_ids"]

    def test_make_qwen_classify_pad_id_carries_both_special_and_pad_token(self):
        assert _reasons(_build(_tokenizer()))[_PAD_ID] == ["pad_token", "special_token"]

    @pytest.mark.parametrize(
        ("native_id", "reason"),
        [(11, "chat_control"), (12, "vision_control"), (13, "vision_control")],
    )
    def test_make_qwen_classify_control_patterns(self, native_id: int, reason: str):
        assert _reasons(_build(_tokenizer()))[native_id] == sorted([reason, "special_token"])

    @pytest.mark.parametrize("token", ["<tool_call>", "</tool_call>", "<tool_response>"])
    def test_make_qwen_classify_tool_control_pattern(self, token: str):
        """The pinned tokenizer's real spellings -- no pipes, and half of
        them closing tags. Design §4.3's `<|tool_*|>` matched none of them."""
        tokenizer = _tokenizer(added={**_METADATA_ADDED_WITHOUT_TOOL, token: 14})
        assert _reasons(_build(tokenizer))[14] == ["tool_control"]

    def test_make_qwen_classify_unrecognized_added_token_hits_the_catch_all(self):
        # `<|fim_prefix|>` is added, not special, and no rule names it.
        assert _reasons(_build(_tokenizer()))[15] == ["unclassified_added_token"]

    def test_make_qwen_classify_control_bearing_text_unions_with_metadata(self):
        # id 3 is an ordinary merge whose decoded text carries U+000A.
        assert _reasons(_build(_tokenizer()))[3] == ["control_bearing_text"]

    def test_make_qwen_classify_every_reason_is_in_the_closed_vocabulary(self):
        for reasons in _reasons(_build(_tokenizer())).values():
            assert set(reasons) <= cv.DENIAL_REASONS

    def test_make_qwen_classify_adds_no_denial_reason_member(self):
        assert cv.DENIAL_REASONS == frozenset(
            {
                "special_token",
                "added_control",
                "chat_control",
                "vision_control",
                "tool_control",
                "pad_token",
                "unknown_token",
                "unclassified_added_token",
                "control_bearing_text",
            }
        )


class TestClassifyRuleRegistry:
    def test_every_rule_reason_is_a_closed_denial_reason(self):
        for rule in qtal.QWEN_CLASSIFY_RULES:
            assert rule.reason in cv.DENIAL_REASONS

    def test_no_rule_is_declared_inert_on_the_pinned_tokenizer(self):
        """Every declaration must be earned by a measurement. Today none is
        needed: all seven rules fire on the pinned tokenizer."""
        assert [r.reason for r in qtal.QWEN_CLASSIFY_RULES if r.inert_reason] == []

    def test_control_bearing_text_is_not_a_classify_rule(self):
        """It is the decode pass (§4.4). A6 reports its count rather than
        requiring it, so A10 must not silently promote it to a hard gate."""
        assert "control_bearing_text" not in {r.reason for r in qtal.QWEN_CLASSIFY_RULES}


class TestVerifyAcceptsAWellFormedPayload:
    def test_verify_qwen_text_allowlist_returns_the_counts(self):
        tokenizer = _tokenizer()
        acceptance = qtal.verify_qwen_text_allowlist(
            _build(tokenizer), tokenizer=tokenizer, native_vocab_size=_NATIVE
        )
        assert acceptance.native_vocab_size == _NATIVE
        assert acceptance.allowed_count + acceptance.denied_count == _NATIVE
        assert acceptance.metadata_id_count == len(_METADATA)
        assert acceptance.no_entry_id_count == _NATIVE - _LEN
        assert acceptance.control_bearing_only_count == 1
        assert acceptance.no_entry_empty_decode_count == _NATIVE - _LEN
        # A10: the stub exercises all seven rules, so none is inert.
        assert min(acceptance.classify_rule_counts.values()) >= 1
        assert set(acceptance.classify_rule_counts) == {
            r.reason for r in qtal.QWEN_CLASSIFY_RULES
        }

    def test_verify_qwen_text_allowlist_does_not_call_the_builder_classifier(self):
        """The verifier recomputes from the tokenizer. It reads the payload
        it is handed, so a payload built elsewhere (or on disk) verifies
        exactly the same way."""
        tokenizer = _tokenizer()
        payload = _build(tokenizer)
        fresh = _tokenizer()
        qtal.verify_qwen_text_allowlist(payload, tokenizer=fresh, native_vocab_size=_NATIVE)


class TestVerifyRefusesMutations:
    """Each test names the defect it injects and its magnitude."""

    def _verify(self, payload: dict, *, native_vocab_size: int = _NATIVE) -> None:
        qtal.verify_qwen_text_allowlist(
            payload, tokenizer=_tokenizer(), native_vocab_size=native_vocab_size
        )

    def test_verify_a1_dropping_one_allowed_id_fails_the_count(self):
        payload = _build(_tokenizer())
        payload["allowed_native_ids"] = payload["allowed_native_ids"][:-1]
        with pytest.raises(qtal.TextTokenAllowlistUnacceptable, match="A1"):
            self._verify(payload)

    def test_verify_a2_an_id_in_both_partitions_fails(self):
        """One id in both halves and one in neither -- the counts still add
        up to 20, so only a set comparison can see it."""
        payload = _build(_tokenizer())
        payload["allowed_native_ids"] = sorted({*payload["allowed_native_ids"][:-1], _PAD_ID})
        with pytest.raises(qtal.TextTokenAllowlistUnacceptable, match="A2"):
            self._verify(payload)

    def test_verify_a3_native_vocab_size_mismatch_fails(self):
        payload = _build(_tokenizer(), native_vocab_size=_NATIVE - 1)
        with pytest.raises(qtal.TextTokenAllowlistUnacceptable, match="A3"):
            self._verify(payload)

    def test_verify_a4a_a_metadata_id_classified_as_ordinary_fails(self):
        """One special id (of 6 metadata ids) misclassified as allowed."""
        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash=SHA_A,
            native_vocab_size=_NATIVE,
            classify=_classify_but_allow(11),
            tokenizer=_tokenizer(),
        )
        with pytest.raises(qtal.TextTokenAllowlistUnacceptable, match="A4a"):
            self._verify(payload)

    def test_verify_a4b_a_no_entry_id_denied_for_another_reason_fails(self):
        """One of the 4 no-entry ids relabelled `pad_token` -- exactly the
        reason substitution design §4.3 argues against."""
        payload = _build(_tokenizer())
        for entry in payload["denied"]:
            if entry["native_id"] == _LEN:
                entry["reasons"] = ["pad_token"]
        with pytest.raises(qtal.TextTokenAllowlistUnacceptable, match="A4b"):
            self._verify(payload)

    def test_verify_a4b_a_non_suffix_no_entry_set_fails(self):
        """The interior-hole tokenizer is a correct classification of a
        DIFFERENT tokenizer shape; A4b's range clause refuses it rather
        than accepting a hole the pinned tokenizer does not have."""
        tokenizer = _interior_hole_tokenizer()
        with pytest.raises(qtal.TextTokenAllowlistUnacceptable, match="A4b"):
            qtal.verify_qwen_text_allowlist(
                _build(tokenizer), tokenizer=tokenizer, native_vocab_size=_NATIVE
            )

    def test_verify_a4c_metadata_ids_outside_the_contiguous_block_fail(self):
        tokenizer = _tokenizer(special_ids=[2, *_SPECIAL_IDS])
        with pytest.raises(qtal.TextTokenAllowlistUnacceptable, match="A4c"):
            qtal.verify_qwen_text_allowlist(
                _build(tokenizer), tokenizer=tokenizer, native_vocab_size=_NATIVE
            )

    def test_verify_a5_a_skipped_control_text_check_fails(self):
        payload = cv.build_qwen_text_allowlist(
            tokenizer_artifact_set_hash=SHA_A,
            native_vocab_size=_NATIVE,
            classify=qtal.make_qwen_classify(_tokenizer(), native_vocab_size=_NATIVE),
            tokenizer=None,
        )
        with pytest.raises(qtal.TextTokenAllowlistUnacceptable, match="A5"):
            self._verify(payload)

    @pytest.mark.parametrize("reasons", [[], ["not_a_reason"]])
    def test_verify_a8_an_empty_or_foreign_reasons_list_fails(self, reasons: list[str]):
        """The closed JSON Schema sees these first, so they are reported as
        A8. A7 is not thereby inert -- see the next test."""
        payload = _build(_tokenizer())
        payload["denied"][0]["reasons"] = reasons
        with pytest.raises(qtal.TextTokenAllowlistUnacceptable, match="A8"):
            self._verify(payload)

    def test_verify_a7_catches_a_reason_the_schema_enum_admits(self, monkeypatch):
        """A7 cross-checks the payload against the PYTHON `DENIAL_REASONS`,
        which is a second, independently maintained list from the schema's
        enum. Shrinking it here stands in for the drift A7 exists to catch:
        a reason the schema still admits but the code no longer knows."""
        payload = _build(_tokenizer())
        monkeypatch.setattr(cv, "DENIAL_REASONS", cv.DENIAL_REASONS - {"unknown_token"})
        with pytest.raises(qtal.TextTokenAllowlistUnacceptable, match="A7"):
            self._verify(payload)

    def test_verify_a8_a_schema_invalid_payload_fails(self):
        payload = _build(_tokenizer())
        payload["unexpected_field"] = True
        with pytest.raises(qtal.TextTokenAllowlistUnacceptable, match="A8"):
            self._verify(payload)

    def test_verify_a10_a_rule_that_matches_nothing_fails(self):
        """The defect that hid `<|tool_*|>` through three governance rounds:
        a rule matching 0 of 20 ids denies nothing, reads as correct, and
        breaks no other criterion. Here `tool_control` is starved by removing
        the one token that feeds it."""
        tokenizer = _tokenizer(added=_ADDED_WITH_NO_TOOL_TOKEN)
        with pytest.raises(qtal.TextTokenAllowlistUnacceptable, match="A10"):
            qtal.verify_qwen_text_allowlist(
                _build(tokenizer), tokenizer=tokenizer, native_vocab_size=_NATIVE
            )

    def test_verify_a10_a_rule_declared_inert_may_match_nothing(self):
        """The escape hatch: written down and reviewable, never silence."""
        tokenizer = _tokenizer(added=_ADDED_WITH_NO_TOOL_TOKEN)
        acceptance = qtal.verify_qwen_text_allowlist(
            _build(tokenizer),
            tokenizer=tokenizer,
            native_vocab_size=_NATIVE,
            rules=_rules_with_inert_tool_control(),
        )
        assert acceptance.classify_rule_counts["tool_control"] == 0

    def test_verify_a10_a_stale_inert_declaration_fails(self):
        """The same defect pointing the other way: a rule declared inert
        that does match. 1 of 20 ids is enough."""
        with pytest.raises(qtal.TextTokenAllowlistUnacceptable, match="A10"):
            qtal.verify_qwen_text_allowlist(
                _build(_tokenizer()),
                tokenizer=_tokenizer(),
                native_vocab_size=_NATIVE,
                rules=_rules_with_inert_tool_control(),
            )

    def test_verify_a9_a_no_entry_id_that_decodes_to_text_fails(self):
        """If a future tokenizer stops returning `''` for a no-entry id,
        A9 says so loudly -- the dropped `_SafeDecoder` would have hidden
        it (design §4.4)."""
        tokens = {**_ORDINARY, **_METADATA}
        tokenizer = _StubTokenizer(tokens=tokens, decoded={3: "line\n", _LEN: "surprise"})
        with pytest.raises(qtal.TextTokenAllowlistUnacceptable, match="A9"):
            qtal.verify_qwen_text_allowlist(
                _build(tokenizer), tokenizer=tokenizer, native_vocab_size=_NATIVE
            )


def _rules_with_inert_tool_control() -> tuple[qtal.ClassifyRule, ...]:
    return tuple(
        qtal.ClassifyRule(rule.reason, rule.description, inert_reason="stub has no tool token")
        if rule.reason == "tool_control"
        else rule
        for rule in qtal.QWEN_CLASSIFY_RULES
    )


def _classify_but_allow(leaked_id: int):
    honest = qtal.make_qwen_classify(_tokenizer(), native_vocab_size=_NATIVE)

    def classify(native_id: int):
        return None if native_id == leaked_id else honest(native_id)

    return classify


class TestComponentLockBinding:
    """Design §4.7: the two components the lock must carry, and the chain
    that makes a tokenizer-byte change move `component_lock_hash`."""

    def _binding(self, *, artifact_hash: str = SHA_A) -> qtal.QwenTextBinding:
        tokenizer = _tokenizer()
        return qtal.build_qwen_text_binding(
            tokenizer=tokenizer,
            tokenizer_artifact_set_hash=artifact_hash,
            native_vocab_size=_NATIVE,
        )

    def test_build_qwen_text_binding_chains_allowlist_into_the_vocabulary(self):
        binding = self._binding()
        assert binding.allowlist["control_text_check"] == "applied"
        assert binding.qwen_text_allowlist_hash == cv.qwen_text_allowlist_hash(binding.allowlist)
        assert binding.composite_vocabulary["qwen"]["text_allowlist_hash"] == (
            binding.qwen_text_allowlist_hash
        )
        assert binding.composite_vocabulary["qwen"]["tokenizer_artifact_set_hash"] == SHA_A

    def test_build_qwen_text_binding_components_are_the_two_design_kinds(self):
        kinds = [c["kind"] for c in self._binding().components]
        assert kinds == sorted(kinds, key=lambda k: k.encode("utf-8"))
        components = {c["kind"]: c for c in self._binding().components}
        assert components["text_tokenizer"]["artifact_sha256"] == SHA_A
        assert components["composite_vocabulary"]["semantic_hash"] == (
            cv.composite_vocabulary_hash(self._binding().composite_vocabulary)
        )

    def test_build_qwen_text_binding_components_validate_inside_a_component_lock(self):
        lock = _component_lock(self._binding().components)
        assert manifests.validate_exact_text_s1_component_lock(lock) == []

    def test_a_tokenizer_byte_change_moves_the_component_lock_hash(self):
        before = manifests.component_lock_hash(_component_lock(self._binding().components))
        after = manifests.component_lock_hash(
            _component_lock(self._binding(artifact_hash=SHA_B).components)
        )
        assert before != after

    def test_a_different_allowlist_moves_the_component_lock_hash(self):
        tokenizer = _tokenizer()
        wide = qtal.build_qwen_text_binding(
            tokenizer=tokenizer,
            tokenizer_artifact_set_hash=SHA_A,
            native_vocab_size=_NATIVE + 1,
        )
        before = manifests.component_lock_hash(_component_lock(self._binding().components))
        after = manifests.component_lock_hash(_component_lock(wide.components))
        assert before != after


_OTHER_REQUIRED_KINDS = sorted(
    (manifests.EXACT_TEXT_S1_REQUIRED_COMPONENT_KIND | {"cbor_profile"})
    - {"text_tokenizer", "composite_vocabulary"}
)


def _component_lock(components) -> dict:
    return {
        "model_component_lock_schema_version": "0.1.0",
        "model_name": "unflatten-word-dense-v0",
        "model_version": "0.1.0",
        "architecture_id": "unflatten-word-dense-v0",
        "ast_version": "0.1.0",
        "profiles": ["word-core-v0"],
        "components": sorted(
            [
                *components,
                *(
                    {"kind": kind, "version": "0.1.0", "semantic_hash": "sha256:" + "c" * 64}
                    for kind in _OTHER_REQUIRED_KINDS
                ),
            ],
            key=lambda component: component["kind"],
        ),
    }


@pytest.fixture(scope="module")
def real():
    """The pinned tokenizer and the binding built from it, once."""
    from unflatten.model import qwen_tokenizer_artifacts as qta

    tokenizer, snapshot = qta.load_pinned_tokenizer()
    artifact_hash = qta.tokenizer_artifact_set_hash(
        snapshot,
        model_id=qta.QWEN_CANDIDATE_MODEL_ID,
        revision=qta.QWEN_CANDIDATE_REVISION,
    )
    binding = qtal.build_qwen_text_binding(
        tokenizer=tokenizer,
        tokenizer_artifact_set_hash=artifact_hash,
        native_vocab_size=151936,
    )
    return tokenizer, binding


@pytest.mark.slow
class TestPinnedTokenizerAcceptance:
    """A1-A9 on the REAL pinned tokenizer, with the counts design §4.3
    measured. A contradiction here means the tokenizer moved or the
    measurement was wrong; both matter more than a green suite."""

    def test_pinned_tokenizer_measurements_match_the_design_table(self, real):
        tokenizer, _ = real
        assert len(tokenizer) == 151669
        assert tokenizer.vocab_size == 151643
        assert len(tokenizer.all_special_ids) == 14
        assert len(tokenizer.get_added_vocab()) == 26
        assert tokenizer.unk_token_id is None
        assert tokenizer.pad_token_id == 151643

    def test_pinned_allowlist_passes_every_acceptance_criterion(self, real):
        tokenizer, binding = real
        acceptance = qtal.verify_qwen_text_allowlist(
            binding.allowlist, tokenizer=tokenizer, native_vocab_size=151936
        )
        assert acceptance.native_vocab_size == 151936
        assert acceptance.allowed_count + acceptance.denied_count == 151936
        assert acceptance.metadata_id_count == 26
        assert acceptance.no_entry_id_count == 267
        assert acceptance.no_entry_empty_decode_count == 267
        # A6: the design's premise is that ordinary merges spelling tab or
        # newline exist. A zero retires that premise and must be recorded,
        # not shrugged off.
        assert acceptance.control_bearing_only_count > 0
        # A10: every rule fires on the pinned tokenizer, none is declared
        # inert. `tool_control` reading 4 is what design §4.3's `<|tool_*|>`
        # spelling read as 0 -- the defect this criterion now counts.
        assert acceptance.classify_rule_counts == {
            "unknown_token": 267,
            "special_token": 14,
            "chat_control": 2,
            "vision_control": 5,
            "tool_control": 4,
            "pad_token": 1,
            "unclassified_added_token": 8,
        }

    def test_pinned_tool_controls_are_the_four_real_spellings(self, real):
        tokenizer, binding = real
        tool_ids = {
            d["native_id"] for d in binding.allowlist["denied"] if "tool_control" in d["reasons"]
        }
        assert tool_ids == {151657, 151658, 151665, 151666}
        assert tokenizer.convert_ids_to_tokens(sorted(tool_ids)) == [
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ]

    def test_pinned_no_entry_ids_are_exactly_the_padding_tail(self, real):
        _, binding = real
        unknown_only = {
            d["native_id"] for d in binding.allowlist["denied"] if d["reasons"] == ["unknown_token"]
        }
        assert unknown_only == set(range(151669, 151936))
