"""DEC-033 / design R3: the bound on consecutive visually-empty paragraphs.

Supersedes DEC-016 variant C, but ONLY under `STANDALONE_V1_PROFILE_ID`
("s2-standalone-page-v1") -- RFC003-ERRATA-002 / RFC004-ERRATA-002 scope
DEC-033's page projection, and therefore this widened bound, to that one
profile. Under DEC-016 C the bound (53, cap+1) counted shape A only (a bare
`PARAGRAPH_OPEN, PARAGRAPH_CLOSE`); shape B -- a paragraph holding only
empty runs, visually identical but carrying `RUN_OPEN, TEXT_BEGIN,
TEXT_END, RUN_CLOSE` in between -- reset the counter and was a recorded,
open escape (17% of visually-empty paragraphs in one gold cache).
DEC-033's page-projection layer now caps the *visually* empty run at 3
before the grammar ever sees a stream (design §4, R4) UNDER THAT PROFILE,
counting both shapes together, so the grammar bound is raised one above
that ceiling -- 4, cap+1 semantics -- and widened to close the shape-B
escape. Every OTHER profile -- including `s2-typed-widened-v1`, which must
keep reproducing its v12 targets exactly -- keeps DEC-016 C's original
53/shape-A-only behaviour untouched.

A bound, not a fix. The remaining cause -- an empty-paragraph count that is
not visible in the pixels -- is DEC-016 variant B's to cure; this file only
proves that the widened grammar refuses an unbounded run of EITHER shape
under the standalone profile, that the legacy profile is unaffected, that
the refusal is reachable through the real decode entry point rather than
only through the predicate, and that the two escapes the projection does
not close (page break, section reopen) remain open.

Every threshold below is written as a LITERAL and never derived from
`cg.MAX_CONSECUTIVE_EMPTY_PARAGRAPHS`: a test that reads the constant it is
checking moves with any mutation of that constant and kills nothing.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import capability_profile as cp  # noqa: E402
from unflatten.model import composite_grammar as cg  # noqa: E402
from unflatten.model import composite_vocab as cv  # noqa: E402
from unflatten.model import events_vocab as ev  # noqa: E402
from unflatten.model import runtime_limits as rl  # noqa: E402
from unflatten.model.capability_profile import (  # noqa: E402
    STANDALONE_V1_PROFILE_ID,
    TYPED_WIDENED_V1_PROFILE_ID,
)
from unflatten.model.free_running_decode import (  # noqa: E402
    DecodeConfig,
    DecodeMaxStepsExceeded,
    decode_free_running,
)

#: The profile the widened DEC-033 bound applies under.
CAPABILITY_PROFILE_ID = STANDALONE_V1_PROFILE_ID
#: A representative pre-DEC-033 profile: must keep DEC-016 C's original
#: 53/shape-A-only behaviour and no TAB bound (see "Profile scoping" below).
LEGACY_CAPABILITY_PROFILE_ID = TYPED_WIDENED_V1_PROFILE_ID
STRUCTURAL_PROFILE = "word-visual-v1.1"


def _make_vocabulary(*, native_vocab_size: int = 8) -> cv.CompositeVocabulary:
    allowlist_payload = cv.build_qwen_text_allowlist(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32,
        native_vocab_size=native_vocab_size,
        classify=lambda native_id: None,
    )
    return cv.make_composite_vocabulary(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32,
        allowlist_payload=allowlist_payload,
    )


def _controller(**kwargs) -> cg.CompositeGrammarController:
    return cg.CompositeGrammarController(
        vocabulary=kwargs.pop("vocabulary", None) or _make_vocabulary(),
        capability_profile_id=kwargs.pop("capability_profile_id", CAPABILITY_PROFILE_ID),
        structural_profile=STRUCTURAL_PROFILE,
        **kwargs,
    )


def _legacy_controller(**kwargs) -> cg.CompositeGrammarController:
    return _controller(capability_profile_id=LEGACY_CAPABILITY_PROFILE_ID, **kwargs)


def _runtime_limits_policy() -> dict[str, object]:
    """A complete, valid runtime limits policy; shape only (see
    `test_identity_producers.limits`), needed to build a real descriptor."""
    values = dict.fromkeys(rl.LIMIT_FIELDS, 1)
    values["text_encoding_budget_ops"] = 10_000
    return rl.build_runtime_limits_policy(policy_version="1.0.0", limits=values)


def _structural(name: str) -> cv.StructuralRef:
    return cv.StructuralRef(local_id=ev.TOKEN_IDS[name])


def _empty_paragraphs(count: int) -> list[cv.TokenRef]:
    """`count` shape-A (bare) empty paragraphs."""
    return [_structural(n) for _ in range(count) for n in ("PARAGRAPH_OPEN", "PARAGRAPH_CLOSE")]


def _empty_run_paragraph() -> list[cv.TokenRef]:
    """One shape-B (visually empty, via an empty run) paragraph."""
    return [
        _structural("PARAGRAPH_OPEN"),
        _structural("RUN_OPEN"),
        _structural("TEXT_BEGIN"),
        _structural("TEXT_END"),
        _structural("RUN_CLOSE"),
        _structural("PARAGRAPH_CLOSE"),
    ]


def _shape_b_paragraphs(count: int) -> list[cv.TokenRef]:
    result: list[cv.TokenRef] = []
    for _ in range(count):
        result.extend(_empty_run_paragraph())
    return result


def _paragraph_with_content() -> list[cv.TokenRef]:
    return [
        _structural("PARAGRAPH_OPEN"),
        _structural("RUN_OPEN"),
        _structural("TEXT_BEGIN"),
        cv.QwenRef(native_id=0),
        _structural("TEXT_END"),
        _structural("RUN_CLOSE"),
        _structural("PARAGRAPH_CLOSE"),
    ]


def _document(body: list[cv.TokenRef]) -> list[cv.TokenRef]:
    return [
        _structural("DOCUMENT_OPEN"),
        _structural("SECTION_OPEN"),
        *body,
        _structural("SECTION_CLOSE"),
        _structural("DOCUMENT_CLOSE"),
        _structural("END_DOCUMENT"),
    ]


# ---------------------------------------------------------------------------
# The bound fires -- shape A
# ---------------------------------------------------------------------------


def test_four_consecutive_empty_paragraphs_shape_a_accepted():
    """Kills a bound lowered by one (4 -> 3)."""
    final = cg.replay(_controller(), CAPABILITY_PROFILE_ID, _document(_empty_paragraphs(4)))
    assert final.mode == "terminated"


def test_fifth_consecutive_empty_paragraph_shape_a_refused():
    """Kills `>=` softened to `>` and the bound raised by one."""
    with pytest.raises(cg.CompositeGrammarViolation, match="PARAGRAPH_OPEN"):
        cg.replay(_controller(), CAPABILITY_PROFILE_ID, _document(_empty_paragraphs(5)))


# ---------------------------------------------------------------------------
# The bound fires -- shape B (the widened case; DEC-016 C's open escape)
# ---------------------------------------------------------------------------


def test_four_consecutive_empty_paragraphs_shape_b_accepted():
    """Shape B now counts toward the same run as shape A."""
    final = cg.replay(
        _controller(), CAPABILITY_PROFILE_ID, _document(_shape_b_paragraphs(4))
    )
    assert final.mode == "terminated"


def test_fifth_consecutive_empty_paragraph_shape_b_refused():
    """Mutant target: resetting the run on `RUN_OPEN`/`TEXT_BEGIN`/
    `TEXT_END`/`RUN_CLOSE` (the pre-DEC-033 behaviour) would let this pass."""
    with pytest.raises(cg.CompositeGrammarViolation, match="PARAGRAPH_OPEN"):
        cg.replay(_controller(), CAPABILITY_PROFILE_ID, _document(_shape_b_paragraphs(5)))


def test_mixed_shape_a_and_shape_b_run_counts_together():
    """Three shape-A empty paragraphs then one shape-B: the fifth
    `PARAGRAPH_OPEN` is still refused, because the two shapes share one run."""
    body = [*_empty_paragraphs(3), *_empty_run_paragraph()]
    final = cg.replay(_controller(), CAPABILITY_PROFILE_ID, _document(body))
    assert final.mode == "terminated"
    with pytest.raises(cg.CompositeGrammarViolation, match="PARAGRAPH_OPEN"):
        cg.replay(
            _controller(),
            CAPABILITY_PROFILE_ID,
            _document([*_empty_paragraphs(3), *_empty_run_paragraph(), *_empty_paragraphs(1)]),
        )


def test_content_inside_the_run_clears_pending_and_does_not_trip_the_bound():
    """A scalar (a Qwen token) between `TEXT_BEGIN`/`TEXT_END` makes the
    paragraph non-empty even though it passed through `RUN_OPEN`/
    `TEXT_BEGIN`/`TEXT_END`/`RUN_CLOSE` -- the same structural shape as
    shape B, but not empty, because `paragraph_pending_empty` is cleared by
    the scalar before `PARAGRAPH_CLOSE` is seen."""
    body = [*_empty_paragraphs(3), *_paragraph_with_content(), *_empty_paragraphs(3)]
    final = cg.replay(_controller(), CAPABILITY_PROFILE_ID, _document(body))
    assert final.mode == "terminated"


def test_paragraph_with_content_resets_the_run():
    """Two 3-runs separated by one paragraph that has content are legal."""
    body = [*_empty_paragraphs(3), *_paragraph_with_content(), *_empty_paragraphs(3)]
    final = cg.replay(_controller(), CAPABILITY_PROFILE_ID, _document(body))
    assert final.mode == "terminated"


def test_non_paragraph_event_resets_the_run():
    """A run broken by any other structural event starts over."""
    body = [
        *_empty_paragraphs(3),
        _structural("PAGE_BREAK"),
        *_empty_paragraphs(3),
    ]
    final = cg.replay(_controller(), CAPABILITY_PROFILE_ID, _document(body))
    assert final.mode == "terminated"


def test_allowed_domain_drops_paragraph_open_at_the_bound():
    """`allowed()` and `step()` must agree: the domain the decoder reads is
    the same one the controller enforces."""
    controller = _controller()
    state = controller.fresh(CAPABILITY_PROFILE_ID)
    for token in [_structural("DOCUMENT_OPEN"), _structural("SECTION_OPEN")]:
        state = controller.step(state, token)

    at_3 = state
    for token in _empty_paragraphs(3):
        at_3 = controller.step(at_3, token)
    open_id = ev.TOKEN_IDS["PARAGRAPH_OPEN"]
    assert open_id in controller.allowed(at_3).structural_local_ids

    at_4 = at_3
    for token in _empty_paragraphs(1):
        at_4 = controller.step(at_4, token)
    assert open_id not in controller.allowed(at_4).structural_local_ids
    assert ev.TOKEN_IDS["SECTION_CLOSE"] in controller.allowed(at_4).structural_local_ids


def test_bound_yields_where_paragraph_open_is_the_only_continuation():
    """The bound narrows the domain; it may never empty it.

    A capability profile that excludes every other child a section admits
    leaves `PARAGRAPH_OPEN` as the only way to continue. Dropping it there
    would turn a legal stream into an un-continuable one -- the decoder
    would raise `DecodeVocabularyExhausted` instead of stopping -- so the
    grammar's own requirement wins over the bound.
    """
    others = ("LIST_OPEN", "PAGE_BREAK", "COLUMN_BREAK", "TABLE_OPEN", "TEXT_FRAME_OPEN")
    open_id = ev.TOKEN_IDS["PARAGRAPH_OPEN"]

    def _at_the_bound(excluded_names):
        controller = _controller(
            capability_excluded_local_ids=frozenset(ev.TOKEN_IDS[n] for n in excluded_names)
        )
        state = controller.fresh(CAPABILITY_PROFILE_ID)
        for token in [_structural("DOCUMENT_OPEN"), _structural("SECTION_OPEN")]:
            state = controller.step(state, token)
        for token in _empty_paragraphs(4):
            state = controller.step(state, token)
        return controller, state

    # SECTION_CLOSE still available: the bound drops PARAGRAPH_OPEN.
    controller, state = _at_the_bound(others)
    assert open_id not in controller.allowed(state).structural_local_ids

    # SECTION_CLOSE excluded too: PARAGRAPH_OPEN is the only continuation
    # left, so it survives the bound and can still be stepped.
    controller, state = _at_the_bound((*others, "SECTION_CLOSE"))
    assert controller.allowed(state).structural_local_ids == (open_id,)
    controller.step(state, _structural("PARAGRAPH_OPEN"))  # must not raise


# ---------------------------------------------------------------------------
# What the bound does, and the escapes it does not close
# ---------------------------------------------------------------------------
#
# Everything below drives the REAL `decode_free_running`. The stub only
# ranks structural tokens; the grammar decides which of them are legal, so
# these tests exercise the bound's actual call site rather than its
# predicate.


class _RankedStub:
    """Scores structural tokens; ignores tensors entirely.

    `ranked` is a plain preference order. `cycle`, when given, outscores it
    and repeats a fixed token sequence -- needed because some loops cannot
    be expressed as a ranking at all: after `PARAGRAPH_OPEN` and after
    `RUN_CLOSE` the legal sets are identical, so no fixed order can emit
    exactly one empty run per paragraph. When a cycle token is illegal (the
    bound firing on `PARAGRAPH_OPEN` is the case that matters) the argmax
    falls through to `ranked`, which always holds the document's exits.

    The two-token prologue is scripted because `DOCUMENT_CLOSE` and
    `SECTION_OPEN` are legal at the same places, so a pure ranking cannot
    both open the first section and decline to open a second one.
    """

    def __init__(
        self, *, ranges: cv.PackedRanges, ranked: list[str], cycle: list[str] | None = None
    ):
        self.ranges = ranges
        self._prologue = ["DOCUMENT_OPEN", "SECTION_OPEN"]
        self._ranked = ranked
        self._cycle = cycle or []
        self._packed = {
            name: ranges.structural_start + ev.TOKEN_IDS[name]
            for name in set(ranked) | set(self._cycle) | set(self._prologue)
        }
        self._step = 0

    def encode_prefix(self, batch):
        del batch
        self._step = 0
        return None, torch.zeros(1, 1)

    def encode_step(self, state, new_token_id):
        del new_token_id
        self._step += 1
        return state, torch.zeros(1, 1)

    def composite_head(self, hidden):
        del hidden
        logits = torch.full((1, self.ranges.total_count), -100.0)
        if self._step < len(self._prologue):
            logits[0, self._packed[self._prologue[self._step]]] = 100.0
            return logits
        for rank, name in enumerate(self._ranked):
            logits[0, self._packed[name]] = 90.0 - rank
        if self._cycle:
            position = (self._step - len(self._prologue)) % len(self._cycle)
            logits[0, self._packed[self._cycle[position]]] = 100.0
        return logits


#: The measured DEC-016 failure mode (p(`PARAGRAPH_OPEN`) far above
#: p(`SECTION_CLOSE`)), and nothing else legal in between.
_LOOP_RANKING = [
    "PARAGRAPH_OPEN",
    "PARAGRAPH_CLOSE",
    "SECTION_CLOSE",
    "DOCUMENT_CLOSE",
    "END_DOCUMENT",
]


def _decode(*, ranked: list[str], max_steps: int, cycle: list[str] | None = None):
    vocabulary = _make_vocabulary()
    controller = _controller(vocabulary=vocabulary)
    return decode_free_running(
        model=_RankedStub(ranges=vocabulary.ranges, ranked=ranked, cycle=cycle),
        controller=controller,
        vocabulary=vocabulary,
        visual_features=torch.zeros(1, 1, 1),
        image_grid_thw=torch.tensor([[1, 1, 1]]),
        image_token_id=0,
        config=DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=max_steps),
    )


def _paragraph_opens(raw, vocabulary_start: int = 0) -> int:
    return sum(
        1
        for packed_id in raw.accepted_tokens
        if packed_id == vocabulary_start + ev.TOKEN_IDS["PARAGRAPH_OPEN"]
    )


def test_free_running_decode_stops_one_run_of_empty_paragraphs_shape_a():
    """What the bound proves, stated as narrowly as it is true.

    With NOTHING legal ranked between the two paragraph tokens and the
    document's exits, the shape-A run ends at 4 and this decode
    terminates. This is also the call site test: deleting the narrowing
    from `_structural_domain` leaves the decoder looping and fails here.
    """
    vocabulary = _make_vocabulary()
    raw = _decode(ranked=_LOOP_RANKING, max_steps=400)
    assert raw.terminated is True
    assert _paragraph_opens(raw, vocabulary.ranges.structural_start) == 4


def test_without_the_bound_the_same_decode_never_terminates(monkeypatch):
    """The negative control for the test above: with the bound raised out
    of reach, this exact stub exhausts `max_steps`. Without this arm, a
    decode that terminates for some unrelated reason would look like proof."""
    monkeypatch.setattr(cg, "MAX_CONSECUTIVE_EMPTY_PARAGRAPHS", 10**9)
    with pytest.raises(DecodeMaxStepsExceeded):
        _decode(ranked=_LOOP_RANKING, max_steps=400)


def test_free_running_decode_stops_one_run_of_empty_paragraphs_shape_b():
    """DEC-016 C's open escape three, now closed: a cycle that only ever
    emits shape-B paragraphs -- visually identical to shape A -- also
    terminates once the widened bound fires, because
    `paragraph_pending_empty` survives `RUN_OPEN`/`TEXT_BEGIN`/`TEXT_END`/
    `RUN_CLOSE` unchanged."""
    raw = _decode(
        ranked=["SECTION_CLOSE", "DOCUMENT_CLOSE", "END_DOCUMENT"],
        cycle=[
            "PARAGRAPH_OPEN",
            "RUN_OPEN",
            "TEXT_BEGIN",
            "TEXT_END",
            "RUN_CLOSE",
            "PARAGRAPH_CLOSE",
        ],
        max_steps=400,
    )
    assert raw.terminated is True


def test_escape_one_page_break_between_runs_defeats_the_bound():
    """RECORDED NEGATIVE RESULT (not a failure).

    `PAGE_BREAK` is legal exactly where the bound fires and resets the run,
    so one extra token buys another 4 empty paragraphs. The bound never
    stops this decode.
    """
    with pytest.raises(DecodeMaxStepsExceeded):
        _decode(
            ranked=["PARAGRAPH_OPEN", "PARAGRAPH_CLOSE", "PAGE_BREAK", *_LOOP_RANKING[2:]],
            max_steps=4000,
        )


def test_escape_two_reopening_a_section_defeats_the_bound():
    """RECORDED NEGATIVE RESULT (not a failure).

    `SECTION_CLOSE` resets the run and `SECTION_OPEN` starts a fresh one.
    A model that ranks re-opening above closing the document loops forever
    with the bound fully in force.
    """
    with pytest.raises(DecodeMaxStepsExceeded):
        _decode(
            ranked=[
                "PARAGRAPH_OPEN",
                "PARAGRAPH_CLOSE",
                "SECTION_CLOSE",
                "SECTION_OPEN",
                "DOCUMENT_CLOSE",
                "END_DOCUMENT",
            ],
            max_steps=4000,
        )


#: The document's exits, always available as the fallback under a cycle.
_EXITS = ["SECTION_CLOSE", "DOCUMENT_CLOSE", "END_DOCUMENT"]


def test_escape_repeated_empty_runs_inside_one_paragraph_stays_open():
    """RECORDED NEGATIVE RESULT (not a failure), still open under DEC-033.

    A model that ranks `RUN_OPEN` above `PARAGRAPH_CLOSE` never closes the
    paragraph at all and emits `RUN_OPEN, TEXT_BEGIN, TEXT_END, RUN_CLOSE`
    forever inside a single one. Nothing about empty PARAGRAPHS is
    involved, so no bound on them can reach it: this is a chain of empty
    RUNS one level down, which the page-projection layer does not bound
    (design R3/R4 only cap the visually-empty PARAGRAPH run). DEC-016's
    canonicalisation is the eventual cure.
    """
    with pytest.raises(DecodeMaxStepsExceeded):
        _decode(
            ranked=[
                "PARAGRAPH_OPEN",
                "RUN_OPEN",
                "TEXT_BEGIN",
                "TEXT_END",
                "RUN_CLOSE",
                "PARAGRAPH_CLOSE",
                *_EXITS,
            ],
            max_steps=6000,
        )


# ---------------------------------------------------------------------------
# The bound is part of the contract
# ---------------------------------------------------------------------------


def test_policy_versions_are_pinned_to_their_recorded_values():
    """`test_identity_producers` builds the descriptor and compares it
    against these very constants, so bumping one there moves nothing and
    fails nothing. Literals are the only form that catches an edit."""
    assert (
        cg.COMPOSITE_GRAMMAR_SCHEMA_VERSION,
        cg.MODE_TRANSITION_POLICY_VERSION,
        cg.BYTE_FRAME_POLICY_VERSION,
        cg.EMPTY_PARAGRAPH_POLICY_VERSION,
    ) == ("1.2.0", "1.0.0", "1.0.0", "2.0.0")


def test_descriptor_carries_the_bound_and_a_changed_bound_moves_the_hash():
    """A stream legal before and illegal after must not pass under the same
    `composite_grammar_hash`, so the bound's VALUE travels in the descriptor."""
    document = {
        "composite_grammar_schema_version": "1.2.0",
        "base_structural_controller_hash": "sha256:" + "11" * 32,
        "structural_token_map_hash": "sha256:" + "22" * 32,
        "composite_vocabulary_hash": "sha256:" + "33" * 32,
        "capability_profile_hash": "sha256:" + "44" * 32,
        "mode_transition_policy_version": "1.0.0",
        "byte_frame_policy_version": "1.0.0",
        "empty_paragraph_policy_version": "2.0.0",
        "max_consecutive_empty_paragraphs": 4,
        "max_consecutive_tabs": 3,
        "budget_policy_hash": "sha256:" + "55" * 32,
    }
    raised = {**document, "max_consecutive_empty_paragraphs": 5}
    assert cg.composite_grammar_hash(raised) != cg.composite_grammar_hash(document)


def test_descriptor_without_the_bound_is_refused():
    """The pre-DEC-016 envelope no longer validates: a descriptor that does
    not name a bound cannot stand for a controller that applies one."""
    document = {
        "composite_grammar_schema_version": "1.0.0",
        "base_structural_controller_hash": "sha256:" + "11" * 32,
        "structural_token_map_hash": "sha256:" + "22" * 32,
        "composite_vocabulary_hash": "sha256:" + "33" * 32,
        "capability_profile_hash": "sha256:" + "44" * 32,
        "mode_transition_policy_version": "1.0.0",
        "byte_frame_policy_version": "1.0.0",
        "budget_policy_hash": "sha256:" + "55" * 32,
    }
    with pytest.raises(cg.CompositeGrammarViolation):
        cg.validate_composite_grammar(document)


# ---------------------------------------------------------------------------
# Profile scoping (RFC003-ERRATA-002 / RFC004-ERRATA-002): every profile
# other than STANDALONE_V1_PROFILE_ID must keep reproducing v12 targets --
# DEC-016 C's original 53/shape-A-only bound, untouched by DEC-033.
# ---------------------------------------------------------------------------


def test_legacy_profile_accepts_fifty_three_consecutive_empty_paragraphs():
    """Mutant target: dropping the profile condition (applying the DEC-033
    bound of 4 everywhere) would refuse this legal, unchanged v12 stream."""
    final = cg.replay(
        _legacy_controller(),
        LEGACY_CAPABILITY_PROFILE_ID,
        _document(_empty_paragraphs(53)),
    )
    assert final.mode == "terminated"


def test_legacy_profile_refuses_the_fifty_fourth():
    """The legacy bound is still enforced -- just at its original value."""
    with pytest.raises(cg.CompositeGrammarViolation, match="PARAGRAPH_OPEN"):
        cg.replay(
            _legacy_controller(),
            LEGACY_CAPABILITY_PROFILE_ID,
            _document(_empty_paragraphs(54)),
        )


def test_legacy_profile_shape_b_still_escapes_the_bound():
    """DEC-016 C's original escape three is unchanged under a legacy
    profile: a shape-B run of 53 never trips the bound at all, because
    `RUN_OPEN` still resets the run (the pre-DEC-033 fallthrough)."""
    final = cg.replay(
        _legacy_controller(),
        LEGACY_CAPABILITY_PROFILE_ID,
        _document(_shape_b_paragraphs(53)),
    )
    assert final.mode == "terminated"


def test_legacy_profile_descriptor_has_no_tab_bound_and_the_legacy_empty_bound():
    """The descriptor records the bounds actually in effect (design R3
    follow-up): a legacy-profile descriptor carries 53 empty paragraphs and
    no `max_consecutive_tabs` field at all."""
    controller = _legacy_controller()
    profile = cp.TYPED_WIDENED_V1_CAPABILITY_PROFILE
    document = cg.build_composite_grammar_descriptor(
        controller=controller,
        profile=profile,
        runtime_limits_policy=_runtime_limits_policy(),
    )
    assert document["max_consecutive_empty_paragraphs"] == 53
    assert "max_consecutive_tabs" not in document


def test_standalone_profile_descriptor_has_both_dec033_bounds():
    controller = _controller()
    profile = cp.STANDALONE_V1_CAPABILITY_PROFILE
    document = cg.build_composite_grammar_descriptor(
        controller=controller,
        profile=profile,
        runtime_limits_policy=_runtime_limits_policy(),
    )
    assert document["max_consecutive_empty_paragraphs"] == 4
    assert document["max_consecutive_tabs"] == 3


# ---------------------------------------------------------------------------
# Old-profile `composite_grammar_hash` is byte-identical to pre-DEC-033
# (T8 follow-up 3): every profile below is a `PYTHONPATH`-scoped `git show
# 9ffdd34` (the parent of 7613bca, the commit before DEC-033's grammar
# bounds landed) run of the same `_make_vocabulary()`/`_runtime_limits_
# policy()` shape through `build_composite_grammar_descriptor` and
# `composite_grammar_hash`. Mutant target: emitting the DEC-033 (1.2.0)
# shape for an old profile changes these literals and must fail here.
# ---------------------------------------------------------------------------

#: `profile_id -> composite_grammar_hash` at commit 9ffdd34, one per
#: non-standalone profile in `capability_profile.KNOWN_CAPABILITY_PROFILES`.
_PRE_DEC033_HASHES = {
    cp.PRIMARY_S1_PROFILE_ID: (
        "sha256:adaacf5a5283390c128d308da10b4637fcc18856b12eb93f2acf016209842444"
    ),
    "dense-v0-widened-v1": (
        "sha256:217cb99904c1ac33527006c3a8500905c854780100669dcd03b900c53d4f6bdc"
    ),
    "s1-typed-frozen-v1": "sha256:f67c2acce18f2137944df23b10d2985dfcbbe53242ad761a68b17440ccacc77f",
    cp.TYPED_WIDENED_V1_PROFILE_ID: (
        "sha256:f6bb506cb4f69e56ee57b4fba7d74cabdbc93f1a969e761a231882ccbfd029ff"
    ),
}


@pytest.mark.parametrize(
    "profile",
    [
        cp.PRIMARY_S1_CAPABILITY_PROFILE,
        cp.WIDENED_V1_CAPABILITY_PROFILE,
        cp.TYPED_FROZEN_V1_CAPABILITY_PROFILE,
        cp.TYPED_WIDENED_V1_CAPABILITY_PROFILE,
    ],
    ids=lambda profile: profile.profile_id,
)
def test_old_profile_composite_grammar_hash_matches_pre_dec033(profile):
    controller = _controller(
        capability_profile_id=profile.profile_id,
        capability_excluded_local_ids=profile.excluded_structural_local_ids,
    )
    document = cg.build_composite_grammar_descriptor(
        controller=controller,
        profile=profile,
        runtime_limits_policy=_runtime_limits_policy(),
    )
    assert cg.composite_grammar_hash(document) == _PRE_DEC033_HASHES[profile.profile_id]
