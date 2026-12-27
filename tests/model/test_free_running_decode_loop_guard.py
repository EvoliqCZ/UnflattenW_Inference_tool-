"""DEC-031 task 2: `LoopGuardV1` unit tests plus two integration tests over
`decode_free_running` (`docs/decisions/DEC-031-strop-proti-zacykleniu.md`,
`docs/plans/spec-s2-gate-approx-text-plan.md` task 2).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import composite_grammar as cg  # noqa: E402
from unflatten.model import composite_vocab as cv  # noqa: E402
from unflatten.model import events_vocab as ev  # noqa: E402
from unflatten.model.capability_profile import STANDALONE_V1_PROFILE_ID  # noqa: E402
from unflatten.model.free_running_decode import (  # noqa: E402
    _LEGACY_MAX_CONSECUTIVE_EMPTY_PARAGRAPH,
    _LEGACY_MAX_CONSECUTIVE_TAB,
    MAX_CONSECUTIVE_EMPTY_PARAGRAPH,
    MAX_CONSECUTIVE_EMPTY_ROW,
    MAX_CONSECUTIVE_TAB,
    MAX_STRUCTURAL_WITHOUT_TEXT,
    DecodeConfig,
    DecodeMaxStepsExceeded,
    LoopGuardV1,
    decode_free_running,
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


def _pack(name: str, vocabulary: cv.CompositeVocabulary) -> int:
    return vocabulary.pack(cv.StructuralRef(local_id=ev.TOKEN_IDS[name]))


# ---------------------------------------------------------------------------
# Unit tests: LoopGuardV1 on synthetic token streams (no model, no controller)
# ---------------------------------------------------------------------------


def test_tab_below_cap_leaves_legal_ids_untouched() -> None:
    vocabulary = _make_vocabulary()
    guard = LoopGuardV1(max_consecutive_tab=3)
    legal_ids = [_pack("TAB", vocabulary), _pack("SECTION_CLOSE", vocabulary)]
    guard.observe("TAB")
    guard.observe("TAB")

    ids, event = guard.filter(legal_ids, vocabulary=vocabulary, mode="structure")

    assert sorted(ids) == sorted(legal_ids)
    assert event is None
    assert guard.counters["ban_tab"] == 0


def test_tab_run_hits_cap_bans_tab() -> None:
    vocabulary = _make_vocabulary()
    guard = LoopGuardV1(max_consecutive_tab=3)
    legal_ids = [_pack("TAB", vocabulary), _pack("SECTION_CLOSE", vocabulary)]
    for _ in range(3):
        guard.observe("TAB")

    ids, event = guard.filter(legal_ids, vocabulary=vocabulary, mode="structure")

    assert _pack("TAB", vocabulary) not in ids
    assert _pack("SECTION_CLOSE", vocabulary) in ids
    assert event == "ban_tab"
    assert guard.counters["ban_tab"] == 1


def test_empty_paragraph_cap_bans_paragraph_open_after_the_capping_close() -> None:
    """Chosen variant (plan task 2 "choose ONE"): once the empty-paragraph
    run hits the cap and the last accepted token was that run's
    `PARAGRAPH_CLOSE`, `PARAGRAPH_OPEN` -- the token that would start the
    next repetition -- is banned. See `LoopGuardV1`'s own docstring for why
    this variant over the plan's stated alternative."""
    vocabulary = _make_vocabulary()
    guard = LoopGuardV1(max_consecutive_empty_paragraph=2)
    for _ in range(2):
        guard.observe("PARAGRAPH_OPEN")
        guard.observe("PARAGRAPH_CLOSE")

    legal_ids = [_pack("PARAGRAPH_OPEN", vocabulary), _pack("RUN_OPEN", vocabulary)]
    ids, event = guard.filter(legal_ids, vocabulary=vocabulary, mode="structure")

    assert _pack("PARAGRAPH_OPEN", vocabulary) not in ids
    assert _pack("RUN_OPEN", vocabulary) in ids
    assert event == "ban_empty_paragraph"
    assert guard.counters["ban_empty_paragraph"] == 1


def test_empty_paragraph_below_cap_does_not_ban() -> None:
    vocabulary = _make_vocabulary()
    guard = LoopGuardV1(max_consecutive_empty_paragraph=2)
    guard.observe("PARAGRAPH_OPEN")
    guard.observe("PARAGRAPH_CLOSE")

    legal_ids = [_pack("PARAGRAPH_OPEN", vocabulary), _pack("RUN_OPEN", vocabulary)]
    ids, event = guard.filter(legal_ids, vocabulary=vocabulary, mode="structure")

    assert _pack("PARAGRAPH_OPEN", vocabulary) in ids
    assert event is None


def test_a_non_empty_paragraph_resets_the_empty_paragraph_run() -> None:
    vocabulary = _make_vocabulary()
    guard = LoopGuardV1(max_consecutive_empty_paragraph=2)
    guard.observe("PARAGRAPH_OPEN")
    guard.observe("PARAGRAPH_CLOSE")  # 1 empty pair
    guard.observe("PARAGRAPH_OPEN")
    guard.observe("TEXT_BEGIN")  # content before the close -- not empty
    guard.observe("TEXT_END")
    guard.observe("PARAGRAPH_CLOSE")  # run resets to 0 here
    guard.observe("PARAGRAPH_OPEN")
    guard.observe("PARAGRAPH_CLOSE")  # 1 empty pair again, not 2

    legal_ids = [_pack("PARAGRAPH_OPEN", vocabulary), _pack("RUN_OPEN", vocabulary)]
    ids, event = guard.filter(legal_ids, vocabulary=vocabulary, mode="structure")

    assert _pack("PARAGRAPH_OPEN", vocabulary) in ids
    assert event is None


_EMPTY_ROW_PATTERN = (
    "ROW_OPEN",
    "CELL_OPEN",
    "PARAGRAPH_OPEN",
    "PARAGRAPH_CLOSE",
    "CELL_CLOSE",
    "ROW_CLOSE",
)


def _observe_empty_row(guard: LoopGuardV1) -> None:
    for name in _EMPTY_ROW_PATTERN:
        guard.observe(name)


def test_empty_row_cap_bans_row_open_after_the_capping_close() -> None:
    vocabulary = _make_vocabulary()
    guard = LoopGuardV1(max_consecutive_empty_row=2)
    _observe_empty_row(guard)
    _observe_empty_row(guard)

    legal_ids = [_pack("ROW_OPEN", vocabulary), _pack("TABLE_CLOSE", vocabulary)]
    ids, event = guard.filter(legal_ids, vocabulary=vocabulary, mode="structure")

    assert _pack("ROW_OPEN", vocabulary) not in ids
    assert _pack("TABLE_CLOSE", vocabulary) in ids
    assert event == "ban_empty_row"
    assert guard.counters["ban_empty_row"] == 1


def test_a_non_empty_row_resets_the_empty_row_run() -> None:
    vocabulary = _make_vocabulary()
    guard = LoopGuardV1(max_consecutive_empty_row=2)
    _observe_empty_row(guard)  # 1 empty row
    for name in (
        "ROW_OPEN",
        "CELL_OPEN",
        "PARAGRAPH_OPEN",
        "TEXT_BEGIN",
        "TEXT_END",
        "PARAGRAPH_CLOSE",
        "CELL_CLOSE",
        "ROW_CLOSE",
    ):
        guard.observe(name)  # a non-empty row -- resets the run to 0

    legal_ids = [_pack("ROW_OPEN", vocabulary), _pack("TABLE_CLOSE", vocabulary)]
    ids, event = guard.filter(legal_ids, vocabulary=vocabulary, mode="structure")

    assert _pack("ROW_OPEN", vocabulary) in ids
    assert event is None


def test_closeout_after_structural_without_text_cap_restricts_to_closing_and_end() -> None:
    vocabulary = _make_vocabulary()
    guard = LoopGuardV1(max_structural_without_text=3)
    for _ in range(3):
        guard.observe("SECTION_OPEN")

    legal_ids = [
        _pack("SECTION_OPEN", vocabulary),
        _pack("SECTION_CLOSE", vocabulary),
        _pack("END_FRAGMENT", vocabulary),
        _pack("END_DOCUMENT", vocabulary),
    ]
    ids, event = guard.filter(legal_ids, vocabulary=vocabulary, mode="structure")

    assert sorted(ids) == sorted(
        [
            _pack("SECTION_CLOSE", vocabulary),
            _pack("END_FRAGMENT", vocabulary),
            _pack("END_DOCUMENT", vocabulary),
        ]
    )
    assert event == "closeout"
    assert guard.counters["closeout"] == 1


def test_text_begin_resets_structural_without_text_and_avoids_closeout() -> None:
    vocabulary = _make_vocabulary()
    guard = LoopGuardV1(max_structural_without_text=3)
    for _ in range(3):
        guard.observe("SECTION_OPEN")
    guard.observe("TEXT_BEGIN")

    legal_ids = [_pack("SECTION_OPEN", vocabulary), _pack("SECTION_CLOSE", vocabulary)]
    ids, event = guard.filter(legal_ids, vocabulary=vocabulary, mode="structure")

    assert _pack("SECTION_OPEN", vocabulary) in ids
    assert event is None


def test_never_empty_fallback_keeps_the_original_set_and_records_noop() -> None:
    """DEC-031 point 3: a filter that would leave nothing keeps the
    grammar's own set instead, and the miss is still recorded."""
    vocabulary = _make_vocabulary()
    guard = LoopGuardV1(max_consecutive_tab=1)
    guard.observe("TAB")

    legal_ids = [_pack("TAB", vocabulary)]  # TAB is the ONLY legal token
    ids, event = guard.filter(legal_ids, vocabulary=vocabulary, mode="structure")

    assert ids == legal_ids
    assert event == "noop"
    assert guard.counters["noop"] == 1
    assert guard.counters["ban_tab"] == 0


def test_counters_accumulate_across_multiple_filter_calls() -> None:
    vocabulary = _make_vocabulary()
    guard = LoopGuardV1(max_consecutive_tab=2)
    tab_id = _pack("TAB", vocabulary)
    close_id = _pack("SECTION_CLOSE", vocabulary)
    guard.observe("TAB")
    guard.observe("TAB")

    ids1, event1 = guard.filter([tab_id, close_id], vocabulary=vocabulary, mode="structure")
    guard.observe("SECTION_CLOSE")  # the model picks the non-TAB alternative
    ids2, event2 = guard.filter([tab_id, close_id], vocabulary=vocabulary, mode="structure")

    assert tab_id not in ids1 and event1 == "ban_tab"
    assert tab_id in ids2 and event2 is None  # run reset by the CLOSE
    assert guard.counters == {
        "ban_tab": 1,
        "ban_empty_paragraph": 0,
        "ban_empty_row": 0,
        "closeout": 0,
        "noop": 0,
    }


# ---------------------------------------------------------------------------
# text-mode cost + noop inflation
# ---------------------------------------------------------------------------


def test_text_mode_call_with_closeout_active_leaves_ids_unchanged_and_touches_no_counter() -> None:
    """Once close-out is triggered, a text-mode step must not be treated as
    a failed filter (it used to record `noop` every such step, making the
    counter meaningless) -- `mode != "structure"` is a pure pass-through,
    no counter moves at all."""
    vocabulary = _make_vocabulary()
    guard = LoopGuardV1(max_structural_without_text=1)
    guard.observe("SECTION_OPEN")  # trips close-out (run == 1 >= cap)

    text_ids = [1, 2, 3, 4, 5]  # stand-in for a ~148k text allowlist
    ids, event = guard.filter(text_ids, vocabulary=vocabulary, mode="text")

    assert ids == text_ids
    assert event is None
    assert guard.counters == {
        "ban_tab": 0,
        "ban_empty_paragraph": 0,
        "ban_empty_row": 0,
        "closeout": 0,
        "noop": 0,
    }


def test_structural_names_is_not_called_when_nothing_is_pending(monkeypatch) -> None:
    """No level-1 ban pending and close-out not yet triggered: `filter`
    must return before ever unpacking `legal_ids` via `_structural_names`
    -- the ~148k-entry text allowlist cost the module docstring measures
    at 22.6% of a decode must not be paid on an inert step."""
    import unflatten.model.free_running_decode as frd

    vocabulary = _make_vocabulary()
    guard = LoopGuardV1(max_consecutive_tab=3, max_structural_without_text=1000)
    legal_ids = [_pack("TAB", vocabulary), _pack("SECTION_CLOSE", vocabulary)]

    called = []
    monkeypatch.setattr(
        frd,
        "_structural_names",
        lambda *a, **k: called.append(1) or {},
    )

    ids, event = guard.filter(legal_ids, vocabulary=vocabulary, mode="structure")

    assert called == []
    assert ids == legal_ids
    assert event is None


# ---------------------------------------------------------------------------
# Integration: decode_free_running with a stub model that always prefers TAB
# ---------------------------------------------------------------------------


def _controller(
    vocabulary: cv.CompositeVocabulary, *, capability_profile_id: str = CAPABILITY_PROFILE_ID
) -> cg.CompositeGrammarController:
    return cg.CompositeGrammarController(
        vocabulary=vocabulary,
        capability_profile_id=capability_profile_id,
        structural_profile=STRUCTURAL_PROFILE,
    )


class _TabLovingModel:
    """Opens a minimal document (`DOCUMENT_OPEN, SECTION_OPEN,
    PARAGRAPH_OPEN`), then scores `TAB` far above every other legal token
    forever -- `TAB` stays legal after a paragraph is open (measured: the
    structural pushdown grammar, unlike its own `MAX_CONSECUTIVE_EMPTY_
    PARAGRAPHS` bound, places no cap on repeated `TAB` at all), so nothing
    but `LoopGuardV1` can ever stop this stream."""

    def __init__(
        self, *, ranges: cv.PackedRanges, visual_tokens: int, script: list[int], tab_id: int
    ):
        self.ranges = ranges
        self.visual_tokens = visual_tokens
        self._script = script
        self._tab_id = tab_id
        self._next_step: int | None = None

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
        logits = torch.zeros(1, self.ranges.total_count)
        if self._next_step < len(self._script):
            logits[0, self._script[self._next_step]] = 100.0
        else:
            logits[0, self._tab_id] = 100.0
        return logits


def _tab_loving_setup(*, capability_profile_id: str = CAPABILITY_PROFILE_ID):
    vocabulary = _make_vocabulary()
    controller = _controller(vocabulary, capability_profile_id=capability_profile_id)
    script = [
        _pack("DOCUMENT_OPEN", vocabulary),
        _pack("SECTION_OPEN", vocabulary),
        _pack("PARAGRAPH_OPEN", vocabulary),
    ]
    tab_id = _pack("TAB", vocabulary)
    model = _TabLovingModel(ranges=vocabulary.ranges, visual_tokens=1, script=script, tab_id=tab_id)
    return vocabulary, controller, model


def test_tab_loop_without_guard_raises_max_steps_exceeded():
    vocabulary, controller, model = _tab_loving_setup()
    config = DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=20)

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
    assert len(excinfo.value.accepted_tokens) == 20
    assert excinfo.value.loop_guard_counters is None


def test_tab_loop_with_guard_v1_terminates():
    """The stub is deterministic and greedy: the ONLY thing that changes
    between this test and the one above is `config.loop_guard` plus a
    small `loop_guard_factory` cap (plan task 2: the caps are overridable
    only here, never via the CLI/`DecodeConfig`)."""
    vocabulary, controller, model = _tab_loving_setup()
    config = DecodeConfig(
        capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=20, loop_guard="v1"
    )

    raw = decode_free_running(
        model=model,
        controller=controller,
        vocabulary=vocabulary,
        visual_features=torch.zeros(1, 1, 1),
        image_grid_thw=torch.tensor([[1, 1, 1]]),
        image_token_id=0,
        config=config,
        loop_guard_factory=lambda: LoopGuardV1(
            max_consecutive_tab=3,
            max_consecutive_empty_paragraph=3,
            max_consecutive_empty_row=3,
            max_structural_without_text=10,
        ),
    )

    assert raw.terminated is True
    assert len(raw.issues) == 1
    assert raw.issues[0]["kind"] == "loop_guard_v1"
    assert raw.issues[0]["counters"]["ban_tab"] >= 1


def test_legacy_profile_default_factory_uses_pre_dec033_tab_cap():
    """`should_fix`: without an explicit `loop_guard_factory`, a profile
    OTHER than `STANDALONE_V1_PROFILE_ID` must keep the pre-DEC-033 TAB cap
    (202), not the DEC-033-widened one (3) -- the profile's own gold data
    allows up to 202 consecutive `TAB`. `max_steps=20` is far short of 202,
    so the guard cannot have tripped yet; a run under the widened cap would
    have terminated well before step 20 (as `test_tab_loop_with_guard_v1_
    terminates` shows with an explicit cap of 3)."""
    vocabulary, controller, model = _tab_loving_setup(capability_profile_id=CAPABILITY_PROFILE_ID)
    config = DecodeConfig(
        capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=20, loop_guard="v1"
    )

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

    assert len(excinfo.value.accepted_tokens) == 20
    assert excinfo.value.loop_guard_counters["ban_tab"] == 0


def test_standalone_profile_default_factory_uses_dec033_widened_tab_cap():
    """The mirror of the test above, under `STANDALONE_V1_PROFILE_ID`: the
    default factory must use the DEC-033 widened cap (3), so the guard has
    already banned `TAB` at least once within `max_steps=20` -- the stub
    keeps preferring `TAB` and the grammar legally offers `FIELD` as the
    fallback (`FIELD` resets the TAB run, so this particular script never
    reaches `MAX_STRUCTURAL_WITHOUT_TEXT`'s close-out within 20 steps
    either; only the counter distinguishes the two profiles here)."""
    vocabulary, controller, model = _tab_loving_setup(
        capability_profile_id=STANDALONE_V1_PROFILE_ID
    )
    config = DecodeConfig(
        capability_profile_id=STANDALONE_V1_PROFILE_ID, max_steps=20, loop_guard="v1"
    )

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

    assert excinfo.value.loop_guard_counters["ban_tab"] >= 1


def test_loop_guard_none_is_byte_identical_to_omitting_the_field():
    """`loop_guard=None` (the explicit default) must not perturb decode at
    all: same accepted tokens as a config that never mentions the field."""
    vocabulary = _make_vocabulary()
    controller = _controller(vocabulary)
    script = [
        _pack("DOCUMENT_OPEN", vocabulary),
        _pack("SECTION_OPEN", vocabulary),
        _pack("SECTION_CLOSE", vocabulary),
        _pack("DOCUMENT_CLOSE", vocabulary),
        _pack("END_DOCUMENT", vocabulary),
    ]

    def _run(config: DecodeConfig) -> tuple[int, ...]:
        model = _TabLovingModel(
            ranges=vocabulary.ranges, visual_tokens=1, script=script, tab_id=script[-1]
        )
        raw = decode_free_running(
            model=model,
            controller=controller,
            vocabulary=vocabulary,
            visual_features=torch.zeros(1, 1, 1),
            image_grid_thw=torch.tensor([[1, 1, 1]]),
            image_token_id=0,
            config=config,
        )
        return raw.accepted_tokens

    default_config = DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10)
    explicit_none_config = DecodeConfig(
        capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10, loop_guard=None
    )

    assert _run(default_config) == _run(explicit_none_config) == tuple(script)


def test_decode_config_rejects_an_unknown_loop_guard_value():
    with pytest.raises(ValueError, match="loop_guard"):
        DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, loop_guard="v2")


def test_loop_guard_caps_pin_dec033_r3_values() -> None:
    """DEC-033 design R3/R9: under `STANDALONE_V1_PROFILE_ID`, TAB and
    empty-paragraph caps are the post-projection data maximum (3). Every
    other profile keeps DEC-031's original pre-projection maxima (202/53).
    """
    assert MAX_CONSECUTIVE_TAB == 3
    assert MAX_CONSECUTIVE_EMPTY_PARAGRAPH == 3
    assert MAX_CONSECUTIVE_EMPTY_ROW == 75
    assert MAX_STRUCTURAL_WITHOUT_TEXT == 2881
    assert _LEGACY_MAX_CONSECUTIVE_TAB == 202
    assert _LEGACY_MAX_CONSECUTIVE_EMPTY_PARAGRAPH == 53
