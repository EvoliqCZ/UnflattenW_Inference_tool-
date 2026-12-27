"""DEC-061 (PROPOSED): page-start story pattern, policy file and the
`StoryPatternController` mask (design `docs/plans/spec-page-start-story-head-design.md`
§3). Everything here is CPU and torch-free."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys

import pytest

from unflatten.model import events_vocab as ev
from unflatten.model import page_start_controller as psc
from unflatten.model import page_start_policy as psp
from unflatten.model.capability_profile import (
    STANDALONE_V1_CAPABILITY_PROFILE,
    V15_HYPERLINK_FLAT_CAPABILITY_PROFILE,
    V15_HYPERLINK_FLAT_PROFILE_ID,
)
from unflatten.model.composite_grammar import (
    CompositeGrammarController,
    CompositeGrammarViolation,
)
from unflatten.model.composite_vocab import (
    ByteControlRef,
    ByteValueRef,
    QwenRef,
    StructuralRef,
)
from unflatten.model.loop_guard_v3 import ForceContentController
from unflatten.model.grammar_controller import build_controller_for_profile

from .loop_guard_v2_fixtures import make_vocabulary

V15_GRAMMAR_HASH = "sha256:cd18872b1266ecf9757bc5a8b9471c2b2d6ca368760d22389c0e0765171ee052"
COMMITTED_POLICY_SHA256 = "sha256:025bcc32ee45ed0f4729245d6434cca2c55594d82ae49743f1f4c6b3412150a3"

VOCAB = make_vocabulary()
CONTROLLER = build_controller_for_profile(VOCAB, V15_HYPERLINK_FLAT_CAPABILITY_PROFILE)
PROFILE_ID = V15_HYPERLINK_FLAT_PROFILE_ID
HEADER_OPEN_ID = ev.TOKEN_IDS["HEADER_OPEN"]
FOOTER_OPEN_ID = ev.TOKEN_IDS["FOOTER_OPEN"]

H = psp.StoryPattern(has_header=True, has_footer=False, source="gold_oracle")
F = psp.StoryPattern(has_header=False, has_footer=True, source="gold_oracle")
HF = psp.StoryPattern(has_header=True, has_footer=True, source="gold_oracle")
NONE = psp.StoryPattern(has_header=False, has_footer=False, source="gold_oracle")

HEADER = ("HEADER_OPEN", "PARAGRAPH_OPEN", "PARAGRAPH_CLOSE", "HEADER_CLOSE")
FOOTER = ("FOOTER_OPEN", "PARAGRAPH_OPEN", "PARAGRAPH_CLOSE", "FOOTER_CLOSE")
PARAGRAPH = ("PARAGRAPH_OPEN", "PARAGRAPH_CLOSE")


def ref(name: str) -> StructuralRef:
    return StructuralRef(local_id=ev.TOKEN_IDS[name])


def drive(controller, state, names):
    for name in names:
        state = controller.step(state, ref(name))
    return state


def start(controller, *names):
    state = controller.fresh(PROFILE_ID)
    return drive(controller, state, ("FRAGMENT_BEGIN", "SECTION_OPEN", *names))


def legal(controller, state) -> set[str]:
    by_id = {local_id: name for name, local_id in ev.TOKEN_IDS.items()}
    return {by_id[i] for i in controller.allowed(state).structural_local_ids}


def wrapped(pattern, base=CONTROLLER):
    return psp.StoryPatternController.wrap(base, pattern=pattern)


# -- story_pattern_from_structural_names ----------------------------------------


def test_story_pattern_from_names_header_then_footer_returns_hf():
    names = ["FRAGMENT_BEGIN", "SECTION_OPEN", *HEADER, *FOOTER, *PARAGRAPH, "SECTION_CLOSE"]
    pattern = psp.story_pattern_from_structural_names(names, source="gold_oracle")
    assert (pattern.has_header, pattern.has_footer) == (True, True)
    assert pattern.kinds() == frozenset({"H", "F"})
    assert pattern.confidence is None


def test_story_pattern_from_names_body_first_returns_none():
    names = ["FRAGMENT_BEGIN", "SECTION_OPEN", *PARAGRAPH, *HEADER]
    pattern = psp.story_pattern_from_structural_names(names, source="gold_oracle")
    assert pattern.kinds() == frozenset()


def test_story_pattern_from_names_ignores_second_section():
    names = [
        "FRAGMENT_BEGIN",
        "SECTION_OPEN",
        *PARAGRAPH,
        "SECTION_CLOSE",
        "SECTION_OPEN",
        *HEADER,
        *FOOTER,
    ]
    pattern = psp.story_pattern_from_structural_names(names, source="gold_oracle")
    assert pattern.kinds() == frozenset()


def test_story_pattern_from_names_without_section_returns_none():
    names = ["FRAGMENT_BEGIN", *PARAGRAPH, "END_FRAGMENT"]
    pattern = psp.story_pattern_from_structural_names(names, source="gold_oracle")
    assert pattern.kinds() == frozenset()


def test_story_pattern_from_names_nested_paragraph_in_header_does_not_end_scan():
    # The first measurement went wrong exactly here: PARAGRAPH_OPEN inside the
    # header is not a section-level token, so the footer after it still counts.
    names = ["FRAGMENT_BEGIN", "SECTION_OPEN", *HEADER, *FOOTER, *PARAGRAPH]
    pattern = psp.story_pattern_from_structural_names(names, source="gold_oracle")
    assert pattern.kinds() == frozenset({"H", "F"})


def test_story_pattern_from_names_document_mode_reads_first_section():
    names = ["DOCUMENT_OPEN", "SECTION_OPEN", *FOOTER, *PARAGRAPH]
    pattern = psp.story_pattern_from_structural_names(names, source="x")
    assert pattern.kinds() == frozenset({"F"})
    assert pattern.source == "x"


def test_story_pattern_as_dict_roundtrips_fields():
    pattern = psp.StoryPattern(
        has_header=True, has_footer=False, source="head:sha256:ab", confidence=0.97
    )
    assert pattern.as_dict() == {
        "has_header": True,
        "has_footer": False,
        "source": "head:sha256:ab",
        "confidence": 0.97,
    }


# -- StoryPatternController mask -------------------------------------------------


def test_controller_requires_header_bans_footer_and_body_at_fresh_section():
    controller = wrapped(H)
    state = start(controller)
    assert legal(controller, state) == {"HEADER_OPEN"}
    decision = controller.decision(state)
    assert decision is not None and decision.banned_local_ids
    assert FOOTER_OPEN_ID in decision.banned_local_ids
    assert not decision.fallback_empty


def test_controller_requires_footer_only_keeps_footer_open():
    controller = wrapped(F)
    assert legal(controller, start(controller)) == {"FOOTER_OPEN"}


def test_controller_pattern_none_bans_both_story_opens():
    controller = wrapped(NONE)
    state = start(controller)
    names = legal(controller, state)
    assert not names & {"HEADER_OPEN", "FOOTER_OPEN"}
    assert "PARAGRAPH_OPEN" in names
    assert names == legal(CONTROLLER, start(CONTROLLER)) - {"HEADER_OPEN", "FOOTER_OPEN"}


def test_controller_after_header_with_footer_required_bans_body_keeps_both_opens():
    controller = wrapped(HF)
    state = start(controller, *HEADER)
    assert legal(controller, state) == {"HEADER_OPEN", "FOOTER_OPEN"}
    decision = controller.decision(state)
    assert decision is not None and decision.forced_story_reopen is True


def test_controller_after_header_without_footer_bans_only_footer():
    controller = wrapped(H)
    state = start(controller, *HEADER)
    names = legal(controller, state)
    assert "FOOTER_OPEN" not in names
    assert {"HEADER_OPEN", "PARAGRAPH_OPEN"} <= names
    decision = controller.decision(state)
    assert decision is not None and decision.forced_story_reopen is False


def test_controller_after_footer_open_is_pass_through():
    controller = wrapped(HF)
    state = start(controller, *HEADER, *FOOTER)
    assert legal(controller, state) == legal(CONTROLLER, dataclasses.replace(state))
    decision = controller.decision(state)
    assert decision is not None
    assert not decision.banned_local_ids and not decision.unexpected_state


def test_controller_footer_group_without_footer_pattern_reports_unexpected_state():
    # Unreachable under the mask; reached here by stepping the inner controller.
    controller = wrapped(NONE)
    state = start(controller)
    state = dataclasses.replace(
        state,
        structural_state=drive(CONTROLLER, start(CONTROLLER), FOOTER).structural_state,
    )
    decision = controller.decision(state)
    assert decision is not None and decision.unexpected_state and not decision.banned_local_ids


def test_controller_after_body_start_is_pass_through_for_second_section():
    controller = wrapped(NONE)
    state = start(controller, *PARAGRAPH)
    assert state.page_start_phase == "done"
    state = drive(controller, state, ("SECTION_CLOSE", "SECTION_OPEN"))
    assert controller.decision(state) is None
    names = legal(controller, state)
    assert {"HEADER_OPEN", "FOOTER_OPEN", "PARAGRAPH_OPEN"} <= names


def test_controller_inside_header_does_not_flip_phase():
    controller = wrapped(H)
    state = start(controller, "HEADER_OPEN", "PARAGRAPH_OPEN")
    assert state.page_start_phase == "stories"
    state = drive(controller, state, ("PARAGRAPH_CLOSE", "HEADER_CLOSE"))
    assert state.page_start_phase == "stories"
    state = drive(controller, state, ("PARAGRAPH_OPEN",))
    assert state.page_start_phase == "done"


def test_controller_empty_keep_set_falls_back_and_reports_fallback_empty():
    excluded = dataclasses.replace(
        CONTROLLER, capability_excluded_local_ids=frozenset({HEADER_OPEN_ID})
    )
    controller = wrapped(H, base=excluded)
    state = start(controller)
    decision = controller.decision(state)
    assert decision is not None
    assert decision.fallback_empty is True and not decision.banned_local_ids
    assert controller.allowed(state) == excluded.allowed(
        dataclasses.replace(state, page_start_phase="stories")
    )


def test_controller_step_refuses_masked_token_with_composite_grammar_violation():
    controller = wrapped(H)
    state = start(controller)
    assert ev.TOKEN_IDS["PARAGRAPH_OPEN"] in CONTROLLER.allowed(state).structural_local_ids
    with pytest.raises(CompositeGrammarViolation, match="PARAGRAPH_OPEN"):
        controller.step(state, ref("PARAGRAPH_OPEN"))


def test_controller_step_refuses_plain_state_it_did_not_create():
    controller = wrapped(H)
    plain = CONTROLLER.fresh(PROFILE_ID)
    with pytest.raises(CompositeGrammarViolation, match="PageStartGrammarState"):
        controller.step(plain, ref("FRAGMENT_BEGIN"))


def test_controller_step_returns_page_start_state_through_text_mode():
    # A-1: the subclass survives dataclasses.replace in structure, text and
    # byte mode of the real composite step sequence.
    controller = wrapped(NONE)
    state = start(controller, "PARAGRAPH_OPEN", "RUN_OPEN", "TEXT_BEGIN")
    assert state.mode == "text" and isinstance(state, psp.PageStartGrammarState)
    allowed_native = next(iter(VOCAB.qwen_text_allowlist), None)
    if allowed_native is not None:
        state = controller.step(state, QwenRef(allowed_native))
        assert isinstance(state, psp.PageStartGrammarState)
    state = controller.step(state, ByteControlRef(kind="byte_begin"))
    assert state.mode == "byte" and isinstance(state, psp.PageStartGrammarState)
    state = controller.step(state, ByteValueRef(0x41))
    assert isinstance(state, psp.PageStartGrammarState)
    state = controller.step(state, ByteControlRef(kind="byte_end"))
    state = controller.step(state, ref("TEXT_END"))
    assert state.mode == "structure" and isinstance(state, psp.PageStartGrammarState)
    assert state.page_start_phase == "done"


def test_controller_fresh_returns_stories_phase_and_checks_profile_binding():
    controller = wrapped(H)
    state = controller.fresh(PROFILE_ID)
    assert isinstance(state, psp.PageStartGrammarState)
    assert state.page_start_phase == "stories"
    with pytest.raises(CompositeGrammarViolation):
        controller.fresh("some-other-profile")


def test_controller_composes_over_force_content_controller():
    inner = ForceContentController.wrap(CONTROLLER)
    controller = wrapped(NONE, base=inner)
    state = start(controller, *PARAGRAPH * 4)
    assert "PARAGRAPH_OPEN" in legal(controller, state)
    assert "PARAGRAPH_OPEN" not in legal(CONTROLLER, state)
    # and the story mask is still the story mask under that inner controller
    fresh = start(controller)
    assert not legal(controller, fresh) & {"HEADER_OPEN", "FOOTER_OPEN"}


def test_controller_word_core_profile_never_intervenes():
    core = CompositeGrammarController(
        vocabulary=VOCAB,
        capability_profile_id=STANDALONE_V1_CAPABILITY_PROFILE.profile_id,
        structural_profile="word-core-v0",
    )
    controller = wrapped(H, base=core)
    state = controller.fresh(core.capability_profile_id)
    state = drive(controller, state, ("FRAGMENT_BEGIN", "SECTION_OPEN"))
    assert controller.decision(state) is None
    assert legal(controller, state) == legal(core, dataclasses.replace(state))


# -- the mask is the gold-correct mask (mutant) ----------------------------------


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _BodyBanMutant(psp.StoryPatternController):
    """Bans the body whenever a header was closed and no footer is required."""

    def _keep(self, *, kinds, at_header_group, child_count, ids):
        keep = psp.StoryPatternController._keep(
            self, kinds=kinds, at_header_group=at_header_group, child_count=child_count, ids=ids
        )
        if at_header_group and child_count >= 1 and kinds == frozenset({"H"}):
            return keep & {HEADER_OPEN_ID}
        return keep


GOLD_H_PAGE = ("HEADER_OPEN", "PARAGRAPH_OPEN", "PARAGRAPH_CLOSE", "HEADER_CLOSE", *PARAGRAPH)


def test_mask_accepts_the_gold_stream_of_a_header_only_page():
    controller = wrapped(H)
    stream = ("FRAGMENT_BEGIN", "SECTION_OPEN", *GOLD_H_PAGE)
    drive(controller, controller.fresh(PROFILE_ID), stream)


def test_mask_mutant_that_bans_body_when_footer_absent_changes_a_correct_page():
    base = wrapped(H)
    mutant = _BodyBanMutant(
        vocabulary=base.vocabulary,
        capability_profile_id=base.capability_profile_id,
        structural_profile=base.structural_profile,
        capability_excluded_local_ids=base.capability_excluded_local_ids,
        inner=CONTROLLER,
        pattern=H,
    )
    stream = ("FRAGMENT_BEGIN", "SECTION_OPEN", *GOLD_H_PAGE)
    drive(base, base.fresh(PROFILE_ID), stream)  # the base accepts the gold page
    with pytest.raises(CompositeGrammarViolation):
        drive(mutant, mutant.fresh(PROFILE_ID), stream)


# -- policy -----------------------------------------------------------------------


def policy_obj(**overrides):
    obj = json.loads(psp.POLICY_PATH.read_text())
    obj.update(overrides)
    return obj


def test_page_start_policy_module_imports_without_torch():
    code = (
        "import sys; import unflatten.model.page_start_policy as m; "
        "m.load_page_start_policy(); "
        "assert 'torch' not in sys.modules, sorted(k for k in sys.modules if 'torch' in k)[:5]"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_policy_module_reexports_controller_classes_lazily():
    assert psp.StoryPatternController is psc.StoryPatternController
    assert psp.PageStartGrammarState is psc.PageStartGrammarState
    with pytest.raises(AttributeError, match="no_such_name"):
        psp.no_such_name  # noqa: B018


@pytest.mark.parametrize("field", ["band_fraction_top", "band_fraction_bottom"])
@pytest.mark.parametrize("value", [0, 0.0, -0.1, 1.0, 1.5, "0.1", True])
def test_parse_policy_refuses_band_fraction_outside_unit_interval(field, value):
    with pytest.raises(ValueError, match=field):
        psp.parse_page_start_policy(policy_obj(**{field: value}), origin="t")


@pytest.mark.parametrize("value", [0, 1.01, "0.9", None])
def test_parse_policy_refuses_confidence_threshold_outside_unit_interval(value):
    with pytest.raises(ValueError, match="confidence_threshold"):
        psp.parse_page_start_policy(policy_obj(confidence_threshold=value), origin="t")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", "other/1"),
        ("policy_id", "other"),
        ("semantics", "page-start-story-semantics/2"),
        ("status", "DRAFT"),
    ],
)
def test_parse_policy_refuses_unknown_identity_fields(field, value):
    with pytest.raises(ValueError, match=field):
        psp.parse_page_start_policy(policy_obj(**{field: value}), origin="t")


def test_load_policy_unreadable_path_raises_value_error_naming_path(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(ValueError, match="missing.json"):
        psp.load_page_start_policy(missing)


def test_committed_policy_is_proposed_with_known_sha256():
    committed = json.loads(psp.POLICY_PATH.read_text())
    policy = psp.load_page_start_policy()
    assert policy.status == "PROPOSED"
    assert policy.policy_id == "page-start-story.v0"
    assert committed["decision"] == "DEC-061"
    assert (policy.band_fraction_top, policy.band_fraction_bottom) == (0.12, 0.12)
    assert policy.confidence_threshold == 0.9
    assert policy.sha256 == psp.page_start_policy_sha256(committed)
    assert policy.sha256 == COMMITTED_POLICY_SHA256


def _identity(policy):
    return policy.feature_identity_sha256(
        merge_size=2, visual_input_policy_hash="sha256:" + "aa" * 32, feature_tap="pooler_output"
    )


def test_feature_identity_survives_status_and_threshold_change():
    base = psp.parse_page_start_policy(policy_obj(), origin="t")
    other = psp.parse_page_start_policy(
        policy_obj(status="RATIFIED", confidence_threshold=0.8), origin="t"
    )
    assert base.sha256 != other.sha256
    assert _identity(base) == _identity(other)


def test_feature_identity_changes_with_band_and_visual_inputs():
    base = psp.parse_page_start_policy(policy_obj(), origin="t")
    wider = psp.parse_page_start_policy(policy_obj(band_fraction_top=0.2), origin="t")
    assert _identity(base) != _identity(wider)
    args = {"merge_size": 2, "visual_input_policy_hash": "sha256:" + "aa" * 32}
    assert base.feature_identity_sha256(
        **args, feature_tap="pooler_output"
    ) != base.feature_identity_sha256(**args, feature_tap="deepstack_0")
    assert base.feature_identity_sha256(
        merge_size=2, visual_input_policy_hash="sha256:" + "aa" * 32, feature_tap="t"
    ) != base.feature_identity_sha256(
        merge_size=1, visual_input_policy_hash="sha256:" + "aa" * 32, feature_tap="t"
    )


def test_policy_load_is_lazy_and_memoised(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps(policy_obj()))
    first = psp.load_page_start_policy(path)
    path.write_text("not json")
    assert psp.load_page_start_policy(path) is first
