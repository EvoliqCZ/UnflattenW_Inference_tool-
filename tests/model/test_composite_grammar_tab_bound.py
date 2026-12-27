"""DEC-033 / design R3: the bound on consecutive `TAB` tokens.

Scoped to `STANDALONE_V1_PROFILE_ID` ("s2-standalone-page-v1") exactly like
the empty-paragraph bound (RFC003-ERRATA-002 / RFC004-ERRATA-002; see
`test_composite_grammar_empty_paragraph_bound.py`'s module docstring):
every other profile has no TAB bound at all, its pre-DEC-033 behaviour.

Unlike the empty-paragraph bound, `TAB` is a leaf whose value is fully
known at emission, so the grammar refuses the 4th consecutive `TAB`
directly rather than deferring the refusal to the next `PARAGRAPH_OPEN`
(cap+1 semantics do not apply here): the page-projection layer guarantees
`max_tab_run_after <= 3` under the standalone profile, so
`MAX_CONSECUTIVE_TABS = 3` sits at that ceiling.

Every threshold below is written as a LITERAL and never derived from
`cg.MAX_CONSECUTIVE_TABS`: a test that reads the constant it is checking
moves with any mutation of that constant and kills nothing.
"""

from __future__ import annotations

import pytest

from unflatten.model import capability_profile as cp
from unflatten.model import composite_grammar as cg
from unflatten.model import composite_vocab as cv
from unflatten.model import events_vocab as ev
from unflatten.model import runtime_limits as rl
from unflatten.model.capability_profile import (
    STANDALONE_V1_PROFILE_ID,
    TYPED_WIDENED_V1_PROFILE_ID,
)

#: The profile the TAB bound applies under.
CAPABILITY_PROFILE_ID = STANDALONE_V1_PROFILE_ID
#: A representative pre-DEC-033 profile: no TAB bound at all.
LEGACY_CAPABILITY_PROFILE_ID = TYPED_WIDENED_V1_PROFILE_ID
STRUCTURAL_PROFILE = "word-visual-v1.1"


def _make_vocabulary() -> cv.CompositeVocabulary:
    allowlist_payload = cv.build_qwen_text_allowlist(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32,
        native_vocab_size=8,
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
    values = dict.fromkeys(rl.LIMIT_FIELDS, 1)
    values["text_encoding_budget_ops"] = 10_000
    return rl.build_runtime_limits_policy(policy_version="1.0.0", limits=values)


def _structural(name: str) -> cv.StructuralRef:
    return cv.StructuralRef(local_id=ev.TOKEN_IDS[name])


def _tabs(count: int) -> list[cv.TokenRef]:
    return [_structural("TAB") for _ in range(count)]


def _document(body: list[cv.TokenRef]) -> list[cv.TokenRef]:
    """`TAB` is a paragraph-level leaf (sibling of `RUN_OPEN`, structural
    grammar `test_paragraph_allows_inline_only`), not a run-internal token,
    so the run of TABs sits directly inside the paragraph."""
    return [
        _structural("DOCUMENT_OPEN"),
        _structural("SECTION_OPEN"),
        _structural("PARAGRAPH_OPEN"),
        *body,
        _structural("PARAGRAPH_CLOSE"),
        _structural("SECTION_CLOSE"),
        _structural("DOCUMENT_CLOSE"),
        _structural("END_DOCUMENT"),
    ]


def test_three_consecutive_tabs_accepted():
    """Kills a bound lowered by one (3 -> 2)."""
    final = cg.replay(_controller(), CAPABILITY_PROFILE_ID, _document(_tabs(3)))
    assert final.mode == "terminated"


def test_fourth_consecutive_tab_refused():
    """Mutant target: removing the TAB bound from `_structural_domain`
    would let a 4th `TAB` pass."""
    with pytest.raises(cg.CompositeGrammarViolation, match="TAB"):
        cg.replay(_controller(), CAPABILITY_PROFILE_ID, _document(_tabs(4)))


def test_non_tab_token_resets_the_run():
    """A `LINE_BREAK` between TABs resets the count, so 3 + 1 + 3 is legal
    even though the bound is 3."""
    body = [*_tabs(3), _structural("LINE_BREAK"), *_tabs(3)]
    final = cg.replay(_controller(), CAPABILITY_PROFILE_ID, _document(body))
    assert final.mode == "terminated"


def test_allowed_domain_drops_tab_at_the_bound():
    """`allowed()` and `step()` must agree: the domain the decoder reads is
    the same one the controller enforces."""
    controller = _controller()
    state = controller.fresh(CAPABILITY_PROFILE_ID)
    for token in [
        _structural("DOCUMENT_OPEN"),
        _structural("SECTION_OPEN"),
        _structural("PARAGRAPH_OPEN"),
    ]:
        state = controller.step(state, token)

    tab_id = ev.TOKEN_IDS["TAB"]
    at_2 = state
    for token in _tabs(2):
        at_2 = controller.step(at_2, token)
    assert tab_id in controller.allowed(at_2).structural_local_ids

    at_3 = at_2
    for token in _tabs(1):
        at_3 = controller.step(at_3, token)
    assert tab_id not in controller.allowed(at_3).structural_local_ids
    assert ev.TOKEN_IDS["PARAGRAPH_CLOSE"] in controller.allowed(at_3).structural_local_ids


def test_descriptor_carries_the_tab_bound_and_a_changed_bound_moves_the_hash():
    """The bound's VALUE travels in the descriptor, so raising it changes
    `composite_grammar_hash` even though every other field is unchanged."""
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
    raised = {**document, "max_consecutive_tabs": 4}
    assert cg.composite_grammar_hash(raised) != cg.composite_grammar_hash(document)


def test_max_consecutive_tabs_constant_is_three():
    """Pins the value R3 fixes; a change here must be a deliberate re-run
    of the projection measurement, not an incidental edit."""
    assert cg.MAX_CONSECUTIVE_TABS == 3


# ---------------------------------------------------------------------------
# Profile scoping (RFC003-ERRATA-002 / RFC004-ERRATA-002): every profile
# other than STANDALONE_V1_PROFILE_ID has no TAB bound at all.
# ---------------------------------------------------------------------------


def test_legacy_profile_accepts_five_consecutive_tabs():
    """Mutant target: dropping the profile condition (applying the TAB
    bound everywhere) would refuse this stream, which the pre-DEC-033
    grammar always accepted -- `TAB` was never bounded before DEC-033."""
    final = cg.replay(_legacy_controller(), LEGACY_CAPABILITY_PROFILE_ID, _document(_tabs(5)))
    assert final.mode == "terminated"


def test_legacy_profile_allowed_domain_never_drops_tab():
    controller = _legacy_controller()
    state = controller.fresh(LEGACY_CAPABILITY_PROFILE_ID)
    for token in [
        _structural("DOCUMENT_OPEN"),
        _structural("SECTION_OPEN"),
        _structural("PARAGRAPH_OPEN"),
        *_tabs(5),
    ]:
        state = controller.step(state, token)
    assert ev.TOKEN_IDS["TAB"] in controller.allowed(state).structural_local_ids


def test_legacy_profile_descriptor_has_no_tab_bound_field():
    """The descriptor records the bounds actually in effect: a
    legacy-profile descriptor never carries `max_consecutive_tabs`, and the
    field being optional in the schema (rather than a sentinel value) is
    what makes that representable."""
    document = cg.build_composite_grammar_descriptor(
        controller=_legacy_controller(),
        profile=cp.TYPED_WIDENED_V1_CAPABILITY_PROFILE,
        runtime_limits_policy=_runtime_limits_policy(),
    )
    assert "max_consecutive_tabs" not in document
    cg.validate_composite_grammar(document)  # optional field, still valid


def test_standalone_profile_descriptor_has_the_tab_bound_field():
    document = cg.build_composite_grammar_descriptor(
        controller=_controller(),
        profile=cp.STANDALONE_V1_CAPABILITY_PROFILE,
        runtime_limits_policy=_runtime_limits_policy(),
    )
    assert document["max_consecutive_tabs"] == 3
