"""DEC-061 (PROPOSED, default off): wiring the page-start story policy into
`decode_free_running` must not move anything that exists, and must change the
token stream only where the mask says so (design §4.3, §4.4, A-2, A-2b).

The pinned literals are imported from `test_loop_guard_v3_default_unchanged`.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.capability_profile import (  # noqa: E402
    TYPED_WIDENED_V1_PROFILE_ID,
    V15_HYPERLINK_FLAT_PROFILE_ID,
)
from unflatten.model.free_running_decode import (  # noqa: E402
    DecodeConfig,
    DecodeMaxStepsExceeded,
    decode_free_running,
)
from unflatten.model.page_start_policy import StoryPattern  # noqa: E402

from .loop_guard_v2_fixtures import pack  # noqa: E402
from .test_loop_guard_v3_default_unchanged import (
    CONTROLLER,
    EF,
    FB,
    NONE_DECODE_SHA256,
    PC,
    PO,
    SC,
    SO,
    VOCAB,
    _digest,
    _EmptyRowModel,
)

HO, HC, FO, FC = (
    pack(n, VOCAB) for n in ("HEADER_OPEN", "HEADER_CLOSE", "FOOTER_OPEN", "FOOTER_CLOSE")
)
POLICY = "page-start-story.v0"
GOLD_NONE = StoryPattern(False, False, "gold_oracle")
GOLD_H = StoryPattern(True, False, "gold_oracle")
GOLD_HF = StoryPattern(True, True, "gold_oracle")


class _ScriptedModel:
    """Wants a page `FB SO <header> <footer> PO PC SC EF` regardless of what the
    mask allows: each step it ranks the next token of its own plan first, where
    the plan is advanced by what the grammar actually accepted (a token it did
    not want just stays where the plan is), so the test sees exactly what the
    controller forced. `plan` is a list of the tokens the model would emit."""

    def __init__(self, plan: list[int]):
        self.plan = plan
        self.accepted: list[int] = []
        self.cursor = 0

    def encode_prefix(self, batch):
        return None, torch.zeros(1, 1)

    def encode_step(self, state, new_token_id):
        token = int(new_token_id)
        self.accepted.append(token)
        if self.cursor < len(self.plan) and token == self.plan[self.cursor]:
            self.cursor += 1
        return state, torch.zeros(1, 1)

    def composite_head(self, hidden):
        logits = torch.zeros(1, VOCAB.ranges.total_count)
        if self.cursor < len(self.plan):
            logits[0, self.plan[self.cursor]] = 100.0
        return logits


#: A body-only page (what the model wants when no header/footer is required).
BODY_PLAN = [FB, SO, PO, PC, SC, EF]
#: A page whose header the model itself opens.
HEADER_PLAN = [FB, SO, HO, PO, PC, HC, PO, PC, SC, EF]


def _run(
    model=None,
    *,
    loop_guard="v2",
    page_start_policy=None,
    pattern=None,
    profile=V15_HYPERLINK_FLAT_PROFILE_ID,
    max_steps=4096,
):
    return decode_free_running(
        model=model if model is not None else _EmptyRowModel(),
        controller=CONTROLLER,
        vocabulary=VOCAB,
        visual_features=torch.zeros(1, 1, 1),
        image_grid_thw=torch.tensor([[1, 1, 1]]),
        image_token_id=0,
        config=DecodeConfig(
            capability_profile_id=profile,
            max_steps=max_steps,
            loop_guard=loop_guard,
            page_start_policy=page_start_policy,
        ),
        page_start_pattern=pattern,
    )


def _record(raw) -> dict:
    (record,) = [i for i in raw.issues if isinstance(i, dict) and i["kind"] == "page_start_policy"]
    return record


# -- the default is unchanged ---------------------------------------------------------


def test_none_decode_output_is_unchanged_with_page_start_field_present():
    with pytest.raises(DecodeMaxStepsExceeded) as info:
        _run(loop_guard=None, page_start_policy=None)
    assert _digest(info.value.accepted_tokens, ()) == NONE_DECODE_SHA256
    assert info.value.page_start_record is None


def test_decode_config_default_page_start_policy_is_none():
    config = DecodeConfig(capability_profile_id=V15_HYPERLINK_FLAT_PROFILE_ID)
    assert config.page_start_policy is None


# -- the mask does what the design says -----------------------------------------------


# -- refusals and thresholds ----------------------------------------------------------


def test_policy_outside_standalone_profiles_is_refused():
    with pytest.raises(ValueError, match="standalone-page capability profile"):
        DecodeConfig(capability_profile_id=TYPED_WIDENED_V1_PROFILE_ID, page_start_policy=POLICY)


def test_unknown_policy_id_is_refused():
    with pytest.raises(ValueError, match="page_start_policy must be None or"):
        DecodeConfig(
            capability_profile_id=V15_HYPERLINK_FLAT_PROFILE_ID, page_start_policy="other.v9"
        )


# -- evidence on the typed failures ---------------------------------------------------


def test_max_steps_exceeded_carries_the_page_start_record():
    with pytest.raises(DecodeMaxStepsExceeded) as info:
        _run(loop_guard=None, page_start_policy=POLICY, pattern=GOLD_NONE)
    record = info.value.page_start_record
    assert record["kind"] == "page_start_policy" and record["applied"] is True
    assert record["counters"]["masked_steps"] == 1


def test_max_steps_exceeded_carries_a_not_applied_record_without_pattern():
    with pytest.raises(DecodeMaxStepsExceeded) as info:
        _run(loop_guard=None, page_start_policy=POLICY, pattern=None)
    assert info.value.page_start_record["reason"] == "no_pattern"


def test_pattern_applies_without_any_loop_guard():
    raw = _run(_ScriptedModel(BODY_PLAN), loop_guard=None, page_start_policy=POLICY, pattern=GOLD_H)
    assert raw.accepted_tokens[:3] == (FB, SO, HO)
    assert _record(raw)["applied"] is True
