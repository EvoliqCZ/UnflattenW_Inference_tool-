"""`header-length-cap.v0` (PROPOSED, default off): a header/footer that is still
open after `cap` tokens is closed by the decode, by narrowing the legal set
(analysis docs/runs/header-length-cap-analysis-2026-10-11.md §9). The policy
only removes tokens, is off by default and is a no-op for every story shorter
than the cap.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import header_length_cap as hlc  # noqa: E402
from unflatten.model.capability_profile import (  # noqa: E402
    STANDALONE_V1_PROFILE_ID,
    V15_HYPERLINK_FLAT_PROFILE_ID,
)
from unflatten.model.free_running_decode import (  # noqa: E402
    DecodeConfig,
    decode_free_running,
)

from .loop_guard_v2_fixtures import pack, qwen  # noqa: E402
from .test_loop_guard_v3_default_unchanged import (
    CONTROLLER,
    EF,
    FB,
    PC,
    PO,
    SC,
    SO,
    VOCAB,
    _EmptyRowModel,
)

HO, HC, FO, FC = (
    pack(n, VOCAB) for n in ("HEADER_OPEN", "HEADER_CLOSE", "FOOTER_OPEN", "FOOTER_CLOSE")
)
POLICY = "header-length-cap.v0"
RUNO, RUNC, TB, TE = (pack(n, VOCAB) for n in ("RUN_OPEN", "RUN_CLOSE", "TEXT_BEGIN", "TEXT_END"))
Q = qwen(3, VOCAB)
#: One non-empty paragraph: 7 tokens (the grammar bounds consecutive EMPTY paragraphs at 4,
#: so a long story is built from paragraphs that carry text).
PARA = [PO, RUNO, TB, Q, TE, RUNC, PC]


def _policy(tmp_path, *, header=None, footer=None, status="PROPOSED", **overrides):
    obj = json.loads(hlc.POLICY_PATH.read_text())
    obj.update(cap_header_tokens=header, cap_footer_tokens=footer, status=status, **overrides)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(obj))
    return str(path)


def _run(model=None, *, policy_path=None, cap=POLICY, loop_guard="v2", max_steps=4096):
    return decode_free_running(
        model=model if model is not None else _EmptyRowModel(),
        controller=CONTROLLER,
        vocabulary=VOCAB,
        visual_features=torch.zeros(1, 1, 1),
        image_grid_thw=torch.tensor([[1, 1, 1]]),
        image_token_id=0,
        config=DecodeConfig(
            capability_profile_id=V15_HYPERLINK_FLAT_PROFILE_ID,
            max_steps=max_steps,
            loop_guard=loop_guard,
            story_length_cap=cap if policy_path is not None else None,
            story_length_cap_policy_path=policy_path,
        ),
    )


def _record(raw) -> dict:
    (record,) = [i for i in raw.issues if isinstance(i, dict) and i["kind"] == "header_length_cap"]
    return record


#: A header the model never closes: 20 empty paragraphs, then it wants the
#: page to end. After a forced close the remaining pairs land in the body.
class _Chain:
    """Wants `FB SO <story_open>` and then non-empty paragraphs, `total` of them, then
    `SC EF` -- decided from the last accepted token only, so it keeps going when a
    forced close takes the stream somewhere its own plan did not expect (a plan
    cursor would stay stuck on a token that is no longer legal)."""

    def __init__(self, story_open: int, total: int = 6):
        self.accepted: list[int] = []
        self.story_open = story_open
        self.total = total

    def encode_prefix(self, batch):
        return None, torch.zeros(1, 1)

    def encode_step(self, state, new_token_id):
        self.accepted.append(int(new_token_id))
        return state, torch.zeros(1, 1)

    def composite_head(self, hidden):
        acc = self.accepted
        last = acc[-1] if acc else None
        done = acc.count(PC) >= self.total
        wanted = {
            None: FB,
            FB: SO,
            SO: self.story_open,
            PO: RUNO,
            RUNO: TB,
            TB: Q,
            Q: TE,
            TE: RUNC,
            RUNC: PC,
            PC: SC if done else PO,
            HC: PO,
            FC: PO,
            self.story_open: PO,
            SC: EF,
        }[last]
        logits = torch.zeros(1, VOCAB.ranges.total_count)
        logits[0, wanted] = 100.0
        return logits


# -- default off ------------------------------------------------------------------


def test_default_config_story_length_cap_is_none():
    config = DecodeConfig(capability_profile_id=V15_HYPERLINK_FLAT_PROFILE_ID)
    assert config.story_length_cap is None
    assert config.story_length_cap_policy_path is None


# -- policy file --------------------------------------------------------------------


def test_packaged_policy_is_proposed_with_both_caps_null():
    policy = hlc.load_header_length_cap_policy()
    assert policy.status == "PROPOSED"
    assert policy.cap_header_tokens is None and policy.cap_footer_tokens is None


@pytest.mark.parametrize("bad", [0, -5, True, "500", 1.5])
def test_policy_rejects_a_cap_that_is_not_a_positive_integer(tmp_path, bad):
    with pytest.raises(ValueError, match="cap_header_tokens"):
        hlc.load_header_length_cap_policy(_policy(tmp_path, header=bad))


def test_config_refuses_a_policy_with_both_caps_null():
    with pytest.raises(ValueError, match="no cap is frozen"):
        DecodeConfig(
            capability_profile_id=V15_HYPERLINK_FLAT_PROFILE_ID,
            story_length_cap=POLICY,
        )


def test_config_refuses_a_non_standalone_profile(tmp_path):
    with pytest.raises(ValueError, match="standalone-page"):
        DecodeConfig(
            capability_profile_id="word-core-v0",
            story_length_cap=POLICY,
            story_length_cap_policy_path=_policy(tmp_path, header=10),
        )


def test_config_refuses_an_unknown_policy_id(tmp_path):
    with pytest.raises(ValueError, match="story_length_cap must be"):
        DecodeConfig(
            capability_profile_id=V15_HYPERLINK_FLAT_PROFILE_ID,
            story_length_cap="header-length-cap.v9",
            story_length_cap_policy_path=_policy(tmp_path, header=10),
        )


def test_config_accepts_the_other_standalone_profile_too(tmp_path):
    DecodeConfig(
        capability_profile_id=STANDALONE_V1_PROFILE_ID,
        story_length_cap=POLICY,
        story_length_cap_policy_path=_policy(tmp_path, header=10),
    )


# -- decode behaviour ---------------------------------------------------------------


def test_cap_composes_with_loop_guard_v1_and_none(tmp_path):
    for guard in (None, "v1"):
        raw = _run(_Chain(HO), policy_path=_policy(tmp_path, header=10), loop_guard=guard)
        assert list(raw.accepted_tokens)[16] == HC


# -- the closing rule, driven through the real controller ---------------------------


def _stepper(tmp_path, header=3):
    policy = hlc.load_header_length_cap_policy(_policy(tmp_path, header=header))
    cap = hlc.StoryLengthCap(policy, VOCAB)
    state = CONTROLLER.fresh(V15_HYPERLINK_FLAT_PROFILE_ID)
    accepted: list[int] = []

    def feed(*ids):
        nonlocal state
        for packed in ids:
            state = CONTROLLER.step(state, VOCAB.unpack(packed))
            accepted.append(packed)
            cap.observe(state, len(accepted))

    return cap, lambda: state, feed, accepted


def _legal(state):
    from unflatten.model.free_running_decode import _legal_packed_ids

    return _legal_packed_ids(CONTROLLER, state, VOCAB)


def test_narrow_leaves_the_legal_set_alone_before_the_cap(tmp_path):
    cap, state, feed, accepted = _stepper(tmp_path, header=6)
    feed(FB, SO, HO, PO, PC)  # 2 story tokens
    legal = _legal(state())
    assert cap.narrow(legal, state(), len(accepted)) == legal


def test_narrow_at_the_cap_keeps_only_the_innermost_close(tmp_path):
    cap, state, feed, accepted = _stepper(tmp_path, header=2)
    feed(FB, SO, HO, PO, PC)
    assert cap.narrow(_legal(state()), state(), len(accepted)) == [HC]


def test_narrow_inside_an_empty_cell_uses_paragraph_open_not_a_dead_close(tmp_path):
    # footer > table > row > cell with no child: CELL_CLOSE is not legal yet.
    cap, state, feed, accepted = _stepper(tmp_path, header=3)
    to, ro, co = (pack(n, VOCAB) for n in ("TABLE_OPEN", "ROW_OPEN", "CELL_OPEN"))
    feed(FB, SO, HO, to, ro, co)
    assert cap.narrow(_legal(state()), state(), len(accepted)) == [PO]


def test_narrow_defers_in_byte_mode_and_counts_it(tmp_path):
    cap, state, feed, accepted = _stepper(tmp_path, header=1)
    feed(FB, SO, HO)

    class _ByteState:
        mode = "byte"
        structural_state = state().structural_state

    legal = [1, 2, 3]
    assert cap.narrow(legal, _ByteState(), 50) == legal
    assert cap.record()["counters"]["deferred_byte_steps"] == 1


def test_rewind_drops_marks_past_the_position(tmp_path):
    cap, state, feed, accepted = _stepper(tmp_path, header=4)
    feed(FB, SO, HO, PO, PC, PO, PC)
    assert cap.narrow(_legal(state()), state(), len(accepted)) == [HC]
    cap.rewind(4)  # back to FB SO HO PO: story 1 token deep
    assert cap.open_story_tokens(4) == 1
