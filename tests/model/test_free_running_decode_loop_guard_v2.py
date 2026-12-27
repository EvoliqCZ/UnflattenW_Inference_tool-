"""DEC-036 loop guard v2, task T5: `LoopGuardV2` inside
`decode_free_running` (`docs/plans/spec-loop-guard-v2-design.md` §2.4, §5).

Same fake-model pattern as `test_free_running_decode_loop_guard.py`: the
model ranks tokens by a policy over the last accepted token, so a loop
is scripted exactly and nothing but the guard can end it.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.capability_profile import (  # noqa: E402
    STANDALONE_V1_CAPABILITY_PROFILE,
    STANDALONE_V1_PROFILE_ID,
)
from unflatten.model.free_running_decode import (  # noqa: E402
    DecodeConfig,
    DecodeMaxStepsExceeded,
    LoopGuardV1,
    decode_free_running,
)
from unflatten.model.loop_guard_v2_caps import load_loop_guard_v2_caps  # noqa: E402
from unflatten.model.grammar_controller import build_controller_for_profile  # noqa: E402

from .loop_guard_v2_fixtures import (  # noqa: E402  # noqa: E402
    caps_payload,
    make_vocabulary,
    pack,
    qwen,
    use_caps,
    write_caps,
)

VOCAB = make_vocabulary()
CONTROLLER = build_controller_for_profile(VOCAB, STANDALONE_V1_CAPABILITY_PROFILE)
HIGH = 1000

FB, SO, SC, EF = (
    pack(n, VOCAB) for n in ("FRAGMENT_BEGIN", "SECTION_OPEN", "SECTION_CLOSE", "END_FRAGMENT")
)
PO, PC, RN, RNC = (
    pack(n, VOCAB) for n in ("PARAGRAPH_OPEN", "PARAGRAPH_CLOSE", "RUN_OPEN", "RUN_CLOSE")
)
TB, TE = pack("TEXT_BEGIN", VOCAB), pack("TEXT_END", VOCAB)
TO, TC, RO, RC = (pack(n, VOCAB) for n in ("TABLE_OPEN", "TABLE_CLOSE", "ROW_OPEN", "ROW_CLOSE"))
CO, CC = pack("CELL_OPEN", VOCAB), pack("CELL_CLOSE", VOCAB)
Q5 = qwen(5, VOCAB)


class _PolicyModel:
    """Scores `script[i]` at step i while the script lasts, then ranks
    `policy[last accepted id]` best first."""

    def __init__(self, *, script: list[int], policy: dict[int, list[int]]):
        self.script = script
        self.policy = policy
        self.accepted: list[int] = []

    def encode_prefix(self, batch):
        return None, torch.zeros(1, 1)

    def encode_step(self, state, new_token_id):
        self.accepted.append(int(new_token_id))
        return state, torch.zeros(1, 1)

    def composite_head(self, hidden):
        logits = torch.zeros(1, VOCAB.ranges.total_count)
        step = len(self.accepted)
        ranked = [self.script[step]] if step < len(self.script) else self.policy[self.accepted[-1]]
        for rank, packed_id in enumerate(ranked):
            logits[0, packed_id] = 100.0 - rank
        return logits


def _decode(model, *, loop_guard, max_steps, loop_guard_factory=None):
    return decode_free_running(
        model=model,
        controller=CONTROLLER,
        vocabulary=VOCAB,
        visual_features=torch.zeros(1, 1, 1),
        image_grid_thw=torch.tensor([[1, 1, 1]]),
        image_token_id=0,
        config=DecodeConfig(
            capability_profile_id=STANDALONE_V1_PROFILE_ID,
            max_steps=max_steps,
            loop_guard=loop_guard,
        ),
        loop_guard_factory=loop_guard_factory,
    )


def _leader_model():
    """`FB SO PO RN TB`, then "……" (Q5) forever; TEXT_END is its second
    choice. After TEXT_END it closes the run, paragraph, section, page."""
    return _PolicyModel(
        script=[FB, SO, PO, RN, TB],
        policy={TB: [Q5, TE], Q5: [Q5, TE], TE: [RNC], RNC: [PC], PC: [SC], SC: [EF]},
    )


def _empty_row_model():
    """`FB SO TO`, then empty rows forever; `TABLE_CLOSE` is the second
    choice after each row."""
    return _PolicyModel(
        script=[FB, SO, TO],
        policy={
            TO: [RO],
            RO: [CO],
            CO: [PO],
            PO: [PC],
            PC: [CC],
            CC: [RC],
            RC: [RO, TC],
            TC: [SC],
            SC: [EF],
        },
    )


@pytest.fixture
def caps_v2(tmp_path, monkeypatch):
    def _install(**kwargs):
        periodic = {p: HIGH for p in range(1, 33)}
        periodic.update(kwargs.pop("periodic", {}))
        kwargs.setdefault("text_run_cap", HIGH)
        path = write_caps(tmp_path, caps_payload(periodic_cap=periodic, **kwargs))
        use_caps(monkeypatch, path)
        return load_loop_guard_v2_caps(path)

    return _install


def test_decode_leader_loop_without_guard_hits_max_steps() -> None:
    with pytest.raises(DecodeMaxStepsExceeded):
        _decode(_leader_model(), loop_guard=None, max_steps=40)


def test_decode_v2_terminates_the_leader_loop(caps_v2) -> None:
    """Text-run cap 3: Q5 at steps 5, 6, 7; step 8 would be the fourth,
    so it is vetoed and greedy falls to TEXT_END."""
    caps = caps_v2(text_run_cap=3)

    raw = _decode(_leader_model(), loop_guard="v2", max_steps=40)

    assert raw.terminated is True
    assert raw.accepted_tokens == (FB, SO, PO, RN, TB, Q5, Q5, Q5, TE, RNC, PC, SC, EF)
    (issue,) = raw.issues
    assert issue["kind"] == "loop_guard_v2"
    assert issue["caps_sha256"] == caps.sha256
    assert issue["interventions"] == [
        {
            "step": 8,
            "rule": "text_run",
            "greedy": Q5,
            "chosen": TE,
            "vetoed": [Q5],
            "period": None,
            "count": 3,
            "unmasked_argmax": None,
        }
    ]
    assert issue["counters"]["text_run"] == 1
    assert issue["counters"]["v1"] == {}  # v2 replaces v1 (DEC-036 addendum 2)


def test_decode_empty_row_loop_without_guard_hits_max_steps() -> None:
    with pytest.raises(DecodeMaxStepsExceeded):
        _decode(_empty_row_model(), loop_guard=None, max_steps=60)


def test_decode_v2_terminates_the_empty_row_loop(caps_v2) -> None:
    """Periodic cap[6] = 1: rows start at steps 3, 9, 15, 21; the fourth
    row's `ROW_OPEN` (step 21) sees C = 2 > 1 and falls to TABLE_CLOSE."""
    caps_v2(periodic={6: 1})

    raw = _decode(_empty_row_model(), loop_guard="v2", max_steps=60)

    row = (RO, CO, PO, PC, CC, RC)
    assert raw.accepted_tokens == (FB, SO, TO, *row * 3, TC, SC, EF)
    (intervention,) = raw.issues[0]["interventions"]
    assert intervention == {
        "step": 21,
        "rule": "periodic",
        "greedy": RO,
        "chosen": TC,
        "vetoed": [RO],
        "period": 6,
        "count": 2,
        "unmasked_argmax": None,
    }


def test_decode_v2_replaces_v1(caps_v2) -> None:
    """DEC-036 addendum 2: v2 replaces
    v1 -- v1 vetoed gold on 11 % of val pages (1 135 of 10 214 under the v15
    profile). Under `"v2"` no v1 rule runs, even a v1 guard handed in by a
    factory: the decode is the same as v2 alone and records no v1 counters."""
    caps_v2(periodic={6: 1})  # v2 ends the loop at the fourth row by itself

    alone = _decode(_empty_row_model(), loop_guard="v2", max_steps=60)
    with_v1 = _decode(
        _empty_row_model(),
        loop_guard="v2",
        max_steps=60,
        loop_guard_factory=lambda: LoopGuardV1(max_consecutive_empty_row=1),
    )

    row = (RO, CO, PO, PC, CC, RC)
    assert alone.accepted_tokens == (FB, SO, TO, *row * 3, TC, SC, EF)
    assert with_v1.accepted_tokens == alone.accepted_tokens  # no v1 ban at row 2
    assert with_v1.issues[0]["counters"]["v1"] == {}


def test_decode_v2_max_steps_failure_carries_the_loop_guard_record(caps_v2) -> None:
    caps = caps_v2()

    with pytest.raises(DecodeMaxStepsExceeded) as excinfo:
        _decode(_leader_model(), loop_guard="v2", max_steps=20)

    record = excinfo.value.loop_guard_record
    assert record["kind"] == "loop_guard_v2"
    assert record["caps_sha256"] == caps.sha256
    assert record["interventions"] == []
    assert excinfo.value.loop_guard_counters == record["counters"]


def test_decode_v2_close_recovery_in_the_loop(caps_v2) -> None:
    """43a50 shape: inside `[SECTION, HEADER]` the model wants
    `SECTION_CLOSE` (illegal) with `TEXT_FRAME_OPEN` second. Rule 3 emits
    `HEADER_CLOSE` at step 3 instead."""
    caps_v2()
    HO, HC = pack("HEADER_OPEN", VOCAB), pack("HEADER_CLOSE", VOCAB)
    TFO = pack("TEXT_FRAME_OPEN", VOCAB)
    model = _PolicyModel(
        script=[FB, SO, HO],
        policy={HO: [SC, TFO], HC: [SC], SC: [EF]},
    )

    raw = _decode(model, loop_guard="v2", max_steps=20)

    assert raw.accepted_tokens == (FB, SO, HO, HC, SC, EF)
    (intervention,) = raw.issues[0]["interventions"]
    assert intervention["rule"] == "close_recovery"
    assert intervention["step"] == 3
    assert intervention["greedy"] == TFO
    assert intervention["unmasked_argmax"] == SC


def test_decode_config_v2_non_standalone_profile_raises(caps_v2) -> None:
    caps_v2()
    with pytest.raises(ValueError, match="loop_guard"):
        DecodeConfig(capability_profile_id="s2-typed-widened-v1", loop_guard="v2")


# ---------------------------------------------------------------------------
# None / v1 stay byte-identical: pinned literals, written by hand from the
# scripts above (true at HEAD 00c81a9 before this change -- verified by
# running these two tests against that revision of the module).
# ---------------------------------------------------------------------------


def _terminating_model():
    return _PolicyModel(script=[FB, SO, SC, EF], policy={})


@pytest.mark.parametrize("loop_guard", [None, "v1"])
def test_decode_none_and_v1_terminated_page_is_byte_identical(loop_guard) -> None:
    raw = _decode(_terminating_model(), loop_guard=loop_guard, max_steps=10)

    assert raw.accepted_tokens == (FB, SO, SC, EF)
    expected_issues = (
        ()
        if loop_guard is None
        else (
            {
                "kind": "loop_guard_v1",
                "counters": {
                    "ban_tab": 0,
                    "ban_empty_paragraph": 0,
                    "ban_empty_row": 0,
                    "closeout": 0,
                    "noop": 0,
                },
            },
        )
    )
    assert raw.issues == expected_issues


@pytest.mark.parametrize("loop_guard", [None, "v1"])
def test_decode_none_and_v1_max_steps_page_is_byte_identical(loop_guard) -> None:
    with pytest.raises(DecodeMaxStepsExceeded) as excinfo:
        _decode(_empty_row_model(), loop_guard=loop_guard, max_steps=20)

    row = (RO, CO, PO, PC, CC, RC)
    assert excinfo.value.accepted_tokens == (FB, SO, TO, *row * 2, RO, CO, PO, PC, CC)
    expected = (
        None
        if loop_guard is None
        else {"ban_tab": 0, "ban_empty_paragraph": 0, "ban_empty_row": 0, "closeout": 0, "noop": 0}
    )
    assert excinfo.value.loop_guard_counters == expected
    assert getattr(excinfo.value, "loop_guard_record", None) is None
