"""DEC-036 loop guard v2, tasks T2-T4: `LoopGuardV2`'s three rules on
synthetic streams (`docs/plans/spec-loop-guard-v2-design.md` §2).

Rules 1 and 2 are model-free: the tests feed packed ids through `veto`
(would the rule refuse this token?) and `observe` (accept it), exactly the
way a gold replay does. Rule 3 runs against the real
`CompositeGrammarController` under the standalone profile with hand-built
logits rows. Every expected veto position below is derived by hand in the
test's own docstring, never by calling the code under test.
"""

from __future__ import annotations

import random

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import composite_vocab as cv  # noqa: E402
from unflatten.model import events_vocab as ev  # noqa: E402
from unflatten.model.capability_profile import (  # noqa: E402
    STANDALONE_V1_CAPABILITY_PROFILE,
    STANDALONE_V1_PROFILE_ID,
)
from unflatten.model.free_running_decode import LoopGuardV2, _legal_packed_ids  # noqa: E402
from unflatten.model.loop_guard_v2_caps import parse_loop_guard_v2_caps  # noqa: E402
from unflatten.model.grammar_controller import build_controller_for_profile  # noqa: E402

from .loop_guard_v2_fixtures import caps_payload, make_vocabulary, pack, qwen  # noqa: E402

VOCAB = make_vocabulary()
HIGH = 1000

_SHORT = {
    "RO": "ROW_OPEN",
    "RC": "ROW_CLOSE",
    "CO": "CELL_OPEN",
    "CC": "CELL_CLOSE",
    "PO": "PARAGRAPH_OPEN",
    "PC": "PARAGRAPH_CLOSE",
    "TO": "TABLE_OPEN",
    "TC": "TABLE_CLOSE",
    "TFO": "TEXT_FRAME_OPEN",
    "TFC": "TEXT_FRAME_CLOSE",
    "RN": "RUN_OPEN",
    "RNC": "RUN_CLOSE",
    "TB": "TEXT_BEGIN",
    "TE": "TEXT_END",
    "TAB": "TAB",
    "PB": "PAGE_BREAK",
    "SO": "SECTION_OPEN",
    "SC": "SECTION_CLOSE",
    "HO": "HEADER_OPEN",
    "HC": "HEADER_CLOSE",
    "FB": "FRAGMENT_BEGIN",
    "EF": "END_FRAGMENT",
    "ED": "END_DOCUMENT",
}


def ids(*tokens: str | int) -> list[int]:
    """Short structural names -> packed ids; an int is a Qwen native id."""
    return [qwen(t, VOCAB) if isinstance(t, int) else pack(_SHORT[t], VOCAB) for t in tokens]


def guard(*, text_run_cap: int = HIGH, periodic: dict[int, int] | None = None, variant="B"):
    caps_obj = caps_payload(
        text_run_cap=text_run_cap,
        periodic_cap={**{p: HIGH for p in range(1, 33)}, **(periodic or {})},
        variant=variant,
    )
    return LoopGuardV2(ranges=VOCAB.ranges, caps=parse_loop_guard_v2_caps(caps_obj, origin="t"))


def first_veto(g: LoopGuardV2, stream: list[int]) -> tuple[int, tuple] | None:
    """Gold-replay style: ask `veto` about each token, then accept it."""
    for index, x in enumerate(stream):
        event = g.veto(x)
        if event is not None:
            return index, event
        g.observe(x)
    return None


def all_vetoes(g: LoopGuardV2, stream: list[int]) -> list[int]:
    hits = []
    for index, x in enumerate(stream):
        if g.veto(x) is not None:
            hits.append(index)
        g.observe(x)
    return hits


def logits_preferring(*ranked: int) -> torch.Tensor:
    """A logits row whose top choices are `ranked`, best first."""
    row = torch.zeros(VOCAB.ranges.total_count)
    for rank, packed_id in enumerate(ranked):
        row[packed_id] = 100.0 - rank
    return row


# ---------------------------------------------------------------------------
# T2 rule 1: text run
# ---------------------------------------------------------------------------


def test_text_run_exactly_cap_is_not_vetoed() -> None:
    g = guard(text_run_cap=4)
    assert first_veto(g, ids(5, 5, 5, 5)) is None


def test_text_run_cap_plus_one_is_vetoed() -> None:
    """Cap 4: tokens 0-3 build a run of 4; token 4 would be the fifth."""
    g = guard(text_run_cap=4)
    assert first_veto(g, ids(5, 5, 5, 5, 5)) == (4, ("text_run", None, 4))


def test_text_run_veto_falls_to_the_second_greedy_choice() -> None:
    g = guard(text_run_cap=2)
    for x in ids(5, 5):
        g.observe(x)
    legal = ids(3, 5, "TE")

    chosen = g.select(logits_preferring(qwen(5, VOCAB), qwen(3, VOCAB)), legal, step=2)

    assert chosen == qwen(3, VOCAB)
    assert g.counters["text_run"] == 1
    assert g.interventions == [
        {
            "step": 2,
            "rule": "text_run",
            "greedy": qwen(5, VOCAB),
            "chosen": qwen(3, VOCAB),
            "vetoed": [qwen(5, VOCAB)],
            "period": None,
            "count": 2,
            "unmasked_argmax": None,
        }
    ]


def test_text_run_another_qwen_token_resets_the_run() -> None:
    g = guard(text_run_cap=2)
    assert first_veto(g, ids(5, 5, 6, 5, 5)) is None


@pytest.mark.parametrize("breaker", ["TE", "TAB"])
def test_text_run_structural_token_resets_and_never_counts(breaker) -> None:
    """E1b: a run broken by `TEXT_END` (or any structural token) starts
    over -- two runs of 2 around it are not one run of 4."""
    g = guard(text_run_cap=2)
    assert first_veto(g, ids(5, 5, breaker, 5, 5)) is None


def test_text_run_byte_token_resets() -> None:
    g = guard(text_run_cap=2)
    stream = ids(5, 5) + [VOCAB.pack(cv.ByteControlRef("byte_begin"))] + ids(5, 5)
    assert first_veto(g, stream) is None


def test_select_only_legal_id_vetoed_keeps_greedy_and_records_noop() -> None:
    g = guard(text_run_cap=1)
    g.observe(qwen(5, VOCAB))
    only = [qwen(5, VOCAB)]

    chosen = g.select(logits_preferring(qwen(5, VOCAB)), only, step=1)

    assert chosen == qwen(5, VOCAB)
    assert g.counters["noop"] == 1
    assert g.counters["text_run"] == 0
    assert g.interventions[0]["rule"] == "noop"
    assert g.interventions[0]["vetoed"] == [qwen(5, VOCAB)]
    assert g.interventions[0]["chosen"] == qwen(5, VOCAB)


def test_select_without_veto_records_nothing() -> None:
    g = guard(text_run_cap=4)
    chosen = g.select(logits_preferring(qwen(5, VOCAB)), ids(5, 3), step=0)
    assert chosen == qwen(5, VOCAB)
    assert g.interventions == []
    assert all(v == 0 for v in g.counters.values())


# ---------------------------------------------------------------------------
# T3 rule 2: periodic unit
# ---------------------------------------------------------------------------

#: The §0 shapes. Each copy starts at the token DEC-036 calls "the token
#: that starts the next repetition".
SHAPES = {
    "leader_p1": (5,),
    "empty_row_p6": ("RO", "CO", "PO", "PC", "CC", "RC"),
    "three_cell_row_p14": ("RO", *("CO", "PO", "PC", "CC") * 3, "RC"),
    "frame_p4": ("TFO", "PO", "PC", "TFC"),
    "table_block_p16": (*("PO", "PC") * 4, "TO", "RO", "CO", "PO", "PC", "CC", "RC", "TC"),
    "table_block_p22": (
        *("PO", "PC") * 4,
        "TO",
        "RO",
        "CO",
        *("PO", "PC") * 4,
        "CC",
        "RC",
        "TC",
    ),
    # canonical rotation starts at RUN_CLOSE (id 46, the unit's smallest);
    # its first minimum-depth position is the first TAB, so the copy is
    # written starting there.
    "tab3_p8": ("TAB", "TAB", "TAB", "RN", "TB", 7, "TE", "RNC"),
}
#: CELL_OPEN is the anchor of the p=4 cell sub-unit inside the three-cell row.
_DEPTH0_STARTERS = {_SHORT[n] for n in ("RO", "CO", "TFO", "TO", "PO", "TAB", "RN")}


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_periodic_veto_lands_on_the_copy_where_count_exceeds_cap(shape) -> None:
    """Loop entered cleanly at its start (one foreign `PAGE_BREAK` before
    it, matching nothing). `L[p]` first matches at copy 2's first token,
    so repeats complete exactly at copy ends: when copy j (1-based) is
    about to start, C = j - 2. Cap 1 -> C > 1 first at copy 4, whose
    first token is stream index 1 + 3p."""
    unit = SHAPES[shape]
    p = len(unit)
    g = guard(periodic={p: 1})
    stream = ids("PB", *unit * 6)

    assert first_veto(g, stream) == (1 + 3 * p, ("periodic", p, 2))


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_periodic_vetoed_token_is_never_a_closer(shape) -> None:
    """Every shape, entered at every phase: whatever rule 2 vetoes is a
    depth-0 starter, never a closer (design §2.2 proof + assert)."""
    unit = SHAPES[shape]
    p = len(unit)
    for phase in range(p):
        g = guard(periodic={q: 0 for q in range(1, 33)})
        stream = ids("PB", *unit[phase:], *unit * 5)
        for index in all_vetoes(g, stream):
            name = ev_name(stream[index])
            assert name is None or name in _DEPTH0_STARTERS, (shape, phase, name)


def ev_name(packed_id: int) -> str | None:
    token = VOCAB.unpack(packed_id)
    if isinstance(token, cv.StructuralRef):
        return {v: k for k, v in ev.TOKEN_IDS.items()}[token.local_id]
    return None


def test_periodic_frame_loop_entered_mid_unit_vetoes_the_frame_open() -> None:
    """The 43a50 shape: a non-empty frame, then empty frames. Indices:
    prefix `TFO PO RN TB 5 TE RNC PC TFC` = 0..8, empty copies start at
    9, 13, 17, 21. `L[4]` starts matching at index 11 (PC == hist[7]),
    so repeats complete at the `PO`s (14, 18, 22): C = 1 after 14, 2
    after 18. With cap 1 the first token with C > 1 and x == hist[n-4]
    is index 19 (`PC`, a closer) -- that is where anchor = W[0] (E2)
    vetoes. The anchor is `TFO`, so the correct veto is index 21."""
    g = guard(periodic={4: 1})
    stream = ids(
        "TFO", "PO", "RN", "TB", 5, "TE", "RNC", "PC", "TFC", *("TFO", "PO", "PC", "TFC") * 5
    )

    index, event = first_veto(g, stream)

    assert index == 21
    assert ev_name(stream[index]) == "TEXT_FRAME_OPEN"
    assert event == ("periodic", 4, 2)


def test_periodic_interrupted_loop_continues_counting() -> None:
    """Another token does not reset the cap. p=1, cap 4. First run of
    four 5s completes three repeats (C=3). A foreign 6 ends the run. In
    the second run the k-th 5 (k >= 2) sees C = 3 + (k - 2) before it:
    k=2 -> 3, k=3 -> 4, k=4 -> 5 > 4. Stream index of that 4th 5 is
    4 + 1 + 3 = 8. A reset on the break (N2b) would allow it."""
    g = guard(periodic={1: 4})
    stream = ids(5, 5, 5, 5, 6, 5, 5, 5, 5)

    assert first_veto(g, stream) == (8, ("periodic", 1, 5))


def test_periodic_interrupted_structural_loop_continues_counting() -> None:
    """Empty rows, cap 2, interrupted by `TC PO PC TO` (matches no
    position 6 back -- checked by hand). Before the break: 3 copies ->
    C = 2. After it: copy 1 re-establishes the unit, copy 2's `RO` sees
    C = 2 (not > 2), copy 2 completes -> C = 3, copy 3's `RO` is vetoed.
    Index: 1 + 18 + 4 + 12 = 35."""
    row = ("RO", "CO", "PO", "PC", "CC", "RC")
    g = guard(periodic={6: 2})
    stream = ids("PB", *row * 3, "TC", "PO", "PC", "TO", *row * 4)

    assert first_veto(g, stream) == (35, ("periodic", 6, 3))


def test_periodic_loop_entered_at_another_phase_counts_as_the_same_unit() -> None:
    """Three empty rows (C = 2), a break `TC PO PC TO` (19-22), then the
    same loop entered at `PO`: rotated copies `PO PC CC RC RO CO` at 23,
    29, 35, 41. Copy 1 matches nothing 6 back (checked by hand); copy 2
    matches throughout and completes the first repeat at 34 (`CO`). The
    same canonical unit, so C = 3 there. The `RO` at 33 still sees
    C = 2 (not > 2); the next `RO`, 39, sees C = 3 and is vetoed. Keying
    C by the raw window (N2) makes the rotation a new unit that never
    reaches its cap in this stream."""
    row = ("RO", "CO", "PO", "PC", "CC", "RC")
    rotated = ("PO", "PC", "CC", "RC", "RO", "CO")
    g = guard(periodic={6: 2})
    stream = ids("PB", *row * 3, "TC", "PO", "PC", "TO", *rotated * 4)

    index, event = first_veto(g, stream)

    assert index == 39
    assert ev_name(stream[index]) == "ROW_OPEN"
    assert event == ("periodic", 6, 3)


def test_periodic_gold_stream_at_cap_gives_zero_vetoes() -> None:
    """m = 5 empty rows: the last anchor (copy 5) holds C = 3. Cap 3 is
    exactly that -- no veto (E2b's `>=` would veto copy 5)."""
    row = ("RO", "CO", "PO", "PC", "CC", "RC")
    g = guard(periodic={6: 3})
    assert all_vetoes(g, ids("PB", *row * 5)) == []


@pytest.mark.parametrize(
    "stream",
    [
        # nested frames unwinding: (PC TFC) x2, net depth -2 per copy
        ("TFO", "PO", "TFO", "PO", "PC", "TFC", "PC", "TFC", "PB"),
        # nested tables unwinding: (CC RC TC) x2, net depth -3 per copy
        ("TO", "RO", "CO", "TO", "RO", "CO", "PO", "PC", "CC", "RC", "TC", "CC", "RC", "TC", "PB"),
    ],
    ids=["frames", "tables"],
)
def test_periodic_closing_cascade_counts_nothing_and_vetoes_nothing(stream) -> None:
    """Net-depth filter: a closing cascade is finite by construction and
    legitimate gold. Caps 0 everywhere, so any count would veto; the
    anchor assert must not fire either (E2c)."""
    g = guard(periodic={p: 0 for p in range(1, 33)})
    packed = ids(*stream)

    assert all_vetoes(g, packed) == []
    assert g.unit_counts == {}


# ---------------------------------------------------------------------------
# T4 rule 3: close-intent recovery (real controller, standalone profile)
# ---------------------------------------------------------------------------

CONTROLLER = build_controller_for_profile(VOCAB, STANDALONE_V1_CAPABILITY_PROFILE)


def state_after(*tokens):
    state = CONTROLLER.fresh(STANDALONE_V1_PROFILE_ID)
    for packed_id in ids(*tokens):
        state = CONTROLLER.step(state, VOCAB.unpack(packed_id))
    return state


def decide(g: LoopGuardV2, state, row: torch.Tensor, *, step: int = 0) -> int:
    legal = _legal_packed_ids(CONTROLLER, state, VOCAB)
    return g.decide(row, legal, domain=CONTROLLER.allowed(state), state=state, step=step)


def test_close_recovery_illegal_ancestor_close_emits_innermost_close() -> None:
    """43a50 step 353: stack [SECTION, HEADER], top-1 `SECTION_CLOSE`
    (illegal: HEADER is open), masked pick `TEXT_FRAME_OPEN`."""
    g = guard()
    state = state_after("FB", "SO", "HO")
    row = logits_preferring(*ids("SC", "TFO"))

    chosen = decide(g, state, row, step=3)

    assert chosen == ids("HC")[0]
    assert g.counters["close_recovery"] == 1
    assert g.interventions == [
        {
            "step": 3,
            "rule": "close_recovery",
            "greedy": ids("TFO")[0],
            "chosen": ids("HC")[0],
            "vetoed": [],
            "period": None,
            "count": None,
            "unmasked_argmax": ids("SC")[0],
        }
    ]


def test_close_recovery_legal_closer_argmax_no_intervention() -> None:
    g = guard()
    state = state_after("FB", "SO", "HO")

    assert decide(g, state, logits_preferring(*ids("HC", "TFO"))) == ids("HC")[0]
    assert g.interventions == []
    assert g.counters["close_recovery"] == 0


def test_close_recovery_illegal_opener_argmax_no_intervention() -> None:
    g = guard()
    state = state_after("FB", "SO", "HO")
    # `SECTION_OPEN` is illegal inside a header; greedy falls to TFO.
    assert decide(g, state, logits_preferring(*ids("SO", "TFO"))) == ids("TFO")[0]
    assert g.interventions == []


def test_close_recovery_variant_b_close_of_a_frame_not_open_no_intervention() -> None:
    g = guard(variant="B")
    state = state_after("FB", "SO", "HO")
    assert decide(g, state, logits_preferring(*ids("TFC", "TFO"))) == ids("TFO")[0]
    assert g.interventions == []
    assert g.counters["close_recovery_unavailable"] == 0


def test_close_recovery_variant_a_close_of_a_frame_not_open_recovers() -> None:
    """The caps file's variant changes behaviour (and the hash, T1)."""
    g = guard(variant="A")
    state = state_after("FB", "SO", "HO")
    assert decide(g, state, logits_preferring(*ids("TFC", "TFO"))) == ids("HC")[0]
    assert g.counters["close_recovery"] == 1


def test_close_recovery_top_close_not_allowed_records_unavailable() -> None:
    """A cell with no paragraph child yet cannot close; the model wants
    `ROW_CLOSE` (illegal). Nothing legal to recover to: record and fall
    through to plain greedy."""
    g = guard()
    state = state_after("FB", "SO", "TO", "RO", "CO")
    row = logits_preferring(*ids("RC", "PO"))

    assert decide(g, state, row) == ids("PO")[0]
    assert g.counters["close_recovery_unavailable"] == 1
    assert g.interventions == []


def test_close_recovery_text_mode_paragraph_close_emits_text_end() -> None:
    g = guard()
    state = state_after("FB", "SO", "PO", "RN", "TB", 5)
    assert state.mode == "text"
    row = logits_preferring(ids("PC")[0], qwen(6, VOCAB))

    assert decide(g, state, row) == ids("TE")[0]
    assert g.interventions[0]["greedy"] == qwen(6, VOCAB)


def test_close_recovery_root_illegal_end_document_emits_end_fragment() -> None:
    g = guard()
    state = state_after("FB", "SO", "SC")
    assert state.structural_state.stack == ()
    row = logits_preferring(*ids("ED", "PO"))

    assert decide(g, state, row) == ids("EF")[0]
    assert g.counters["close_recovery"] == 1


@pytest.mark.parametrize("variant", ["A", "B"])
def test_close_recovery_root_illegal_x_close_records_unavailable(variant) -> None:
    g = guard(variant=variant)
    state = state_after("FB", "SO", "SC")
    row = logits_preferring(*ids("SC", "PO"))

    assert decide(g, state, row) == ids("PO")[0]
    assert g.counters["close_recovery_unavailable"] == 1
    assert g.counters["close_recovery"] == 0


def test_close_recovery_variant_c_waits_for_a_counted_repeat() -> None:
    g = guard(variant="C")
    state = state_after("FB", "SO", "HO")
    row = logits_preferring(*ids("SC", "TFO"))
    assert decide(g, state, row) == ids("TFO")[0]

    for x in ids("TFO", "PO", "PC", "TFC") * 2:
        g.observe(x)
    assert decide(g, state, row) == ids("HC")[0]


_GOLD_STREAMS = [
    (
        "FB",
        "SO",
        "HO",
        "TFO",
        "PO",
        "PC",
        "TFC",
        "TFO",
        "PO",
        "PC",
        "TFC",
        "HC",
        "PO",
        "RN",
        "TB",
        5,
        6,
        "TE",
        "RNC",
        "PC",
        "SC",
        "EF",
    ),
    (
        "FB",
        "SO",
        "TO",
        "RO",
        "CO",
        "PO",
        "PC",
        "CC",
        "CO",
        "PO",
        "RN",
        "TB",
        7,
        "TE",
        "RNC",
        "PC",
        "CC",
        "RC",
        "RO",
        "CO",
        "PO",
        "PC",
        "CC",
        "RC",
        "TC",
        "SC",
        "EF",
    ),
    (
        "FB",
        "SO",
        "PO",
        "PC",
        "PO",
        "PC",
        "PO",
        "RN",
        "TB",
        1,
        1,
        1,
        "TE",
        "RNC",
        "TAB",
        "TAB",
        "RN",
        "TB",
        2,
        "TE",
        "RNC",
        "PC",
        "TO",
        "RO",
        "CO",
        "PO",
        "PC",
        "CC",
        "RC",
        "TC",
        "PO",
        "PC",
        "SC",
        "EF",
    ),
    ("FB", "PO", "RN", "TB", 3, "TE", "RNC", "PC", "TFO", "PO", "PC", "TFC", "EF"),
]
_CLOSERS = sorted(
    {pack(n, VOCAB) for n in ev.TOKEN_IDS if n.endswith("_CLOSE")}
    | {pack(n, VOCAB) for n in ("TEXT_END", "END_FRAGMENT", "END_DOCUMENT")}
)


@pytest.mark.parametrize("variant", ["A", "B", "C"])
def test_close_recovery_property_output_is_legal_and_a_closer(variant) -> None:
    """Over every prefix of the gold-shaped streams (> 200 prefix x row
    cases), with a random closer forced to the unmasked top: whenever
    rule 3 changes the decision, the output is in the legal set and is a
    closer."""
    rng = random.Random(36)
    cases = recovered = 0
    for stream in _GOLD_STREAMS:
        packed = ids(*stream)
        state = CONTROLLER.fresh(STANDALONE_V1_PROFILE_ID)
        g = guard(variant=variant, periodic={p: 0 for p in range(1, 33)})
        for x in packed:
            if state.mode in ("structure", "text"):
                for _ in range(3):
                    row = torch.tensor(
                        [rng.uniform(-5, 5) for _ in range(VOCAB.ranges.total_count)]
                    )
                    row[rng.choice(_CLOSERS)] = 50.0
                    legal = _legal_packed_ids(CONTROLLER, state, VOCAB)
                    before = g.counters["close_recovery"]
                    out = g.decide(
                        row, legal, domain=CONTROLLER.allowed(state), state=state, step=0
                    )
                    assert out in legal
                    if g.counters["close_recovery"] > before:
                        recovered += 1
                        assert out in _CLOSERS
                    cases += 1
            state = CONTROLLER.step(state, VOCAB.unpack(x))
            g.observe(x)
    assert cases >= 200
    assert recovered > 0
