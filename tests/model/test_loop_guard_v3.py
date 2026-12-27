"""DEC-055 loop guard v3 (PROPOSED): R1-R4 on hand-written token streams.

Every expected veto/rewind position is derived by hand in the test's own
comment, never by calling the code under test. Each detector carries two
mutants (lesson "separation needs two mutants"): one that misses the loop
and one that fires on legitimate repetition; the test oracle must reject
both, which proves it can fail.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import loop_guard_v3 as v3  # noqa: E402
from unflatten.model.capability_profile import STANDALONE_V1_CAPABILITY_PROFILE  # noqa: E402
from unflatten.model.composite_grammar import CompositeGrammarViolation  # noqa: E402
from unflatten.model.free_running_decode import _legal_packed_ids  # noqa: E402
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
    "RN": "RUN_OPEN",
    "RNC": "RUN_CLOSE",
    "TB": "TEXT_BEGIN",
    "TE": "TEXT_END",
    "TAB": "TAB",
    "SO": "SECTION_OPEN",
    "SC": "SECTION_CLOSE",
    "FB": "FRAGMENT_BEGIN",
    "EF": "END_FRAGMENT",
}


def ids(*tokens: str | int) -> list[int]:
    return [qwen(t, VOCAB) if isinstance(t, int) else pack(_SHORT[t], VOCAB) for t in tokens]


def policy_payload(**overrides) -> dict:
    payload = {
        "schema": v3.POLICY_SCHEMA,
        "policy_id": v3.POLICY_ID,
        "status": "PROPOSED",
        "decision": "DEC-055",
        "semantics": v3.POLICY_SEMANTICS,
        "base_guard": "v2",
        "arms": ["r1", "r1+r3", "r1+r3+r4", "r1+r4", "r2", "r2+r3", "r2+r3+r4", "r2+r4"],
        "default_arm": "r1",
        "text_free_unit_cap": 3,
        "empty_run_unit_cap": 5,
        "unit_period_max": 32,
        "max_cells_per_row": 3,
        "max_rows_per_table": 4,
        "long_period_min": 33,
        "long_period_max": 64,
        "long_period_reps": 2,
        "max_rewinds": 2,
    }
    payload.update(overrides)
    return payload


def policy(**overrides) -> v3.LoopGuardV3Policy:
    return v3.parse_loop_guard_v3_policy(policy_payload(**overrides), origin="t")


V2_CAPS = parse_loop_guard_v2_caps(
    caps_payload(text_run_cap=HIGH, periodic_cap={p: HIGH for p in range(1, 33)}), origin="t"
)


def guard(arm: str = "r1", **overrides) -> v3.LoopGuardV3:
    pol = policy(**overrides)
    return v3.LoopGuardV3(ranges=VOCAB.ranges, policy=pol, arm=v3.parse_arm(arm), v2_caps=V2_CAPS)


def first_veto(g, stream: list[int]) -> tuple[int, tuple] | None:
    """Gold-replay style: ask `veto` about each token, then accept it."""
    for index, x in enumerate(stream):
        event = g.veto(x)
        if event is not None:
            return index, event
        g.observe(x)
    return None


class TextBlindMutant(v3.LoopGuardV3):
    """Mutant: periodicity over structure only -- every text token looks alike."""

    def _blind(self, x: int) -> int:
        return qwen(0, VOCAB) if self._is_text(x) else x

    def observe(self, packed_id: int) -> None:
        super().observe(self._blind(packed_id))

    def veto(self, packed_id: int):
        return super().veto(self._blind(packed_id))


class LateByOneMutant(v3.LoopGuardV3):
    """Mutant: counts one copy fewer than there are (misses the loop at K)."""

    def _repeat_event(self, x):
        saved = list(self._runs)
        self._runs = [max(0, r - p) for p, r in enumerate(saved)]
        try:
            return super()._repeat_event(x)
        finally:
            self._runs = saved


def mutant(cls, arm: str = "r1", **overrides):
    return cls(
        ranges=VOCAB.ranges, policy=policy(**overrides), arm=v3.parse_arm(arm), v2_caps=V2_CAPS
    )


EMPTY_CELL = ["CO", "PO", "PC", "CC"]
PREFIX = ["FB", "SO", "TO", "RO"]


# ---------------------------------------------------------------------------
# policy and arm parsing (refusal paths)
# ---------------------------------------------------------------------------


def test_parse_arm_accepts_the_measured_arms():
    assert v3.parse_arm("r2+r3+r4") == v3.Arm(
        name="r2+r3+r4", rewind=True, long_period=True, force_content=True
    )
    assert v3.parse_arm("r1") == v3.Arm(
        name="r1", rewind=False, long_period=False, force_content=False
    )


@pytest.mark.parametrize("bad", ["", "r3", "r1+r2", "r4+r1", "r1+r1", "r1+r5", "v2", None])
def test_parse_arm_refuses_malformed_arms(bad):
    with pytest.raises(ValueError, match="arm"):
        v3.parse_arm(bad)


@pytest.mark.parametrize(
    "overrides, field",
    [
        ({"policy_id": "loop-guard-v2"}, "policy_id"),
        ({"status": "DECIDED"}, "status"),
        ({"default_arm": "r2+r3"}, "default_arm"),
        ({"text_free_unit_cap": 0}, "text_free_unit_cap"),
        ({"long_period_min": 32}, "unit_period_max < long_period_min"),
        ({"base_guard": "v1"}, "base_guard"),
    ],
)
def test_parse_policy_refuses_bad_fields(overrides, field):
    payload = policy_payload(**overrides)
    if overrides.get("default_arm") == "r2+r3":
        payload["arms"] = ["r1"]
    with pytest.raises(ValueError, match=field):
        v3.parse_loop_guard_v3_policy(payload, origin="t")


def test_committed_policy_is_proposed_with_provisional_caps():
    committed = json.loads(v3.POLICY_PATH.read_text())
    pol = v3.load_loop_guard_v3_policy()
    assert pol.status == "PROPOSED"
    assert (
        pol.text_free_unit_cap,
        pol.empty_run_unit_cap,
        pol.max_cells_per_row,
        pol.max_rows_per_table,
    ) == (32, 160, 60, 84)
    assert pol.sha256 == v3.loop_guard_v3_policy_sha256(committed)


def test_resolve_arm_refuses_an_arm_the_policy_does_not_list():
    with pytest.raises(ValueError, match="not one of"):
        v3.resolve_arm(policy(arms=["r1"], default_arm="r1"), "r2")
    assert v3.resolve_arm(policy(), None).name == "r1"


# ---------------------------------------------------------------------------
# R1 unit cap
# ---------------------------------------------------------------------------


def test_unit_cap_vetoes_the_cell_that_would_start_copy_k_plus_one():
    # PREFIX is 4 tokens; three empty cells are tokens 4..15 (K=3 allowed);
    # the 4th CELL_OPEN is token 16.
    stream = ids(*PREFIX, *EMPTY_CELL * 4)
    assert first_veto(guard(), stream) == (16, ("unit_cap", 4, 3))


def test_unit_cap_exactly_k_copies_is_not_vetoed():
    stream = ids(*PREFIX, *EMPTY_CELL * 3, "RC", "TC")
    assert first_veto(guard(), stream) is None


def test_unit_cap_counts_consecutive_copies_not_a_page_total():
    # 2 empty cells, a text cell, 3 empty cells: 5 on the page, never 4 in
    # a row (a page total like v2's would veto the 5th).
    text_cell = ["CO", "PO", "RN", "TB", 1, "TE", "RNC", "PC", "CC"]
    stream = ids(*PREFIX, *EMPTY_CELL * 2, *text_cell, *EMPTY_CELL * 3, "RC", "TC")
    assert first_veto(guard(max_cells_per_row=HIGH), stream) is None


def test_unit_cap_veto_lands_on_the_next_opener_whatever_it_would_hold():
    # Like v2 the veto is on the unit's anchor: after K empty cells the next
    # CELL_OPEN (token 16) is refused before anyone knows it would hold text.
    text_cell = ["CO", "PO", "RN", "TB", 1, "TE", "RNC", "PC", "CC"]
    stream = ids(*PREFIX, *EMPTY_CELL * 3, *text_cell)
    assert first_veto(guard(max_cells_per_row=HIGH), stream) == (16, ("unit_cap", 4, 3))


def test_unit_cap_ignores_units_that_carry_text():
    # Identical text cells repeat 5 times: text-bearing units are v2's job.
    text_cell = ["CO", "PO", "RN", "TB", 1, "TE", "RNC", "PC", "CC"]
    stream = ids(*PREFIX, *text_cell * 5)
    assert first_veto(guard(max_cells_per_row=HIGH), stream) is None


def test_unit_cap_mutant_that_counts_late_misses_the_loop():
    stream = ids(*PREFIX, *EMPTY_CELL * 4)
    assert first_veto(mutant(LateByOneMutant), stream) != (16, ("unit_cap", 4, 3))


def test_unit_cap_mutant_that_ignores_text_fires_on_legitimate_text_cells():
    class TextFree(v3.LoopGuardV3):
        def _is_text(self, packed_id):
            return False

    text_cell = ["CO", "PO", "RN", "TB", 1, "TE", "RNC", "PC", "CC"]
    stream = ids(*PREFIX, *text_cell * 5)
    assert first_veto(mutant(TextFree, max_cells_per_row=HIGH), stream) is not None


def test_unit_cap_treats_images_as_content():
    # 5 back-to-back floating images inside a paragraph: content, not a loop.
    stream = [*ids("FB", "SO", "PO"), *[pack("FLOATING_IMAGE", VOCAB)] * 5]
    assert first_veto(guard(), stream) is None


def test_unit_cap_mutant_that_counts_images_as_empty_fires_on_them():
    class ImageBlind(v3.LoopGuardV3):
        def _is_content(self, packed_id):
            return self._is_text(packed_id)

    stream = [*ids("FB", "SO", "PO"), *[pack("FLOATING_IMAGE", VOCAB)] * 5]
    assert first_veto(mutant(ImageBlind), stream) is not None


def test_unit_cap_empty_rows_vetoes_the_row_open():
    # empty 1-cell row = RO CO PO PC CC RC (6 tokens); FB SO TO = 3 tokens;
    # rows at 3..20, the 4th ROW_OPEN is token 21.
    row = ["RO", *EMPTY_CELL, "RC"]
    stream = ids("FB", "SO", "TO", *row * 4)
    assert first_veto(guard(max_rows_per_table=HIGH), stream) == (21, ("unit_cap", 6, 3))


def test_empty_runs_use_their_own_cap():
    # PO RN-empty-run chain inside one paragraph: FB SO PO = 3 tokens, runs
    # of 4 tokens from 3; empty_run_unit_cap=5, so the 6th RUN_OPEN (3 + 20)
    # is vetoed although text_free_unit_cap is 3.
    empty_run = ["RN", "TB", "TE", "RNC"]
    stream = ids("FB", "SO", "PO", *empty_run * 6)
    assert first_veto(guard(), stream) == (23, ("unit_cap", 4, 5))


def test_empty_run_pairs_are_not_counted_at_their_own_period():
    # 5 empty runs are fine (cap 5); a period-8 pair must not fire at 3 pairs.
    empty_run = ["RN", "TB", "TE", "RNC"]
    stream = ids("FB", "SO", "PO", *empty_run * 5, "PC")
    assert first_veto(guard(), stream) is None


# ---------------------------------------------------------------------------
# R1 cardinality
# ---------------------------------------------------------------------------


def test_cardinality_vetoes_the_cell_past_the_row_width():
    # distinct text cells, so only cardinality can fire; 4th CELL_OPEN = 4 + 3*9.
    cells = [["CO", "PO", "RN", "TB", k, "TE", "RNC", "PC", "CC"] for k in (1, 2, 3, 4)]
    stream = ids(*PREFIX, *[t for c in cells for t in c])
    assert first_veto(guard(), stream) == (31, ("cardinality", 0, 3))


def test_cardinality_vetoes_the_row_past_the_table_length():
    rows = [["RO", "CO", "PO", "RN", "TB", k, "TE", "RNC", "PC", "CC", "RC"] for k in range(1, 6)]
    stream = ids("FB", "SO", "TO", *[t for r in rows for t in r])
    # 3 + 4 rows * 11 tokens = 47: the 5th ROW_OPEN.
    assert first_veto(guard(), stream) == (47, ("cardinality", 0, 4))


def test_cardinality_tracks_nested_tables_separately():
    # outer row: 1 cell holding an inner 1x3 table; outer row width stays 1.
    inner = [
        "TO",
        "RO",
        *EMPTY_CELL,
        "CO",
        "PO",
        "RN",
        "TB",
        1,
        "TE",
        "RNC",
        "PC",
        "CC",
        *EMPTY_CELL,
        "RC",
        "TC",
    ]
    stream = ids(*PREFIX, "CO", *inner, "PC", "CC", "CO", "PO", "PC", "CC", "RC", "TC")
    # the outer cell holds the table then a paragraph -- grammar is not checked here
    assert first_veto(guard(), stream) is None


# ---------------------------------------------------------------------------
# R3 long periods
# ---------------------------------------------------------------------------


def _paragraph(texts: list[int]) -> list[str | int]:
    return ["PO", "RN", "TB", *texts, "TE", "RNC", "PC"]


BLOCK = _paragraph([1, 2, 3, 4] * 7 + [5])  # 35 tokens, period > 32


def test_long_period_vetoes_the_third_copy_of_a_repeated_block():
    # FB SO = 2 tokens; copies at 2..36 and 37..71 (reps=2); the 3rd PO is 72.
    stream = ids("FB", "SO", *BLOCK * 3)
    assert first_veto(guard("r1+r3"), stream) == (72, ("long_period", 35, 2))


def test_long_period_ignores_text_free_blocks():
    # A text-free net-0 block of 36 tokens (9 empty cells) repeated: R3 is
    # about blocks that carry content, so only R1's caps may act here.
    block = ["RO", *EMPTY_CELL * 8, "RC"]  # 34 tokens
    stream = ids("FB", "SO", "TO", *block * 4)
    assert (
        first_veto(
            guard("r1+r3", text_free_unit_cap=10, max_cells_per_row=HIGH, max_rows_per_table=HIGH),
            stream,
        )
        is None
    )


def test_long_period_is_off_without_r3():
    stream = ids("FB", "SO", *BLOCK * 3)
    assert first_veto(guard("r1"), stream) is None


def test_long_period_rows_with_different_text_never_fire():
    blocks = [_paragraph([1, 2, 3, 4] * 7 + [k]) for k in (5, 6, 7, 1)]
    stream = ids("FB", "SO", *[t for b in blocks for t in b])
    assert first_veto(guard("r1+r3"), stream) is None


def test_long_period_mutant_blind_to_text_fires_on_rows_with_different_text():
    blocks = [_paragraph([1, 2, 3, 4] * 7 + [k]) for k in (5, 6, 7, 1)]
    stream = ids("FB", "SO", *[t for b in blocks for t in b])
    assert first_veto(mutant(TextBlindMutant, "r1+r3"), stream) is not None


def test_long_period_mutant_that_counts_late_misses_the_block_loop():
    stream = ids("FB", "SO", *BLOCK * 3)
    assert first_veto(mutant(LateByOneMutant, "r1+r3"), stream) is None


# ---------------------------------------------------------------------------
# R2 rewind
# ---------------------------------------------------------------------------


def logits_preferring(*ranked: int) -> torch.Tensor:
    row = torch.zeros(VOCAB.ranges.total_count)
    for rank, packed_id in enumerate(ranked):
        row[packed_id] = 100.0 - rank
    return row


class _State:
    mode = "text"  # never structure: keeps R4 and close recovery out of these unit tests
    empty_paragraph_run = 0


def _decide(g, candidate: int, legal: list[int], *, step: int = 0):
    return g.decide(logits_preferring(candidate), legal, domain=None, state=_State(), step=step)


def _feed(g, stream):
    for x in stream:
        g.observe(x)


def test_rewind_goes_back_to_the_table_open_and_bans_it(monkeypatch):
    # FB SO PO PC (0..3), TO at 4, RO at 5, cells from 6.
    g = guard("r2")
    monkeypatch.setattr(g.v2, "_close_recovery", lambda *a, **k: None)
    _feed(g, ids("FB", "SO", "PO", "PC", "TO", "RO", *EMPTY_CELL * 3))
    co = ids("CO")[0]
    decision = _decide(g, co, [co, ids("RC")[0]])
    assert decision == v3.Rewind(
        position=4, banned=ids("TO")[0], rule="unit_cap", period=4, count=3
    )


def test_rewind_inside_a_table_with_content_rewinds_to_the_first_empty_row(monkeypatch):
    content_row = ["RO", "CO", "PO", "RN", "TB", 1, "TE", "RNC", "PC", "CC", "RC"]
    empty_row = ["RO", *EMPTY_CELL, "RC"]
    g = guard("r2", max_rows_per_table=HIGH)
    monkeypatch.setattr(g.v2, "_close_recovery", lambda *a, **k: None)
    # FB SO TO = 3, content row 3..13, empty rows start at 14.
    _feed(g, ids("FB", "SO", "TO", *content_row, *empty_row * 3))
    ro = ids("RO")[0]
    decision = _decide(g, ro, [ro, ids("TC")[0]])
    assert (decision.position, decision.banned) == (14, ro)


def test_rewind_to_rebuilds_detection_state_and_keeps_bans(monkeypatch):
    g = guard("r2")
    monkeypatch.setattr(g.v2, "_close_recovery", lambda *a, **k: None)
    stream = ids("FB", "SO", "PO", "PC", "TO", "RO", *EMPTY_CELL * 3)
    _feed(g, stream)
    co = ids("CO")[0]
    decision = _decide(g, co, [co])
    g.rewind_to(decision)
    fresh = guard("r2")
    _feed(fresh, stream[:4])
    assert g._hist == fresh._hist and g._runs == fresh._runs
    assert g.v2.unit_counts == fresh.v2.unit_counts
    assert g.bans == {4: {ids("TO")[0]}}
    assert g.counters["rewind"] == 1 and g.rewinds == 1
    # the ban narrows the legal set at position 4: TO is excluded
    to, po = ids("TO", "PO")
    assert _decide(g, to, [to, po]) == po


def test_rewind_falls_back_to_veto_after_max_rewinds(monkeypatch):
    g = guard("r2", max_rewinds=1)
    monkeypatch.setattr(g.v2, "_close_recovery", lambda *a, **k: None)
    g.rewinds = 1
    _feed(g, ids("FB", "SO", "PO", "PC", "TO", "RO", *EMPTY_CELL * 3))
    co, rc = ids("CO", "RC")
    assert _decide(g, co, [co, rc]) == rc
    assert g.counters["rewind_exhausted"] == 1 and g.counters["unit_cap"] == 1


def test_r1_arm_vetoes_where_r2_would_rewind(monkeypatch):
    g = guard("r1")
    monkeypatch.setattr(g.v2, "_close_recovery", lambda *a, **k: None)
    _feed(g, ids("FB", "SO", "PO", "PC", "TO", "RO", *EMPTY_CELL * 3))
    co, rc = ids("CO", "RC")
    assert _decide(g, co, [co, rc], step=18) == rc
    assert g.interventions == [
        {
            "step": 18,
            "rule": "unit_cap",
            "greedy": co,
            "chosen": rc,
            "vetoed": [co],
            "period": 4,
            "count": 3,
        }
    ]
    assert g.loop_interventions() == 1


# ---------------------------------------------------------------------------
# R4 force content
# ---------------------------------------------------------------------------

BASE = build_controller_for_profile(VOCAB, STANDALONE_V1_CAPABILITY_PROFILE)
FORCE = v3.ForceContentController.wrap(BASE)


def _run(controller, stream):
    state = controller.fresh(controller.capability_profile_id)
    for x in stream:
        state = controller.step(state, VOCAB.unpack(x))
    return state


FOUR_EMPTY = ["FB", "SO", *["PO", "PC"] * 4]


def test_base_grammar_forbids_paragraph_open_at_the_bound():
    state = _run(BASE, ids(*FOUR_EMPTY))
    assert ids("PO")[0] not in _legal_packed_ids(BASE, state, VOCAB)
    assert not v3.force_content_active(_run(BASE, ids("FB", "SO", *["PO", "PC"] * 3)))
    assert v3.force_content_active(state)


def test_force_content_keeps_paragraph_open_and_forbids_the_empty_close():
    state = _run(FORCE, ids(*FOUR_EMPTY))
    po, pc, rn = ids("PO", "PC", "RN")
    assert po in _legal_packed_ids(FORCE, state, VOCAB)
    opened = FORCE.step(state, VOCAB.unpack(po))
    legal = _legal_packed_ids(FORCE, opened, VOCAB)
    assert pc not in legal and rn in legal
    with pytest.raises(CompositeGrammarViolation):
        FORCE.step(opened, VOCAB.unpack(pc))
    # content resets the run; the close is legal again after it
    after_text = _run(FORCE, ids(*FOUR_EMPTY, "PO", "RN", "TB", 1, "TE", "RNC"))
    assert pc in _legal_packed_ids(FORCE, after_text, VOCAB)


def test_force_content_below_the_bound_is_the_base_domain():
    stream = ids("FB", "SO", *["PO", "PC"] * 3, "PO", "RN", "TB", 1, "TE", "RNC", "PC", "TO", "RO")
    b_state = BASE.fresh(BASE.capability_profile_id)
    f_state = FORCE.fresh(FORCE.capability_profile_id)
    for x in stream:
        assert _legal_packed_ids(BASE, b_state, VOCAB) == _legal_packed_ids(FORCE, f_state, VOCAB)
        b_state = BASE.step(b_state, VOCAB.unpack(x))
        f_state = FORCE.step(f_state, VOCAB.unpack(x))


def test_force_content_is_counted_as_its_own_rule_not_a_loop(monkeypatch):
    g = guard("r1+r4", text_free_unit_cap=10)
    monkeypatch.setattr(g.v2, "_close_recovery", lambda *a, **k: None)
    state = _run(FORCE, ids(*FOUR_EMPTY))
    _feed(g, ids(*FOUR_EMPTY))
    po = ids("PO")[0]
    legal = _legal_packed_ids(FORCE, state, VOCAB)
    assert (
        g.decide(logits_preferring(po), legal, domain=FORCE.allowed(state), state=state, step=10)
        == po
    )
    assert g.counters["force_content"] == 1
    assert g.loop_interventions() == 0
