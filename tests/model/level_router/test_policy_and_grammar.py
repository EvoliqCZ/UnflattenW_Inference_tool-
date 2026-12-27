"""RFC007 (PROPOSED) level-router policy and grammar-state tracker.

Pure data + pure functions -- no torch, no gradient (DEC-047 condition 5).
"""

from __future__ import annotations

import dataclasses

import pytest

from unflatten.model import events_vocab
from unflatten.model.composite_vocab import QwenRef, StructuralRef, pack, packed_ranges
from unflatten.model.level_router.grammar_state import (
    GrammarState,
    GrammarTrace,
    grammar_state_ids,
    num_grammar_states,
)
from unflatten.model.level_router.policy import (
    LEVEL_ROUTER_POLICY_V0_PROPOSED,
    LevelRouterPolicy,
    LevelRouterPolicyError,
    level_router_policy_from_payload,
)

_RANGES = packed_ranges(12)


def _s(name: str) -> int:
    return pack(StructuralRef(events_vocab.TOKEN_IDS[name]), _RANGES)


def _q(native: int) -> int:
    return pack(QwenRef(native), _RANGES)


def _policy(**overrides) -> LevelRouterPolicy:
    return dataclasses.replace(LEVEL_ROUTER_POLICY_V0_PROPOSED, **overrides)


# --- policy ----------------------------------------------------------------


def test_proposed_policy_is_marked_proposed_not_ratified():
    assert LEVEL_ROUTER_POLICY_V0_PROPOSED.status == "PROPOSED"


def test_policy_hash_pinned_literal():
    """A pinned literal, not re-derived from the source under test (repo
    lesson "self-referential fixture"): any field or encoding change to the
    PROPOSED policy must be a visible edit here."""
    assert LEVEL_ROUTER_POLICY_V0_PROPOSED.policy_hash() == (
        "sha256:f2933ba46570b949185a67158e06d84e9ae437f169cf8607803a394e3a4a1ebb"
    )


def test_policy_payload_round_trips_and_hash_is_stable():
    payload = LEVEL_ROUTER_POLICY_V0_PROPOSED.to_payload()
    again = level_router_policy_from_payload(payload)
    assert again == LEVEL_ROUTER_POLICY_V0_PROPOSED
    assert again.policy_hash() == LEVEL_ROUTER_POLICY_V0_PROPOSED.policy_hash()


def test_policy_hash_moves_with_every_topology_field():
    base = LEVEL_ROUTER_POLICY_V0_PROPOSED.policy_hash()
    for change in (
        {"memory_dim": 128},
        {"num_heads": 2},
        {"level_names": ("final", "deepstack.0")},
        {"state_containers": ("table", "cell")},
        {"state_embedding_dim": 16},
        {"router_temperature_milli": 500},
        {"status": "RATIFIED"},
    ):
        assert _policy(**change).policy_hash() != base, change


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"level_names": ()}, "level_names"),
        ({"level_names": ("final", "final")}, "duplicate"),
        ({"level_names": ("final", "aligner")}, "aligner"),
        ({"level_names": ("deepstack.x",)}, "deepstack"),
        ({"memory_dim": 0}, "memory_dim"),
        ({"memory_dim": 10, "num_heads": 4}, "divisible"),
        ({"num_heads": 0}, "num_heads"),
        ({"state_containers": ("table", "banana")}, "banana"),
        ({"state_containers": ("cell", "cell")}, "duplicate"),
        ({"state_embedding_dim": 0}, "state_embedding_dim"),
        ({"router_temperature_milli": 0}, "router_temperature_milli"),
        ({"attach_point": "decoder_layer_3"}, "attach_point"),
        ({"status": "DECIDED"}, "status"),
        ({"policy_id": "other"}, "policy_id"),
    ],
)
def test_invalid_policy_is_refused(overrides, match):
    with pytest.raises(LevelRouterPolicyError, match=match):
        _policy(**overrides)


def test_payload_with_unknown_key_is_refused():
    payload = LEVEL_ROUTER_POLICY_V0_PROPOSED.to_payload()
    payload["top_k"] = 1
    with pytest.raises(LevelRouterPolicyError, match="top_k"):
        level_router_policy_from_payload(payload)


def test_deepstack_level_indices_are_reported():
    assert LEVEL_ROUTER_POLICY_V0_PROPOSED.deepstack_level_indices() == (0, 1, 2)
    assert _policy(level_names=("final",)).deepstack_level_indices() == ()


# --- grammar state -----------------------------------------------------------


def test_num_states_formula():
    policy = _policy(state_containers=("table", "cell"))
    # (containers + "other") x in_text x in_table
    assert num_grammar_states(policy) == 3 * 2 * 2


def test_empty_state_is_zero():
    assert GrammarState.initial().state_id(LEVEL_ROUTER_POLICY_V0_PROPOSED) == 0


def test_table_cell_text_states_differ_and_nest():
    policy = _policy(state_containers=("table", "row", "cell", "paragraph"))
    ids = [
        _s("DOCUMENT_OPEN"),
        _s("TABLE_OPEN"),
        _s("ROW_OPEN"),
        _s("CELL_OPEN"),
        _s("PARAGRAPH_OPEN"),
        _s("TEXT_BEGIN"),
        _q(3),
        _s("TEXT_END"),
        _s("PARAGRAPH_CLOSE"),
        _s("CELL_CLOSE"),
        _s("ROW_CLOSE"),
        _s("TABLE_CLOSE"),
        _s("PARAGRAPH_OPEN"),
        _s("TEXT_BEGIN"),
    ]
    got = grammar_state_ids(ids, _RANGES, policy)
    assert len(got) == len(ids)
    states = [GrammarState.initial()]
    for token in ids:
        states.append(states[-1].advance(token, _RANGES))
    # positions: after TABLE_OPEN / CELL_OPEN / TEXT_BEGIN in cell / body TEXT_BEGIN
    table, cell, cell_text, body_text = got[1], got[3], got[5], got[13]
    assert len({table, cell, cell_text, body_text}) == 4
    assert states[6].in_text and states[6].innermost == "paragraph" and states[6].in_table
    assert not states[13].in_table and states[14].in_text
    # the Qwen text token inside TEXT_BEGIN..TEXT_END keeps the text state
    assert got[6] == got[5]
    # after TABLE_CLOSE the state returns to the document-level state
    assert got[11] == got[0]


def test_container_not_listed_falls_back_to_nearest_listed_ancestor():
    policy = _policy(state_containers=("paragraph",))
    ids = [_s("PARAGRAPH_OPEN"), _s("RUN_OPEN"), _s("HYPERLINK_OPEN")]
    got = grammar_state_ids(ids, _RANGES, policy)
    assert got[0] == got[1] == got[2] != 0


def test_suspend_and_resume_pop_and_push():
    policy = _policy(state_containers=("table", "cell"))
    ids = [_s("TABLE_OPEN"), _s("SUSPEND_NODE(table)"), _s("RESUME_NODE(table)")]
    got = grammar_state_ids(ids, _RANGES, policy)
    assert got[1] == 0
    assert got[0] == got[2] != 0


def test_unmatched_close_is_ignored_not_raised():
    """Free-running decode is grammar-constrained, but the tracker must stay
    total on any id sequence: an unmatched close changes nothing."""
    policy = _policy(state_containers=("cell",))
    got = grammar_state_ids([_s("CELL_CLOSE"), _q(1)], _RANGES, policy)
    assert got == [0, 0]


def test_trace_matches_batch_function_and_rolls_back():
    policy = LEVEL_ROUTER_POLICY_V0_PROPOSED
    ids = [_s("TABLE_OPEN"), _s("ROW_OPEN"), _s("CELL_OPEN"), _s("TEXT_BEGIN"), _q(2)]
    trace = GrammarTrace.start()
    seen = []
    for token in ids:
        trace = trace.advance(token, _RANGES)
        seen.append(trace.state.state_id(policy))
    assert seen == grammar_state_ids(ids, _RANGES, policy)
    assert trace.length == len(ids)
    back = trace.back(2)
    assert back.length == 3
    assert back.state.state_id(policy) == seen[2]
    with pytest.raises(ValueError, match="back"):
        trace.back(6)
    assert trace.back(0) is trace
