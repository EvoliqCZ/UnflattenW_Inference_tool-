"""`LoopGuardV3.snapshot` (speculative decode's rollback copy): independent
decode state, shared v2 memoisation caches."""

from __future__ import annotations

import copy

import pytest

pytest.importorskip("torch")

from unflatten.model import loop_guard_v3 as v3  # noqa: E402

from .test_loop_guard_v3 import EMPTY_CELL, _decide, _feed, guard, ids  # noqa: E402

STREAM = ("FB", "SO", "PO", "PC", "TO", "RO", *EMPTY_CELL * 3)


def _rewound_guard(monkeypatch) -> v3.LoopGuardV3:
    """r2 guard after one rewind_to: bans, rewinds, counters, interventions set."""
    g = guard("r2")
    monkeypatch.setattr(g.v2, "_close_recovery", lambda *a, **k: None)
    _feed(g, ids(*STREAM))
    co = ids("CO")[0]
    g.rewind_to(_decide(g, co, [co, ids("RC")[0]]))
    # rewind_to swapped in a fresh v2; keep close recovery out of the picture
    monkeypatch.setattr(g.v2, "_close_recovery", lambda *a, **k: None)
    _feed(g, ids("TO", "RO", "CO"))
    return g


def _state(g: v3.LoopGuardV3) -> tuple:
    return (
        tuple(g._hist),
        tuple(g._runs),
        [list(t) for t in g._tables],
        {p: set(b) for p, b in g.bans.items()},
        g.rewinds,
        dict(g.counters),
        copy.deepcopy(g.interventions),
        tuple(g.v2._hist),
        dict(g.v2.counters),
        copy.deepcopy(g.v2.interventions),
    )


def test_loop_guard_v3_snapshot_copies_decode_state_independently(monkeypatch):
    g = _rewound_guard(monkeypatch)
    g.interventions.append({"step": 1, "rule": "unit_cap", "vetoed": [7]})
    before = _state(g)
    clone = g.snapshot()

    # in-place mutation first (rewind_to rebinds bans/_tables and would hide aliasing)
    g.bans[next(iter(g.bans))].add(12345)
    g.counters["noop"] += 1
    g.interventions[-1]["vetoed"].append(8)
    g._tables[-1].append(99)
    g.observe(ids("PO")[0])
    g.rewind_to(v3.Rewind(position=2, banned=ids("PO")[0], rule="unit_cap", period=4, count=3))

    assert _state(clone) == before


def test_loop_guard_v3_snapshot_decides_like_the_original(monkeypatch):
    g = _rewound_guard(monkeypatch)
    clone = g.snapshot()
    monkeypatch.setattr(clone.v2, "_close_recovery", lambda *a, **k: None)
    legal = ids("TO", "PO", "CO", "RC")
    for candidate in legal:
        assert _decide(clone, candidate, legal, step=7) == _decide(g, candidate, legal, step=7)
    assert clone.record() == g.record()


def test_loop_guard_v3_snapshot_matches_deepcopy_observable_state(monkeypatch):
    g = _rewound_guard(monkeypatch)
    assert _state(g.snapshot()) == _state(copy.deepcopy(g))


def test_loop_guard_v3_snapshot_shares_v2_memoisation_caches(monkeypatch):
    g = _rewound_guard(monkeypatch)
    clone = g.snapshot()
    assert clone.v2._tokens is g.v2._tokens
    assert clone.v2._windows is g.v2._windows
    assert clone.v2._anchors is g.v2._anchors
    assert clone.v2 is not g.v2
