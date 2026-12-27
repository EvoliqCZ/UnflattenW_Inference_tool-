"""`LoopGuardV1.snapshot`/`LoopGuardV2.snapshot` (2026-09-28): a cheap
replacement for `copy.deepcopy` in speculative decode's per-position guard
bookkeeping (`decode_integration.py`'s `_guard_snapshot`,
`docs/runs/dspark-rehearsal-2026-09-27.md` §9 point 4).

`LoopGuardV2.snapshot` deliberately shares its memoisation caches
(`_tokens`/`_windows`/`_anchors`) with the clone instead of copying them --
these tests pin that sharing (by identity) and that it never leaks into the
guard's actual DECODE state (`_hist`, `counters`, `interventions`, ...),
which must be fully independent between original and clone.
"""

from __future__ import annotations

from unflatten.model.free_running_decode import LoopGuardV1, LoopGuardV2
from unflatten.model.loop_guard_v2_caps import parse_loop_guard_v2_caps

from .loop_guard_v2_fixtures import caps_payload, make_vocabulary, pack, qwen

VOCAB = make_vocabulary()


def _caps():
    return parse_loop_guard_v2_caps(
        caps_payload(text_run_cap=1000, periodic_cap={p: 1000 for p in range(1, 33)}),
        origin="fixture",
    )


def _guard() -> LoopGuardV2:
    return LoopGuardV2(ranges=VOCAB.ranges, caps=_caps())


def test_loop_guard_v2_snapshot_copies_decode_state_independently() -> None:
    guard = _guard()
    for token in (qwen(1, VOCAB), qwen(1, VOCAB), qwen(2, VOCAB)):
        guard.observe(token)
    clone = guard.snapshot()

    # Further mutation of either guard's decode state must not leak into
    # the other -- this is the correctness bar a `_hist`/`counters` alias
    # would silently break.
    guard.observe(qwen(3, VOCAB))
    clone.observe(qwen(4, VOCAB))

    assert guard._hist != clone._hist
    assert guard._hist[:-1] == clone._hist[:-1]
    assert guard.counters is not clone.counters
    assert guard.interventions is not clone.interventions
    assert guard.unit_counts is not clone.unit_counts
    assert guard.max_anchor_count is not clone.max_anchor_count


def test_loop_guard_v2_snapshot_shares_memoisation_caches_by_reference() -> None:
    guard = _guard()
    guard.observe(qwen(1, VOCAB))
    clone = guard.snapshot()

    # The memo caches are the exact objects `copy.deepcopy` used to spend
    # its time walking -- proving identity (not just equal contents) pins
    # that this cost is gone.
    assert clone._tokens is guard._tokens
    assert clone._windows is guard._windows
    assert clone._anchors is guard._anchors

    # A cache entry computed on either object after the snapshot is visible
    # from the other -- by construction (shared dict), and harmless because
    # `_token`/`_window`/`_anchor` are pure functions of their argument.
    guard._token(pack("TAB", VOCAB))
    assert pack("TAB", VOCAB) in clone._tokens


def test_loop_guard_v2_snapshot_matches_deepcopy_observable_state() -> None:
    """The clone must decide identically to a `copy.deepcopy` of the same
    guard -- the fix changes HOW the copy is made, never WHAT state it
    carries."""
    import copy

    guard = _guard()
    for token in (qwen(1, VOCAB), qwen(1, VOCAB), qwen(2, VOCAB), qwen(1, VOCAB)):
        guard.observe(token)
    deep = copy.deepcopy(guard)
    clone = guard.snapshot()

    def state(g: LoopGuardV2) -> tuple:
        return (
            tuple(g._hist), tuple(g._runs), dict(g.unit_counts), g._text_run_token,
            g._text_run_len, dict(g.counters), [dict(i) for i in g.interventions],
            g.max_text_run, dict(g.max_anchor_count),
        )

    assert state(clone) == state(deep)


def test_loop_guard_v1_snapshot_copies_state_independently() -> None:
    guard = LoopGuardV1()
    guard.observe("TAB")
    guard.observe("TAB")
    clone = guard.snapshot()

    guard.observe("TAB")
    clone.observe("PARAGRAPH_OPEN")

    assert guard._tab_run == 3
    assert clone._tab_run == 0
    assert guard.counters is not clone.counters


def test_loop_guard_v1_snapshot_matches_deepcopy_observable_state() -> None:
    import copy

    guard = LoopGuardV1()
    guard.observe("TAB")
    guard.observe("TAB")
    deep = copy.deepcopy(guard)
    clone = guard.snapshot()

    def state(g: LoopGuardV1) -> tuple:
        return (
            g._tab_run, g._ep_run, g._er_run, g._awaiting_paragraph_close,
            g._row_state, g._row_cells, g._structural_since_text, g._last_name,
            dict(g.counters),
        )

    assert state(clone) == state(deep)
