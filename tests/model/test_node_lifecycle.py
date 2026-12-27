"""M3 item 2: local node slots/anchors (design §5.4 D4)."""

from __future__ import annotations

import pytest

from unflatten.model.node_lifecycle import (
    NodeLifecycleError,
    NodeLifecycleTracker,
    NodeState,
)


def test_open_creates_root_node_with_no_parent():
    tracker = NodeLifecycleTracker()
    state = tracker.open("document", event_index=0)
    assert state.local_node_id == "n0"
    assert state.slot_kind == "opened_node"
    assert state.parent_local_node_id is None
    assert state.open_event_index == 0
    assert state.close_event_index is None


def test_nested_open_derives_parent_from_local_stack_only():
    tracker = NodeLifecycleTracker()
    doc = tracker.open("document", event_index=0)
    section = tracker.open("section", event_index=1)
    paragraph = tracker.open("paragraph", event_index=2)
    assert section.parent_local_node_id == doc.local_node_id
    assert paragraph.parent_local_node_id == section.local_node_id


def test_leaf_does_not_push_onto_open_stack():
    tracker = NodeLifecycleTracker()
    tracker.open("document", event_index=0)
    run = tracker.open("run", event_index=1)
    leaf = tracker.leaf("line_break", event_index=2)
    assert leaf.slot_kind == "leaf"
    assert leaf.parent_local_node_id == run.local_node_id
    assert leaf.leaf_event_index == 2
    assert leaf.open_event_index is None
    # Closing "run" must close the run frame, not the leaf (leaf was never pushed).
    closed = tracker.close(event_index=3)
    assert closed.local_node_id == run.local_node_id


def test_close_seals_open_event_and_pops_stack():
    tracker = NodeLifecycleTracker()
    doc = tracker.open("document", event_index=0)
    closed = tracker.close(event_index=1)
    assert closed.local_node_id == doc.local_node_id
    assert closed.close_event_index == 1
    # sealed in place -- tracker.states reflects the update, not a stale copy.
    assert tracker.states[0].close_event_index == 1


def test_close_with_nothing_open_raises_node_lifecycle_error():
    tracker = NodeLifecycleTracker()
    with pytest.raises(NodeLifecycleError):
        tracker.close(event_index=0)


def test_local_node_ids_are_assigned_in_acceptance_order():
    tracker = NodeLifecycleTracker()
    tracker.open("document", event_index=0)
    tracker.open("section", event_index=1)
    tracker.leaf("page_break", event_index=2)
    ids = [s.local_node_id for s in tracker.states]
    assert ids == ["n0", "n1", "n2"]


def test_apply_structural_token_routes_open_leaf_close_and_ignores_controls():
    tracker = NodeLifecycleTracker()
    doc_state = tracker.apply_structural_token("DOCUMENT_OPEN", event_index=0)
    assert isinstance(doc_state, NodeState)
    assert doc_state.node_type == "document"

    none_result = tracker.apply_structural_token("TEXT_BEGIN", event_index=1)
    assert none_result is None

    closed = tracker.apply_structural_token("DOCUMENT_CLOSE", event_index=2)
    assert closed.local_node_id == doc_state.local_node_id
    assert closed.close_event_index == 2


def test_apply_structural_token_resume_creates_continuation_proxy_once():
    tracker = NodeLifecycleTracker()
    resumed = tracker.apply_structural_token("RESUME_NODE(document)", event_index=0)
    assert resumed.slot_kind == "continuation_proxy"
    assert resumed.node_type == "document"
    assert resumed.resume_event_index == 0
    assert resumed.open_event_index is None
    # Not double-created: exactly one node state exists for it.
    assert len(tracker.states) == 1
    assert tracker.states[0].local_node_id == resumed.local_node_id


def test_apply_structural_token_suspend_pops_without_sealing_close():
    tracker = NodeLifecycleTracker()
    resumed = tracker.apply_structural_token("RESUME_NODE(document)", event_index=0)
    suspended = tracker.apply_structural_token("SUSPEND_NODE(document)", event_index=1)
    assert suspended.local_node_id == resumed.local_node_id
    assert suspended.close_event_index is None
    # Popped off the local open stack: a further close() has nothing to pop.
    with pytest.raises(NodeLifecycleError):
        tracker.close(event_index=2)


def test_anchor_is_stored_verbatim_when_provided():
    import torch

    tracker = NodeLifecycleTracker()
    anchor = torch.randn(4)
    state = tracker.open("document", event_index=0, anchor=anchor)
    assert torch.equal(state.anchor, anchor)
