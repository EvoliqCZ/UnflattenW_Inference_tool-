"""RFC007 in the resident runtime / service: a checkpoint decides whether the
router is built, and the runtime refuses what it cannot serve correctly."""

from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.candidate_loader import build_stub_qwen_candidate  # noqa: E402
from unflatten.model.candidate_runtime import (  # noqa: E402
    CandidateRuntimeIdentityMismatch,
    build_candidate_model,
    runtime_level_router_policy,
)
from unflatten.model.level_router.policy import LEVEL_ROUTER_POLICY_V0_PROPOSED  # noqa: E402

_RATIFIED = dataclasses.replace(
    LEVEL_ROUTER_POLICY_V0_PROPOSED,
    status="RATIFIED",
    memory_dim=8,
    num_heads=2,
    state_embedding_dim=4,
)
_DEEPSTACK_TAP = "pooler_output+deepstack:5,11,17"


def _candidate():
    return build_stub_qwen_candidate(visual_hidden_size=6, hidden_size=8, vocab_size=12, seed=0)


def test_v15b_checkpoint_without_router_key_builds_the_plain_model():
    assert runtime_level_router_policy({"model_state_dict": {}}) is None
    model = build_candidate_model(_candidate(), torch.device("cpu"))
    assert model.level_router is None


def test_router_checkpoint_with_deepstack_tap_builds_the_router():
    state = {"level_router_policy": _RATIFIED.to_payload(), "visual_feature_tap": _DEEPSTACK_TAP}
    policy = runtime_level_router_policy(state)
    assert policy == _RATIFIED
    model = build_candidate_model(_candidate(), torch.device("cpu"), level_router_policy=policy)
    assert model.level_router is not None
    assert not model.training


def test_router_checkpoint_without_deepstack_levels_is_refused():
    """The router reads the DeepStack levels as memories; a checkpoint whose
    tap declares only pooler_output (or none: every v15b checkpoint) cannot
    have been trained with it and is refused before any GPU load."""
    for tap in (None, "pooler_output"):
        state = {"level_router_policy": _RATIFIED.to_payload()}
        if tap is not None:
            state["visual_feature_tap"] = tap
        with pytest.raises(CandidateRuntimeIdentityMismatch, match="visual_feature_tap"):
            runtime_level_router_policy(state)


def test_router_checkpoint_with_a_proposed_policy_is_refused():
    state = {
        "level_router_policy": dataclasses.replace(_RATIFIED, status="PROPOSED").to_payload(),
        "visual_feature_tap": _DEEPSTACK_TAP,
    }
    with pytest.raises(CandidateRuntimeIdentityMismatch, match="PROPOSED"):
        runtime_level_router_policy(state)


def test_router_checkpoint_with_a_malformed_policy_is_refused():
    payload = {**_RATIFIED.to_payload(), "top_k": 2}
    state = {"level_router_policy": payload, "visual_feature_tap": _DEEPSTACK_TAP}
    with pytest.raises(CandidateRuntimeIdentityMismatch, match="level_router_policy"):
        runtime_level_router_policy(state)


def test_router_weights_never_load_into_a_plain_model():
    """The other direction is the strict load: a router checkpoint whose
    policy key was stripped cannot silently drop the router's weights."""
    candidate = _candidate()
    routed = build_candidate_model(candidate, torch.device("cpu"), level_router_policy=_RATIFIED)
    plain = build_candidate_model(candidate, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="level_router"):
        plain.load_state_dict(routed.state_dict(), strict=True)
