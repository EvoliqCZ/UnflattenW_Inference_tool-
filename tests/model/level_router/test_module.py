"""RFC007 variant B reader/router module on tiny CPU tensors (DEC-047 condition 5).

The one "training" here is a toy regression over a few hundred CPU steps on
an 8-dim module -- the router-conditioning evidence the RFC asks for, not a
model run.
"""

from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.level_router.module import (  # noqa: E402
    DocumentLevelRouter,
    LevelRouterInputMissing,
    gather_level_features,
)
from unflatten.model.level_router.policy import LEVEL_ROUTER_POLICY_V0_PROPOSED  # noqa: E402

_VISUAL_DIM = 6
_D_MODEL = 8


def _policy(**overrides):
    base = dict(memory_dim=8, num_heads=2, state_embedding_dim=4)
    base.update(overrides)
    return dataclasses.replace(LEVEL_ROUTER_POLICY_V0_PROPOSED, **base)


def _router(policy=None, seed=0):
    torch.manual_seed(seed)
    return DocumentLevelRouter(
        d_model=_D_MODEL, visual_dim=_VISUAL_DIM, policy=policy or _policy()
    )


def _features(batch=2, tokens=5, lengths=(5, 3), levels=3, seed=1):
    torch.manual_seed(seed)
    final = torch.randn(batch, tokens, _VISUAL_DIM)
    total = sum(lengths)
    deepstack = tuple(torch.randn(total, _VISUAL_DIM) for _ in range(levels))
    return final, torch.tensor(lengths), deepstack


def _perturb(module, seed=3):
    torch.manual_seed(seed)
    with torch.no_grad():
        for param in module.parameters():
            param.add_(0.5 * torch.randn_like(param))


def test_step0_output_is_exactly_zero():
    router = _router()
    final, lengths, deepstack = _features()
    levels, padding = gather_level_features(
        router.policy,
        visual_features=final,
        visual_valid_lengths=lengths,
        deepstack_visual_embeds=deepstack,
    )
    memory = router.build_memory(levels, padding)
    hidden = torch.randn(2, 7, _D_MODEL)
    state_ids = torch.randint(0, router.num_states, (2, 7))
    out = router(hidden, state_ids, memory)
    assert torch.equal(out.delta, torch.zeros_like(out.delta))
    assert out.level_weights.shape == (2, 7, 4)
    assert torch.allclose(out.level_weights.sum(-1), torch.ones(2, 7))


def test_gather_scatters_flat_deepstack_rows_into_padded_page_grid():
    final, lengths, deepstack = _features()
    levels, padding = gather_level_features(
        _policy(),
        visual_features=final,
        visual_valid_lengths=lengths,
        deepstack_visual_embeds=deepstack,
    )
    assert len(levels) == 4
    assert torch.equal(levels[0], final)
    # page 0 owns flat rows 0..4, page 1 owns rows 5..7 (row-major scatter order)
    assert torch.equal(levels[1][0], deepstack[0][:5])
    assert torch.equal(levels[1][1, :3], deepstack[0][5:8])
    assert torch.equal(levels[1][1, 3:], torch.zeros(2, _VISUAL_DIM))
    assert padding.tolist() == [[False] * 5, [False, False, False, True, True]]


def test_gather_refuses_missing_or_short_deepstack_levels():
    final, lengths, deepstack = _features(levels=2)
    with pytest.raises(LevelRouterInputMissing, match="deepstack_visual_embeds"):
        gather_level_features(
            _policy(),
            visual_features=final,
            visual_valid_lengths=lengths,
            deepstack_visual_embeds=None,
        )
    with pytest.raises(LevelRouterInputMissing, match="deepstack.2"):
        gather_level_features(
            _policy(),
            visual_features=final,
            visual_valid_lengths=lengths,
            deepstack_visual_embeds=deepstack,
        )


def test_gather_refuses_row_count_mismatch():
    final, lengths, deepstack = _features()
    bad = (deepstack[0][:-1], deepstack[1], deepstack[2])
    with pytest.raises(LevelRouterInputMissing, match="rows"):
        gather_level_features(
            _policy(),
            visual_features=final,
            visual_valid_lengths=lengths,
            deepstack_visual_embeds=bad,
        )


def test_final_only_policy_needs_no_deepstack():
    final, lengths, _ = _features()
    levels, _ = gather_level_features(
        _policy(level_names=("final",)),
        visual_features=final,
        visual_valid_lengths=lengths,
        deepstack_visual_embeds=None,
    )
    assert len(levels) == 1


def test_padded_visual_rows_never_reach_the_output():
    router = _router()
    _perturb(router)
    final, lengths, deepstack = _features()
    hidden = torch.randn(2, 4, _D_MODEL)
    state_ids = torch.randint(0, router.num_states, (2, 4))

    def run(final_tensor):
        levels, padding = gather_level_features(
            router.policy,
            visual_features=final_tensor,
            visual_valid_lengths=lengths,
            deepstack_visual_embeds=deepstack,
        )
        return router(hidden, state_ids, router.build_memory(levels, padding)).delta

    changed = final.clone()
    changed[1, 3:] = 1e3  # padding rows of page 1
    assert torch.equal(run(final), run(changed))


def test_each_position_depends_only_on_its_own_hidden_and_state():
    """Causal-safe by construction: the reader attends over the (fixed,
    prefix-computed) visual memory, never across decode positions."""
    router = _router()
    _perturb(router)
    final, lengths, deepstack = _features(batch=1, lengths=(5,))
    levels, padding = gather_level_features(
        router.policy,
        visual_features=final,
        visual_valid_lengths=lengths,
        deepstack_visual_embeds=deepstack,
    )
    memory = router.build_memory(levels, padding)
    hidden = torch.randn(1, 6, _D_MODEL)
    state_ids = torch.randint(0, router.num_states, (1, 6))
    full = router(hidden, state_ids, memory).delta
    for t in range(6):
        single = router(hidden[:, t : t + 1], state_ids[:, t : t + 1], memory).delta
        assert torch.allclose(full[:, t : t + 1], single, atol=1e-6)


def test_level_projections_are_level_specific():
    router = _router()
    assert len(router.level_projections) == 4
    assert router.level_projections[0][1].weight.data_ptr() != (
        router.level_projections[1][1].weight.data_ptr()
    )


# --- router conditioning on a toy task ----------------------------------------


def _toy_train(*, use_state: bool, steps: int = 400, seed: int = 0):
    """Level 0 carries the target for grammar state 1, level 1 for state 2.

    Every token inside one level of one page is the same vector, so the
    attention pattern is irrelevant and the ONLY way to fit both states is
    for the router to weight the right level per state. `use_state=False`
    hides the state (all ids 0) -- the control that shows the test can fail.
    """
    policy = _policy(level_names=("final", "deepstack.0"), router_temperature_milli=1000)
    torch.manual_seed(seed)
    router = DocumentLevelRouter(d_model=_D_MODEL, visual_dim=_VISUAL_DIM, policy=policy)
    target_map = torch.randn(_VISUAL_DIM, _D_MODEL)
    optimizer = torch.optim.Adam(router.parameters(), lr=1e-2)
    generator = torch.Generator().manual_seed(seed + 1)
    batch, tokens = 16, 3
    for _ in range(steps):
        a = torch.randn(batch, 1, _VISUAL_DIM, generator=generator).expand(-1, tokens, -1)
        b = torch.randn(batch, 1, _VISUAL_DIM, generator=generator).expand(-1, tokens, -1)
        lengths = torch.full((batch,), tokens)
        levels, padding = gather_level_features(
            policy,
            visual_features=a.contiguous(),
            visual_valid_lengths=lengths,
            deepstack_visual_embeds=(b.reshape(-1, _VISUAL_DIM),),
        )
        memory = router.build_memory(levels, padding)
        hidden = torch.randn(batch, 2, _D_MODEL, generator=generator)
        state_ids = torch.tensor([[1, 2]] * batch)
        target = torch.stack([a[:, 0] @ target_map, b[:, 0] @ target_map], dim=1)
        out = router(hidden, state_ids if use_state else torch.zeros_like(state_ids), memory)
        loss = torch.nn.functional.mse_loss(out.delta, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        out = router(hidden, state_ids if use_state else torch.zeros_like(state_ids), memory)
    return out.level_weights.mean(0)  # (2 positions, 2 levels)


def test_router_learns_state_conditioned_level_weights_on_toy_task():
    weights = _toy_train(use_state=True)
    assert weights[0, 0] > 0.8, weights  # state 1 -> level "final"
    assert weights[1, 1] > 0.8, weights  # state 2 -> level "deepstack.0"


def test_router_without_state_cannot_separate_levels_control():
    """Control arm: the same toy task with the grammar state hidden. The two
    positions then get (near) identical level weights -- so the positive
    test above is failable, not tautological."""
    weights = _toy_train(use_state=False)
    assert torch.allclose(weights[0], weights[1], atol=0.1), weights
