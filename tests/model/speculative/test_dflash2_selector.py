"""Top-k path selector, candidate lattice and the UBTree selector mapping of `DFlash2Drafter`."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.speculative.dflash import DflashConfig  # noqa: E402
from unflatten.model.speculative.dflash2 import (  # noqa: E402
    DFlash2Drafter,
    DraftLattice,
    TiedTokenFactorizer,
    TopKPathSelector,
    _first_argmax,
    greedy_path,
    pack_prefix_windows,
    ubtree_bigram_selector_state,
)

_VOCAB, _DIM, _WINDOW, _BLOCK, _K = 16, 8, 5, 4, 3


def _config(**overrides) -> DflashConfig:
    defaults = dict(
        hidden_dim=_DIM, d_model=_DIM, vocab_size=_VOCAB, block_size=_BLOCK, variant="dflash2",
        dspark_hidden_taps=(0, 1, 2), dspark_prefix_window=_WINDOW, dspark_v2_n_layers=2,
        dspark_v2_n_heads=2, dspark_v2_n_kv_heads=1, dspark_v2_head_dim=4,
        dspark_v2_ffn_intermediate=6, dflash2_conv_kernel_size=2, dflash2_conv_group_size=2,
        dflash2_selector_rank=4, dflash2_selector_top_k=_K, dflash2_factorizer_hidden_width=6,
    )
    defaults.update(overrides)
    return DflashConfig(**defaults)


def _drafter(*, trained_selector: bool, seed: int = 2) -> DFlash2Drafter:
    torch.manual_seed(seed)
    model = DFlash2Drafter(
        _config(),
        frozen_token_embedding_weight=torch.randn(_VOCAB, _DIM),
        frozen_output_head_weight=torch.randn(_VOCAB, _DIM),
    )
    with torch.no_grad():
        # Every trainable backbone parameter is moved: at init the convolutions are the identity
        # and every block row is mask_embedding, so the candidates would be the same at every
        # position and a predecessor off-by-one could not show.
        for name, param in model.named_parameters():
            if param.requires_grad and not name.startswith("selector."):
                param.copy_(torch.randn_like(param))
        if trained_selector:  # the successor projection starts at zero; move it (and make it loud)
            for param in model.selector.parameters():
                param.copy_(2.0 * torch.randn_like(param))
    return model


def _assert_positions_differ(candidate_ids: torch.Tensor, anchor: int) -> None:
    """Guard for the fixture: neighbouring positions must have different candidates and the
    anchor must not be the top candidate, otherwise a shifted predecessor would go unnoticed."""
    for t in range(1, candidate_ids.shape[0]):
        assert candidate_ids[t].tolist() != candidate_ids[t - 1].tolist(), t
    assert anchor not in candidate_ids[:, 0].tolist()


def _taps(rows: int = 1):
    return torch.randn(rows, 3, _DIM)


def _selector_case(trained: bool = False):
    torch.manual_seed(5)
    selector = TopKPathSelector(_DIM, _DIM, rank=4, width=6)
    if trained:
        with torch.no_grad():
            for param in selector.parameters():
                param.copy_(torch.randn_like(param))
    emb = torch.randn(_VOCAB, _DIM)
    hidden = torch.randn(2, _BLOCK - 1, _DIM)
    unary = torch.randn(2, _BLOCK - 1, _K)
    ids = torch.stack([torch.randperm(_VOCAB)[:_K] for _ in range(2 * (_BLOCK - 1))]).view(
        2, _BLOCK - 1, _K
    )
    pred = torch.randint(0, _VOCAB, (2, _BLOCK - 1))
    return selector, hidden, unary, ids, pred, emb


def test_selector_scores_fresh_selector_equals_unary_logits() -> None:
    selector, hidden, unary, ids, pred, emb = _selector_case()
    out = selector.scores(
        hidden=hidden, unary=unary, candidate_ids=ids, predecessor_ids=pred, embedding_weight=emb
    )
    assert torch.equal(out, unary)


def test_tied_token_factorizer_fresh_successor_output_is_zero() -> None:
    factorizer = TiedTokenFactorizer(_DIM, 6, 4)
    assert not factorizer.successor_mlp.output_projection.weight.any()
    assert factorizer.predecessor_mlp.output_projection.weight.any()


def test_selector_scores_trained_successor_depends_on_predecessor() -> None:
    selector, hidden, unary, ids, pred, emb = _selector_case(trained=True)
    other = (pred + 1) % _VOCAB
    a = selector.scores(
        hidden=hidden, unary=unary, candidate_ids=ids, predecessor_ids=pred, embedding_weight=emb
    )
    b = selector.scores(
        hidden=hidden, unary=unary, candidate_ids=ids, predecessor_ids=other, embedding_weight=emb
    )
    assert not torch.allclose(a, unary, atol=1e-4)
    assert not torch.allclose(a, b, atol=1e-4)


def test_selector_scores_unavailable_predecessor_equals_unary() -> None:
    """P2: id -1 (LABEL_UNAVAILABLE) contributes nothing. Without the mask the correction of row
    0 (clamped) would show up here."""
    selector, hidden, unary, ids, pred, emb = _selector_case(trained=True)
    pred[0, 1] = -1
    out = selector.scores(
        hidden=hidden, unary=unary, candidate_ids=ids, predecessor_ids=pred, embedding_weight=emb
    )
    assert torch.equal(out[0, 1], unary[0, 1])
    assert not torch.allclose(out[0, 0], unary[0, 0], atol=1e-4)  # the other positions still count


def test_selector_scores_very_negative_predecessor_is_masked_not_indexed() -> None:
    """Any negative id is "unavailable"; it must be clamped before the lookup (a raw index of
    -1000 would raise, and -1 would silently read the last row)."""
    selector, hidden, unary, ids, pred, emb = _selector_case(trained=True)
    pred[...] = -1000
    out = selector.scores(
        hidden=hidden, unary=unary, candidate_ids=ids, predecessor_ids=pred, embedding_weight=emb
    )
    assert torch.equal(out, unary)


def test_forward_training_blocks_unavailable_predecessor_gives_no_gradient() -> None:
    model = _drafter(trained_selector=True)
    windows, lengths = pack_prefix_windows([(3, 1)], _WINDOW)
    kwargs = dict(hidden_taps=_taps(), prefix_windows=windows, prefix_lengths=lengths)
    masked = model.forward_training_blocks(
        **kwargs, predecessor_ids=torch.full((1, _BLOCK - 1), -1)
    )
    assert not masked.predecessor_valid.any()
    masked.candidate_scores.sum().backward()
    for name, param in model.selector.named_parameters():
        assert param.grad is None or not param.grad.any(), name
    model.zero_grad()
    live = model.forward_training_blocks(**kwargs, predecessor_ids=torch.full((1, _BLOCK - 1), 2))
    assert live.predecessor_valid.all()
    live.candidate_scores.sum().backward()
    assert model.selector.hidden_projection.weight.grad.abs().sum() > 0


def test_forward_training_blocks_padded_batch_selector_gradients_are_finite() -> None:
    model = _drafter(trained_selector=True)
    windows, lengths = pack_prefix_windows([(), (3, 1), (1, 2, 3, 4, 5)], _WINDOW)
    out = model.forward_training_blocks(
        hidden_taps=_taps(3), prefix_windows=windows, prefix_lengths=lengths,
        predecessor_ids=torch.tensor([[7, 2, 3], [7, -1, 4], [7, 5, 6]]),
    )
    out.candidate_scores.sum().backward()
    for name, param in model.selector.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    assert model.selector.hidden_projection.weight.grad.abs().sum() > 0


def test_forward_training_blocks_shapes_and_candidates_are_descending_unary_top_k() -> None:
    model = _drafter(trained_selector=True)
    windows, lengths = pack_prefix_windows([(3, 1), ()], _WINDOW)
    out = model.forward_training_blocks(
        hidden_taps=_taps(2), prefix_windows=windows, prefix_lengths=lengths,
        predecessor_ids=torch.randint(0, _VOCAB, (2, _BLOCK - 1)),
    )
    assert out.unary_logits.shape == (2, _BLOCK - 1, _VOCAB)
    assert out.candidate_ids.shape == (2, _BLOCK - 1, _K)
    assert out.candidate_scores.shape == (2, _BLOCK - 1, _K)
    unary_at = out.unary_logits.gather(-1, out.candidate_ids)
    assert bool((unary_at[..., :-1] >= unary_at[..., 1:]).all())
    assert bool((out.unary_logits.max(-1).values == unary_at[..., 0]).all())


def test_forward_training_blocks_wrong_predecessor_shape_refused() -> None:
    model = _drafter(trained_selector=False)
    windows, lengths = pack_prefix_windows([()], _WINDOW)
    with pytest.raises(ValueError, match="predecessor_ids"):
        model.forward_training_blocks(
            hidden_taps=_taps(), prefix_windows=windows, prefix_lengths=lengths,
            predecessor_ids=torch.zeros(1, _BLOCK, dtype=torch.long),
        )


@pytest.mark.parametrize("bad", [0, -1, _VOCAB + 1])
def test_draft_block_top_k_out_of_range_refused(bad: int) -> None:
    model = _drafter(trained_selector=False)
    with pytest.raises(ValueError, match="top_k"):
        model.draft_block(hidden_taps=tuple(_taps()[0]), prefix_tokens=(), first_token=1, top_k=bad)


def test_draft_blocks_fresh_selector_equals_unary_argmax_path() -> None:
    model = _drafter(trained_selector=False)
    windows, lengths = pack_prefix_windows([(3, 1, 4), (2,)], _WINDOW)
    taps = _taps(2)
    first = torch.tensor([7, 5])
    out = model.draft_blocks(
        hidden_taps=taps, prefix_windows=windows, prefix_lengths=lengths, first_tokens=first
    )
    assert out.shape == (2, _BLOCK)
    assert out[:, 0].tolist() == [7, 5]
    with torch.no_grad():
        h = model.block_states(
            hidden_taps=taps, prefix_windows=windows, prefix_lengths=lengths
        )[:, 1:]
        argmax = model.output_head(h).argmax(-1)
    assert torch.equal(out[:, 1:], argmax)


def test_greedy_path_lattice_equals_draft_block() -> None:
    for seed in range(2, 6):
        drafter = _drafter(trained_selector=True, seed=seed)
        taps = tuple(torch.randn(_DIM) for _ in range(3))
        lattice = drafter.draft_lattice(hidden_taps=taps, prefix_tokens=(3, 1, 4), first_token=7)
        _assert_positions_differ(lattice.candidate_ids, anchor=7)
        expected = drafter.draft_block(hidden_taps=taps, prefix_tokens=(3, 1, 4), first_token=7)
        assert greedy_path(lattice) == expected, seed
        assert expected[0] == 7 and len(expected) == _BLOCK
    assert lattice.edge_logits.shape == (_BLOCK - 1, _K, _K)
    assert lattice.candidate_ids.shape == (_BLOCK - 1, _K)
    assert lattice.unary_logits.dtype == torch.float32 == lattice.edge_logits.dtype


def test_greedy_path_trained_selector_differs_from_unary_argmax_somewhere() -> None:
    """Guards the equality test above: the selector must actually move the path."""
    moved = 0
    for seed in range(8):
        drafter = _drafter(trained_selector=True, seed=seed)
        taps = tuple(torch.randn(_DIM) for _ in range(3))
        lattice = drafter.draft_lattice(hidden_taps=taps, prefix_tokens=(3,), first_token=7)
        unary_path = (7,) + tuple(int(i) for i in lattice.candidate_ids[:, 0])
        moved += greedy_path(lattice) != unary_path
    assert moved > 0


def test_draft_lattice_unary_logits_are_output_head_at_candidates_descending() -> None:
    drafter = _drafter(trained_selector=True)
    taps = tuple(torch.randn(_DIM) for _ in range(3))
    lattice = drafter.draft_lattice(hidden_taps=taps, prefix_tokens=(3, 1), first_token=7)
    stacked, windows, lengths = drafter._single_example(taps, (3, 1))
    with torch.no_grad():
        h = drafter.block_states(
            hidden_taps=stacked, prefix_windows=windows, prefix_lengths=lengths
        )[0, 1:]
        full = drafter.output_head(h)
    assert torch.allclose(lattice.unary_logits, full.gather(-1, lattice.candidate_ids))
    assert bool((lattice.unary_logits[:, :-1] >= lattice.unary_logits[:, 1:]).all())
    assert bool((full.max(-1).values == lattice.unary_logits[:, 0]).all())


def test_draft_lattice_edge_row_matches_selector_scores_for_that_predecessor() -> None:
    drafter = _drafter(trained_selector=True)
    taps = tuple(torch.randn(_DIM) for _ in range(3))
    lattice = drafter.draft_lattice(hidden_taps=taps, prefix_tokens=(3, 1), first_token=7)
    _assert_positions_differ(lattice.candidate_ids, anchor=7)
    stacked, windows, lengths = drafter._single_example(taps, (3, 1))
    with torch.no_grad():
        h = drafter.block_states(
            hidden_taps=stacked, prefix_windows=windows, prefix_lengths=lengths
        )[0, 1:]
        emb = drafter.token_embedding.weight
        for t in range(_BLOCK - 1):
            predecessors = [7] if t == 0 else lattice.candidate_ids[t - 1].tolist()
            for p, predecessor in enumerate(predecessors):
                row = drafter.selector.scores(
                    hidden=h[t], unary=lattice.unary_logits[t],
                    candidate_ids=lattice.candidate_ids[t],
                    predecessor_ids=torch.tensor(predecessor), embedding_weight=emb,
                )
                assert torch.allclose(lattice.edge_logits[t, p], row, atol=1e-5), (t, p)
    assert torch.isinf(lattice.edge_logits[0, 1:]).all()
    assert bool((lattice.edge_logits[0, 1:] < 0).all())
    assert torch.isfinite(lattice.edge_logits[1:]).all()


def test_forward_training_blocks_scores_equal_lattice_edge_on_the_same_predecessors() -> None:
    """Training and decoding paths are separate code; teacher-forcing the lattice's own
    predecessors must give the lattice's edge row."""
    drafter = _drafter(trained_selector=True)
    taps = tuple(torch.randn(_DIM) for _ in range(3))
    lattice = drafter.draft_lattice(hidden_taps=taps, prefix_tokens=(3, 1), first_token=7)
    _assert_positions_differ(lattice.candidate_ids, anchor=7)
    stacked, windows, lengths = drafter._single_example(taps, (3, 1))
    predecessors = torch.tensor([[7] + lattice.candidate_ids[:-1, 0].tolist()])
    out = drafter.forward_training_blocks(
        hidden_taps=stacked, prefix_windows=windows, prefix_lengths=lengths,
        predecessor_ids=predecessors,
    )
    assert torch.equal(out.candidate_ids[0], lattice.candidate_ids)
    for t in range(_BLOCK - 1):
        assert torch.allclose(out.candidate_scores[0, t], lattice.edge_logits[t, 0], atol=1e-5), t


def test_draft_blocks_top_k_override_changes_candidate_count_not_parameters() -> None:
    drafter = _drafter(trained_selector=True)
    before = {k: v.clone() for k, v in drafter.state_dict().items()}
    taps = tuple(torch.randn(_DIM) for _ in range(3))
    lattice = drafter.draft_lattice(hidden_taps=taps, prefix_tokens=(3,), first_token=7, top_k=2)
    assert lattice.candidate_ids.shape == (_BLOCK - 1, 2)
    assert lattice.edge_logits.shape == (_BLOCK - 1, 2, 2)
    path = drafter.draft_block(hidden_taps=taps, prefix_tokens=(3,), first_token=7, top_k=2)
    assert greedy_path(lattice) == path
    assert all(torch.equal(before[k], v) for k, v in drafter.state_dict().items())


def test_first_argmax_tie_returns_first_index() -> None:
    assert int(_first_argmax(torch.tensor([1.0, 3.0, 3.0, 0.0]))) == 1
    assert _first_argmax(torch.tensor([[2.0, 2.0], [0.0, 1.0]])).tolist() == [0, 1]


def test_greedy_path_tied_edge_logits_take_higher_unary_first_candidate() -> None:
    ids = torch.tensor([[5, 6], [7, 8]])
    edges = torch.tensor(
        [[[1.0, 1.0], [float("-inf")] * 2], [[2.0, 2.0], [9.0, 9.0]]], dtype=torch.float32
    )
    lattice = DraftLattice(
        anchor=1, candidate_ids=ids, unary_logits=torch.zeros(2, 2), edge_logits=edges
    )
    assert greedy_path(lattice) == (1, 5, 7)


def test_greedy_path_follows_chosen_candidate_row() -> None:
    ids = torch.tensor([[5, 6], [7, 8]])
    edges = torch.tensor(
        [[[0.0, 1.0], [float("-inf")] * 2], [[3.0, 2.0], [0.0, 4.0]]], dtype=torch.float32
    )
    lattice = DraftLattice(
        anchor=1, candidate_ids=ids, unary_logits=torch.zeros(2, 2), edge_logits=edges
    )
    assert greedy_path(lattice) == (1, 6, 8)  # position 0 picks 6 (row 1), which selects row 1


def test_materialize_chunked_equals_rows_computed_directly() -> None:
    factorizer = TiedTokenFactorizer(_DIM, 6, 4)
    with torch.no_grad():
        for param in factorizer.parameters():
            param.copy_(torch.randn_like(param))
    emb = torch.randn(_VOCAB, _DIM)
    pred, succ = factorizer.materialize(emb, chunk_rows=5)  # 16 rows in chunks 5,5,5,1
    with torch.no_grad():
        assert torch.allclose(pred, factorizer.predecessor_mlp(emb), atol=1e-6)
        assert torch.allclose(succ, factorizer.successor_mlp(emb), atol=1e-6)
    assert pred.shape == succ.shape == (_VOCAB, 4)


UBTREE_KEYS = {
    "bigram_selector.hidden_projection.weight",
    "bigram_selector.tied_token_factorizer.predecessor_mlp.input_projection.weight",
    "bigram_selector.tied_token_factorizer.predecessor_mlp.output_projection.weight",
    "bigram_selector.tied_token_factorizer.successor_mlp.input_projection.weight",
    "bigram_selector.tied_token_factorizer.successor_mlp.output_projection.weight",
    "bigram_selector.depth_conditioner.unary_log_scale",
    "bigram_selector.depth_conditioner.correction_log_scale",
}


def test_ubtree_bigram_selector_state_keys_and_shapes_literal() -> None:
    drafter = _drafter(trained_selector=True)
    state = ubtree_bigram_selector_state(drafter)
    assert set(state) == UBTREE_KEYS
    p = "bigram_selector.tied_token_factorizer."
    assert state["bigram_selector.hidden_projection.weight"].shape == (4, _DIM)  # (rank, d_model)
    assert state[p + "predecessor_mlp.input_projection.weight"].shape == (6, _DIM)  # (width, emb)
    assert state[p + "predecessor_mlp.output_projection.weight"].shape == (4, 6)  # (rank, width)
    assert state[p + "successor_mlp.input_projection.weight"].shape == (6, _DIM)
    assert state[p + "successor_mlp.output_projection.weight"].shape == (4, 6)
    for name in ("unary_log_scale", "correction_log_scale"):
        scale = state["bigram_selector.depth_conditioner." + name]
        assert scale.shape == (_BLOCK - 1,) and not scale.any()


def test_ubtree_bigram_selector_state_is_a_copy_of_our_tensors() -> None:
    drafter = _drafter(trained_selector=True)
    state = ubtree_bigram_selector_state(drafter)
    mine = drafter.selector.hidden_projection.weight
    assert torch.equal(state["bigram_selector.hidden_projection.weight"], mine)
    with torch.no_grad():
        mine.add_(1.0)
    assert not torch.equal(state["bigram_selector.hidden_projection.weight"], mine)


def test_ubtree_bigram_selector_state_reference_formula_reproduces_our_scores() -> None:
    """Independent re-statement of the UBTree score (read from the source at ac8e7718):
    alpha_t * unary + lambda_t * sum_r (W_h h)_r * P[p]_r * S[c]_r with alpha = lambda = exp(0)."""
    drafter = _drafter(trained_selector=True)
    state = ubtree_bigram_selector_state(drafter)
    _, hidden, unary, ids, pred, _ = _selector_case(trained=True)
    emb = drafter.token_embedding.weight
    p = "bigram_selector.tied_token_factorizer."

    def mlp(role: str, x: torch.Tensor) -> torch.Tensor:
        inner = torch.nn.functional.silu(x @ state[p + role + "_mlp.input_projection.weight"].T)
        return inner @ state[p + role + "_mlp.output_projection.weight"].T

    gate = hidden @ state["bigram_selector.hidden_projection.weight"].T
    correction = torch.einsum(
        "...r,...kr->...k", gate * mlp("predecessor", emb[pred]), mlp("successor", emb[ids])
    )
    alpha = state["bigram_selector.depth_conditioner.unary_log_scale"].exp().view(1, -1, 1)
    lam = state["bigram_selector.depth_conditioner.correction_log_scale"].exp().view(1, -1, 1)
    with torch.no_grad():
        ours = drafter.selector.scores(
            hidden=hidden, unary=unary, candidate_ids=ids, predecessor_ids=pred,
            embedding_weight=emb,
        )
        assert torch.allclose(alpha * unary + lam * correction, ours, atol=1e-5)
        assert not torch.allclose(ours, unary, atol=1e-3)  # the correction is not trivially zero
