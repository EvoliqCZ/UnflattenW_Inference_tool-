"""`DSparkDrafter`'s sequential Markov-head walk at eval time (2026-09-28,
DSpark v1 draft cost: 16.7 ms/round, 28 % of speculative wall time on the
RTX 4070).

Item 2: the walk keeps every drafted token on the device and syncs once
per block (`.tolist()`), instead of `int(argmax.item())` per step -- it must
draft exactly what the old per-step-sync loop drafted.

Item 3: `shortlist=K` (opt-in, approximate) computes the full readout only
for the first computed step, then scores later steps over that step's
top-K rows. With `K >= vocab` it must equal the full walk; with small `K`
every later token must come from the first step's top-K.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.speculative.dflash import (  # noqa: E402
    DflashConfig,
    DSparkDrafter,
    DSparkIncrementalCache,
)


def _config(**overrides) -> DflashConfig:
    fields = dict(
        hidden_dim=6, d_model=8, vocab_size=30, block_size=5, variant="dspark",
        dspark_hidden_taps=(0, 1), markov_head=True, dspark_prefix_window=4,
        dspark_context_last=True,
    )
    fields.update(overrides)
    return DflashConfig(**fields)


def _model(seed: int = 0, **overrides) -> DSparkDrafter:
    torch.manual_seed(seed)
    model = DSparkDrafter(_config(**overrides)).eval()
    with torch.no_grad():  # spread the logits so argmax ties never decide a test
        model.output_head.weight.mul_(4.0)
    return model


def _cases(model: DSparkDrafter, n: int = 12):
    g = torch.Generator().manual_seed(7)
    vocab = model.config.vocab_size
    for i in range(n):
        taps = tuple(torch.randn(6, generator=g) for _ in range(model.config.n_tap_inputs))
        prefix = tuple(int(t) for t in torch.randint(0, vocab, (1 + i % 6,), generator=g))
        yield taps, prefix, int(torch.randint(0, vocab, (1,), generator=g))


def _reference_walk(model: DSparkDrafter, block_state, first_token):
    """The pre-2026-09-28 loop, verbatim: one `.item()` per step."""
    prev_embed = model.start_embedding.view(1, -1)
    drafted: list[int] = []
    if first_token is not None:
        drafted.append(int(first_token))
        prev_embed = model.token_embedding(torch.tensor([int(first_token)]))
    for _ in range(model.config.block_size - len(drafted)):
        if model.config.markov_head:
            step_repr = model.markov_proj(torch.cat([block_state, prev_embed], dim=-1))
        else:
            step_repr = block_state
        token = int(model.output_head(step_repr).argmax(dim=-1).item())
        drafted.append(token)
        if model.config.markov_head:
            prev_embed = model.token_embedding(torch.tensor([token]))
    return tuple(drafted)


@pytest.mark.parametrize("seed_first", [True, False])
@pytest.mark.parametrize("markov", [True, False])
def test_draft_block_device_walk_equals_per_step_sync_reference(seed_first, markov) -> None:
    model = _model(markov_head=markov)
    with torch.no_grad():
        for taps, prefix, first in _cases(model):
            first_token = first if seed_first else None
            state = model._block_state(hidden_taps=taps, prefix_tokens=prefix)
            expected = _reference_walk(model, state, first_token)
            got = model.draft_block(hidden_taps=taps, prefix_tokens=prefix, first_token=first_token)
            assert got == expected
            assert all(type(t) is int for t in got)


def test_draft_block_incremental_device_walk_equals_reference() -> None:
    model = _model()
    cache = DSparkIncrementalCache(model.config)
    with torch.no_grad():
        for taps, prefix, first in _cases(model):
            state = model._block_state(hidden_taps=taps, prefix_tokens=prefix)
            got = model.draft_block_incremental(
                cache, hidden_taps=taps, committed_tokens=prefix, first_token=first
            )
            assert got == _reference_walk(model, state, first)


@pytest.mark.parametrize("shortlist", [0, 4])
def test_walk_never_syncs_per_step(monkeypatch, shortlist) -> None:
    """Item 2's point: no `.item()`/`int(tensor)`/`bool(tensor)` inside the
    walk -- the ids come back in ONE `.tolist()` per block."""
    model = _model()
    taps, prefix, first = next(_cases(model))
    with torch.no_grad():
        state = model._block_state(hidden_taps=taps, prefix_tokens=prefix)

    def refuse(*_a, **_k):
        raise AssertionError("per-step host sync inside the Markov walk")

    calls = {"tolist": 0}
    real_tolist = torch.Tensor.tolist

    def counting_tolist(self):
        calls["tolist"] += 1
        return real_tolist(self)

    monkeypatch.setattr(model, "_block_state", lambda **_k: state)
    for name in ("item", "__int__", "__bool__"):
        monkeypatch.setattr(torch.Tensor, name, refuse)
    monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
    got = model.draft_block(
        hidden_taps=taps, prefix_tokens=prefix, first_token=first, shortlist=shortlist
    )
    monkeypatch.undo()
    assert len(got) == model.config.block_size
    assert calls["tolist"] == 1


def _first_step_logits(model: DSparkDrafter, block_state, first_token):
    prev = (
        model.token_embedding(torch.tensor([first_token]))
        if first_token is not None
        else model.start_embedding.view(1, -1)
    )
    return model.output_head(model.markov_proj(torch.cat([block_state, prev], dim=-1)))[0]


@pytest.mark.parametrize("seed_first", [True, False])
def test_shortlist_covering_the_vocabulary_equals_the_full_walk(seed_first) -> None:
    model = _model()
    vocab = model.config.vocab_size
    cache = DSparkIncrementalCache(model.config)
    with torch.no_grad():
        for taps, prefix, first in _cases(model):
            first_token = first if seed_first else None
            full = model.draft_block(
                hidden_taps=taps, prefix_tokens=prefix, first_token=first_token
            )
            for k in (vocab, vocab + 50):
                assert model.draft_block(
                    hidden_taps=taps, prefix_tokens=prefix, first_token=first_token, shortlist=k
                ) == full
            assert model.draft_block_incremental(
                cache, hidden_taps=taps, committed_tokens=prefix, first_token=first_token,
                shortlist=vocab,
            ) == full


@pytest.mark.parametrize("seed_first", [True, False])
def test_shortlist_later_tokens_come_from_the_first_step_top_k(seed_first) -> None:
    model = _model()
    k = 3
    outside = 0
    with torch.no_grad():
        for taps, prefix, first in _cases(model, n=20):
            first_token = first if seed_first else None
            state = model._block_state(hidden_taps=taps, prefix_tokens=prefix)
            logits = _first_step_logits(model, state, first_token)
            allowed = set(logits.topk(k).indices.tolist())
            got = model.draft_block(
                hidden_taps=taps, prefix_tokens=prefix, first_token=first_token, shortlist=k
            )
            computed = got[1:] if seed_first else got
            assert computed[0] == int(logits.argmax())  # first computed step: full readout
            assert set(computed[1:]) <= allowed
            full = model.draft_block(
                hidden_taps=taps, prefix_tokens=prefix, first_token=first_token
            )
            outside += any(t not in allowed for t in full[len(got) - len(computed) + 1:])
    assert outside > 0  # K=3 really restricts: the full walk leaves the shortlist somewhere


def test_shortlist_zero_is_the_full_walk() -> None:
    model = _model()
    with torch.no_grad():
        for taps, prefix, first in _cases(model):
            assert model.draft_block(
                hidden_taps=taps, prefix_tokens=prefix, first_token=first, shortlist=0
            ) == model.draft_block(hidden_taps=taps, prefix_tokens=prefix, first_token=first)


def test_shortlist_rows_come_from_the_output_head_hook() -> None:
    """A head exposing `shortlist_rows(ids) -> (weight, bias)` (the eval
    `TiedOutputHead`) supplies the rows; a plain `nn.Linear` is sliced."""
    model = _model()
    linear = model.output_head
    seen: list[torch.Tensor] = []

    class Head(torch.nn.Module):
        def forward(self, hidden):
            return linear(hidden)

        def shortlist_rows(self, ids):
            seen.append(ids)
            return linear.weight[ids].double(), linear.bias[ids].double()

    taps, prefix, first = next(_cases(model))
    with torch.no_grad():
        full = model.draft_block(hidden_taps=taps, prefix_tokens=prefix, first_token=first)
        model.output_head = Head()
        got = model.draft_block(hidden_taps=taps, prefix_tokens=prefix, first_token=first,
                                shortlist=model.config.vocab_size)
    assert got == full
    assert len(seen) == 1 and seen[0].tolist() == sorted(seen[0].tolist())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("shortlist", [0, 4])
def test_walk_on_cuda_syncs_once_per_block(shortlist) -> None:
    """On the device the only host sync of the walk is its final
    `.tolist()` (`torch.cuda.set_sync_debug_mode` warns on each one)."""
    import warnings

    model = _model().cuda()
    taps, prefix, first = next(_cases(model))
    with torch.no_grad():
        state = model._block_state(hidden_taps=taps, prefix_tokens=prefix)
        seed = model._seed_tensor(first)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("warn")
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                got = model._markov_walk(state, seed, shortlist=shortlist)
        finally:
            torch.cuda.set_sync_debug_mode("default")
    syncs = [w for w in caught if "synchroniz" in str(w.message)]
    assert len(got) == model.config.block_size
    assert len(syncs) == 1, [str(w.message) for w in syncs]
