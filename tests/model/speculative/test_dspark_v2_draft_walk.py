"""`DSparkV2Drafter` draft cost at eval (2026-09-28: draft_total 48 s over
~3 250 rounds, ~14.8 ms/round on the RTX 4070).

Exact fix: the base logits `output_head(h_k)` do not depend on the drafted
tokens, so all `block_size - 1` slots are read out in ONE call; only the
rank-`dspark_v2_markov_rank` correction stays sequential. Drafted tokens and
confidences must equal the old per-slot-readout loop.

Opt-in, approximate: `shortlist=K` scores each slot's Markov-corrected
logits only over that slot's top-K base ids.

Not exact, so NOT wired: `DSparkV2IncrementalCache` computes the
`[prefix, context, block]` layout, but training and `draft_blocks` use
`_block_states_batched`'s `[context, prefix, block]` -- every prefix
position there attends to the context row, so the two layouts are
different functions whatever `config.dspark_context_last` says.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.speculative.dflash import DflashConfig  # noqa: E402
from unflatten.model.speculative.dspark_v2 import DSparkV2Drafter  # noqa: E402


def _config(**overrides) -> DflashConfig:
    fields = dict(
        hidden_dim=8, d_model=8, vocab_size=40, block_size=5, variant="dspark_v2",
        dspark_hidden_taps=(0, 1), markov_head=True, dspark_seed_first_token=True,
        dspark_prefix_window=5, dspark_context_last=True, dspark_v2_n_layers=2,
        dspark_v2_n_heads=2, dspark_v2_n_kv_heads=1, dspark_v2_head_dim=4,
        dspark_v2_ffn_intermediate=6, dspark_v2_markov_rank=4,
    )
    fields.update(overrides)
    return DflashConfig(**fields)


def _model(seed: int = 0) -> DSparkV2Drafter:
    torch.manual_seed(seed)
    model = DSparkV2Drafter(_config()).eval()
    with torch.no_grad():  # spread logits so argmax ties never decide a test
        model.output_head.weight.mul_(4.0)
        model.markov_out.weight.normal_(0.0, 2.0)
    return model


def _batch(model: DSparkV2Drafter, batch: int = 6, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    window, vocab = model.config.dspark_prefix_window, model.config.vocab_size
    taps = torch.randn(batch, model.config.n_tap_inputs, 8, generator=g)
    windows = torch.randint(0, vocab, (batch, window), generator=g)
    lengths = torch.randint(0, window + 1, (batch,), generator=g)
    first = torch.randint(0, vocab, (batch,), generator=g)
    return dict(hidden_taps=taps, prefix_windows=windows, prefix_lengths=lengths,
                first_tokens=first)


def _reference_draft_blocks(model: DSparkV2Drafter, **inputs):
    """The pre-2026-09-28 loop, verbatim: a full readout per slot."""
    states = model._block_states_batched(
        hidden_taps=inputs["hidden_taps"], prefix_windows=inputs["prefix_windows"],
        prefix_lengths=inputs["prefix_lengths"],
    )
    h = states[:, 1:, :]
    prev = inputs["first_tokens"]
    tokens, confidences = [prev], [torch.ones(h.shape[0])]
    for k in range(model.config.block_size - 1):
        low_rank = model.markov_embed(prev)
        logits = model.output_head(h[:, k, :]) + model.markov_out(low_rank)
        token = logits.argmax(dim=-1)
        confidences.append(torch.sigmoid(
            model.confidence_head(torch.cat([h[:, k, :], low_rank], dim=-1)).squeeze(-1)
        ))
        tokens.append(token)
        prev = token
    return torch.stack(tokens, dim=1), torch.stack(confidences, dim=1)


class _CountingHead(torch.nn.Module):
    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.calls = 0

    def forward(self, hidden):
        self.calls += 1
        return self.inner(hidden)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_draft_blocks_one_readout_equals_per_slot_reference(seed) -> None:
    model = _model(seed)
    inputs = _batch(model, seed=seed + 10)
    with torch.no_grad():
        ref_tokens, ref_conf = _reference_draft_blocks(model, **inputs)
        tokens, conf = model.draft_blocks(**inputs)
    assert torch.equal(tokens, ref_tokens)
    assert torch.allclose(conf, ref_conf, atol=1e-6, rtol=0)
    assert len(set(tokens[:, 1:].flatten().tolist())) > 3  # slots really vary


def test_draft_blocks_reads_the_vocabulary_out_once() -> None:
    model = _model()
    model.output_head = _CountingHead(model.output_head)
    with torch.no_grad():
        model.draft_blocks(**_batch(model))
    assert model.output_head.calls == 1


def test_draft_block_single_equals_reference() -> None:
    model = _model()
    inputs = _batch(model, batch=1)
    n = int(inputs["prefix_lengths"][0])
    with torch.no_grad():
        ref_tokens, ref_conf = _reference_draft_blocks(model, **inputs)
        tokens, conf = model.draft_block(
            hidden_taps=tuple(inputs["hidden_taps"][0]),
            prefix_tokens=tuple(inputs["prefix_windows"][0, :n].tolist()),
            first_token=int(inputs["first_tokens"][0]),
        )
    assert tokens == tuple(ref_tokens[0].tolist())
    assert conf == pytest.approx(ref_conf[0].tolist(), abs=1e-6)


def test_shortlist_covering_the_vocabulary_equals_the_full_walk() -> None:
    model = _model()
    inputs = _batch(model)
    vocab = model.config.vocab_size
    with torch.no_grad():
        full_tokens, full_conf = model.draft_blocks(**inputs)
        for k in (vocab, vocab + 7):
            tokens, conf = model.draft_blocks(**inputs, shortlist=k)
            assert torch.equal(tokens, full_tokens)
            assert torch.equal(conf, full_conf)


def test_shortlist_restricts_each_slot_to_its_base_top_k() -> None:
    model = _model()
    inputs = _batch(model, batch=12)
    k = 3
    with torch.no_grad():
        states = model._block_states_batched(
            hidden_taps=inputs["hidden_taps"], prefix_windows=inputs["prefix_windows"],
            prefix_lengths=inputs["prefix_lengths"],
        )
        allowed = model.output_head(states[:, 1:, :]).topk(k, dim=-1).indices
        tokens, _conf = model.draft_blocks(**inputs, shortlist=k)
        full, _ = model.draft_blocks(**inputs)
    drafted = tokens[:, 1:]
    assert (allowed == drafted.unsqueeze(-1)).any(dim=-1).all()
    assert not (allowed == full[:, 1:].unsqueeze(-1)).any(dim=-1).all()  # K=3 bites


def test_draft_block_passes_the_shortlist() -> None:
    model = _model()
    inputs = _batch(model, batch=1)
    n = int(inputs["prefix_lengths"][0])
    kwargs = dict(
        hidden_taps=tuple(inputs["hidden_taps"][0]),
        prefix_tokens=tuple(inputs["prefix_windows"][0, :n].tolist()),
        first_token=int(inputs["first_tokens"][0]),
    )
    with torch.no_grad():
        batched, _ = model.draft_blocks(**inputs, shortlist=2)
        single, _ = model.draft_block(**kwargs, shortlist=2)
    assert single == tuple(batched[0].tolist())


def test_context_last_layout_is_not_the_trained_computation() -> None:
    """Why eval does not use `DSparkV2IncrementalCache`: its
    `[prefix, context, block]` block states differ from the
    `[context, prefix, block]` ones training and `draft_blocks` compute."""
    model = _model()
    inputs = _batch(model, batch=1)
    n = int(inputs["prefix_lengths"].clamp(min=2)[0])
    inputs["prefix_lengths"][0] = n
    with torch.no_grad():
        trained = model._block_states_batched(
            hidden_taps=inputs["hidden_taps"], prefix_windows=inputs["prefix_windows"],
            prefix_lengths=inputs["prefix_lengths"],
        )
        context_last = model._block_states_context_last_full(
            hidden_taps=tuple(inputs["hidden_taps"][0]),
            prefix_tokens=tuple(inputs["prefix_windows"][0, :n].tolist()),
        )
    assert not torch.allclose(trained, context_last, atol=1e-4)
