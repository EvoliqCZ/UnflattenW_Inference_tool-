"""`DSparkV2IncrementalCache` (2026-09-28): a per-round key/value cache for
`DSparkV2Drafter`'s 5-layer GQA+SwiGLU transformer, valid only under the
opt-in `config.dspark_context_last=True` reordering (`[prefix, context,
block]` instead of the paper-faithful default `[context, prefix, block]`).
Correctness bar: matches `DSparkV2Drafter._block_states_context_last_full`
(an independent, non-cached construction) across multiple rounds including
window eviction and a decode rollback -- see
`docs/runs/dspark-rehearsal-2026-09-27.md` §21.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.speculative.dflash import DflashConfig  # noqa: E402
from unflatten.model.speculative.drafter import DecoderSnapshot  # noqa: E402
from unflatten.model.speculative.dspark_v2 import (  # noqa: E402
    DSparkV2Drafter,
    DSparkV2IncrementalCache,
    DSparkV2SpeculativeDrafter,
)


def _config(**overrides) -> DflashConfig:
    defaults = dict(
        hidden_dim=8,
        d_model=8,
        vocab_size=16,
        block_size=4,
        variant="dspark_v2",
        dspark_hidden_taps=(0, 1, 2),
        markov_head=True,
        dspark_seed_first_token=True,
        dspark_prefix_window=4,
        dspark_v2_n_layers=2,
        dspark_v2_n_heads=2,
        dspark_v2_n_kv_heads=1,
        dspark_v2_head_dim=4,
        dspark_v2_ffn_intermediate=6,
        dspark_v2_markov_rank=4,
        dspark_context_last=True,
    )
    defaults.update(overrides)
    return DflashConfig(**defaults)


def _taps(hidden_dim: int = 8, n: int = 3) -> tuple[torch.Tensor, ...]:
    return tuple(torch.randn(hidden_dim) for _ in range(n))


class TestIncrementalCacheConstruction:
    def test_rejects_non_dspark_v2_config(self) -> None:
        config = DflashConfig(hidden_dim=8, d_model=8, vocab_size=16)
        with pytest.raises(ValueError, match="variant='dspark_v2'"):
            DSparkV2IncrementalCache(config)

    def test_rejects_context_last_false(self) -> None:
        config = _config(dspark_context_last=False)
        with pytest.raises(ValueError, match="dspark_context_last"):
            DSparkV2IncrementalCache(config)


class TestIncrementalMatchesFullRecomputeAcrossRounds:
    def test_single_round_matches_full_recompute(self) -> None:
        torch.manual_seed(0)
        config = _config()
        model = DSparkV2Drafter(config)
        model.eval()
        taps = _taps()
        cache = DSparkV2IncrementalCache(config)

        expected = model._block_states_context_last_full(
            hidden_taps=taps, prefix_tokens=(1, 2, 3)
        )
        got = cache.block_states(model, hidden_taps=taps, committed_tokens=(1, 2, 3))
        assert torch.allclose(expected, got, atol=1e-5, rtol=0)

    def test_growing_prefix_multi_round_matches(self) -> None:
        torch.manual_seed(1)
        config = _config()
        model = DSparkV2Drafter(config)
        model.eval()
        cache = DSparkV2IncrementalCache(config)

        history: tuple[int, ...] = ()
        for new_tokens in [(1,), (2, 3), (4,)]:
            history = history + new_tokens
            taps = _taps()
            expected = model._block_states_context_last_full(
                hidden_taps=taps, prefix_tokens=history
            )
            got = cache.block_states(model, hidden_taps=taps, committed_tokens=history)
            assert torch.allclose(
                expected, got, atol=1e-5, rtol=0
            ), f"mismatch at history={history}"

    def test_window_eviction_matches_full_recompute(self) -> None:
        """History grows past `dspark_prefix_window` (4), forcing a cold
        rebuild every round from then on (see class docstring: eviction
        cannot reuse a per-layer cache here either, same reasoning as
        `dflash.py`'s `DSparkIncrementalCache`)."""
        torch.manual_seed(2)
        config = _config(dspark_prefix_window=3)
        model = DSparkV2Drafter(config)
        model.eval()
        cache = DSparkV2IncrementalCache(config)

        history: tuple[int, ...] = ()
        for new_tokens in [(1, 2), (3,), (4, 5), (6,), (7, 8, 9)]:
            history = history + new_tokens
            taps = _taps()
            expected = model._block_states_context_last_full(
                hidden_taps=taps, prefix_tokens=history
            )
            got = cache.block_states(model, hidden_taps=taps, committed_tokens=history)
            assert torch.allclose(
                expected, got, atol=1e-5, rtol=0
            ), f"mismatch at history={history}"

    def test_rollback_shrinking_prefix_matches_full_recompute(self) -> None:
        torch.manual_seed(3)
        config = _config()
        model = DSparkV2Drafter(config)
        model.eval()
        cache = DSparkV2IncrementalCache(config)

        rounds = [(1, 2, 3, 4), (1, 2, 3, 4, 5, 6), (1, 2, 3), (1, 2, 3, 9, 10)]
        for history in rounds:
            taps = _taps()
            expected = model._block_states_context_last_full(
                hidden_taps=taps, prefix_tokens=history
            )
            got = cache.block_states(model, hidden_taps=taps, committed_tokens=history)
            assert torch.allclose(
                expected, got, atol=1e-5, rtol=0
            ), f"mismatch at history={history}"

    def test_diverging_prefix_matches_full_recompute(self) -> None:
        torch.manual_seed(4)
        config = _config()
        model = DSparkV2Drafter(config)
        model.eval()
        cache = DSparkV2IncrementalCache(config)

        rounds = [(1, 2, 3, 4), (8, 9, 10)]
        for history in rounds:
            taps = _taps()
            expected = model._block_states_context_last_full(
                hidden_taps=taps, prefix_tokens=history
            )
            got = cache.block_states(model, hidden_taps=taps, committed_tokens=history)
            assert torch.allclose(
                expected, got, atol=1e-5, rtol=0
            ), f"mismatch at history={history}"

    def test_repeated_update_with_same_tokens_is_a_no_op(self) -> None:
        torch.manual_seed(5)
        config = _config()
        model = DSparkV2Drafter(config)
        model.eval()
        cache = DSparkV2IncrementalCache(config)
        cache.update(model, (1, 2, 3))
        k0, v0 = cache.k[0], cache.v[0]
        cache.update(model, (1, 2, 3))
        assert cache.k[0] is k0
        assert cache.v[0] is v0

    def test_draft_block_incremental_matches_draft_block_context_last(self) -> None:
        torch.manual_seed(6)
        config = _config()
        model = DSparkV2Drafter(config)
        model.eval()
        cache = DSparkV2IncrementalCache(config)
        taps = _taps()
        expected = model.draft_block_context_last(
            hidden_taps=taps, prefix_tokens=(1, 2, 3), first_token=7
        )
        got = model.draft_block_incremental(
            cache, hidden_taps=taps, committed_tokens=(1, 2, 3), first_token=7
        )
        assert expected == got


class TestDSparkV2SpeculativeDrafterIncrementalWiring:
    def test_uses_incremental_cache_when_given(self) -> None:
        torch.manual_seed(7)
        config = _config()
        model = DSparkV2Drafter(config)
        model.eval()
        cache = DSparkV2IncrementalCache(config)

        def hidden_state_provider(prefix: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
            return _taps()

        def anchor_provider(prefix: tuple[int, ...]) -> int:
            return 5

        drafter = DSparkV2SpeculativeDrafter(
            model=model,
            hidden_state_provider=hidden_state_provider,
            anchor_provider=anchor_provider,
            incremental_cache=cache,
        )
        tokens, confidences = drafter.draft_with_confidence(
            DecoderSnapshot(committed_tokens=(1, 2, 3))
        )
        assert len(tokens) == config.block_size
        assert len(confidences) == config.block_size
        assert cache._tokens == (1, 2, 3)

    def test_default_has_no_cache_and_behaves_as_before(self) -> None:
        torch.manual_seed(8)
        config = _config(dspark_context_last=False)
        model = DSparkV2Drafter(config)
        model.eval()
        drafter = DSparkV2SpeculativeDrafter(
            model=model,
            hidden_state_provider=lambda p: _taps(),
            anchor_provider=lambda p: 2,
        )
        tokens, confidences = drafter.draft_with_confidence(
            DecoderSnapshot(committed_tokens=(1, 2))
        )
        assert len(tokens) == config.block_size

    def test_incremental_cache_failure_is_fail_closed(self) -> None:
        torch.manual_seed(9)
        config = _config()
        model = DSparkV2Drafter(config)
        model.eval()
        cache = DSparkV2IncrementalCache(config)

        def broken_provider(prefix: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
            raise RuntimeError("boom")

        drafter = DSparkV2SpeculativeDrafter(
            model=model,
            hidden_state_provider=broken_provider,
            anchor_provider=lambda p: 1,
            incremental_cache=cache,
        )
        tokens, confidences = drafter.draft_with_confidence(
            DecoderSnapshot(committed_tokens=(1,))
        )
        assert (tokens, confidences) == ((), ())
        assert isinstance(drafter.last_error, RuntimeError)
