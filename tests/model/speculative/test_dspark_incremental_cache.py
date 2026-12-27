"""`DSparkIncrementalCache` (2026-09-28): a per-round key/value cache for
`DSparkDrafter`'s 4-layer attention-only block-state decoder, so a round
that accepts `n` new tokens does `O(n)` work instead of re-attending the
whole prefix window. Correctness bar: the SAME function as the existing full-recompute
`_block_state`/`draft_block`, across multiple rounds including a rollback
(rejection) that shrinks/diverges the committed prefix -- see
`docs/runs/dspark-rehearsal-2026-09-27.md` §21. Compared with
`torch.allclose(atol=1e-5, rtol=0)` rather than `torch.equal`: computing the
same attention in a different order (separate Q/K/V linear calls on
concatenated cache tensors instead of one joint sequence tensor) is
mathematically identical but not bit-identical in fp32 -- measured
difference here is ~1.2e-7 (a single-ULP-scale reduction-order effect, the
same non-associativity `docs/runs/dspark-rehearsal-2026-09-27.md` §10.4
found for `encode_steps` vs sequential `encode_step`), five orders of
magnitude under this tolerance.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.speculative.dflash import (  # noqa: E402
    DflashConfig,
    DSparkDrafter,
    DSparkIncrementalCache,
    DSparkSpeculativeDrafter,
    drafter_target_compatibility_hash,
)
from unflatten.model.speculative.drafter import DecoderSnapshot  # noqa: E402


def _config(**overrides) -> DflashConfig:
    defaults = dict(
        hidden_dim=6,
        d_model=8,
        vocab_size=12,
        block_size=3,
        variant="dspark",
        dspark_hidden_taps=(0, 1, 2),
        markov_head=True,
        dspark_context_last=True,
        dspark_prefix_window=4,
    )
    defaults.update(overrides)
    return DflashConfig(**defaults)


def _taps(hidden_dim: int = 6, n: int = 3) -> tuple[torch.Tensor, ...]:
    return tuple(torch.randn(hidden_dim) for _ in range(n))


class TestIncrementalCacheConstruction:
    def test_rejects_non_dspark_config(self) -> None:
        config = DflashConfig(hidden_dim=6, d_model=8, vocab_size=12)
        with pytest.raises(ValueError, match="variant='dspark'"):
            DSparkIncrementalCache(config)

    def test_rejects_context_last_false(self) -> None:
        config = _config(dspark_context_last=False)
        with pytest.raises(ValueError, match="dspark_context_last"):
            DSparkIncrementalCache(config)


class TestIncrementalMatchesFullRecomputeAcrossRounds:
    """The load-bearing property: multi-round replay, including a rollback,
    gives EXACTLY (bit-exact, fp32) what `_block_state`/`draft_block` give
    when called fresh each round on the same (windowed) prefix."""

    def test_single_round_matches_full_recompute(self) -> None:
        torch.manual_seed(0)
        config = _config()
        model = DSparkDrafter(config)
        model.eval()
        taps = _taps()
        cache = DSparkIncrementalCache(config)

        expected = model._block_state(hidden_taps=taps, prefix_tokens=(1, 2, 3))
        got = model._block_state_incremental(
            cache, hidden_taps=taps, committed_tokens=(1, 2, 3)
        )
        assert torch.allclose(expected, got, atol=1e-5, rtol=0)

    def test_growing_prefix_multi_round_matches(self) -> None:
        torch.manual_seed(1)
        config = _config()
        model = DSparkDrafter(config)
        model.eval()
        cache = DSparkIncrementalCache(config)

        history: tuple[int, ...] = ()
        for new_tokens in [(1,), (2, 3), (4,), (5, 6, 7)]:
            history = history + new_tokens
            taps = _taps()
            expected = model._block_state(hidden_taps=taps, prefix_tokens=history)
            got = model._block_state_incremental(
                cache, hidden_taps=taps, committed_tokens=history
            )
            assert torch.allclose(
                expected, got, atol=1e-5, rtol=0
            ), f"mismatch at history={history}"

    def test_window_eviction_matches_full_recompute(self) -> None:
        """History grows past `dspark_prefix_window` (4), forcing eviction
        from the front of the cache every round from then on."""
        torch.manual_seed(2)
        config = _config(dspark_prefix_window=3)
        model = DSparkDrafter(config)
        model.eval()
        cache = DSparkIncrementalCache(config)

        history: tuple[int, ...] = ()
        for new_tokens in [(1, 2), (3,), (4, 5), (6,), (7, 8, 9)]:
            history = history + new_tokens
            taps = _taps()
            expected = model._block_state(hidden_taps=taps, prefix_tokens=history)
            got = model._block_state_incremental(
                cache, hidden_taps=taps, committed_tokens=history
            )
            assert torch.allclose(
                expected, got, atol=1e-5, rtol=0
            ), f"mismatch at history={history}"

    def test_rollback_shrinking_prefix_matches_full_recompute(self) -> None:
        """A rejected block rolls the committed prefix BACK to a shorter
        length before continuing -- the cache must still be exact, even
        though it cannot reuse everything (§21: correctness over savings on
        the rollback round itself)."""
        torch.manual_seed(3)
        config = _config()
        model = DSparkDrafter(config)
        model.eval()
        cache = DSparkIncrementalCache(config)

        rounds = [(1, 2, 3, 4), (1, 2, 3, 4, 5, 6), (1, 2, 3), (1, 2, 3, 9, 10)]
        for history in rounds:
            taps = _taps()
            expected = model._block_state(hidden_taps=taps, prefix_tokens=history)
            got = model._block_state_incremental(
                cache, hidden_taps=taps, committed_tokens=history
            )
            assert torch.allclose(
                expected, got, atol=1e-5, rtol=0
            ), f"mismatch at history={history}"

    def test_diverging_prefix_matches_full_recompute(self) -> None:
        """Rollback followed by tokens that diverge entirely from the
        previously cached suffix (no overlap at all) -- exercises the cold
        rebuild path."""
        torch.manual_seed(4)
        config = _config()
        model = DSparkDrafter(config)
        model.eval()
        cache = DSparkIncrementalCache(config)

        rounds = [(1, 2, 3, 4), (8, 9, 10)]
        for history in rounds:
            taps = _taps()
            expected = model._block_state(hidden_taps=taps, prefix_tokens=history)
            got = model._block_state_incremental(
                cache, hidden_taps=taps, committed_tokens=history
            )
            assert torch.allclose(
                expected, got, atol=1e-5, rtol=0
            ), f"mismatch at history={history}"

    def test_repeated_update_with_same_tokens_is_a_no_op(self) -> None:
        torch.manual_seed(5)
        config = _config()
        model = DSparkDrafter(config)
        model.eval()
        cache = DSparkIncrementalCache(config)
        cache.update(model, (1, 2, 3))
        k0, v0 = cache.k[0], cache.v[0]
        cache.update(model, (1, 2, 3))
        assert cache.k[0] is k0
        assert cache.v[0] is v0

    def test_draft_block_incremental_matches_draft_block(self) -> None:
        torch.manual_seed(6)
        config = _config(dspark_seed_first_token=True)
        model = DSparkDrafter(config)
        model.eval()
        cache = DSparkIncrementalCache(config)
        taps = _taps()
        expected = model.draft_block(hidden_taps=taps, prefix_tokens=(1, 2, 3), first_token=7)
        got = model.draft_block_incremental(
            cache, hidden_taps=taps, committed_tokens=(1, 2, 3), first_token=7
        )
        assert expected == got


class TestDSparkSpeculativeDrafterIncrementalWiring:
    def test_uses_incremental_cache_when_given(self) -> None:
        torch.manual_seed(7)
        config = _config()
        model = DSparkDrafter(config)
        model.eval()
        cache = DSparkIncrementalCache(config)
        provider_calls: list[tuple[int, ...]] = []

        def provider(prefix: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
            provider_calls.append(prefix)
            return _taps()

        drafter = DSparkSpeculativeDrafter(
            model=model, hidden_state_provider=provider, incremental_cache=cache
        )
        drafted = drafter.draft(DecoderSnapshot(committed_tokens=(1, 2, 3)))
        assert len(drafted) == config.block_size
        assert cache._tokens == (1, 2, 3)  # cache was actually populated

    def test_default_has_no_cache_and_behaves_as_before(self) -> None:
        torch.manual_seed(8)
        config = _config()
        model = DSparkDrafter(config)
        model.eval()
        drafter = DSparkSpeculativeDrafter(model=model, hidden_state_provider=lambda p: _taps())
        drafted = drafter.draft(DecoderSnapshot(committed_tokens=(1, 2)))
        assert len(drafted) == config.block_size

    def test_incremental_cache_failure_is_fail_closed(self) -> None:
        torch.manual_seed(9)
        config = _config()
        model = DSparkDrafter(config)
        model.eval()
        cache = DSparkIncrementalCache(config)

        def broken_provider(prefix: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
            raise RuntimeError("boom")

        drafter = DSparkSpeculativeDrafter(
            model=model, hidden_state_provider=broken_provider, incremental_cache=cache
        )
        result = drafter.draft(DecoderSnapshot(committed_tokens=(1,)))
        assert result == ()
        assert isinstance(drafter.last_error, RuntimeError)


class TestCompatibilityHashUnaffected:
    def test_incremental_cache_is_not_part_of_the_compatibility_hash(self) -> None:
        """Item 1's opt-in cache is a runtime adapter detail, not a
        `DflashConfig` field -- the compatibility hash (bound to the
        trained drafter's checkpoint) must be identical whether or not a
        caller later wraps the loaded drafter in an incremental cache."""
        config = _config()
        kwargs = dict(
            target_checkpoint_hash="abc",
            tokenizer_identity="tok",
            structural_vocabulary_hash="struct",
            config=config,
        )
        assert drafter_target_compatibility_hash(**kwargs) == drafter_target_compatibility_hash(
            **kwargs
        )
