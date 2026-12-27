"""`DflashConfig(variant="dspark_v2")` and `DSparkV2Drafter` (2026-09-28):
LiquidAI DSpark paper/model-card architecture (GQA + SwiGLU transformer
layers, low-rank Markov head, confidence head), distinct from `dspark.py`'s
attention-only `"dspark"` variant."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.speculative.dflash import (  # noqa: E402
    DflashConfig,
    drafter_target_compatibility_hash,
)
from unflatten.model.speculative.drafter import DecoderSnapshot  # noqa: E402
from unflatten.model.speculative.dspark_v2 import (  # noqa: E402
    DSparkV2Drafter,
    DSparkV2SpeculativeDrafter,
    position_weights,
    survival_labels,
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
        dspark_prefix_window=5,
        dspark_v2_n_layers=2,
        dspark_v2_n_heads=2,
        dspark_v2_n_kv_heads=1,
        dspark_v2_head_dim=4,
        dspark_v2_ffn_intermediate=6,
        dspark_v2_markov_rank=4,
    )
    defaults.update(overrides)
    return DflashConfig(**defaults)


def _taps(hidden_dim: int = 8, n: int = 3) -> tuple[torch.Tensor, ...]:
    return tuple(torch.randn(hidden_dim) for _ in range(n))


class TestDflashConfigDsparkV2:
    def test_requires_markov_head(self) -> None:
        with pytest.raises(ValueError, match="markov_head"):
            _config(markov_head=False)

    def test_requires_seed_first_token(self) -> None:
        with pytest.raises(ValueError, match="dspark_seed_first_token"):
            _config(dspark_seed_first_token=False)

    def test_requires_block_size_at_least_two(self) -> None:
        with pytest.raises(ValueError, match="block_size"):
            _config(block_size=1)

    def test_requires_heads_times_head_dim_equals_d_model(self) -> None:
        with pytest.raises(ValueError, match="dspark_v2_n_heads"):
            _config(dspark_v2_n_heads=3, dspark_v2_head_dim=4)  # 12 != d_model=8

    def test_requires_n_heads_multiple_of_n_kv_heads(self) -> None:
        with pytest.raises(ValueError, match="dspark_v2_n_kv_heads"):
            _config(dspark_v2_n_heads=2, dspark_v2_n_kv_heads=3, dspark_v2_head_dim=4)

    def test_default_variant_unaffected(self) -> None:
        config = DflashConfig(hidden_dim=6, d_model=8, vocab_size=12)
        assert config.variant == "block_diffusion"


class TestCompatibilityHashUnaffected:
    def _hash(self, config: DflashConfig) -> str:
        return drafter_target_compatibility_hash(
            target_checkpoint_hash="sha256:" + "a" * 64,
            tokenizer_identity="tok-1",
            structural_vocabulary_hash="struct-1",
            config=config,
        )

    def test_dspark_v2_fields_do_not_change_dspark_hash(self) -> None:
        base = DflashConfig(
            hidden_dim=6, d_model=8, vocab_size=12, block_size=4,
            variant="dspark", dspark_hidden_taps=(0, 1, 2), markov_head=True,
        )
        from dataclasses import replace

        mutated = replace(base, dspark_v2_n_layers=99, dspark_v2_ffn_intermediate=999)
        assert self._hash(base) == self._hash(mutated)

    def test_dspark_v2_fields_do_not_change_block_diffusion_hash(self) -> None:
        base = DflashConfig(hidden_dim=6, d_model=8, vocab_size=12)
        from dataclasses import replace

        mutated = replace(base, dspark_v2_n_layers=99, dspark_v2_markov_rank=999)
        assert self._hash(base) == self._hash(mutated)

    def test_dspark_v2_field_change_does_change_dspark_v2_hash(self) -> None:
        base = _config()
        from dataclasses import replace

        mutated = replace(base, dspark_v2_ffn_intermediate=base.dspark_v2_ffn_intermediate + 2)
        assert self._hash(base) != self._hash(mutated)


class TestDSparkV2DrafterConstruction:
    def test_rejects_non_dspark_v2_config(self) -> None:
        wrong = DflashConfig(hidden_dim=6, d_model=8, vocab_size=12)
        with pytest.raises(ValueError, match="dspark_v2"):
            DSparkV2Drafter(wrong)


class TestDraftBlock:
    def test_anchor_is_first_slot_with_certain_confidence(self) -> None:
        config = _config()
        drafter = DSparkV2Drafter(config).eval()
        tokens, confidences = drafter.draft_block(
            hidden_taps=_taps(), prefix_tokens=(1, 2, 3), first_token=5
        )
        assert tokens[0] == 5
        assert confidences[0] == 1.0
        assert len(tokens) == config.block_size
        assert len(confidences) == config.block_size

    def test_deterministic_in_eval_mode(self) -> None:
        torch.manual_seed(0)
        config = _config()
        drafter = DSparkV2Drafter(config).eval()
        taps = _taps()
        first = drafter.draft_block(hidden_taps=taps, prefix_tokens=(1, 2, 3), first_token=5)
        second = drafter.draft_block(hidden_taps=taps, prefix_tokens=(1, 2, 3), first_token=5)
        assert first == second

    def test_batched_draft_blocks_matches_single_draft_block(self) -> None:
        torch.manual_seed(1)
        config = _config()
        drafter = DSparkV2Drafter(config).eval()
        taps = _taps()
        prefix = (1, 2, 3)
        tokens, _confidences = drafter.draft_block(
            hidden_taps=taps, prefix_tokens=prefix, first_token=5
        )
        taps_batch = torch.stack([tap.reshape(-1) for tap in taps]).unsqueeze(0)
        window_ids = torch.zeros(1, config.dspark_prefix_window, dtype=torch.long)
        window_ids[0, : len(prefix)] = torch.tensor(prefix, dtype=torch.long)
        lengths = torch.tensor([len(prefix)])
        first_tokens = torch.tensor([5])
        batched_tokens, _batched_confidences = drafter.draft_blocks(
            hidden_taps=taps_batch,
            prefix_windows=window_ids,
            prefix_lengths=lengths,
            first_tokens=first_tokens,
        )
        assert tuple(batched_tokens[0].tolist()) == tokens


class TestForwardTrainingBlocks:
    def test_shapes(self) -> None:
        config = _config()
        drafter = DSparkV2Drafter(config)
        batch = 3
        taps = torch.randn(batch, len(config.dspark_hidden_taps), config.hidden_dim)
        windows = torch.randint(0, config.vocab_size, (batch, config.dspark_prefix_window))
        lengths = torch.tensor([1, 2, config.dspark_prefix_window])
        targets = torch.randint(0, config.vocab_size, (batch, config.block_size))
        logits, confidence_logits = drafter.forward_training_blocks(
            hidden_taps=taps, prefix_windows=windows, prefix_lengths=lengths, target_blocks=targets
        )
        assert logits.shape == (batch, config.block_size - 1, config.vocab_size)
        assert confidence_logits.shape == (batch, config.block_size - 1)

    def test_rejects_wrong_target_block_width(self) -> None:
        config = _config()
        drafter = DSparkV2Drafter(config)
        taps = torch.randn(1, len(config.dspark_hidden_taps), config.hidden_dim)
        windows = torch.zeros(1, config.dspark_prefix_window, dtype=torch.long)
        lengths = torch.tensor([0])
        targets = torch.zeros(1, config.block_size + 1, dtype=torch.long)
        with pytest.raises(ValueError, match="block_size"):
            drafter.forward_training_blocks(
                hidden_taps=taps, prefix_windows=windows, prefix_lengths=lengths,
                target_blocks=targets,
            )


class TestSurvivalLabelsAndWeights:
    def test_survival_labels_cumulative_leading_match(self) -> None:
        logits = torch.zeros(1, 3, 4)
        logits[0, 0, 2] = 10.0  # argmax 2, matches target[0]
        logits[0, 1, 1] = 10.0  # argmax 1, matches target[1]
        logits[0, 2, 0] = 10.0  # argmax 0, does NOT match target[2] (3)
        targets = torch.tensor([[2, 1, 3]])
        labels = survival_labels(logits, targets)
        assert labels.tolist() == [[1.0, 1.0, 0.0]]

    def test_survival_labels_first_slot_mismatch_zeroes_rest(self) -> None:
        logits = torch.zeros(1, 2, 4)
        logits[0, 0, 0] = 10.0  # argmax 0, target wants 1 -> mismatch
        logits[0, 1, 1] = 10.0  # argmax 1, matches target[1] -- but slot0 already failed
        targets = torch.tensor([[1, 1]])
        labels = survival_labels(logits, targets)
        assert labels.tolist() == [[0.0, 0.0]]

    def test_position_weights_decay(self) -> None:
        weights = position_weights(3, gamma=4, device=torch.device("cpu"))
        assert weights[0].item() == pytest.approx(1.0)
        assert weights[1].item() < weights[0].item()
        assert weights[2].item() < weights[1].item()


class _StubHiddenProvider:
    """Fixed taps regardless of prefix -- deterministic across calls, unlike
    `_taps()` (which draws fresh random tensors each time)."""

    def __init__(self) -> None:
        self._taps = _taps()

    def __call__(self, prefix: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
        return self._taps


class TestDSparkV2SpeculativeDrafter:
    def test_draft_with_confidence_seeds_from_anchor_provider(self) -> None:
        config = _config()
        model = DSparkV2Drafter(config).eval()
        drafter = DSparkV2SpeculativeDrafter(
            model=model,
            hidden_state_provider=_StubHiddenProvider(),
            anchor_provider=lambda prefix: 7,
        )
        tokens, confidences = drafter.draft_with_confidence(DecoderSnapshot())
        assert tokens[0] == 7
        assert confidences[0] == 1.0
        assert len(tokens) == config.block_size

    def test_draft_without_confidence_matches_draft_with_confidence_tokens(self) -> None:
        config = _config()
        model = DSparkV2Drafter(config).eval()
        drafter = DSparkV2SpeculativeDrafter(
            model=model,
            hidden_state_provider=_StubHiddenProvider(),
            anchor_provider=lambda prefix: 7,
        )
        snapshot = DecoderSnapshot()
        tokens_a, _ = drafter.draft_with_confidence(snapshot)
        tokens_b = drafter.draft(snapshot)
        assert tokens_a == tokens_b

    def test_no_anchor_means_no_draft(self) -> None:
        config = _config()
        model = DSparkV2Drafter(config).eval()
        drafter = DSparkV2SpeculativeDrafter(
            model=model,
            hidden_state_provider=_StubHiddenProvider(),
            anchor_provider=lambda prefix: None,
        )
        tokens, confidences = drafter.draft_with_confidence(DecoderSnapshot())
        assert tokens == ()
        assert confidences == ()

    def test_fail_closed_on_provider_error(self) -> None:
        config = _config()
        model = DSparkV2Drafter(config).eval()

        def _raise(prefix: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
            raise RuntimeError("boom")

        drafter = DSparkV2SpeculativeDrafter(
            model=model, hidden_state_provider=_raise, anchor_provider=lambda prefix: 1
        )
        tokens, confidences = drafter.draft_with_confidence(DecoderSnapshot())
        assert tokens == ()
        assert confidences == ()
        assert isinstance(drafter.last_error, RuntimeError)
