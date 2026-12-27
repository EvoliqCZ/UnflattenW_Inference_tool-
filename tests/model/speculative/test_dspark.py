"""DSpark drafter variant (2026-09-27): `DflashConfig(variant="dspark")`,
`DSparkDrafter`, `DSparkSpeculativeDrafter`. Same lossless-equivalence and
determinism discipline as `test_dflash.py`, plus the Markov-head ablation
this variant's own docstring names."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.speculative.dflash import (  # noqa: E402
    DflashConfig,
    DSparkDrafter,
    DSparkSpeculativeDrafter,
    drafter_target_compatibility_hash,
)
from unflatten.model.speculative.drafter import (  # noqa: E402
    DecoderSnapshot,
    OffDrafter,
    run_speculative_decode,
    token_stream_ast_hash,
)


def _dspark_config(**overrides) -> DflashConfig:
    defaults = dict(
        hidden_dim=6,
        d_model=8,
        vocab_size=12,
        block_size=4,
        variant="dspark",
        dspark_hidden_taps=(0, 1, 2),
        markov_head=True,
    )
    defaults.update(overrides)
    return DflashConfig(**defaults)


def _taps(hidden_dim: int = 6, n: int = 3) -> tuple[torch.Tensor, ...]:
    return tuple(torch.randn(hidden_dim) for _ in range(n))


class TestDflashConfigDspark:
    def test_rejects_unknown_variant(self) -> None:
        with pytest.raises(ValueError, match="variant"):
            _dspark_config(variant="not-a-variant")

    def test_dspark_requires_nonempty_hidden_taps(self) -> None:
        with pytest.raises(ValueError, match="dspark_hidden_taps"):
            _dspark_config(dspark_hidden_taps=())

    def test_default_variant_is_block_diffusion(self) -> None:
        config = DflashConfig(hidden_dim=6, d_model=8, vocab_size=12)
        assert config.variant == "block_diffusion"


class TestDSparkDrafterConstruction:
    def test_rejects_non_dspark_config(self) -> None:
        block_diffusion_config = DflashConfig(hidden_dim=6, d_model=8, vocab_size=12)
        with pytest.raises(ValueError, match="variant='dspark'"):
            DSparkDrafter(block_diffusion_config)


class TestDSparkDrafterDeterminism:
    def test_draft_block_is_deterministic_given_fixed_weights(self) -> None:
        torch.manual_seed(0)
        model = DSparkDrafter(_dspark_config())
        model.eval()
        taps = _taps()
        first = model.draft_block(hidden_taps=taps, prefix_tokens=(1, 2))
        second = model.draft_block(hidden_taps=taps, prefix_tokens=(1, 2))
        assert first == second

    def test_draft_block_returns_block_size_tokens(self) -> None:
        torch.manual_seed(0)
        config = _dspark_config(block_size=6)
        model = DSparkDrafter(config)
        result = model.draft_block(hidden_taps=_taps(), prefix_tokens=(1,))
        assert len(result) == 6

    def test_draft_block_has_no_gradient_side_effect(self) -> None:
        torch.manual_seed(0)
        model = DSparkDrafter(_dspark_config())
        taps = tuple(torch.randn(6, requires_grad=True) for _ in range(3))
        model.draft_block(hidden_taps=taps, prefix_tokens=(1,))
        for param in model.parameters():
            assert param.grad is None


class TestMarkovHeadAblation:
    """§ task item 6: mutating `markov_head` must change the drafted block --
    proof that position `i` actually depends on position `i - 1`'s drafted
    token when the flag is on, unlike the ablation arm."""

    def test_markov_head_changes_drafted_block_vs_ablation(self) -> None:
        torch.manual_seed(0)
        with_markov = DSparkDrafter(_dspark_config(markov_head=True, block_size=5))
        torch.manual_seed(0)
        without_markov = DSparkDrafter(_dspark_config(markov_head=False, block_size=5))
        torch.manual_seed(1)
        taps = _taps()
        with_result = with_markov.draft_block(hidden_taps=taps, prefix_tokens=(1, 2, 3))
        without_result = without_markov.draft_block(hidden_taps=taps, prefix_tokens=(1, 2, 3))
        assert with_result != without_result

    def test_without_markov_head_every_position_is_identical(self) -> None:
        """The ablation arm has no intra-block dependency at all: every
        position reads the same block state, so a drafter whose output
        head is injective in that state produces the SAME token at every
        position -- the defect this test would catch is a Markov head that
        silently activates anyway."""
        torch.manual_seed(0)
        model = DSparkDrafter(_dspark_config(markov_head=False, block_size=4))
        result = model.draft_block(hidden_taps=_taps(), prefix_tokens=())
        assert len(set(result)) == 1


class TestForwardTrainingBlock:
    def test_shape_matches_block_size_and_vocab(self) -> None:
        torch.manual_seed(0)
        config = _dspark_config(block_size=3, vocab_size=9)
        model = DSparkDrafter(config)
        logits = model.forward_training_block(
            hidden_taps=_taps(), prefix_tokens=(1,), target_block=(0, 1, 2)
        )
        assert logits.shape == (1, 3, 9)

    def test_rejects_wrong_length_target_block(self) -> None:
        torch.manual_seed(0)
        model = DSparkDrafter(_dspark_config(block_size=3))
        with pytest.raises(ValueError, match="block_size"):
            model.forward_training_block(
                hidden_taps=_taps(), prefix_tokens=(), target_block=(0, 1)
            )

    def test_carries_gradient_to_trainable_parameters(self) -> None:
        torch.manual_seed(0)
        model = DSparkDrafter(_dspark_config(block_size=2))
        logits = model.forward_training_block(
            hidden_taps=_taps(), prefix_tokens=(), target_block=(0, 1)
        )
        logits.sum().backward()
        assert model.hidden_proj.weight.grad is not None


_REFERENCE_STREAM = (2, 4, 6, 8, 10, 1)


class _StubPrimaryWithHiddenTaps:
    def __init__(self, stream: tuple[int, ...] = _REFERENCE_STREAM) -> None:
        self.stream = stream

    def next_token(self, prefix: tuple[int, ...]) -> int | None:
        if len(prefix) >= len(self.stream):
            return None
        return self.stream[len(prefix)]

    def verify_step(self, prefix: tuple[int, ...], candidate_token: int) -> bool:
        expected = self.next_token(prefix)
        return expected is not None and expected == candidate_token

    def hidden_taps_for_prefix(self, prefix: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
        return tuple(torch.full((6,), float(len(prefix))) for _ in range(3))


class TestDSparkSpeculativeDrafterLosslessEquivalence:
    def test_random_weights_low_acceptance_but_identical_output(self) -> None:
        torch.manual_seed(0)
        primary = _StubPrimaryWithHiddenTaps()
        off_result = run_speculative_decode(
            primary, OffDrafter(), max_tokens=len(_REFERENCE_STREAM)
        )

        config = _dspark_config(vocab_size=64, block_size=3)
        model = DSparkDrafter(config)
        model.eval()
        adapter = DSparkSpeculativeDrafter(
            model=model, hidden_state_provider=primary.hidden_taps_for_prefix
        )
        spec_result = run_speculative_decode(
            primary, adapter, max_tokens=len(_REFERENCE_STREAM)
        )
        assert spec_result.committed_tokens == off_result.committed_tokens
        assert token_stream_ast_hash(spec_result.committed_tokens) == token_stream_ast_hash(
            off_result.committed_tokens
        )

    def test_runtime_error_fails_closed_to_primary(self) -> None:
        primary = _StubPrimaryWithHiddenTaps()
        off_result = run_speculative_decode(
            primary, OffDrafter(), max_tokens=len(_REFERENCE_STREAM)
        )

        def _raising_provider(prefix: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
            raise RuntimeError("simulated hidden-state tap failure")

        adapter = DSparkSpeculativeDrafter(
            model=DSparkDrafter(_dspark_config(vocab_size=64)),
            hidden_state_provider=_raising_provider,
        )
        spec_result = run_speculative_decode(
            primary, adapter, max_tokens=len(_REFERENCE_STREAM)
        )
        assert spec_result.committed_tokens == off_result.committed_tokens
        assert isinstance(adapter.last_error, RuntimeError)

    def test_draft_never_raises_out_of_the_adapter(self) -> None:
        adapter = DSparkSpeculativeDrafter(
            model=DSparkDrafter(_dspark_config()),
            hidden_state_provider=lambda prefix: (_ for _ in ()).throw(ValueError("boom")),
        )
        result = adapter.draft(DecoderSnapshot())
        assert result == ()
        assert isinstance(adapter.last_error, ValueError)


class TestCompatibilityHashMovesWithVariantFields:
    def test_hash_changes_with_variant(self) -> None:
        args = dict(
            target_checkpoint_hash="sha256:" + "a" * 64,
            tokenizer_identity="sha256:" + "b" * 64,
            structural_vocabulary_hash="sha256:" + "c" * 64,
        )
        base = drafter_target_compatibility_hash(
            config=DflashConfig(hidden_dim=6, d_model=8, vocab_size=12), **args
        )
        dspark = drafter_target_compatibility_hash(config=_dspark_config(), **args)
        assert base != dspark

    def test_hash_changes_with_dspark_hidden_taps(self) -> None:
        args = dict(
            target_checkpoint_hash="sha256:" + "a" * 64,
            tokenizer_identity="sha256:" + "b" * 64,
            structural_vocabulary_hash="sha256:" + "c" * 64,
        )
        base = drafter_target_compatibility_hash(
            config=_dspark_config(dspark_hidden_taps=(0, 1, 2)), **args
        )
        changed = drafter_target_compatibility_hash(
            config=_dspark_config(dspark_hidden_taps=(0, 4, 8)), **args
        )
        assert base != changed

    def test_hash_changes_with_markov_head(self) -> None:
        args = dict(
            target_checkpoint_hash="sha256:" + "a" * 64,
            tokenizer_identity="sha256:" + "b" * 64,
            structural_vocabulary_hash="sha256:" + "c" * 64,
        )
        base = drafter_target_compatibility_hash(
            config=_dspark_config(markov_head=True), **args
        )
        changed = drafter_target_compatibility_hash(
            config=_dspark_config(markov_head=False), **args
        )
        assert base != changed

    def test_unset_prefix_window_keeps_the_pre_existing_hash(self) -> None:
        """Literal pinned BEFORE `dspark_prefix_window` existed: the new
        optional field must not move any existing drafter's identity."""
        config = DflashConfig(
            hidden_dim=6, d_model=8, vocab_size=12, block_size=4, variant="dspark",
            dspark_hidden_taps=(0, 1, 2), markov_head=True,
        )
        assert drafter_target_compatibility_hash(
            target_checkpoint_hash="sha256:" + "a" * 64,
            tokenizer_identity="tok",
            structural_vocabulary_hash="sv",
            config=config,
        ) == "sha256:7657eb8228de3fc59a8a37d780d83137827276bb061a5da3cee732764ad7321e"

    def test_hash_changes_with_prefix_window(self) -> None:
        args = dict(
            target_checkpoint_hash="sha256:" + "a" * 64,
            tokenizer_identity="sha256:" + "b" * 64,
            structural_vocabulary_hash="sha256:" + "c" * 64,
        )
        unset = drafter_target_compatibility_hash(config=_dspark_config(), **args)
        windowed = drafter_target_compatibility_hash(
            config=_dspark_config(dspark_prefix_window=4), **args
        )
        assert unset != windowed


class TestPrefixWindow:
    """Real-data finding (DSpark rehearsal 2026-09-27): `_block_state` ran
    the 4-layer decoder over the WHOLE committed prefix on every draft --
    thousands of tokens on a real page, so one draft cost more than the
    target steps it was meant to save. `dspark_prefix_window` bounds it."""

    def test_window_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="dspark_prefix_window"):
            _dspark_config(dspark_prefix_window=0)

    def test_windowed_draft_reads_only_the_last_window_tokens(self) -> None:
        torch.manual_seed(0)
        windowed = DSparkDrafter(_dspark_config(dspark_prefix_window=3, vocab_size=64))
        unwindowed = DSparkDrafter(_dspark_config(vocab_size=64))
        unwindowed.load_state_dict(windowed.state_dict())
        taps = _taps()
        long_prefix = (5, 9, 1, 2, 3, 7, 8)
        assert windowed.draft_block(hidden_taps=taps, prefix_tokens=long_prefix) == (
            unwindowed.draft_block(hidden_taps=taps, prefix_tokens=long_prefix[-3:])
        )

    def test_window_mutant_full_prefix_differs(self) -> None:
        """The previous test would pass vacuously if the prefix never
        mattered; this one proves the tokens BEFORE the window do change
        the unwindowed draft on the same weights."""
        torch.manual_seed(0)
        unwindowed = DSparkDrafter(_dspark_config(vocab_size=64))
        taps = _taps()
        long_prefix = (5, 9, 1, 2, 3, 7, 8)
        full = unwindowed.forward_training_block(
            hidden_taps=taps, prefix_tokens=long_prefix, target_block=(0, 1, 2, 3)
        )
        cut = unwindowed.forward_training_block(
            hidden_taps=taps, prefix_tokens=long_prefix[-3:], target_block=(0, 1, 2, 3)
        )
        assert not torch.allclose(full, cut)


def _batch_inputs(config: DflashConfig, prefixes, seed: int = 3):
    generator = torch.Generator().manual_seed(seed)
    window = config.dspark_prefix_window
    taps = torch.randn(
        len(prefixes), len(config.dspark_hidden_taps), config.hidden_dim, generator=generator
    )
    windows = torch.zeros(len(prefixes), window, dtype=torch.long)
    lengths = torch.zeros(len(prefixes), dtype=torch.long)
    for row, prefix in enumerate(prefixes):
        cut = prefix[-window:]
        windows[row, : len(cut)] = torch.tensor(cut, dtype=torch.long)
        lengths[row] = len(cut)
    return taps, windows, lengths


class TestBatchedForms:
    """The trainer and the offline acceptance measurement use batched forms;
    each must equal the one-block method it batches, or the offline numbers
    describe a different drafter than the one that decodes."""

    def _model(self, **overrides) -> DSparkDrafter:
        torch.manual_seed(0)
        config = _dspark_config(dspark_prefix_window=4, vocab_size=32, **overrides)
        return DSparkDrafter(config).eval()

    def test_forward_training_blocks_equals_per_block_forward(self) -> None:
        model = self._model()
        prefixes = [(1, 2, 3, 4, 5, 6), (7,), (3, 3, 9, 10)]
        targets = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 0]])
        taps, windows, lengths = _batch_inputs(model.config, prefixes)
        batched = model.forward_training_blocks(
            hidden_taps=taps, prefix_windows=windows, prefix_lengths=lengths,
            target_blocks=targets,
        )
        for row, prefix in enumerate(prefixes):
            single = model.forward_training_block(
                hidden_taps=tuple(taps[row]), prefix_tokens=prefix,
                target_block=tuple(targets[row].tolist()),
            )
            assert torch.allclose(batched[row], single[0], atol=1e-5)

    def test_draft_blocks_equals_per_block_draft(self) -> None:
        model = self._model()
        prefixes = [(1, 2, 3, 4, 5, 6), (7,), (3, 3, 9, 10), (11, 12)]
        taps, windows, lengths = _batch_inputs(model.config, prefixes)
        batched = model.draft_blocks(
            hidden_taps=taps, prefix_windows=windows, prefix_lengths=lengths
        )
        for row, prefix in enumerate(prefixes):
            single = model.draft_block(hidden_taps=tuple(taps[row]), prefix_tokens=prefix)
            assert tuple(batched[row].tolist()) == single

    def test_batched_forms_refuse_without_a_window(self) -> None:
        torch.manual_seed(0)
        model = DSparkDrafter(_dspark_config())
        taps = torch.randn(1, 3, 6)
        with pytest.raises(ValueError, match="dspark_prefix_window"):
            model.draft_blocks(
                hidden_taps=taps,
                prefix_windows=torch.zeros(1, 2, dtype=torch.long),
                prefix_lengths=torch.ones(1, dtype=torch.long),
            )


class TestTapDtype:
    def test_bf16_taps_feed_an_fp32_drafter(self) -> None:
        """The target hands over bf16 hidden states; the drafter's own
        weights may be fp32 (training) -- `_block_state` must cast, not
        raise a matmul dtype error."""
        torch.manual_seed(0)
        model = DSparkDrafter(_dspark_config())
        taps = tuple(t.to(torch.bfloat16) for t in _taps())
        assert len(model.draft_block(hidden_taps=taps, prefix_tokens=(1, 2))) == 4


class TestTapNorm:
    """Rehearsal finding 2026-09-27: the tapped layers differ in scale by
    ~15x (mean norms ~38 / 43 / 135 / 550 at layers 9 / 18 / 27 / 35), and
    the drafter fed them raw into one projection. `dspark_tap_norm`
    normalizes each tap first; unset keeps every existing drafter and hash."""

    def test_unset_keeps_the_pre_existing_hash(self) -> None:
        config = DflashConfig(
            hidden_dim=6, d_model=8, vocab_size=12, block_size=4, variant="dspark",
            dspark_hidden_taps=(0, 1, 2), markov_head=True, dspark_tap_norm=False,
        )
        assert drafter_target_compatibility_hash(
            target_checkpoint_hash="sha256:" + "a" * 64,
            tokenizer_identity="tok",
            structural_vocabulary_hash="sv",
            config=config,
        ) == "sha256:7657eb8228de3fc59a8a37d780d83137827276bb061a5da3cee732764ad7321e"

    def test_normed_draft_ignores_a_per_tap_rescale(self) -> None:
        torch.manual_seed(0)
        model = DSparkDrafter(_dspark_config(dspark_tap_norm=True, vocab_size=64))
        taps = _taps()
        scaled = tuple(t * s for t, s in zip(taps, (1.0, 15.0, 400.0), strict=True))
        assert model.draft_block(hidden_taps=taps, prefix_tokens=(1, 2)) == model.draft_block(
            hidden_taps=scaled, prefix_tokens=(1, 2)
        )

    def test_mutant_without_norm_sees_the_rescale(self) -> None:
        torch.manual_seed(0)
        model = DSparkDrafter(_dspark_config(vocab_size=64))
        taps = _taps()
        scaled = tuple(t * s for t, s in zip(taps, (1.0, 15.0, 400.0), strict=True))
        a = model.forward_training_block(
            hidden_taps=taps, prefix_tokens=(1, 2), target_block=(0, 1, 2, 3)
        )
        b = model.forward_training_block(
            hidden_taps=scaled, prefix_tokens=(1, 2), target_block=(0, 1, 2, 3)
        )
        assert not torch.allclose(a, b)

    def test_batched_forms_apply_the_same_norm(self) -> None:
        torch.manual_seed(0)
        config = _dspark_config(dspark_prefix_window=4, vocab_size=32, dspark_tap_norm=True)
        model = DSparkDrafter(config).eval()
        prefixes = [(1, 2, 3, 4, 5), (7,)]
        taps, windows, lengths = _batch_inputs(config, prefixes)
        taps = taps * torch.tensor([1.0, 20.0, 300.0]).view(1, 3, 1)
        batched = model.draft_blocks(
            hidden_taps=taps, prefix_windows=windows, prefix_lengths=lengths
        )
        for row, prefix in enumerate(prefixes):
            single = model.draft_block(hidden_taps=tuple(taps[row]), prefix_tokens=prefix)
            assert tuple(batched[row].tolist()) == single


class TestFinalTap:
    """Rehearsal finding 2026-09-27: frozen-decoder taps alone left ~92 % of
    held-out blocks wrong at the FIRST token, which the target's own
    dense-adapted final hidden state predicts at ~90 % through the frozen
    head. `dspark_final_tap` appends that state as one more tap (last)."""

    def test_unset_keeps_the_pre_existing_hash(self) -> None:
        config = DflashConfig(
            hidden_dim=6, d_model=8, vocab_size=12, block_size=4, variant="dspark",
            dspark_hidden_taps=(0, 1, 2), markov_head=True, dspark_final_tap=False,
        )
        assert drafter_target_compatibility_hash(
            target_checkpoint_hash="sha256:" + "a" * 64,
            tokenizer_identity="tok",
            structural_vocabulary_hash="sv",
            config=config,
        ) == "sha256:7657eb8228de3fc59a8a37d780d83137827276bb061a5da3cee732764ad7321e"

    def test_final_tap_widens_the_projection_by_one_tap(self) -> None:
        model = DSparkDrafter(_dspark_config(dspark_final_tap=True))
        assert model.hidden_proj.in_features == 6 * 4
        assert model.config.n_tap_inputs == 4
        assert _dspark_config().n_tap_inputs == 3

    def test_draft_takes_the_extra_tap(self) -> None:
        torch.manual_seed(0)
        model = DSparkDrafter(_dspark_config(dspark_final_tap=True, dspark_tap_norm=True))
        assert len(model.draft_block(hidden_taps=_taps(n=4), prefix_tokens=(1,))) == 4


class TestContextLast:
    """Rehearsal finding 2026-09-27: with the context first and the block
    state read at the last PREFIX token, the read position's residual stream
    is a token embedding and the target state reaches it only through
    attention -- even the final hidden as a tap left ~94 % of held-out
    blocks wrong at the first token. `dspark_context_last` puts the context
    after the prefix and reads the block state there."""

    def test_unset_keeps_the_pre_existing_hash(self) -> None:
        config = DflashConfig(
            hidden_dim=6, d_model=8, vocab_size=12, block_size=4, variant="dspark",
            dspark_hidden_taps=(0, 1, 2), markov_head=True, dspark_context_last=False,
        )
        assert drafter_target_compatibility_hash(
            target_checkpoint_hash="sha256:" + "a" * 64,
            tokenizer_identity="tok",
            structural_vocabulary_hash="sv",
            config=config,
        ) == "sha256:7657eb8228de3fc59a8a37d780d83137827276bb061a5da3cee732764ad7321e"

    def test_context_last_changes_the_block_state_on_the_same_weights(self) -> None:
        torch.manual_seed(0)
        last = DSparkDrafter(_dspark_config(dspark_context_last=True, vocab_size=64))
        first = DSparkDrafter(_dspark_config(vocab_size=64))
        first.load_state_dict(last.state_dict())
        taps, prefix = _taps(), (1, 2, 3)
        a = last.forward_training_block(hidden_taps=taps, prefix_tokens=prefix,
                                        target_block=(0, 1, 2, 3))
        b = first.forward_training_block(hidden_taps=taps, prefix_tokens=prefix,
                                         target_block=(0, 1, 2, 3))
        assert not torch.allclose(a, b)

    def test_context_last_with_empty_prefix_equals_context_first(self) -> None:
        torch.manual_seed(0)
        last = DSparkDrafter(_dspark_config(dspark_context_last=True, vocab_size=64))
        first = DSparkDrafter(_dspark_config(vocab_size=64))
        first.load_state_dict(last.state_dict())
        taps = _taps()
        assert last.draft_block(hidden_taps=taps, prefix_tokens=()) == first.draft_block(
            hidden_taps=taps, prefix_tokens=()
        )

    def test_batched_forms_match_the_one_block_forms(self) -> None:
        torch.manual_seed(0)
        config = _dspark_config(dspark_prefix_window=4, vocab_size=32, dspark_context_last=True)
        model = DSparkDrafter(config).eval()
        prefixes = [(1, 2, 3, 4, 5, 6), (7,), (3, 3, 9, 10), (11, 12)]
        targets = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 0], [1, 1, 1, 1]])
        taps, windows, lengths = _batch_inputs(config, prefixes)
        drafted = model.draft_blocks(
            hidden_taps=taps, prefix_windows=windows, prefix_lengths=lengths
        )
        logits = model.forward_training_blocks(
            hidden_taps=taps, prefix_windows=windows, prefix_lengths=lengths,
            target_blocks=targets,
        )
        for row, prefix in enumerate(prefixes):
            assert tuple(drafted[row].tolist()) == model.draft_block(
                hidden_taps=tuple(taps[row]), prefix_tokens=prefix
            )
            single = model.forward_training_block(
                hidden_taps=tuple(taps[row]), prefix_tokens=prefix,
                target_block=tuple(targets[row].tolist()),
            )
            assert torch.allclose(logits[row], single[0], atol=1e-5)


class TestSeedFirstToken:
    """Rehearsal finding 2026-09-27: position 0 was the weak link (teacher-
    forced top-1 0.21-0.39 while positions 1-7 reached 0.30-0.49), and it is
    the one token the primary already decides exactly from its cached hidden
    state. `dspark_seed_first_token` makes the block start with the
    primary's token and the Markov head continue from it."""

    def test_unset_keeps_the_pre_existing_hash(self) -> None:
        config = DflashConfig(
            hidden_dim=6, d_model=8, vocab_size=12, block_size=4, variant="dspark",
            dspark_hidden_taps=(0, 1, 2), markov_head=True, dspark_seed_first_token=False,
        )
        assert drafter_target_compatibility_hash(
            target_checkpoint_hash="sha256:" + "a" * 64,
            tokenizer_identity="tok",
            structural_vocabulary_hash="sv",
            config=config,
        ) == "sha256:7657eb8228de3fc59a8a37d780d83137827276bb061a5da3cee732764ad7321e"

    def test_seed_requires_the_markov_head(self) -> None:
        with pytest.raises(ValueError, match="markov_head"):
            _dspark_config(markov_head=False, dspark_seed_first_token=True)

    def test_seeded_block_starts_with_the_seed_and_keeps_block_size(self) -> None:
        torch.manual_seed(0)
        model = DSparkDrafter(_dspark_config(vocab_size=64, dspark_seed_first_token=True))
        block = model.draft_block(hidden_taps=_taps(), prefix_tokens=(1, 2), first_token=37)
        assert block[0] == 37 and len(block) == 4

    def test_seed_changes_the_continuation(self) -> None:
        torch.manual_seed(0)
        model = DSparkDrafter(_dspark_config(vocab_size=64, dspark_seed_first_token=True))
        taps = _taps()
        continuations = {
            model.draft_block(hidden_taps=taps, prefix_tokens=(1, 2), first_token=t)[1:]
            for t in range(20)
        }
        assert len(continuations) > 1

    def test_seeded_batched_draft_matches_one_block(self) -> None:
        torch.manual_seed(0)
        config = _dspark_config(dspark_prefix_window=4, vocab_size=32,
                                dspark_seed_first_token=True)
        model = DSparkDrafter(config).eval()
        prefixes = [(1, 2, 3, 4, 5), (7,), (9, 9)]
        seeds = torch.tensor([3, 17, 30])
        taps, windows, lengths = _batch_inputs(config, prefixes)
        batched = model.draft_blocks(
            hidden_taps=taps, prefix_windows=windows, prefix_lengths=lengths, first_tokens=seeds
        )
        for row, prefix in enumerate(prefixes):
            assert tuple(batched[row].tolist()) == model.draft_block(
                hidden_taps=tuple(taps[row]), prefix_tokens=prefix, first_token=int(seeds[row])
            )
