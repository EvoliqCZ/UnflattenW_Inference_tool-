"""RFC004 §37.2, §37.4-5: `dflash_speculator` drafter, compatibility hash, adapter."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.speculative.dflash import (  # noqa: E402
    DflashConfig,
    DflashDrafter,
    DflashDrafterStale,
    DflashSpeculativeDrafter,
    assert_drafter_compatible,
    assert_taps_compatible,
    drafter_target_compatibility_hash,
    taps_compatibility_hash,
)
from unflatten.model.speculative.drafter import (  # noqa: E402
    DecoderSnapshot,
    OffDrafter,
    SpeculativeDecodingConfig,
    run_speculative_decode,
    token_stream_ast_hash,
)


def _config(**overrides) -> DflashConfig:
    defaults = dict(hidden_dim=6, d_model=8, vocab_size=12, block_size=3, num_steps=2, seed=0)
    defaults.update(overrides)
    return DflashConfig(**defaults)


class TestDflashConfig:
    def test_rejects_block_size_below_one(self) -> None:
        with pytest.raises(ValueError, match="block_size"):
            _config(block_size=0)

    def test_rejects_num_steps_below_one(self) -> None:
        with pytest.raises(ValueError, match="num_steps"):
            _config(num_steps=0)

    def test_rejects_unpinned_anchor_policy(self) -> None:
        with pytest.raises(ValueError, match="anchor_policy"):
            _config(anchor_policy="leftmost_first")


class TestDflashDrafterDeterminism:
    def test_draft_block_is_deterministic_given_fixed_weights(self) -> None:
        torch.manual_seed(0)
        model = DflashDrafter(_config())
        model.eval()
        hidden = torch.randn(6)
        first = model.draft_block(hidden_tap=hidden, prefix_tokens=(1, 2))
        second = model.draft_block(hidden_tap=hidden, prefix_tokens=(1, 2))
        assert first == second

    def test_draft_block_deterministic_regardless_of_training_mode(self) -> None:
        torch.manual_seed(0)
        model = DflashDrafter(_config())
        hidden = torch.randn(6)
        model.train()
        train_mode = model.draft_block(hidden_tap=hidden, prefix_tokens=())
        model.eval()
        eval_mode = model.draft_block(hidden_tap=hidden, prefix_tokens=())
        assert train_mode == eval_mode

    def test_draft_block_returns_block_size_tokens(self) -> None:
        torch.manual_seed(0)
        config = _config(block_size=5)
        model = DflashDrafter(config)
        result = model.draft_block(hidden_tap=torch.randn(6), prefix_tokens=(1,))
        assert len(result) == 5

    def test_draft_block_has_no_gradient_side_effect(self) -> None:
        torch.manual_seed(0)
        model = DflashDrafter(_config())
        hidden = torch.randn(6, requires_grad=True)
        model.draft_block(hidden_tap=hidden, prefix_tokens=(1,))
        for param in model.parameters():
            assert param.grad is None


class TestCompatibilityHash:
    def test_hash_is_deterministic(self) -> None:
        config = _config()
        args = dict(
            target_checkpoint_hash="sha256:" + "a" * 64,
            tokenizer_identity="sha256:" + "b" * 64,
            structural_vocabulary_hash="sha256:" + "c" * 64,
            config=config,
        )
        assert drafter_target_compatibility_hash(**args) == drafter_target_compatibility_hash(
            **args
        )

    def test_hash_changes_with_target_checkpoint(self) -> None:
        config = _config()
        base = drafter_target_compatibility_hash(
            target_checkpoint_hash="sha256:" + "a" * 64,
            tokenizer_identity="sha256:" + "b" * 64,
            structural_vocabulary_hash="sha256:" + "c" * 64,
            config=config,
        )
        changed = drafter_target_compatibility_hash(
            target_checkpoint_hash="sha256:" + "9" * 64,
            tokenizer_identity="sha256:" + "b" * 64,
            structural_vocabulary_hash="sha256:" + "c" * 64,
            config=config,
        )
        assert base != changed

    def test_hash_changes_with_block_config(self) -> None:
        args = dict(
            target_checkpoint_hash="sha256:" + "a" * 64,
            tokenizer_identity="sha256:" + "b" * 64,
            structural_vocabulary_hash="sha256:" + "c" * 64,
        )
        base = drafter_target_compatibility_hash(config=_config(block_size=3), **args)
        changed = drafter_target_compatibility_hash(config=_config(block_size=4), **args)
        assert base != changed

    def test_assert_drafter_compatible_passes_on_match(self) -> None:
        assert_drafter_compatible(expected_hash="sha256:x", current_hash="sha256:x")

    def test_assert_drafter_compatible_refuses_on_mismatch(self) -> None:
        with pytest.raises(DflashDrafterStale, match="mismatch"):
            assert_drafter_compatible(expected_hash="sha256:x", current_hash="sha256:y")


class TestTapsCompatibilityHash:
    """`taps_compatibility_hash` (2026-09-28): what a taps export depends on,
    independent of the drafter architecture trained on it (unblocks
    `dspark_v2` against `dspark`-exported taps, see the runbook §0.2)."""

    def _args(self, **overrides) -> dict:
        defaults = dict(
            target_checkpoint_hash="sha256:" + "a" * 64,
            tokenizer_identity="sha256:" + "b" * 64,
            structural_vocabulary_hash="sha256:" + "c" * 64,
            hidden_taps=(9, 18, 27, 35),
            final_tap=True,
            dtype="bfloat16",
            export_mode="teacher_forced",
        )
        defaults.update(overrides)
        return defaults

    def test_hash_is_deterministic(self) -> None:
        args = self._args()
        assert taps_compatibility_hash(**args) == taps_compatibility_hash(**args)

    def test_hash_changes_with_target_checkpoint(self) -> None:
        base = taps_compatibility_hash(**self._args())
        changed = taps_compatibility_hash(
            **self._args(target_checkpoint_hash="sha256:" + "9" * 64)
        )
        assert base != changed

    def test_hash_changes_with_hidden_taps(self) -> None:
        base = taps_compatibility_hash(**self._args())
        changed = taps_compatibility_hash(**self._args(hidden_taps=(1, 2, 3, 4)))
        assert base != changed

    def test_hash_changes_with_export_mode(self) -> None:
        base = taps_compatibility_hash(**self._args())
        changed = taps_compatibility_hash(**self._args(export_mode="free_running"))
        assert base != changed

    def test_hash_is_independent_of_drafter_architecture(self) -> None:
        """The whole point of this hash: a `dspark` and a `dspark_v2`
        drafter (different `block_size`, `variant`, head counts, ...) must
        be able to compute the SAME taps binding for the same export, since
        neither of those fields is a parameter of this function at all."""
        import inspect

        params = set(inspect.signature(taps_compatibility_hash).parameters)
        assert "block_size" not in params
        assert "variant" not in params
        assert "num_steps" not in params


class TestAssertTapsCompatible:
    def test_passes_when_current_hash_is_in_the_accepted_set(self) -> None:
        assert_taps_compatible(
            expected_hashes=frozenset({"sha256:x", "sha256:y"}), current_hash="sha256:y"
        )

    def test_refuses_when_current_hash_matches_none(self) -> None:
        with pytest.raises(DflashDrafterStale, match="mismatch"):
            assert_taps_compatible(
                expected_hashes=frozenset({"sha256:x"}), current_hash="sha256:z"
            )


_REFERENCE_STREAM = (2, 4, 6, 8, 10, 1)


class _StubPrimaryWithHidden:
    """Deterministic greedy primary + a fake hidden tap per prefix length."""

    def __init__(self, stream: tuple[int, ...] = _REFERENCE_STREAM) -> None:
        self.stream = stream

    def next_token(self, prefix: tuple[int, ...]) -> int | None:
        if len(prefix) >= len(self.stream):
            return None
        return self.stream[len(prefix)]

    def verify_step(self, prefix: tuple[int, ...], candidate_token: int) -> bool:
        expected = self.next_token(prefix)
        return expected is not None and expected == candidate_token

    def hidden_for_prefix(self, prefix: tuple[int, ...]) -> torch.Tensor:
        return torch.full((6,), float(len(prefix)))


class TestDflashSpeculativeDrafterLosslessEquivalence:
    def test_random_weights_low_acceptance_but_identical_output(self) -> None:
        torch.manual_seed(0)
        primary = _StubPrimaryWithHidden()
        off_result = run_speculative_decode(
            primary, OffDrafter(), max_tokens=len(_REFERENCE_STREAM)
        )

        config = _config(vocab_size=64, block_size=2, num_steps=2)
        model = DflashDrafter(config)
        model.eval()
        adapter = DflashSpeculativeDrafter(
            model=model, hidden_state_provider=primary.hidden_for_prefix
        )
        spec_result = run_speculative_decode(
            primary, adapter, max_tokens=len(_REFERENCE_STREAM)
        )
        assert spec_result.committed_tokens == off_result.committed_tokens
        assert token_stream_ast_hash(spec_result.committed_tokens) == token_stream_ast_hash(
            off_result.committed_tokens
        )

    def test_runtime_error_fails_closed_to_primary_with_identical_output(self) -> None:
        primary = _StubPrimaryWithHidden()
        off_result = run_speculative_decode(
            primary, OffDrafter(), max_tokens=len(_REFERENCE_STREAM)
        )

        def _raising_provider(prefix: tuple[int, ...]) -> torch.Tensor:
            raise RuntimeError("simulated hidden-state tap failure")

        config = _config(vocab_size=64, block_size=2, num_steps=2)
        adapter = DflashSpeculativeDrafter(
            model=DflashDrafter(config), hidden_state_provider=_raising_provider
        )
        spec_result = run_speculative_decode(
            primary, adapter, max_tokens=len(_REFERENCE_STREAM)
        )
        assert spec_result.committed_tokens == off_result.committed_tokens
        assert isinstance(adapter.last_error, RuntimeError)

    def test_draft_never_raises_out_of_the_adapter(self) -> None:
        adapter = DflashSpeculativeDrafter(
            model=DflashDrafter(_config()),
            hidden_state_provider=lambda prefix: (_ for _ in ()).throw(ValueError("boom")),
        )
        result = adapter.draft(DecoderSnapshot())
        assert result == ()
        assert isinstance(adapter.last_error, ValueError)


class TestSpeculativeDecodingConfigComposition:
    """§37.5: DFlash and MTP must never activate together without an
    implemented, tested composition contract -- none exists, so any attempt
    to name a composed active speculator is refused by `drafter.py`'s own
    (unmodified) `SpeculativeDecodingConfig` validation, which only accepts
    exactly one of the two registered names or `"off"`."""

    def test_composed_active_speculator_is_refused(self) -> None:
        with pytest.raises(ValueError, match="is not in installed_speculators"):
            SpeculativeDecodingConfig(
                mtp_aux_training_used=False,
                installed_speculators=("dflash_speculator", "mtp_speculator"),
                runtime_active_speculator="supported_composition",
                drafter_target_compatibility_hash="sha256:abc",
            )

    def test_installing_dflash_does_not_activate_it(self) -> None:
        config = SpeculativeDecodingConfig(
            mtp_aux_training_used=False,
            installed_speculators=("dflash_speculator",),
        )
        assert config.runtime_active_speculator == "off"
