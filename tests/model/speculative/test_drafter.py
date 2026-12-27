"""RFC004 §37 SpeculativeDrafter protocol: off fallback, lossless equivalence, rollback."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from unflatten.model.speculative.drafter import (
    DecoderSnapshot,
    OffDrafter,
    OracleDrafter,
    SpeculativeDecodingConfig,
    run_speculative_decode,
    token_stream_ast_hash,
)

#: A fixed reference stream the stub primary decoder walks through greedily.
_REFERENCE_STREAM = (11, 22, 33, 44, 55, 66, 7)
_MAX_TOKENS = len(_REFERENCE_STREAM)


class _StubPrimary:
    """Deterministic greedy "primary decoder + grammar verify" over a fixed stream."""

    def __init__(self, stream: tuple[int, ...] = _REFERENCE_STREAM) -> None:
        self.stream = stream

    def next_token(self, prefix: tuple[int, ...]) -> int | None:
        if len(prefix) >= len(self.stream):
            return None
        return self.stream[len(prefix)]

    def verify_step(self, prefix: tuple[int, ...], candidate_token: int) -> bool:
        expected = self.next_token(prefix)
        return expected is not None and expected == candidate_token


class TestOffFallback:
    def test_off_drafter_reproduces_primary_only_decode(self) -> None:
        primary = _StubPrimary()
        result = run_speculative_decode(primary, OffDrafter(), max_tokens=_MAX_TOKENS)
        assert result.committed_tokens == _REFERENCE_STREAM

    def test_off_drafter_stops_at_end_of_stream(self) -> None:
        primary = _StubPrimary()
        result = run_speculative_decode(primary, OffDrafter(), max_tokens=1000)
        assert result.committed_tokens == _REFERENCE_STREAM


class TestLosslessEquivalence:
    def test_oracle_drafter_matches_off_token_stream(self) -> None:
        primary = _StubPrimary()
        off_result = run_speculative_decode(primary, OffDrafter(), max_tokens=_MAX_TOKENS)
        oracle_result = run_speculative_decode(
            primary, OracleDrafter(primary=primary, max_block=3), max_tokens=_MAX_TOKENS
        )
        assert oracle_result.committed_tokens == off_result.committed_tokens

    def test_oracle_drafter_matches_off_ast_hash(self) -> None:
        primary = _StubPrimary()
        off_result = run_speculative_decode(primary, OffDrafter(), max_tokens=_MAX_TOKENS)
        oracle_result = run_speculative_decode(
            primary, OracleDrafter(primary=primary, max_block=2), max_tokens=_MAX_TOKENS
        )
        assert token_stream_ast_hash(oracle_result.committed_tokens) == token_stream_ast_hash(
            off_result.committed_tokens
        )

    def test_rejected_draft_falls_back_without_corrupting_stream(self) -> None:
        primary = _StubPrimary()

        class _WrongDrafter:
            def draft(self, snapshot: DecoderSnapshot) -> tuple[int, ...]:
                return (999, 998)  # never matches the primary stream

        result = run_speculative_decode(primary, _WrongDrafter(), max_tokens=_MAX_TOKENS)
        assert result.committed_tokens == _REFERENCE_STREAM


class TestRollback:
    def test_exception_between_verify_and_commit_leaves_snapshot_untouched(self) -> None:
        primary = _StubPrimary()
        pre_draft = DecoderSnapshot(committed_tokens=(11, 22))

        def raising_commit(snapshot: DecoderSnapshot, accepted: tuple[int, ...]) -> DecoderSnapshot:
            raise RuntimeError("simulated failure between verify and commit")

        with pytest.raises(RuntimeError, match="simulated failure"):
            run_speculative_decode(
                primary,
                OffDrafter(),
                max_tokens=_MAX_TOKENS,
                start=pre_draft,
                commit=raising_commit,
            )
        # `pre_draft` itself is untouched -- DecoderSnapshot is immutable and
        # nothing in `run_speculative_decode` mutates it before `commit` runs.
        assert pre_draft.committed_tokens == (11, 22)

    def test_decode_resumes_cleanly_from_the_pre_rollback_snapshot(self) -> None:
        primary = _StubPrimary()
        pre_draft = DecoderSnapshot(committed_tokens=(11, 22))

        def raising_commit(snapshot: DecoderSnapshot, accepted: tuple[int, ...]) -> DecoderSnapshot:
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            run_speculative_decode(
                primary,
                OffDrafter(),
                max_tokens=_MAX_TOKENS,
                start=pre_draft,
                commit=raising_commit,
            )
        resumed = run_speculative_decode(
            primary, OffDrafter(), max_tokens=_MAX_TOKENS, start=pre_draft
        )
        assert resumed.committed_tokens == _REFERENCE_STREAM


class TestModelBackedPrimaryDecoder:
    """RFC004 §37.4-5 (DEC-047): a real `QwenDenseCandidateModel` (stub
    backend) wired behind `PrimaryDecoder`, using `IncrementalDecodeState
    .snapshot`/`.rollback_to` (candidate_model.py) to reconcile this
    harness's prefix-based calling convention with the model's append-only
    `encode_step` -- the module docstring's named gap, closed. Skipped
    (not merely soft-imported) when `torch` is unavailable, matching the
    rest of `tests/model/`'s convention."""

    @staticmethod
    def _build():
        torch = pytest.importorskip("torch")
        from unflatten.model.candidate_loader import build_stub_qwen_candidate
        from unflatten.model.candidate_model import QwenDenseCandidateModel, TeacherForcedBatch
        from unflatten.model.composite_vocab import packed_ranges

        visual_dim, d_model, qwen_vocab, visual_tokens = 6, 8, 12, 5
        candidate = build_stub_qwen_candidate(
            visual_hidden_size=visual_dim, hidden_size=d_model, vocab_size=qwen_vocab, seed=0
        )
        ranges = packed_ranges(qwen_vocab)
        torch.manual_seed(1)
        model = QwenDenseCandidateModel(
            decode=candidate.decode,
            inject_visual=candidate.inject_visual,
            visual_dim=visual_dim,
            d_model=d_model,
            ranges=ranges,
            qwen_embedding_weight=candidate.embed_tokens.weight,
            qwen_lm_head_weight=candidate.lm_head_weight,
        )
        model.eval()

        torch.manual_seed(3)
        visual_features = torch.randn(1, visual_tokens, visual_dim)
        placeholder_id = ranges.qwen_start + candidate.image_token_id
        composite_input_ids = torch.full((1, visual_tokens), placeholder_id, dtype=torch.long)
        batch = TeacherForcedBatch(
            visual_features=visual_features,
            composite_input_ids=composite_input_ids,
            composite_attention_mask=torch.ones(1, visual_tokens, dtype=torch.long),
            image_grid_thw=torch.tensor([[1, 1, visual_tokens]]),
        )
        return model, batch

    class _ModelPrimaryDecoder:
        """`PrimaryDecoder` over a real KV cache. Greedy = argmax of
        `composite_head`'s own logits at the current hidden state --
        genuinely the model's own next-token decision, not a fixture
        constant. `_sync_to` is the KV-cache reconciliation: a one-token
        forward extension calls `encode_step`; a shrink rewinds via
        `IncrementalDecodeState.rollback_to` to a previously visited
        checkpoint -- exactly the situation `run_speculative_decode`
        produces when a round's verification restarts from `committed`
        after a longer, ultimately-rejected block was explored."""

        def __init__(self, model, prefix_state, prefix_hidden) -> None:
            self._model = model
            self._state = prefix_state
            self._cached_prefix: tuple[int, ...] = ()
            self._checkpoints = {0: prefix_state.snapshot()}
            self._hiddens = {0: prefix_hidden}

        def _greedy_from(self, hidden):
            logits = self._model.composite_head(hidden.view(1, 1, -1))
            return int(logits[0, 0].argmax().item())

        def _sync_to(self, prefix: tuple[int, ...]) -> None:
            if prefix == self._cached_prefix:
                return
            if len(prefix) < len(self._cached_prefix):
                self._state = self._state.rollback_to(self._checkpoints[len(prefix)])
                self._cached_prefix = prefix
                return
            if (
                len(prefix) == len(self._cached_prefix) + 1
                and prefix[: len(self._cached_prefix)] == self._cached_prefix
            ):
                new_token = prefix[-1]
                self._state, hidden = self._model.encode_step(self._state, new_token)
                self._cached_prefix = prefix
                self._checkpoints[len(prefix)] = self._state.snapshot()
                self._hiddens[len(prefix)] = hidden
                return
            raise AssertionError(f"unexpected prefix jump from {self._cached_prefix} to {prefix}")

        def next_token(self, prefix: tuple[int, ...]) -> int | None:
            self._sync_to(prefix)
            return self._greedy_from(self._hiddens[len(prefix)])

        def verify_step(self, prefix: tuple[int, ...], candidate_token: int) -> bool:
            return self.next_token(prefix) == candidate_token

    def _primary(self):
        model, batch = self._build()
        import torch

        with torch.inference_mode():
            prefix_state, prefix_hidden = model.encode_prefix(batch)
        return self._ModelPrimaryDecoder(model, prefix_state, prefix_hidden)

    def test_off_drafter_runs_the_models_own_greedy_decode(self) -> None:
        import torch

        with torch.inference_mode():
            result = run_speculative_decode(self._primary(), OffDrafter(), max_tokens=4)
        assert len(result.committed_tokens) == 4

    def test_oracle_drafter_matches_the_models_own_greedy_decode(self) -> None:
        # `max_block=1`: the stub's greedy decode is a fixed point (same
        # hidden -> same token forever, no end-of-stream `None`), so a
        # multi-token block would over-accept past `max_tokens` --
        # `run_speculative_decode`'s existing loop (unchanged by this task)
        # bounds ROUNDS, not tokens within an accepted block, exactly like
        # `_StubPrimary`'s own tests rely on a stream that ends via `None`
        # to stay in bounds instead.
        import torch

        with torch.inference_mode():
            off_result = run_speculative_decode(self._primary(), OffDrafter(), max_tokens=4)
            oracle_primary = self._primary()
            oracle_result = run_speculative_decode(
                oracle_primary,
                OracleDrafter(primary=oracle_primary, max_block=1),
                max_tokens=4,
            )
        assert oracle_result.committed_tokens == off_result.committed_tokens

    def test_reject_and_rollback_still_matches_the_models_own_greedy_decode(self) -> None:
        """A drafter proposing 2 correct tokens then 1 deliberately wrong
        one, every round: `run_speculative_decode` accepts the 2, rejects
        the 3rd, and the NEXT round's verification restarts from the
        (shorter) committed prefix -- exercising `_ModelPrimaryDecoder`'s
        `rollback_to` shrink path. Final token stream must still match the
        model's own greedy decode exactly."""
        import torch

        class _TwoCorrectOneWrongDrafter:
            def __init__(self, primary) -> None:
                self._primary = primary

            def draft(self, snapshot: DecoderSnapshot) -> tuple[int, ...]:
                prefix = list(snapshot.committed_tokens)
                proposed: list[int] = []
                for _ in range(2):
                    token = self._primary.next_token(tuple(prefix))
                    if token is None:
                        return tuple(proposed)
                    proposed.append(token)
                    prefix.append(token)
                proposed.append(-1)  # never matches a real composite id
                return tuple(proposed)

        # `max_tokens=4` divides evenly by the 2 tokens each round accepts
        # (see the fixed-point note on `test_oracle_drafter_matches_the_
        # models_own_greedy_decode`), so no round can push committed length
        # past the cap.
        with torch.inference_mode():
            off_result = run_speculative_decode(self._primary(), OffDrafter(), max_tokens=4)
            spec_primary = self._primary()
            spec_result = run_speculative_decode(
                spec_primary,
                _TwoCorrectOneWrongDrafter(spec_primary),
                max_tokens=4,
            )
        assert spec_result.committed_tokens == off_result.committed_tokens


class TestSpeculativeDecodingConfig:
    def test_off_needs_no_installed_speculators(self) -> None:
        config = SpeculativeDecodingConfig(mtp_aux_training_used=False)
        assert config.runtime_active_speculator == "off"

    def test_active_speculator_must_be_installed(self) -> None:
        with pytest.raises(ValueError, match="is not in installed_speculators"):
            SpeculativeDecodingConfig(
                mtp_aux_training_used=False,
                runtime_active_speculator="dflash_speculator",
                drafter_target_compatibility_hash="hash",
            )

    def test_active_speculator_requires_compatibility_hash(self) -> None:
        with pytest.raises(ValueError, match="requires drafter_target_compatibility_hash"):
            SpeculativeDecodingConfig(
                mtp_aux_training_used=False,
                installed_speculators=("dflash_speculator",),
                runtime_active_speculator="dflash_speculator",
            )

    def test_unknown_installed_speculator_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown speculator"):
            SpeculativeDecodingConfig(
                mtp_aux_training_used=False, installed_speculators=("legacy_visual_dflash",)
            )

    def test_valid_active_speculator_constructs(self) -> None:
        config = SpeculativeDecodingConfig(
            mtp_aux_training_used=True,
            installed_speculators=("dflash_speculator",),
            runtime_active_speculator="dflash_speculator",
            drafter_target_compatibility_hash="sha256:abc",
        )
        assert config.runtime_active_speculator == "dflash_speculator"


@dataclass(frozen=True)
class _Back:
    """A primary decision that is not a token: rewind to ``position``."""

    position: int


class _ScriptedPrimary:
    """Primary that answers from a fixed script, whatever the prefix is."""

    def __init__(self, script: tuple[object, ...]) -> None:
        self._script = iter(script)

    def next_token(self, prefix: tuple[int, ...]) -> object:
        return next(self._script, None)

    def verify_step(self, prefix: tuple[int, ...], candidate_token: int) -> bool:
        return False


_REWIND_SCRIPT = (1, 2, 3, _Back(position=1), 7, 8, None)


def _run_rewind(max_tokens: int, script: tuple[object, ...] = _REWIND_SCRIPT):
    calls: list[tuple[tuple[int, ...], object]] = []

    def rewind(snapshot: DecoderSnapshot, decision: object) -> DecoderSnapshot:
        calls.append((snapshot.committed_tokens, decision))
        assert isinstance(decision, _Back)
        return DecoderSnapshot(committed_tokens=snapshot.committed_tokens[: decision.position])

    result = run_speculative_decode(
        _ScriptedPrimary(script), OffDrafter(), max_tokens=max_tokens, rewind=rewind
    )
    return result, calls


def test_run_speculative_decode_rewind_truncates_and_spends_one_step() -> None:
    result, calls = _run_rewind(max_tokens=1000)
    assert result.committed_tokens == (1, 7, 8)
    assert calls == [((1, 2, 3), _Back(position=1))]


def test_run_speculative_decode_budget_counts_rewound_tokens_and_the_rewind() -> None:
    result, _ = _run_rewind(max_tokens=5)
    assert result.committed_tokens == (1, 7)


def test_run_speculative_decode_rewind_at_the_last_budget_step_is_carried_out() -> None:
    # Plain decode does the same: the rewind is the last step inside the budget.
    result, calls = _run_rewind(max_tokens=4)
    assert len(calls) == 1
    assert result.committed_tokens == (1,)


def test_run_speculative_decode_rewind_beyond_the_budget_is_never_decided() -> None:
    result, calls = _run_rewind(max_tokens=3)
    assert calls == []
    assert result.committed_tokens == (1, 2, 3)


def test_run_speculative_decode_non_token_decision_without_rewind_raises_type_error() -> None:
    with pytest.raises(TypeError, match="no rewind callback"):
        run_speculative_decode(
            _ScriptedPrimary((1, _Back(position=0))), OffDrafter(), max_tokens=10
        )


def test_run_speculative_decode_rewind_returning_longer_snapshot_raises_value_error() -> None:
    with pytest.raises(ValueError, match="longer"):
        run_speculative_decode(
            _ScriptedPrimary((1, _Back(position=0))),
            OffDrafter(),
            max_tokens=10,
            rewind=lambda snapshot, decision: DecoderSnapshot(
                committed_tokens=snapshot.committed_tokens + (5,)
            ),
        )


def test_oracle_drafter_stops_at_a_non_token_decision() -> None:
    primary = _ScriptedPrimary((4, 5, _Back(position=0), 6))
    drafter = OracleDrafter(primary=primary, max_block=8)
    assert drafter.draft(DecoderSnapshot()) == (4, 5)
