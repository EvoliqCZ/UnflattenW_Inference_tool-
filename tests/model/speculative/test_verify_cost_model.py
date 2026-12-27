"""`drafter.VerifyCostModel`/`choose_verify_length` and `run_speculative_
decode`'s optional confidence-scheduled truncation (2026-09-28, DSpark v2).
"""

from __future__ import annotations

import pytest

from unflatten.model.speculative.drafter import (
    DecoderSnapshot,
    OffDrafter,
    OracleDrafter,
    VerifyCostModel,
    choose_verify_length,
    run_speculative_decode,
)

_REFERENCE_STREAM = (11, 22, 33, 44, 55, 66, 7)
_MAX_TOKENS = len(_REFERENCE_STREAM)


class _StubPrimary:
    def __init__(self, stream: tuple[int, ...] = _REFERENCE_STREAM) -> None:
        self.stream = stream

    def next_token(self, prefix: tuple[int, ...]) -> int | None:
        if len(prefix) >= len(self.stream):
            return None
        return self.stream[len(prefix)]

    def verify_step(self, prefix: tuple[int, ...], candidate_token: int) -> bool:
        expected = self.next_token(prefix)
        return expected is not None and expected == candidate_token


class _ConstantConfidenceDrafter:
    """Proposes the primary's own oracle stream (so every candidate always
    verifies) with a caller-fixed confidence value on every slot."""

    def __init__(self, primary: _StubPrimary, *, confidence: float, max_block: int = 4) -> None:
        self._oracle = OracleDrafter(primary=primary, max_block=max_block)
        self._confidence = confidence

    def draft(self, snapshot: DecoderSnapshot) -> tuple[int, ...]:
        return self._oracle.draft(snapshot)

    def draft_with_confidence(
        self, snapshot: DecoderSnapshot
    ) -> tuple[tuple[int, ...], tuple[float, ...]]:
        tokens = self._oracle.draft(snapshot)
        return tokens, (self._confidence,) * len(tokens)


class TestChooseVerifyLength:
    def _cost_model(self) -> VerifyCostModel:
        return VerifyCostModel(plain_step_cost_ms=34.0, verify_round_cost_ms=61.0)

    def test_all_confident_chooses_full_length(self) -> None:
        assert choose_verify_length((1.0,) * 7, self._cost_model()) == 7

    def test_all_zero_confidence_chooses_zero(self) -> None:
        assert choose_verify_length((0.0,) * 7, self._cost_model()) == 0

    def test_empty_survival_probs_chooses_zero(self) -> None:
        assert choose_verify_length((), self._cost_model()) == 0

    def test_rejects_non_positive_plain_step_cost(self) -> None:
        with pytest.raises(ValueError, match="plain_step_cost_ms"):
            VerifyCostModel(plain_step_cost_ms=0.0, verify_round_cost_ms=1.0)

    def test_rejects_non_positive_verify_round_cost(self) -> None:
        with pytest.raises(ValueError, match="verify_round_cost_ms"):
            VerifyCostModel(plain_step_cost_ms=1.0, verify_round_cost_ms=0.0)


class TestConfidenceScheduledDecode:
    def _cost_model(self) -> VerifyCostModel:
        return VerifyCostModel(plain_step_cost_ms=34.0, verify_round_cost_ms=61.0)

    def test_confidence_one_matches_todays_block_verify(self) -> None:
        """Forcing confidence to 1.0 must reproduce exactly the token
        stream a full, unscheduled block verify (no cost model) produces."""
        primary_a = _StubPrimary()
        drafter_a = _ConstantConfidenceDrafter(primary_a, confidence=1.0)
        with_schedule = run_speculative_decode(
            primary_a, drafter_a, max_tokens=_MAX_TOKENS, verify_cost_model=self._cost_model()
        )

        primary_b = _StubPrimary()
        drafter_b = _ConstantConfidenceDrafter(primary_b, confidence=1.0)
        without_schedule = run_speculative_decode(primary_b, drafter_b, max_tokens=_MAX_TOKENS)

        assert with_schedule.committed_tokens == without_schedule.committed_tokens
        assert with_schedule.committed_tokens == _REFERENCE_STREAM

    def test_confidence_zero_matches_plain_decode_token_for_token(self) -> None:
        """Forcing confidence to 0.0 must reproduce exactly `OffDrafter`'s
        primary-only decode -- speculation is skipped every round."""
        primary_a = _StubPrimary()
        drafter_a = _ConstantConfidenceDrafter(primary_a, confidence=0.0)
        scheduled = run_speculative_decode(
            primary_a, drafter_a, max_tokens=_MAX_TOKENS, verify_cost_model=self._cost_model()
        )

        primary_b = _StubPrimary()
        plain = run_speculative_decode(primary_b, OffDrafter(), max_tokens=_MAX_TOKENS)

        assert scheduled.committed_tokens == plain.committed_tokens
        assert scheduled.committed_tokens == _REFERENCE_STREAM

    def test_none_cost_model_ignores_confidence(self) -> None:
        """`verify_cost_model=None` (default) must behave exactly as before
        this parameter existed, even for a confidence-capable drafter."""
        primary = _StubPrimary()
        drafter = _ConstantConfidenceDrafter(primary, confidence=0.0)
        result = run_speculative_decode(primary, drafter, max_tokens=_MAX_TOKENS)
        assert result.committed_tokens == _REFERENCE_STREAM

    def test_drafter_without_confidence_is_unaffected_by_cost_model(self) -> None:
        """A plain `SpeculativeDrafter` with no `draft_with_confidence`
        ignores `verify_cost_model` entirely (byte-identical, module
        docstring)."""
        primary = _StubPrimary()
        drafter = OracleDrafter(primary=primary, max_block=4)
        result = run_speculative_decode(
            primary, drafter, max_tokens=_MAX_TOKENS, verify_cost_model=self._cost_model()
        )
        assert result.committed_tokens == _REFERENCE_STREAM
