"""RFC004 §37.2/§37.4: `DflashSpeculativeDrafter` lossless-equivalence against
a real `QwenDenseCandidateModel` KV cache (stub backend) -- same wiring as
`test_drafter.py::TestModelBackedPrimaryDecoder`, reused here only to prove
the tap-provider contract works against a real, non-opaque hidden state, not
just the stub token stream in `test_dflash.py`. Skipped when torch is
unavailable, matching the rest of `tests/model/`."""

from __future__ import annotations

import pytest

from unflatten.model.speculative.dflash import DflashConfig, DflashDrafter, DflashSpeculativeDrafter
from unflatten.model.speculative.drafter import OffDrafter, run_speculative_decode


class TestDflashAgainstRealKVCache:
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
        return model, batch, ranges.total_count, d_model

    class _ModelPrimaryWithHiddenTaps:
        """Same prefix<->KV-cache reconciliation as
        `test_drafter.TestModelBackedPrimaryDecoder._ModelPrimaryDecoder`,
        plus a public tap accessor for `DflashSpeculativeDrafter`."""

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

        def hidden_for_prefix(self, prefix: tuple[int, ...]):
            self._sync_to(prefix)
            return self._hiddens[len(prefix)]

    def _primary(self):
        model, batch, vocab_size, d_model = self._build()
        import torch

        with torch.inference_mode():
            prefix_state, prefix_hidden = model.encode_prefix(batch)
        primary = self._ModelPrimaryWithHiddenTaps(model, prefix_state, prefix_hidden)
        return primary, vocab_size, d_model

    def test_dflash_adapter_with_random_weights_matches_off_over_real_kv_cache(self) -> None:
        import torch

        primary, vocab_size, d_model = self._primary()
        with torch.inference_mode():
            off_result = run_speculative_decode(primary, OffDrafter(), max_tokens=4)

            spec_primary, _, _ = self._primary()
            config = DflashConfig(
                hidden_dim=d_model, d_model=8, vocab_size=vocab_size, block_size=2, num_steps=2
            )
            torch.manual_seed(7)
            adapter = DflashSpeculativeDrafter(
                model=DflashDrafter(config).eval(),
                hidden_state_provider=spec_primary.hidden_for_prefix,
            )
            spec_result = run_speculative_decode(spec_primary, adapter, max_tokens=4)

        assert spec_result.committed_tokens == off_result.committed_tokens
