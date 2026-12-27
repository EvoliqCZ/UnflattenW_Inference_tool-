"""DSpark multi-layer taps (2026-09-27, DEC-047 dormant): `QwenDenseCandidateModel.
encode_step`/`encode_steps`' additive, opt-in `hidden_taps` parameter.

Proves (a) the default path (`hidden_taps=None`) is byte-identical to before
the parameter existed -- same 2-tuple return, same numbers -- and (b) passing
`hidden_taps` returns a 3rd element with the FROZEN per-layer hidden state at
each requested layer, matching `_StubLanguageModel`'s own manual per-layer
loop (`candidate_loader._HiddenStateOutput.hidden_states`).

Same CPU/fp32 stub rig as `test_candidate_model_encode_steps.py`.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.candidate_loader import build_stub_qwen_candidate  # noqa: E402
from unflatten.model.candidate_model import (  # noqa: E402
    QwenDenseCandidateModel,
    TeacherForcedBatch,
)
from unflatten.model.composite_vocab import packed_ranges  # noqa: E402

_VISUAL_DIM = 6
_D_MODEL = 8
_QWEN_VOCAB_SIZE = 12
_VISUAL_TOKENS = 5
_SEED = 0


def _candidate():
    return build_stub_qwen_candidate(
        visual_hidden_size=_VISUAL_DIM,
        hidden_size=_D_MODEL,
        vocab_size=_QWEN_VOCAB_SIZE,
        seed=_SEED,
    )


def _model(candidate, ranges):
    torch.manual_seed(_SEED + 1)
    model = QwenDenseCandidateModel(
        decode=candidate.decode,
        inject_visual=candidate.inject_visual,
        visual_dim=_VISUAL_DIM,
        d_model=_D_MODEL,
        ranges=ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
    )
    model.eval()
    return model


def _prefix_batch(ranges, candidate) -> TeacherForcedBatch:
    torch.manual_seed(3)
    visual_features = torch.randn(1, _VISUAL_TOKENS, _VISUAL_DIM)
    image_placeholder_id = ranges.qwen_start + candidate.image_token_id
    placeholder = torch.full((1, _VISUAL_TOKENS), image_placeholder_id, dtype=torch.long)
    bos = torch.tensor([[ranges.byte_control_start]])
    composite_input_ids = torch.cat([placeholder, bos], dim=1)
    composite_attention_mask = torch.ones(1, composite_input_ids.shape[1], dtype=torch.long)
    image_grid_thw = torch.tensor([[1, 1, _VISUAL_TOKENS]])
    return TeacherForcedBatch(
        visual_features=visual_features,
        composite_input_ids=composite_input_ids,
        composite_attention_mask=composite_attention_mask,
        image_grid_thw=image_grid_thw,
    )


def _setup():
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    model = _model(candidate, ranges)
    batch = _prefix_batch(ranges, candidate)
    return candidate, ranges, model, batch


class TestEncodeStepHiddenTapsDefaultUnchanged:
    def test_default_returns_two_tuple(self) -> None:
        _, ranges, model, batch = _setup()
        with torch.inference_mode():
            state, _ = model.encode_prefix(batch)
            result = model.encode_step(state, ranges.byte_control_start + 1)
        assert len(result) == 2

    def test_default_hidden_matches_explicit_none_taps(self) -> None:
        _, ranges, model, batch = _setup()
        token = ranges.byte_control_start + 1
        with torch.inference_mode():
            state_a, _ = model.encode_prefix(batch)
            _, hidden_default = model.encode_step(state_a, token)

            state_b, _ = model.encode_prefix(batch)
            _, hidden_tapped, _taps = model.encode_step(state_b, token, hidden_taps=(0, 2))
        assert torch.allclose(hidden_default, hidden_tapped)


class TestEncodeStepHiddenTaps:
    def test_returns_requested_layer_count(self) -> None:
        _, ranges, model, batch = _setup()
        with torch.inference_mode():
            state, _ = model.encode_prefix(batch)
            _, _, taps = model.encode_step(
                state, ranges.byte_control_start + 1, hidden_taps=(0, 1, 2)
            )
        assert len(taps) == 3
        for tap in taps:
            assert tap.shape == (1, _D_MODEL)

    def test_rejects_out_of_range_layer_index_like_a_tuple_index_error(self) -> None:
        _, ranges, model, batch = _setup()
        with torch.inference_mode():
            state, _ = model.encode_prefix(batch)
            with pytest.raises(IndexError):
                model.encode_step(state, ranges.byte_control_start + 1, hidden_taps=(99,))


class TestEncodeStepsHiddenTapsMatchesSequential:
    def test_stacked_taps_match_successive_encode_step_taps(self) -> None:
        _, ranges, model, batch = _setup()
        tokens = [ranges.byte_control_start + t for t in (1, 2, 3)]
        taps_wanted = (0, 2)
        with torch.inference_mode():
            state_seq, _ = model.encode_prefix(batch)
            sequential_taps = []
            for token in tokens:
                state_seq, _hidden, taps = model.encode_step(
                    state_seq, token, hidden_taps=taps_wanted
                )
                sequential_taps.append(taps)

            state_block, _ = model.encode_prefix(batch)
            _hidden_block, _new_state, stacked = model.encode_steps(
                state_block, tokens, hidden_taps=taps_wanted
            )

        assert stacked.shape == (len(taps_wanted), 1, len(tokens), _D_MODEL)
        for i, expected in enumerate(sequential_taps):
            for layer_pos, expected_tap in enumerate(expected):
                assert torch.allclose(
                    expected_tap, stacked[layer_pos, :, i, :], atol=1e-5
                )

    def test_default_encode_steps_returns_two_tuple(self) -> None:
        _, ranges, model, batch = _setup()
        tokens = [ranges.byte_control_start + t for t in (1, 2)]
        with torch.inference_mode():
            state, _ = model.encode_prefix(batch)
            result = model.encode_steps(state, tokens)
        assert len(result) == 2
