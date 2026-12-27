"""`decode_graph` taps (S7 DFlash 2 prep, task 11): with `tap_layers` set on the cache, a decode
step that asks for `output_hidden_states` runs through the piecewise graphs and returns the
layer inputs the graphs already hold as static outputs. Without `tap_layers` nothing changes."""

from __future__ import annotations

import pytest
import torch

from tests.model.test_decode_graph import (
    _HIDDEN,
    _PREFIX,
    _WIDTH,
    _block_positions,
    _needs_cuda,
    _prefill,
    _step_position,
    _tiny_text_model,
)
from unflatten.model.decode_graph import (
    GraphedStaticKVCache,
    SpeculativeGraphedKVCache,
    graphed_decode_step_or_none,
)
from unflatten.model.speculative.static_kv_cache import StaticKVCache

_TAPS = (1, 2, 3)


def _tapped_call(model, cache, embeds, position_ids, **kwargs):
    call = {
        "inputs_embeds": embeds,
        "position_ids": position_ids,
        "past_key_values": cache,
        "use_cache": True,
        "output_hidden_states": True,
        "attn_implementation_override": None,
    }
    call.update(kwargs)
    return graphed_decode_step_or_none(model, **call)


def _hf_hidden_states(model, cache, embeds, position_ids):
    length = cache.get_seq_length()
    return model(
        inputs_embeds=embeds,
        attention_mask=torch.ones(1, length + embeds.shape[1], dtype=torch.long,
                                  device=embeds.device),
        position_ids=position_ids,
        past_key_values=cache,
        use_cache=True,
        output_hidden_states=True,
    ).hidden_states


def test_graphed_step_or_none_taps_requested_without_tap_layers_still_declined() -> None:
    model = _tiny_text_model(layers=4)
    cache = GraphedStaticKVCache(capacity=16)
    with torch.inference_mode():
        _prefill(model, cache, torch.randn(1, _PREFIX, _HIDDEN))
        out = _tapped_call(
            model, cache, torch.randn(1, 1, _HIDDEN), _step_position(100, torch.device("cpu"))
        )
    assert out is None
    assert cache.graph_runner is None


def test_graphed_step_taps_cpu_equal_hf_hidden_states_bit_for_bit() -> None:
    model = _tiny_text_model(layers=4)
    torch.manual_seed(1)
    prefix = torch.randn(1, _PREFIX, _HIDDEN)
    graphed = GraphedStaticKVCache(capacity=32)
    graphed.tap_layers = _TAPS
    reference = StaticKVCache(capacity=32)
    with torch.inference_mode():
        _prefill(model, graphed, prefix)
        _prefill(model, reference, prefix)
        for i in range(4):
            embeds = torch.randn(1, 1, _HIDDEN)
            position = _step_position(100 + i, embeds.device)
            out = _tapped_call(model, graphed, embeds, position)
            want = _hf_hidden_states(model, reference, embeds, position)
            assert out is not None
            assert len(out.hidden_states) == 5
            for index, tap in enumerate(out.hidden_states):
                if index in _TAPS:
                    assert torch.equal(tap, want[index]), (i, index)
                else:
                    assert tap is None
    assert graphed.graph_runner is not None


@pytest.mark.parametrize("q", [2, 4, 8])
def test_verify_step_taps_cpu_rows_match_hf_hidden_states(q) -> None:
    model = _tiny_text_model(layers=4)
    torch.manual_seed(4)
    prefix = torch.randn(1, _PREFIX, _HIDDEN)
    block = torch.randn(1, q, _HIDDEN)
    cache = SpeculativeGraphedKVCache(capacity=40, width=_WIDTH)
    cache.tap_layers = _TAPS
    with torch.inference_mode():
        _prefill(model, cache, prefix)
        out = _tapped_call(
            model, cache, block, _block_positions(100, q, block.device),
            attn_implementation_override="unflatten_split_causal",
        )
        # HF over one pass of prefix + block (q == kv: plain causal path)
        sequence = torch.cat([prefix, block], dim=1)
        positions = torch.cat(
            [torch.arange(_PREFIX), 100 + torch.arange(q)]
        ).view(1, 1, -1).expand(3, 1, -1)
        want = model(
            inputs_embeds=sequence,
            attention_mask=torch.ones(1, sequence.shape[1], dtype=torch.long),
            position_ids=positions,
            past_key_values=StaticKVCache(capacity=40),
            use_cache=True,
            output_hidden_states=True,
        ).hidden_states
    assert out is not None
    for index, tap in enumerate(out.hidden_states):
        if index in _TAPS:
            assert tap.shape == (1, q, _HIDDEN)
            torch.testing.assert_close(tap, want[index][:, _PREFIX:], atol=1e-5, rtol=0)
        else:
            assert tap is None


def test_verify_step_taps_requested_without_tap_layers_declined() -> None:
    model = _tiny_text_model(layers=4)
    cache = SpeculativeGraphedKVCache(capacity=40, width=_WIDTH)
    with torch.inference_mode():
        _prefill(model, cache, torch.randn(1, _PREFIX, _HIDDEN))
        out = _tapped_call(
            model, cache, torch.randn(1, 3, _HIDDEN), _block_positions(100, 3, torch.device("cpu")),
            attn_implementation_override="unflatten_split_causal",
        )
    assert out is None


@pytest.mark.parametrize("bad", [(-1,), (4,), (1, 9)])
def test_residual_taps_layer_index_out_of_range_refused(bad) -> None:
    model = _tiny_text_model(layers=4)
    cache = GraphedStaticKVCache(capacity=16)
    with torch.inference_mode():
        _prefill(model, cache, torch.randn(1, _PREFIX, _HIDDEN))
        position = _step_position(100, torch.device("cpu"))
        cache.graphed_step(model, torch.randn(1, 1, _HIDDEN), position)
    assert cache.graph_runner is not None
    with pytest.raises(ValueError, match="layer"):
        cache.graph_runner.residual_taps(bad)
    assert len(cache.graph_runner.residual_taps((0, 3))) == 2


def test_tap_layers_out_of_range_refused_by_the_step() -> None:
    model = _tiny_text_model(layers=4)
    cache = GraphedStaticKVCache(capacity=16)
    cache.tap_layers = (7,)
    with torch.inference_mode():
        _prefill(model, cache, torch.randn(1, _PREFIX, _HIDDEN))
        with pytest.raises(ValueError, match="layer"):
            _tapped_call(
                model, cache, torch.randn(1, 1, _HIDDEN), _step_position(100, torch.device("cpu"))
            )


def test_encode_step_hidden_taps_through_candidate_hook_use_graph_when_tap_layers_set(
    monkeypatch,
) -> None:
    from tests.model.test_deepstack_reference import IMAGE, TEXT_HIDDEN, VOCAB, tiny_qwen3_vl
    from unflatten.model import composite_vocab as cv
    from unflatten.model.candidate_loader import candidate_from_hf_model
    from unflatten.model.candidate_model import QwenDenseCandidateModel, TeacherForcedBatch

    calls: list[int] = []
    original = GraphedStaticKVCache.graphed_step

    def counting(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(GraphedStaticKVCache, "graphed_step", counting)
    candidate = candidate_from_hf_model(
        tiny_qwen3_vl(), model_id="tiny/qwen3-vl", dtype=torch.float32, attn_implementation="sdpa"
    )
    ranges = cv.packed_ranges(VOCAB)
    torch.manual_seed(1)
    model = QwenDenseCandidateModel(
        decode=candidate.decode, inject_visual=candidate.inject_visual,
        visual_dim=TEXT_HIDDEN, d_model=TEXT_HIDDEN, ranges=ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
    )
    model.eval()
    visual_tokens = 8
    batch = TeacherForcedBatch(
        visual_features=torch.randn(1, visual_tokens, TEXT_HIDDEN),
        composite_input_ids=torch.tensor(
            [[ranges.qwen_start + IMAGE] * visual_tokens + [ranges.byte_control_start]]
        ),
        composite_attention_mask=torch.ones(1, visual_tokens + 1, dtype=torch.long),
        image_grid_thw=torch.tensor([[1, 4, 8]]),
    )
    results = {}
    for taps in ((), (1,)):
        cache = GraphedStaticKVCache(capacity=visual_tokens + 1 + 16)
        cache.tap_layers = taps
        calls.clear()
        with torch.inference_mode():
            state, _ = model.encode_prefix(batch, initial_cache=cache)
            out = model.encode_step(state, ranges.qwen_start + 3, hidden_taps=(1,))
        results[taps] = (len(calls), out[2][0])
    assert results[()][0] == 0
    assert results[(1,)][0] > 0
    torch.testing.assert_close(results[(1,)][1], results[()][1], atol=1e-5, rtol=0)


@_needs_cuda
def test_graphed_step_taps_cuda_replay_equal_hf_hidden_states_over_many_steps() -> None:
    """20 consecutive bf16 steps; the taps of ALL steps are kept (as `TapCapture.by_position`
    keeps them) and compared with HF only after the loop. A tap that aliases a static graph
    buffer is right right after its step and wrong once the next replay overwrote it."""
    model = _tiny_text_model(layers=4).to("cuda", torch.bfloat16)
    torch.manual_seed(2)
    prefix = torch.randn(1, _PREFIX, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    graphed = GraphedStaticKVCache(capacity=48)
    graphed.tap_layers = _TAPS
    reference = StaticKVCache(capacity=48)
    kept, wanted = [], []
    with torch.inference_mode():
        _prefill(model, graphed, prefix)
        _prefill(model, reference, prefix)
        for i in range(20):
            embeds = torch.randn(1, 1, _HIDDEN, device="cuda", dtype=torch.bfloat16)
            position = _step_position(100 + i, embeds.device)
            kept.append(_tapped_call(model, graphed, embeds, position).hidden_states)
            wanted.append(_hf_hidden_states(model, reference, embeds, position))
        for i, (got, want) in enumerate(zip(kept, wanted, strict=True)):
            for index in _TAPS:
                assert torch.equal(got[index], want[index]), (i, index)


@_needs_cuda
def test_verify_step_taps_cuda_kept_across_blocks_close_to_hf_hidden_states() -> None:
    """Several verify blocks, taps of every block kept and compared after the last one."""
    model = _tiny_text_model(layers=4).to("cuda", torch.bfloat16)
    torch.manual_seed(5)
    prefix = torch.randn(1, _PREFIX, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    blocks = [torch.randn(1, q, _HIDDEN, device="cuda", dtype=torch.bfloat16)
              for q in (3, 8, 2, 5, 7)]
    cache = SpeculativeGraphedKVCache(capacity=64, width=_WIDTH)
    cache.tap_layers = _TAPS
    kept, first = [], 100
    with torch.inference_mode():
        _prefill(model, cache, prefix)
        for block in blocks:
            q = block.shape[1]
            out = _tapped_call(
                model, cache, block, _block_positions(first, q, block.device),
                attn_implementation_override="unflatten_split_causal",
            )
            kept.append(out.hidden_states)
            cache.crop(cache.get_seq_length() - q)  # blocks start at the same length
        # HF reference: prefix + each block in its own one-pass forward
        for block, got in zip(blocks, kept, strict=True):
            q = block.shape[1]
            sequence = torch.cat([prefix, block], dim=1)
            positions = torch.cat(
                [torch.arange(_PREFIX, device="cuda"), first + torch.arange(q, device="cuda")]
            ).view(1, 1, -1).expand(3, 1, -1)
            want = model(
                inputs_embeds=sequence,
                attention_mask=torch.ones(1, sequence.shape[1], dtype=torch.long, device="cuda"),
                position_ids=positions,
                past_key_values=StaticKVCache(capacity=64),
                use_cache=True,
                output_hidden_states=True,
            ).hidden_states
            for index in _TAPS:
                torch.testing.assert_close(
                    got[index], want[index][:, _PREFIX:], atol=3e-2, rtol=3e-2
                )
