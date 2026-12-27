"""`decode_graph`: the piecewise CUDA-graph q=1 decode step over a
`GraphedStaticKVCache` (owner speed item 1, 2026-09-29,
`docs/runs/cuda-graphs-decode-2026-09-29.md`).

CPU tests run the SAME segment decomposition eagerly against a tiny real
`Qwen3VLTextModel` and require bit-identical hidden states and K/V to HF's
own forward over a `StaticKVCache` -- the decomposition is what gets
captured on CUDA, so this is the half of exactness a CPU can prove. The
CUDA tests (skipped without a GPU) prove the other half: graph replay ==
the eager decomposition == HF's forward, bit for bit."""

from __future__ import annotations

import pytest
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

from unflatten.model.decode_graph import (
    GraphedStaticKVCache,
    SpeculativeGraphedKVCache,
    VerifyBlockGraph,
    graphed_decode_step_or_none,
)
from unflatten.model.speculative.static_kv_cache import (
    StaticKVCache,
    StaticKVCacheCapacityExceeded,
)

_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_HIDDEN = 64
_PREFIX = 7


def _tiny_text_model(*, attn: str = "sdpa", layers: int = 3, seed: int = 0) -> Qwen3VLTextModel:
    config = Qwen3VLTextConfig(
        vocab_size=32,
        hidden_size=_HIDDEN,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [4, 2, 2],
            "mrope_interleaved": True,
        },
    )
    config._attn_implementation = attn
    torch.manual_seed(seed)
    return Qwen3VLTextModel(config).eval()


def _prefill(model: Qwen3VLTextModel, cache, prefix: torch.Tensor) -> None:
    steps = prefix.shape[1]
    positions = torch.arange(steps, device=prefix.device).view(1, 1, -1).expand(3, 1, -1)
    model(
        inputs_embeds=prefix,
        attention_mask=torch.ones(1, steps, dtype=torch.long, device=prefix.device),
        position_ids=positions,
        past_key_values=cache,
        use_cache=True,
    )


def _step_position(value: int, device: torch.device) -> torch.Tensor:
    # `encode_step`'s own shape: one mRoPE id broadcast over the 3 axes.
    return torch.full((3, 1, 1), value, dtype=torch.long, device=device)


def _reference_step(model, cache: StaticKVCache, embeds: torch.Tensor, position: int):
    length = cache.get_seq_length()
    return model(
        inputs_embeds=embeds,
        attention_mask=torch.ones(1, length + 1, dtype=torch.long, device=embeds.device),
        position_ids=_step_position(position, embeds.device),
        past_key_values=cache,
        use_cache=True,
    ).last_hidden_state


def _graphed_step(model, cache: GraphedStaticKVCache, embeds: torch.Tensor, position: int):
    out = graphed_decode_step_or_none(
        model,
        inputs_embeds=embeds,
        position_ids=_step_position(position, embeds.device),
        past_key_values=cache,
        use_cache=True,
        output_hidden_states=False,
        attn_implementation_override=None,
    )
    assert out is not None
    return out.last_hidden_state


def _run_both(model, *, steps: int, device: torch.device, capacity: int = 32):
    torch.manual_seed(1)
    prefix = torch.randn(1, _PREFIX, _HIDDEN, device=device)
    step_embeds = [torch.randn(1, 1, _HIDDEN, device=device) for _ in range(steps)]
    reference_cache = StaticKVCache(capacity=capacity)
    graphed_cache = GraphedStaticKVCache(capacity=capacity)
    reference, graphed = [], []
    with torch.inference_mode():
        _prefill(model, reference_cache, prefix)
        _prefill(model, graphed_cache, prefix)
        for index, embeds in enumerate(step_embeds):
            # A position that is NOT the cache length, like Qwen's
            # `rope_deltas + composite_len + context_len` continuation.
            position = 100 + index
            reference.append(_reference_step(model, reference_cache, embeds, position))
            graphed.append(_graphed_step(model, graphed_cache, embeds, position))
    return reference, graphed, reference_cache, graphed_cache


def test_graphed_step_cpu_matches_hf_forward_bit_for_bit():
    model = _tiny_text_model()
    reference, graphed, reference_cache, graphed_cache = _run_both(
        model, steps=5, device=torch.device("cpu")
    )

    for want, got in zip(reference, graphed, strict=True):
        assert torch.equal(want, got)
    assert graphed_cache.get_seq_length() == reference_cache.get_seq_length() == _PREFIX + 5
    for layer in range(3):
        assert torch.equal(graphed_cache._keys[layer], reference_cache._keys[layer])
        assert torch.equal(graphed_cache._values[layer], reference_cache._values[layer])


def test_reference_q1_step_hands_sdpa_no_mask():
    """The decomposition calls SDPA with `attention_mask=None`; that is only
    exact because HF's own forward does the same for this shape (q=1 over a
    `StaticKVCache`, all-ones 2D mask). Pinned so a transformers upgrade that
    starts materialising a mask here fails loudly instead of drifting."""
    model = _tiny_text_model()
    cache = StaticKVCache(capacity=16)
    seen = []
    original = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def spy(*args, **kwargs):
        seen.append(args[4])
        return original(*args, **kwargs)

    with torch.inference_mode():
        _prefill(model, cache, torch.randn(1, _PREFIX, _HIDDEN))
        ALL_ATTENTION_FUNCTIONS["sdpa"] = spy
        try:
            _reference_step(model, cache, torch.randn(1, 1, _HIDDEN), 50)
        finally:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = original
    assert seen == [None, None, None]


def test_graphed_step_after_crop_writes_at_the_cropped_length():
    """Speculative rollback (`IncrementalDecodeState.crop`) only moves the
    length pointer; the next graphed step must write at the new length, the
    same slot a `StaticKVCache` step would."""
    model = _tiny_text_model()
    torch.manual_seed(2)
    prefix = torch.randn(1, _PREFIX, _HIDDEN)
    embeds = [torch.randn(1, 1, _HIDDEN) for _ in range(3)]
    reference_cache = StaticKVCache(capacity=32)
    graphed_cache = GraphedStaticKVCache(capacity=32)
    with torch.inference_mode():
        _prefill(model, reference_cache, prefix)
        _prefill(model, graphed_cache, prefix)
        for index in range(2):
            _reference_step(model, reference_cache, embeds[index], 60 + index)
            _graphed_step(model, graphed_cache, embeds[index], 60 + index)
        reference_cache.crop(-1)
        graphed_cache.crop(-1)
        want = _reference_step(model, reference_cache, embeds[2], 61)
        got = _graphed_step(model, graphed_cache, embeds[2], 61)
    assert torch.equal(want, got)
    assert graphed_cache.get_seq_length() == _PREFIX + 2


def test_graphed_step_refuses_to_grow_past_capacity():
    model = _tiny_text_model()
    cache = GraphedStaticKVCache(capacity=_PREFIX + 1)
    with torch.inference_mode():
        _prefill(model, cache, torch.randn(1, _PREFIX, _HIDDEN))
        _graphed_step(model, cache, torch.randn(1, 1, _HIDDEN), 10)
        with pytest.raises(StaticKVCacheCapacityExceeded):
            _graphed_step(model, cache, torch.randn(1, 1, _HIDDEN), 11)
    assert cache.get_seq_length() == _PREFIX + 1


def test_graphed_step_refuses_an_empty_cache():
    """The step needs the prefill to have allocated every layer's buffer."""
    model = _tiny_text_model()
    with torch.inference_mode(), pytest.raises(ValueError, match="prefill"):
        _graphed_step(model, GraphedStaticKVCache(capacity=8), torch.randn(1, 1, _HIDDEN), 0)


def test_graphed_step_refuses_a_non_sdpa_attention_pin():
    model = _tiny_text_model(attn="eager")
    cache = GraphedStaticKVCache(capacity=16)
    with torch.inference_mode():
        _prefill(model, cache, torch.randn(1, _PREFIX, _HIDDEN))
        with pytest.raises(ValueError, match="sdpa"):
            _graphed_step(model, cache, torch.randn(1, 1, _HIDDEN), 9)


@pytest.mark.parametrize(
    ("cache_factory", "steps", "kwargs"),
    [
        # not a graphed cache: today's path
        (lambda: StaticKVCache(capacity=16), 1, {}),
        (lambda: None, 1, {}),
        # a verify block (q > 1) always runs eagerly
        (lambda: GraphedStaticKVCache(capacity=16), 2, {}),
        # DSpark taps need every layer's hidden state
        (lambda: GraphedStaticKVCache(capacity=16), 1, {"output_hidden_states": True}),
        # the split-causal verify override
        (lambda: GraphedStaticKVCache(capacity=16), 1,
         {"attn_implementation_override": "unflatten_split_causal"}),
        (lambda: GraphedStaticKVCache(capacity=16), 1, {"use_cache": False}),
    ],
)
def test_graphed_step_or_none_declines_everything_but_a_plain_q1_step(
    cache_factory, steps, kwargs
):
    model = _tiny_text_model()
    call = {
        "inputs_embeds": torch.randn(1, steps, _HIDDEN),
        "position_ids": torch.zeros(3, 1, steps, dtype=torch.long),
        "past_key_values": cache_factory(),
        "use_cache": True,
        "output_hidden_states": False,
        "attn_implementation_override": None,
    }
    call.update(kwargs)
    assert graphed_decode_step_or_none(model, **call) is None


def test_graphed_cache_eager_q1_update_still_works_like_static():
    """A q=1 call the graph path declines (e.g. DSpark taps) goes through
    HF's forward and the ordinary `StaticKVCache.update`."""
    model = _tiny_text_model()
    reference_cache = StaticKVCache(capacity=16)
    graphed_cache = GraphedStaticKVCache(capacity=16)
    embeds = torch.randn(1, 1, _HIDDEN)
    with torch.inference_mode():
        prefix = torch.randn(1, _PREFIX, _HIDDEN)
        _prefill(model, reference_cache, prefix)
        _prefill(model, graphed_cache, prefix)
        want = _reference_step(model, reference_cache, embeds, 30)
        got = _reference_step(model, graphed_cache, embeds, 30)
    assert torch.equal(want, got)


@_needs_cuda
def test_graphed_step_cuda_replay_matches_hf_forward_bit_for_bit():
    model = _tiny_text_model().to("cuda")
    reference, graphed, reference_cache, graphed_cache = _run_both(
        model, steps=6, device=torch.device("cuda")
    )
    assert graphed_cache.graph_runner is not None
    assert graphed_cache.graph_runner.captured
    for want, got in zip(reference, graphed, strict=True):
        assert torch.equal(want, got)
    for layer in range(3):
        assert torch.equal(graphed_cache._keys[layer], reference_cache._keys[layer])


@_needs_cuda
def test_graphed_step_cuda_bf16_replay_matches_hf_forward_bit_for_bit():
    model = _tiny_text_model().to(device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(3)
    prefix = torch.randn(1, _PREFIX, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    reference_cache = StaticKVCache(capacity=40)
    graphed_cache = GraphedStaticKVCache(capacity=40)
    with torch.inference_mode():
        _prefill(model, reference_cache, prefix)
        _prefill(model, graphed_cache, prefix)
        for index in range(20):
            embeds = torch.randn(1, 1, _HIDDEN, device="cuda", dtype=torch.bfloat16)
            want = _reference_step(model, reference_cache, embeds, 200 + index)
            got = _graphed_step(model, graphed_cache, embeds, 200 + index)
            assert torch.equal(want, got), f"step {index}"


def _fp8_steps(model, *, graphed: bool, prefix, step_embeds) -> list[torch.Tensor]:
    cache = GraphedStaticKVCache(capacity=40) if graphed else StaticKVCache(capacity=40)
    outputs = []
    with torch.inference_mode():
        _prefill(model, cache, prefix)
        for index, embeds in enumerate(step_embeds):
            step = _graphed_step if graphed else _reference_step
            outputs.append(step(model, cache, embeds, 300 + index))
    if graphed:
        assert cache.graph_runner is not None and cache.graph_runner.captured
    return outputs


@_needs_cuda
def test_graphed_fp8_shared_input_quant_replays_bit_identical_on_every_step():
    """`fp8_shared_input_quant` under `static_graph`
    (`docs/runs/fp8-qkv-fusion-2026-09-29.md` §6): the graph path calls
    q/k/v directly (no `self_attn` forward, so no scope hooks), so the
    sharing decision is made at warm-up/capture and baked into the replay.
    Every later step feeds a DIFFERENT input -- a stale quantized buffer
    baked into the graph would diverge from step 2 on. All four arms must be
    `torch.equal` to eager static unshared on every step."""
    from unflatten.model.quantization.quantize import (
        quantize_module,
        share_sibling_input_quantization,
    )

    model = _tiny_text_model().to(device="cuda", dtype=torch.bfloat16)
    quantize_module(model, "fp8")
    torch.manual_seed(5)
    prefix = torch.randn(1, _PREFIX, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    step_embeds = [
        torch.randn(1, 1, _HIDDEN, device="cuda", dtype=torch.bfloat16) for _ in range(20)
    ]
    reference = _fp8_steps(model, graphed=False, prefix=prefix, step_embeds=step_embeds)
    graphed_unshared = _fp8_steps(model, graphed=True, prefix=prefix, step_embeds=step_embeds)
    sharing = share_sibling_input_quantization(model)
    graphed_shared = _fp8_steps(model, graphed=True, prefix=prefix, step_embeds=step_embeds)
    eager_shared = _fp8_steps(model, graphed=False, prefix=prefix, step_embeds=step_embeds)
    sharing.remove()
    for index, want in enumerate(reference):
        assert torch.equal(graphed_unshared[index], want), f"graphed unshared step {index}"
        assert torch.equal(graphed_shared[index], want), f"graphed shared step {index}"
        assert torch.equal(eager_shared[index], want), f"eager shared step {index}"


# -- K-row verify graph (dormant, DEC-096 / RFC005-ERRATA-019) ----------------

_WIDTH = 8


def _block_positions(first: int, q: int, device: torch.device) -> torch.Tensor:
    # A verify block's mRoPE ids: one id per row, broadcast over the 3 axes.
    return (first + torch.arange(q, device=device)).view(1, 1, q).expand(3, 1, q).contiguous()


def _reference_sequence(model, prefix: torch.Tensor, *blocks: tuple[torch.Tensor, int]):
    """HF's own forward of `prefix` (positions 0..) followed by every
    `(embeds, first_position)` block in ONE pass over an empty `StaticKVCache`:
    q == kv, so HF takes its plain causal path. Returns the hidden states of
    every row and the cache holding every row's K/V.

    Not a cached q-row forward on purpose: over a `StaticKVCache` that
    path hands SDPA NO mask for 1 < q < kv (the base `DynamicCache` layers are
    never populated, so HF sees kv_length == q) and SDPA gets ALL the keys. With
    no mask it falls back to `is_causal`, whose causal triangle is aligned to
    the top-left corner, so the q query rows see only the first 1..q keys --
    the prefix rows are masked out of the wrong places, not cropped away.
    Measured in this suite's tiny model; it is the reason the verify graph
    needs an explicit mask on CPU."""
    device = prefix.device
    parts = [prefix] + [embeds for embeds, _ in blocks]
    positions = [torch.arange(prefix.shape[1], device=device)] + [
        first + torch.arange(embeds.shape[1], device=device) for embeds, first in blocks
    ]
    sequence = torch.cat(parts, dim=1)
    position_ids = torch.cat(positions).view(1, 1, -1).expand(3, 1, -1)
    cache = StaticKVCache(capacity=40)
    hidden = model(
        inputs_embeds=sequence,
        attention_mask=torch.ones(1, sequence.shape[1], dtype=torch.long, device=device),
        position_ids=position_ids,
        past_key_values=cache,
        use_cache=True,
    ).last_hidden_state
    return hidden, cache


def _verify_block(model, cache: SpeculativeGraphedKVCache, embeds: torch.Tensor, first: int):
    return cache.verify_step(
        model, embeds, _block_positions(first, embeds.shape[1], embeds.device)
    )


@pytest.mark.parametrize("q", [2, 5, 8])
def test_verify_step_cpu_matches_hf_forward(q):
    model = _tiny_text_model()
    torch.manual_seed(4)
    prefix = torch.randn(1, _PREFIX, _HIDDEN)
    block = torch.randn(1, q, _HIDDEN)
    verify_cache = SpeculativeGraphedKVCache(capacity=40, width=_WIDTH)
    with torch.inference_mode():
        reference_all, reference_cache = _reference_sequence(model, prefix, (block, 100))
        _prefill(model, verify_cache, prefix)
        verified = _verify_block(model, verify_cache, block, 100)
    reference = reference_all[:, _PREFIX:]
    torch.testing.assert_close(verified, reference, atol=1e-5, rtol=0)
    assert verified.shape == (1, q, _HIDDEN)
    assert verify_cache.get_seq_length() == _PREFIX + q
    for layer in range(3):
        torch.testing.assert_close(
            verify_cache._keys[layer][:, :, : _PREFIX + q],
            reference_cache._keys[layer][:, :, : _PREFIX + q],
            atol=1e-5,
            rtol=0,
        )


def test_verify_step_then_q1_step_matches_reference_sequence():
    model = _tiny_text_model()
    torch.manual_seed(5)
    prefix = torch.randn(1, _PREFIX, _HIDDEN)
    block = torch.randn(1, 4, _HIDDEN)
    single = torch.randn(1, 1, _HIDDEN)
    verify_cache = SpeculativeGraphedKVCache(capacity=40, width=_WIDTH)
    with torch.inference_mode():
        # accepted 3 of the 4 verified rows, then one plain step at position 103
        reference_all, _ = _reference_sequence(model, prefix, (block[:, :3], 100), (single, 103))
        _prefill(model, verify_cache, prefix)
        _verify_block(model, verify_cache, block, 100)
        verify_cache.crop(_PREFIX + 3)
        got = _graphed_step(model, verify_cache, single, 103)
    want = reference_all[:, -1:]
    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)
    assert verify_cache.get_seq_length() == _PREFIX + 4


def test_verify_step_after_crop_writes_at_cropped_length():
    model = _tiny_text_model()
    torch.manual_seed(6)
    prefix = torch.randn(1, _PREFIX, _HIDDEN)
    first = torch.randn(1, 6, _HIDDEN)
    second = torch.randn(1, 3, _HIDDEN)
    verify_cache = SpeculativeGraphedKVCache(capacity=40, width=_WIDTH)
    with torch.inference_mode():
        # 2 of the 6 verified rows were accepted; the next block continues at 102
        _, reference_cache = _reference_sequence(model, prefix, (first[:, :2], 100), (second, 102))
        _prefill(model, verify_cache, prefix)
        _verify_block(model, verify_cache, first, 100)
        verify_cache.crop(_PREFIX + 2)
        _verify_block(model, verify_cache, second, 102)
    assert verify_cache.get_seq_length() == _PREFIX + 5
    for layer in range(3):
        torch.testing.assert_close(
            verify_cache._keys[layer][:, :, _PREFIX + 2 : _PREFIX + 5],
            reference_cache._keys[layer][:, :, _PREFIX + 2 : _PREFIX + 5],
            atol=1e-5,
            rtol=0,
        )
        torch.testing.assert_close(
            verify_cache._values[layer][:, :, _PREFIX + 2 : _PREFIX + 5],
            reference_cache._values[layer][:, :, _PREFIX + 2 : _PREFIX + 5],
            atol=1e-5,
            rtol=0,
        )


def test_verify_step_refuses_past_capacity():
    """The graph writes `width` rows (real + padding) at the length, so a block
    that would run the padding past the buffer is refused, not written out of
    bounds."""
    model = _tiny_text_model()
    cache = SpeculativeGraphedKVCache(capacity=_PREFIX + 7, width=_WIDTH)
    with torch.inference_mode():
        _prefill(model, cache, torch.randn(1, _PREFIX, _HIDDEN))
        with pytest.raises(StaticKVCacheCapacityExceeded):
            _verify_block(model, cache, torch.randn(1, 3, _HIDDEN), 100)
    assert cache.get_seq_length() == _PREFIX


def test_verify_step_refuses_more_rows_than_width():
    model = _tiny_text_model()
    cache = SpeculativeGraphedKVCache(capacity=40, width=4)
    with torch.inference_mode():
        _prefill(model, cache, torch.randn(1, _PREFIX, _HIDDEN))
        with pytest.raises(ValueError, match="rows"):
            _verify_block(model, cache, torch.randn(1, 5, _HIDDEN), 100)


def _hook_call(model, cache, q: int, **kwargs):
    call = {
        "inputs_embeds": torch.randn(1, q, _HIDDEN),
        "position_ids": _block_positions(100, q, torch.device("cpu")),
        "past_key_values": cache,
        "use_cache": True,
        "output_hidden_states": False,
        "attn_implementation_override": "unflatten_split_causal",
    }
    call.update(kwargs)
    return graphed_decode_step_or_none(model, **call)


def test_graphed_step_or_none_routes_verify_only_for_speculative_cache():
    model = _tiny_text_model()
    speculative = SpeculativeGraphedKVCache(capacity=40, width=_WIDTH)
    plain = GraphedStaticKVCache(capacity=40)
    with torch.inference_mode():
        prefix = torch.randn(1, _PREFIX, _HIDDEN)
        _prefill(model, speculative, prefix)
        _prefill(model, plain, prefix)

        out = _hook_call(model, speculative, 3)
        assert out is not None
        assert out.last_hidden_state.shape == (1, 3, _HIDDEN)
        assert speculative.verify_runner is not None
        assert speculative.get_seq_length() == _PREFIX + 3
        speculative.crop(_PREFIX)

        # DSpark/DFlash taps need every layer's hidden state: declined
        assert _hook_call(model, speculative, 3, output_hidden_states=True) is None
        # more rows than the verify width: declined
        assert _hook_call(model, speculative, _WIDTH + 1) is None
        # no cache use / no positions: declined
        assert _hook_call(model, speculative, 3, use_cache=False) is None
        assert _hook_call(model, speculative, 3, position_ids=None) is None
        # a plain graphed cache keeps declining a verify block
        assert _hook_call(model, plain, 3) is None
        assert speculative.get_seq_length() == _PREFIX


def test_graphed_step_or_none_q1_on_speculative_cache_uses_the_production_graph():
    model = _tiny_text_model()
    cache = SpeculativeGraphedKVCache(capacity=40, width=_WIDTH)
    with torch.inference_mode():
        _prefill(model, cache, torch.randn(1, _PREFIX, _HIDDEN))
        out = _hook_call(model, cache, 1, attn_implementation_override=None)
        assert out is not None
        # the split-causal override on a q=1 step is declined exactly as today
        assert _hook_call(model, cache, 1) is None
    assert cache.graph_runner is not None
    assert cache.verify_runner is None


def test_graphed_step_or_none_declines_a_verify_block_on_an_unprefilled_cache():
    model = _tiny_text_model()
    cache = SpeculativeGraphedKVCache(capacity=40, width=_WIDTH)
    assert _hook_call(model, cache, 3) is None


@_needs_cuda
def test_verify_step_cuda_bf16_close_to_hf_forward():
    model = _tiny_text_model().to(device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(7)
    prefix = torch.randn(1, _PREFIX, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    block = torch.randn(1, 8, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    verify_cache = SpeculativeGraphedKVCache(capacity=40, width=_WIDTH)
    with torch.inference_mode():
        reference_all, _ = _reference_sequence(model, prefix, (block, 100))
        _prefill(model, verify_cache, prefix)
        first = _verify_block(model, verify_cache, block, 100)
        verify_cache.crop(_PREFIX)
        second = _verify_block(model, verify_cache, block, 100)
    assert verify_cache.verify_runner is not None and verify_cache.verify_runner.captured
    reference = reference_all[:, _PREFIX:]
    assert (first.float() - reference.float()).abs().max().item() <= 2e-2
    assert torch.equal(first, second)


@_needs_cuda
def test_verify_step_cuda_bf16_production_shapes_match_one_pass_hf_forward(monkeypatch):
    """The production shape: a verify block holds only the drafts (q <= 7 of
    the 8 graph rows), so the padding path always runs. Mixes q = 7, 2, 5 with
    q=1 steps on the production graph, crops after each one (the accepted
    rows), replays at different lengths, and compares every block with ONE HF
    forward of the whole accepted sequence plus that block."""
    captures: list[int] = []
    original_capture = VerifyBlockGraph._capture

    def counting_capture(self, length):
        captures.append(length)
        return original_capture(self, length)

    monkeypatch.setattr(VerifyBlockGraph, "_capture", counting_capture)
    device = "cuda"
    model = _tiny_text_model().to(device=device, dtype=torch.bfloat16)
    torch.manual_seed(11)
    prefix = torch.randn(1, _PREFIX, _HIDDEN, device=device, dtype=torch.bfloat16)

    def hook(cache, embeds, first):
        q = embeds.shape[1]
        out = graphed_decode_step_or_none(
            model,
            inputs_embeds=embeds,
            position_ids=_block_positions(first, q, embeds.device),
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=False,
            attn_implementation_override="unflatten_split_causal" if q > 1 else None,
        )
        assert out is not None
        return out.last_hidden_state

    # (kind, q, accepted rows kept): "v" a verify block, "s" a q=1 step
    script = [
        ("v", 7, 3), ("s", 1, 1), ("v", 2, 0), ("s", 1, 1),
        ("v", 5, 5), ("v", 7, 1), ("s", 1, 1), ("v", 3, 2),
    ]  # fmt: skip
    cache = SpeculativeGraphedKVCache(capacity=200, width=_WIDTH)
    accepted_embeds: list[torch.Tensor] = []
    accepted_positions: list[torch.Tensor] = []
    next_position = 100
    lengths_seen: set[int] = set()
    with torch.inference_mode():
        _prefill(model, cache, prefix)
        for kind, q, keep_rows in script:
            block = torch.randn(1, q, _HIDDEN, device=device, dtype=torch.bfloat16)
            length_before = cache.get_seq_length()
            lengths_seen.add(length_before)
            hidden = hook(cache, block, next_position)
            assert cache.get_seq_length() == length_before + q

            sequence = torch.cat([prefix, *accepted_embeds, block], dim=1)
            positions = torch.cat(
                [
                    torch.arange(_PREFIX, device=device),
                    *accepted_positions,
                    next_position + torch.arange(q, device=device),
                ]
            )
            reference = model(
                inputs_embeds=sequence,
                attention_mask=torch.ones(1, sequence.shape[1], dtype=torch.long, device=device),
                position_ids=positions.view(1, 1, -1).expand(3, 1, -1),
                past_key_values=StaticKVCache(capacity=200),
                use_cache=True,
            ).last_hidden_state[:, -q:]
            assert (hidden.float() - reference.float()).abs().max().item() <= 2e-2, (kind, q)

            keep = keep_rows if kind == "v" else 1
            cache.crop(length_before + keep)
            accepted_embeds.append(block[:, :keep])
            accepted_positions.append(next_position + torch.arange(keep, device=device))
            next_position += keep

    assert len(lengths_seen) >= 5
    assert cache.verify_runner is not None and cache.verify_runner.captured
    assert len(captures) == 1  # one capture, every later block a replay
    assert cache.graph_runner is not None and cache.graph_runner.captured


@_needs_cuda
def test_q1_step_on_speculative_cache_is_bit_identical_to_graphed_static_cache():
    model = _tiny_text_model().to(device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(12)
    prefix = torch.randn(1, _PREFIX, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    speculative = SpeculativeGraphedKVCache(capacity=50, width=_WIDTH)
    plain = GraphedStaticKVCache(capacity=50)
    with torch.inference_mode():
        _prefill(model, speculative, prefix)
        _prefill(model, plain, prefix)
        for i in range(4):
            embeds = torch.randn(1, 1, _HIDDEN, device="cuda", dtype=torch.bfloat16)
            assert torch.equal(
                _graphed_step(model, speculative, embeds, 100 + i),
                _graphed_step(model, plain, embeds, 100 + i),
            )


@_needs_cuda
def test_encode_steps_through_the_candidate_decode_hook_runs_the_verify_graph(monkeypatch):
    """The real chain on a tiny real Qwen3-VL: `encode_steps` ->
    `candidate_loader`'s `decode` closure -> `graphed_decode_step_or_none` ->
    `SpeculativeGraphedKVCache.verify_step`. A silently skipped route (say, a
    dropped `position_ids`) would leave the output right and only the speed
    gone, so the test counts the verify graph's own calls, and compares every
    block with sequential `encode_step` calls on an eager `StaticKVCache`."""
    from tests.model.test_deepstack_reference import IMAGE, TEXT_HIDDEN, VOCAB, tiny_qwen3_vl
    from unflatten.model import composite_vocab as cv
    from unflatten.model.candidate_loader import candidate_from_hf_model
    from unflatten.model.candidate_model import QwenDenseCandidateModel, TeacherForcedBatch

    steps: list[int] = []
    captures: list[int] = []
    original_step = VerifyBlockGraph.step
    original_capture = VerifyBlockGraph._capture

    def counting_step(self, inputs_embeds, position_ids, length):
        steps.append(inputs_embeds.shape[1])
        return original_step(self, inputs_embeds, position_ids, length)

    def counting_capture(self, length):
        captures.append(length)
        return original_capture(self, length)

    monkeypatch.setattr(VerifyBlockGraph, "step", counting_step)
    monkeypatch.setattr(VerifyBlockGraph, "_capture", counting_capture)

    hf_model = tiny_qwen3_vl().to("cuda")
    candidate = candidate_from_hf_model(
        hf_model, model_id="tiny/qwen3-vl", dtype=torch.float32, attn_implementation="sdpa"
    )
    ranges = cv.packed_ranges(VOCAB)
    torch.manual_seed(1)
    model = QwenDenseCandidateModel(
        decode=candidate.decode,
        inject_visual=candidate.inject_visual,
        visual_dim=TEXT_HIDDEN,
        d_model=TEXT_HIDDEN,
        ranges=ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
    ).to("cuda")
    model.eval()

    visual_tokens = 8
    torch.manual_seed(3)
    batch = TeacherForcedBatch(
        visual_features=torch.randn(1, visual_tokens, TEXT_HIDDEN, device="cuda"),
        composite_input_ids=torch.tensor(
            [[ranges.qwen_start + IMAGE] * visual_tokens + [ranges.byte_control_start]],
            device="cuda",
        ),
        composite_attention_mask=torch.ones(1, visual_tokens + 1, dtype=torch.long, device="cuda"),
        image_grid_thw=torch.tensor([[1, 4, 8]], device="cuda"),
    )
    capacity = visual_tokens + 1 + 64
    spec_cache = SpeculativeGraphedKVCache(capacity=capacity, width=_WIDTH)
    ref_cache = StaticKVCache(capacity=capacity)
    token_pool = [ranges.qwen_start + i for i in range(VOCAB - 4)]

    # (block size, rows kept after the verify): the production q <= 7 shapes
    script = [(7, 3), (2, 0), (5, 5), (1, 1), (7, 1), (3, 2)]
    with torch.inference_mode():
        spec_state, _ = model.encode_prefix(batch, initial_cache=spec_cache)
        ref_state, _ = model.encode_prefix(batch, initial_cache=ref_cache)
        cursor = 0
        verify_rounds = 0
        for q, keep in script:
            tokens = [token_pool[(cursor + i) % len(token_pool)] for i in range(q)]
            cursor += q
            hidden, spec_state = model.encode_steps(spec_state, tokens)
            reference_rows = []
            for token in tokens:
                ref_state, row = model.encode_step(ref_state, token)
                reference_rows.append(row)
            reference = torch.stack([row.reshape(-1) for row in reference_rows]).unsqueeze(0)
            assert hidden.shape == reference.shape
            assert (hidden - reference).abs().max().item() <= 1e-3, q
            spec_state = spec_state.crop(q - keep)
            ref_state = ref_state.crop(q - keep)
            verify_rounds += q > 1

    assert verify_rounds == 5
    assert steps == [7, 2, 5, 7, 3]  # every q > 1 block, none skipped
    assert len(captures) == 1
    assert spec_cache.verify_runner is not None and spec_cache.verify_runner.captured


def _deep_crop_cache(model, prefix, first, second, single, keep: int):
    """Drive a real `SpeculativeGraphedKVCache` through two verify blocks and a
    q=1 step, then crop to `_PREFIX + keep`: a v3 rewind that lands before BOTH
    earlier blocks. The kept rows are the first `keep` rows of `first`."""
    cache = SpeculativeGraphedKVCache(capacity=40, width=_WIDTH)
    _prefill(model, cache, prefix)
    _verify_block(model, cache, first, 100)  # q=8
    cache.crop(_PREFIX + 5)
    _verify_block(model, cache, second, 105)  # q=6
    cache.crop(_PREFIX + 9)
    _graphed_step(model, cache, single, 109)  # q=1
    cache.crop(_PREFIX + keep)
    return cache


def test_verify_step_after_deep_crop_across_earlier_blocks_matches_reference():
    model = _tiny_text_model()
    torch.manual_seed(7)
    prefix = torch.randn(1, _PREFIX, _HIDDEN)
    first = torch.randn(1, 8, _HIDDEN)
    second = torch.randn(1, 6, _HIDDEN)
    single = torch.randn(1, 1, _HIDDEN)
    block = torch.randn(1, 4, _HIDDEN)
    with torch.inference_mode():
        cache = _deep_crop_cache(model, prefix, first, second, single, keep=2)
        verified = _verify_block(model, cache, block, 102)
        reference_all, reference_cache = _reference_sequence(
            model, prefix, (first[:, :2], 100), (block, 102)
        )
    torch.testing.assert_close(verified, reference_all[:, _PREFIX + 2 :], atol=1e-5, rtol=0)
    assert cache.get_seq_length() == _PREFIX + 6
    for layer in range(3):
        for got, want in (
            (cache._keys[layer], reference_cache._keys[layer]),
            (cache._values[layer], reference_cache._values[layer]),
        ):
            torch.testing.assert_close(
                got[:, :, _PREFIX + 2 : _PREFIX + 6],
                want[:, :, _PREFIX + 2 : _PREFIX + 6],
                atol=1e-5,
                rtol=0,
            )


def test_q1_step_after_deep_crop_matches_reference():
    model = _tiny_text_model()
    torch.manual_seed(8)
    prefix = torch.randn(1, _PREFIX, _HIDDEN)
    first = torch.randn(1, 8, _HIDDEN)
    second = torch.randn(1, 6, _HIDDEN)
    single = torch.randn(1, 1, _HIDDEN)
    after = torch.randn(1, 1, _HIDDEN)
    with torch.inference_mode():
        cache = _deep_crop_cache(model, prefix, first, second, single, keep=2)
        got = _graphed_step(model, cache, after, 102)
        reference_all, _ = _reference_sequence(model, prefix, (first[:, :2], 100), (after, 102))
    torch.testing.assert_close(got, reference_all[:, -1:], atol=1e-5, rtol=0)
    assert cache.get_seq_length() == _PREFIX + 3
