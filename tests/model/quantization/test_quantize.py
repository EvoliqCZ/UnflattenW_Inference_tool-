"""`quantize_candidate`: decoder-only default, opt-in vision, our heads
untouched, model output close to bf16 within format-specific tolerances.

Uses `candidate_loader.build_stub_qwen_candidate` (CPU/fp32), same
default-suite choice as `test_candidate_model_prefill_chunking.py`.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from unflatten.model.candidate_loader import build_stub_qwen_candidate  # noqa: E402
from unflatten.model.candidate_model import (  # noqa: E402
    QwenDenseCandidateModel,
    TeacherForcedBatch,
)
from unflatten.model.composite_vocab import packed_ranges  # noqa: E402
from unflatten.model.quantization.linear import Fp8Linear, Int8Linear  # noqa: E402
from unflatten.model.quantization.quantize import (  # noqa: E402
    QuantizationError,
    decoder_module,
    quantize_candidate,
    quantize_module,
    share_sibling_input_quantization,
    vision_module,
)
from unflatten.model.quantization.spec import QuantizationSpec  # noqa: E402

_VISUAL_DIM = 6
_D_MODEL = 8
_QWEN_VOCAB_SIZE = 12
_VISUAL_TOKENS = 5


def _model_and_candidate(seed: int = 0):
    candidate = build_stub_qwen_candidate(
        visual_hidden_size=_VISUAL_DIM,
        hidden_size=_D_MODEL,
        vocab_size=_QWEN_VOCAB_SIZE,
        seed=seed,
    )
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    torch.manual_seed(seed + 1)
    model = QwenDenseCandidateModel(
        decode=candidate.decode, inject_visual=candidate.inject_visual,
        visual_dim=_VISUAL_DIM, d_model=_D_MODEL, ranges=ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
    )
    model.eval()
    return model, candidate, ranges


def _prefix_batch(ranges, candidate) -> TeacherForcedBatch:
    torch.manual_seed(3)
    visual_features = torch.randn(1, _VISUAL_TOKENS, _VISUAL_DIM)
    image_placeholder_id = ranges.qwen_start + candidate.image_token_id
    placeholder = torch.full((1, _VISUAL_TOKENS), image_placeholder_id, dtype=torch.long)
    tail = torch.tensor([[0, ranges.byte_control_start]])
    composite_input_ids = torch.cat([placeholder, tail], dim=1)
    composite_attention_mask = torch.ones(1, composite_input_ids.shape[1], dtype=torch.long)
    image_grid_thw = torch.tensor([[1, 1, _VISUAL_TOKENS]])
    return TeacherForcedBatch(
        visual_features=visual_features, composite_input_ids=composite_input_ids,
        composite_attention_mask=composite_attention_mask, image_grid_thw=image_grid_thw,
    )


class TestModuleRecovery:
    def test_decoder_module_is_a_real_nn_module_with_linears(self):
        _model, candidate, _ranges = _model_and_candidate()
        decoder = decoder_module(candidate)
        assert isinstance(decoder, nn.Module)
        assert any(isinstance(m, nn.Linear) for m in decoder.modules())

    def test_vision_module_is_a_real_nn_module(self):
        _model, candidate, _ranges = _model_and_candidate()
        assert isinstance(vision_module(candidate), nn.Module)

    def test_refuses_a_function_with_no_matching_free_variable(self):
        def plain():
            return None

        from unflatten.model.quantization.quantize import _module_from_closure

        with pytest.raises(QuantizationError):
            _module_from_closure(plain, "nonexistent")


class TestQuantizeModule:
    def test_bf16_precision_is_a_no_op(self):
        _model, candidate, _ranges = _model_and_candidate()
        decoder = decoder_module(candidate)
        linear_before = next(m for m in decoder.modules() if isinstance(m, nn.Linear))
        report = quantize_module(decoder, "bf16")
        assert report.modules == ()
        assert next(m for m in decoder.modules() if isinstance(m, nn.Linear)) is linear_before

    @pytest.mark.parametrize("precision", ["int8", "fp8", "int4"])
    def test_replaces_every_linear_and_reports_bytes(self, precision):
        _model, candidate, _ranges = _model_and_candidate()
        decoder = decoder_module(candidate)
        n_linear_before = sum(1 for m in decoder.modules() if isinstance(m, nn.Linear))
        report = quantize_module(decoder, precision, group_size=4)
        assert len(report.modules) == n_linear_before
        remaining_plain_linears = [
            m for m in decoder.modules() if isinstance(m, nn.Linear) and not hasattr(m, "scale")
        ]
        assert remaining_plain_linears == []
        assert report.bytes_after < report.bytes_before


class TestQuantizeCandidate:
    def test_default_spec_touches_nothing(self):
        _model, candidate, _ranges = _model_and_candidate()
        report = quantize_candidate(candidate, QuantizationSpec())
        assert report.modules == ()

    def test_decoder_only_default_leaves_vision_untouched(self):
        _model, candidate, _ranges = _model_and_candidate()
        vision = vision_module(candidate)
        linears_before = [m for m in vision.modules() if isinstance(m, nn.Linear)]
        report = quantize_candidate(candidate, QuantizationSpec(decoder_precision="int8"))
        assert all(record.qualified_name.startswith("language_model.") for record in report.modules)
        linears_after = [m for m in vision.modules() if isinstance(m, nn.Linear)]
        assert linears_before == linears_after

    def test_vision_opt_in_also_quantizes_vision(self):
        _model, candidate, _ranges = _model_and_candidate()
        report = quantize_candidate(
            candidate, QuantizationSpec(decoder_precision="int8", vision_precision="fp8")
        )
        kinds = {record.qualified_name.split(".")[0] for record in report.modules}
        assert "language_model" in kinds
        assert "visual" in kinds

    def test_our_heads_are_never_reachable_from_a_candidate(self):
        model, candidate, _ranges = _model_and_candidate()
        head_params_before = {
            name: param.clone()
            for name, param in model.composite_head.state_dict().items()
        }
        quantize_candidate(candidate, QuantizationSpec(decoder_precision="int4", group_size=4))
        for name, before in head_params_before.items():
            after = model.composite_head.state_dict()[name]
            assert torch.equal(before, after)
        assert isinstance(model.dense_adapter, nn.Module)
        assert isinstance(model.node_visual_aligner, nn.Module)

    @pytest.mark.parametrize(
        ("precision", "cls"), [("int8", Int8Linear), ("fp8", Fp8Linear)]
    )
    def test_encode_prefix_still_runs_through_a_quantized_decoder(self, precision, cls):
        model, candidate, ranges = _model_and_candidate()
        batch = _prefix_batch(ranges, candidate)
        with torch.inference_mode():
            _state_before, hidden_before = model.encode_prefix(batch)
        quantize_candidate(candidate, QuantizationSpec(decoder_precision=precision))
        decoder = decoder_module(candidate)
        assert any(isinstance(m, cls) for m in decoder.modules())
        with torch.inference_mode():
            _state_after, hidden_after = model.encode_prefix(batch)
        assert hidden_after.shape == hidden_before.shape
        # Format-specific tolerance: quantizing the frozen decoder's linears
        # changes its numbers, but not wildly, on this tiny stub.
        assert torch.allclose(hidden_after, hidden_before, atol=2.0, rtol=1.0)


_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _tiny_qwen3vl_layer(seed: int = 0) -> nn.Module:
    """One REAL HF `Qwen3VLTextDecoderLayer` (tiny config, every dim a
    multiple of 16 so the CUDA `_scaled_mm` path qualifies) -- the wiring is
    tested against the actual frozen-decoder classes, not a look-alike."""
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer

    config = Qwen3VLTextConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(seed)
    layer = Qwen3VLTextDecoderLayer(config, layer_idx=0)
    with torch.no_grad():
        for param in layer.parameters():
            param.normal_(0.0, 0.2)
    layer.eval()
    return layer


def _layer_inputs(device: str, dtype: torch.dtype, seq: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(1, seq, 64, generator=generator).to(device, dtype) * 3
    cos = torch.randn(1, seq, 16, generator=generator).to(device, dtype)
    sin = torch.randn(1, seq, 16, generator=generator).to(device, dtype)
    return hidden, (cos, sin)


class TestShareSiblingInputQuantization:
    def test_wires_qkv_and_gate_up_groups_but_not_o_or_down(self):
        layer = _tiny_qwen3vl_layer()
        quantize_module(layer, "fp8")
        sharing = share_sibling_input_quantization(layer)
        attn, mlp = layer.self_attn, layer.mlp
        assert sharing.group_count == 2
        assert attn.q_proj.shared_input_quant is not None
        assert attn.q_proj.shared_input_quant is attn.k_proj.shared_input_quant
        assert attn.q_proj.shared_input_quant is attn.v_proj.shared_input_quant
        assert mlp.gate_proj.shared_input_quant is mlp.up_proj.shared_input_quant
        assert mlp.gate_proj.shared_input_quant is not attn.q_proj.shared_input_quant
        assert attn.o_proj.shared_input_quant is None
        assert mlp.down_proj.shared_input_quant is None

    def test_parent_forward_clears_the_cache_scope(self):
        """The cache lives for ONE parent forward: a stale entry (planted
        here) is dropped on entry, and an entry made inside (planted the
        way the CUDA fast path would make it -- CPU never takes that path)
        does not survive the exit."""
        layer = _tiny_qwen3vl_layer()
        quantize_module(layer, "fp8")
        share_sibling_input_quantization(layer)
        shared = layer.mlp.gate_proj.shared_input_quant
        stale = torch.randn(2, 64)
        shared.quantize(stale, stale)
        seen_inside: list[bool] = []

        def inside(_module, args):
            seen_inside.append(shared.holds_entry)
            shared.quantize(args[0], args[0].reshape(-1, 64))

        layer.mlp.gate_proj.register_forward_pre_hook(inside)
        with torch.inference_mode():
            layer.mlp(torch.randn(1, 3, 64))
        assert seen_inside == [False]
        assert not shared.holds_entry

    def test_remove_restores_the_unshared_default(self):
        layer = _tiny_qwen3vl_layer()
        quantize_module(layer, "fp8")
        sharing = share_sibling_input_quantization(layer)
        sharing.remove()
        linears = [m for m in layer.modules() if isinstance(m, Fp8Linear)]
        assert linears and all(m.shared_input_quant is None for m in linears)
        assert not layer.self_attn._forward_pre_hooks
        assert not layer.self_attn._forward_hooks
        assert not layer.mlp._forward_pre_hooks
        assert not layer.mlp._forward_hooks

    def test_refuses_a_tree_with_no_fp8_sibling_group(self):
        """An opt-in that silently wires nothing is the failure this refuses
        (e.g. the flag set on an int8 decoder)."""
        layer = _tiny_qwen3vl_layer()
        quantize_module(layer, "int8")
        with pytest.raises(QuantizationError):
            share_sibling_input_quantization(layer)

    def test_refuses_siblings_with_different_in_features(self):
        parent = nn.Module()
        parent.gate_proj = Fp8Linear.from_linear(nn.Linear(64, 32))
        parent.up_proj = Fp8Linear.from_linear(nn.Linear(48, 32))
        with pytest.raises(QuantizationError):
            share_sibling_input_quantization(parent)

    @_needs_cuda
    @pytest.mark.parametrize("seq", [1, 3, 17])
    def test_real_hf_layer_output_bit_identical_shared_vs_unshared(self, seq):
        """The owner's condition, at layer level: the REAL HF decoder-layer
        forward (unchanged) through fp8 siblings gives a `torch.equal`
        output with sharing on and off, and sharing really engaged (2
        activation quantizations fewer per layer: 5 -> 2 for q/k/v + gate/
        up, plus o_proj and down_proj unchanged = 7 -> 4)."""
        from unittest.mock import patch

        from unflatten.model.quantization import linear as linear_mod

        layer = _tiny_qwen3vl_layer().to("cuda", torch.bfloat16)
        quantize_module(layer, "fp8")
        hidden, rope = _layer_inputs("cuda", torch.bfloat16, seq, seed=seq)
        with torch.inference_mode():
            with patch.object(
                linear_mod, "_quantize_activation", wraps=linear_mod._quantize_activation
            ) as spy:
                unshared = layer(hidden, rope)
            unshared_quants = spy.call_count
            sharing = share_sibling_input_quantization(layer)
            with patch.object(
                linear_mod, "_quantize_activation", wraps=linear_mod._quantize_activation
            ) as spy:
                shared = layer(hidden, rope)
            shared_quants = spy.call_count
            sharing.remove()
            again = layer(hidden, rope)
        assert (unshared_quants, shared_quants) == (7, 4)
        assert torch.equal(shared, unshared)
        assert torch.equal(again, unshared)
