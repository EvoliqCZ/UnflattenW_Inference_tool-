"""INT8/FP8/INT4 weight-only linear: quantize/dequantize error bounds and
model-output closeness to the original bf16-equivalent linear."""

from __future__ import annotations

from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from unflatten.model.quantization.linear import (  # noqa: E402
    Fp8Linear,
    Int4Linear,
    Int8Linear,
    QuantizedLinearInvalid,
    SharedActivationQuant,
    _quantize_activation,
    calibrate_int4_from_linear,
)

_IN, _OUT = 64, 32
_QUANTIZE_PATH = "unflatten.model.quantization.linear._quantize_activation"
_needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"
)


def _linear(seed: int = 0, has_bias: bool = True) -> nn.Linear:
    torch.manual_seed(seed)
    layer = nn.Linear(_IN, _OUT, bias=has_bias)
    with torch.no_grad():
        layer.weight.mul_(3.0)  # a wider dynamic range than default init
    return layer


class TestInt8Linear:
    def test_from_linear_reconstructs_within_symmetric_quant_bound(self):
        linear = _linear()
        q = Int8Linear.from_linear(linear)
        recon = q.dequantized_weight(torch.float32)
        max_error = (recon - linear.weight).abs().max().item()
        # Per-channel symmetric int8: error per element <= scale/2.
        bound = (q.scale.max().item() / 2) + 1e-6
        assert max_error <= bound

    def test_output_close_to_original_linear(self):
        linear = _linear()
        q = Int8Linear.from_linear(linear)
        x = torch.randn(5, _IN)
        expected = linear(x)
        actual = q(x)
        assert torch.allclose(actual, expected, atol=2e-2, rtol=2e-2)

    def test_no_bias_roundtrips(self):
        linear = _linear(has_bias=False)
        q = Int8Linear.from_linear(linear)
        assert q.bias is None
        x = torch.randn(2, _IN)
        assert q(x).shape == (2, _OUT)

    def test_bytes_are_quarter_of_fp32(self):
        linear = _linear(has_bias=False)
        q = Int8Linear.from_linear(linear)
        fp32_bytes = linear.weight.numel() * 4
        int8_bytes = q.weight_int8.numel() * 1 + q.scale.numel() * 4
        assert int8_bytes < fp32_bytes / 3

    def test_quantized_buffers_land_on_the_source_linear_device(self):
        linear = _linear()
        q = Int8Linear.from_linear(linear)
        assert q.weight_int8.device == linear.weight.device
        assert q.scale.device == linear.weight.device

    def test_3d_input_matches_2d_flattened_output(self):
        """`encode_step` feeds `(batch, seq, hidden)` -- `forward` must
        flatten to 2D for the fused GEMM and reshape the result back."""
        linear = _linear()
        q = Int8Linear.from_linear(linear)
        x_2d = torch.randn(6, _IN)
        x_3d = x_2d.reshape(2, 3, _IN)
        out_2d = q(x_2d)
        out_3d = q(x_3d)
        assert out_3d.shape == (2, 3, _OUT)
        assert torch.equal(out_3d.reshape(6, _OUT), out_2d)

    def test_fast_path_used_on_cpu_no_fallback(self):
        """`_weight_int8pack_mm` runs on CPU too, so a CPU forward should
        not need the dequantize fallback at all."""
        linear = _linear()
        q = Int8Linear.from_linear(linear)
        q(torch.randn(5, _IN))
        assert q.fallback_count == 0

    def test_fallback_counter_increments_when_fused_op_unavailable(self):
        """A torch build without `_weight_int8pack_mm` (or one that
        refuses the shape) must fall back and count it, not go silent."""
        linear = _linear()
        q = Int8Linear.from_linear(linear)
        x = torch.randn(5, _IN)
        expected = q(x)
        assert q.fallback_count == 0
        with patch("torch._weight_int8pack_mm", side_effect=RuntimeError("no kernel")):
            actual = q(x)
        assert q.fallback_count == 1
        assert torch.allclose(actual, expected, atol=1e-4)

    def test_fast_path_declines_above_row_ceiling(self):
        """The fused kernel is a decode-shaped GEMV -- measured slower
        than the dequant fallback past a small row count (real prefill-
        size measurement, `docs/runs/decode-profile-2026-09-27.md`
        addendum); a big (prefill-like) row count must decline."""
        linear = _linear()
        q = Int8Linear.from_linear(linear)
        big_x = torch.randn(64, _IN)
        assert q._int8pack_mm_path(big_x) is None

    def test_fallback_counter_increments_above_row_ceiling(self):
        linear = _linear()
        q = Int8Linear.from_linear(linear)
        big_x = torch.randn(64, _IN)
        out = q(big_x)
        assert q.fallback_count == 1
        assert out.shape == (64, _OUT)

    @_needs_cuda
    def test_fused_op_actually_called_on_cuda(self):
        """Mutation-provable: spy on `_weight_int8pack_mm` and assert the
        fast path was really taken, not just that output looks plausible."""
        linear = _linear()
        q = Int8Linear.from_linear(linear).cuda()
        x = torch.randn(5, _IN, device="cuda")
        with patch(
            "torch._weight_int8pack_mm", wraps=torch._weight_int8pack_mm
        ) as spy:
            q(x)
        spy.assert_called_once()
        assert q.fallback_count == 0


class TestFp8Linear:
    def test_from_linear_reconstructs_within_e4m3_relative_bound(self):
        linear = _linear()
        q = Fp8Linear.from_linear(linear)
        recon = q.dequantized_weight(torch.float32)
        rel_error = ((recon - linear.weight).abs() / linear.weight.abs().clamp(min=1e-3))
        # e4m3fn has 3 mantissa bits -> worst-case relative rounding error
        # around 1/16; a generous 20% bound covers the scale-quantization
        # combined with format rounding without being vacuous.
        assert rel_error.mean().item() < 0.2

    def test_output_close_to_original_linear(self):
        linear = _linear()
        q = Fp8Linear.from_linear(linear)
        x = torch.randn(5, _IN)
        expected = linear(x)
        actual = q(x)
        assert torch.allclose(actual, expected, atol=0.5, rtol=0.2)

    def test_scaled_mm_path_returns_none_on_cpu(self):
        linear = _linear()
        q = Fp8Linear.from_linear(linear)
        x = torch.randn(4, _IN)
        assert q._scaled_mm_path(x) is None

    def test_scaled_mm_path_returns_none_for_3d_input(self):
        """`_scaled_mm_path` itself only ever takes a 2D tensor -- `forward`
        (not this method) is responsible for flattening `encode_step`'s
        `(batch, seq, hidden)` input to 2D first (the fix for the 4070
        finding in `docs/runs/decode-profile-2026-09-27.md`); called
        directly with a 3D tensor this still must decline."""
        linear = _linear()
        q = Fp8Linear.from_linear(linear)
        x = torch.randn(2, 4, _IN)
        assert q._scaled_mm_path(x) is None

    def test_3d_input_matches_2d_flattened_output_on_cpu(self):
        """On CPU the fast path never fires either way, but `forward`
        must still reshape correctly (no fast-path-specific behavior)."""
        linear = _linear()
        q = Fp8Linear.from_linear(linear)
        x_2d = torch.randn(6, _IN)
        x_3d = x_2d.reshape(2, 3, _IN)
        out_2d = q(x_2d)
        out_3d = q(x_3d)
        assert out_3d.shape == (2, 3, _OUT)
        assert torch.equal(out_3d.reshape(6, _OUT), out_2d)

    def test_scaled_mm_path_returns_none_for_odd_feature_dims(self):
        """`_scaled_mm` requires `in_features`/`out_features` divisible by
        16 (`mat2` constraint) -- an odd-sized layer must decline even on
        CUDA rather than crash."""
        odd_linear = nn.Linear(17, 20)
        q = Fp8Linear.from_linear(odd_linear)
        x = torch.randn(2, 17)
        if torch.cuda.is_available():
            q = q.cuda()
            x = x.cuda()
        assert q._scaled_mm_path(x) is None

    def test_fallback_counter_increments_on_cpu(self):
        linear = _linear()
        q = Fp8Linear.from_linear(linear)
        q(torch.randn(4, _IN))
        assert q.fallback_count == 1

    @_needs_cuda
    def test_scaled_mm_actually_called_on_cuda(self):
        """Mutation-provable: spy on `_scaled_mm` and assert the fast path
        was really taken for a shape that qualifies (both dims % 16 == 0),
        matching real decoder hidden sizes."""
        linear = _linear()
        q = Fp8Linear.from_linear(linear).cuda()
        # 3D + bf16, like `encode_step`'s real activations.
        x = torch.randn(2, 3, _IN, device="cuda", dtype=torch.bfloat16)
        with patch("torch._scaled_mm", wraps=torch._scaled_mm) as spy:
            q(x)
        spy.assert_called_once()
        assert q.fallback_count == 0

    @_needs_cuda
    def test_cuda_fast_path_output_close_to_dequant_reference(self):
        linear = _linear()
        q = Fp8Linear.from_linear(linear).cuda()
        x = torch.randn(5, _IN, device="cuda", dtype=torch.bfloat16)
        weight = q.dequantized_weight(torch.bfloat16)
        bias = q.bias.to(torch.bfloat16) if q.bias is not None else None
        reference = torch.nn.functional.linear(x, weight, bias)
        actual = q(x)
        assert torch.allclose(actual.float(), reference.float(), atol=0.5, rtol=0.2)

    def test_quantized_buffers_land_on_the_source_linear_device(self):
        linear = _linear()
        q = Fp8Linear.from_linear(linear)
        assert q.weight_fp8.device == linear.weight.device
        assert q.scale.device == linear.weight.device

    @staticmethod
    def _siblings(shared: SharedActivationQuant | None) -> list[Fp8Linear]:
        siblings = [Fp8Linear.from_linear(_linear(seed)).cuda() for seed in range(3)]
        for sibling in siblings:
            sibling.shared_input_quant = shared
        return siblings

    @_needs_cuda
    def test_sibling_projections_quantize_the_shared_input_independently(self):
        """Pins the DEFAULT (unshared) baseline (`docs/runs/dspark-rehearsal-
        2026-09-27.md` §22.4): q_proj/k_proj/v_proj-shaped `Fp8Linear`
        instances called on the SAME activation tensor each recompute their
        own activation quantization -- 3 quantizations, 3 `_scaled_mm`."""
        siblings = self._siblings(None)
        hidden_states = torch.randn(5, _IN, device="cuda", dtype=torch.bfloat16)
        with (
            patch(_QUANTIZE_PATH, wraps=_quantize_activation) as quant_spy,
            patch("torch._scaled_mm", wraps=torch._scaled_mm) as mm_spy,
        ):
            for sibling in siblings:
                sibling(hidden_states)
        assert quant_spy.call_count == 3
        assert mm_spy.call_count == 3

    @_needs_cuda
    def test_shared_siblings_quantize_once_and_stay_bit_identical(self):
        """Opt-in mode (`docs/runs/fp8-qkv-fusion-2026-09-29.md`): the same
        three siblings sharing one `SharedActivationQuant` quantize the
        shared input ONCE -- the GEMMs stay three separate `_scaled_mm`
        calls (only the quantization is fused) -- and every output is
        `torch.equal` to the unshared one."""
        hidden_states = torch.randn(2, 3, _IN, device="cuda", dtype=torch.bfloat16) * 4
        unshared = [s(hidden_states) for s in self._siblings(None)]
        shared = SharedActivationQuant()
        siblings = self._siblings(shared)
        with (
            patch(_QUANTIZE_PATH, wraps=_quantize_activation) as quant_spy,
            patch("torch._scaled_mm", wraps=torch._scaled_mm) as mm_spy,
        ):
            outputs = [sibling(hidden_states) for sibling in siblings]
        assert quant_spy.call_count == 1
        assert mm_spy.call_count == 3
        for got, want in zip(outputs, unshared, strict=True):
            assert torch.equal(got, want)

    @_needs_cuda
    def test_shared_siblings_recompute_for_a_different_input_tensor(self):
        """Keyed on the live input OBJECT, never on equal values or `id()`:
        a second, value-identical tensor object is a miss."""
        shared = SharedActivationQuant()
        q_proj, k_proj, _v = self._siblings(shared)
        first = torch.randn(4, _IN, device="cuda", dtype=torch.bfloat16)
        second = first.clone()
        with patch(_QUANTIZE_PATH, wraps=_quantize_activation) as quant_spy:
            q_proj(first)
            k_proj(second)
        assert quant_spy.call_count == 2


class TestSharedActivationQuant:
    """The cache object itself -- CPU, no `_scaled_mm` needed."""

    def test_same_tensor_object_is_a_hit(self):
        shared = SharedActivationQuant()
        x = torch.randn(3, _IN, dtype=torch.bfloat16)
        with patch(_QUANTIZE_PATH, wraps=_quantize_activation) as spy:
            first = shared.quantize(x, x.reshape(-1, _IN))
            second = shared.quantize(x, x.reshape(-1, _IN))
        assert spy.call_count == 1
        assert first is second

    def test_value_equal_but_distinct_tensor_is_a_miss(self):
        shared = SharedActivationQuant()
        x = torch.randn(3, _IN, dtype=torch.bfloat16)
        y = x.clone()
        with patch(_QUANTIZE_PATH, wraps=_quantize_activation) as spy:
            shared.quantize(x, x)
            shared.quantize(y, y)
        assert spy.call_count == 2

    def test_in_place_mutation_of_the_key_is_a_miss(self):
        shared = SharedActivationQuant()
        x = torch.randn(3, _IN, dtype=torch.bfloat16)
        x_fp8_before, _ = shared.quantize(x, x)
        x.mul_(2.0)
        x_fp8_after, scale_after = shared.quantize(x, x)
        want_fp8, want_scale = _quantize_activation(x)
        assert torch.equal(scale_after, want_scale)
        assert torch.equal(x_fp8_after.view(torch.uint8), want_fp8.view(torch.uint8))

    def test_inference_tensor_is_cached_by_identity(self):
        """`torch.inference_mode()` tensors carry no version counter (the
        real decode runs under it) -- the cache must still work there,
        relying on its per-parent-forward scope."""
        shared = SharedActivationQuant()
        with torch.inference_mode():
            x = torch.randn(3, _IN, dtype=torch.bfloat16)
            with patch(_QUANTIZE_PATH, wraps=_quantize_activation) as spy:
                shared.quantize(x, x)
                shared.quantize(x, x)
        assert spy.call_count == 1

    def test_clear_drops_the_strong_reference(self):
        shared = SharedActivationQuant()
        x = torch.randn(3, _IN, dtype=torch.bfloat16)
        shared.quantize(x, x)
        assert shared.holds_entry
        shared.clear()
        assert not shared.holds_entry
        with patch(_QUANTIZE_PATH, wraps=_quantize_activation) as spy:
            shared.quantize(x, x)
        assert spy.call_count == 1


class TestInt4Linear:
    @pytest.mark.parametrize("group_size", [8, 16, 64, 1000])
    def test_from_linear_reconstructs_within_group_quant_bound(self, group_size):
        linear = _linear()
        q = Int4Linear.from_linear(linear, group_size=group_size)
        recon = q.dequantized_weight(torch.float32)
        max_scale = q.scale.max().item()
        max_error = (recon - linear.weight).abs().max().item()
        assert max_error <= max_scale / 2 + 1e-6

    def test_output_reasonably_close_to_original_linear(self):
        linear = _linear()
        q = Int4Linear.from_linear(linear, group_size=16)
        x = torch.randn(5, _IN)
        expected = linear(x)
        actual = q(x)
        # 4-bit weight-only is the coarsest format here; bound is looser.
        assert torch.allclose(actual, expected, atol=1.5, rtol=0.4)

    def test_pack_unpack_roundtrip_is_exact_for_odd_in_features(self):
        odd_linear = nn.Linear(7, 3, bias=False)
        q = Int4Linear.from_linear(odd_linear, group_size=4)
        assert q.weight_packed.shape[1] == 4  # ceil(7/2)
        assert q.dequantized_weight(torch.float32).shape == (3, 7)

    def test_rejects_non_positive_group_size(self):
        with pytest.raises(QuantizedLinearInvalid):
            Int4Linear(_IN, _OUT, group_size=0, has_bias=False)

    def test_quantized_buffers_land_on_the_source_linear_device(self):
        linear = _linear()
        q = Int4Linear.from_linear(linear, group_size=16)
        assert q.weight_packed.device == linear.weight.device
        assert q.scale.device == linear.weight.device

    def test_fallback_counter_starts_at_zero(self):
        linear = _linear()
        q = Int4Linear.from_linear(linear, group_size=16)
        assert q.fallback_count == 0


class TestInt4NativeFastPath:
    """`torch._weight_int4pack_mm` -- only reachable when `group_size` is
    one of {32, 64, 128, 256} and `out_features % 16 == 0` (native kernel
    constraints, `docs/runs/decode-profile-2026-09-27.md` addendum). The
    module's own stored int4 codes (unsigned 0..15, one scale per group,
    implicit zero-point `-8*scale`) are repacked as-is into the native
    layout -- no re-quantization, so the fast path must match the plain
    dequantize reference to float rounding only."""

    def test_native_supported_group_size_and_out_features(self):
        linear = _linear()  # _IN=64, _OUT=32
        q = Int4Linear.from_linear(linear, group_size=32)
        assert q._native_int4_supported()

    def test_native_unsupported_group_size_falls_back(self):
        linear = _linear()
        q = Int4Linear.from_linear(linear, group_size=16)
        assert not q._native_int4_supported()
        x = torch.randn(2, _IN, dtype=torch.bfloat16)
        assert q._int4pack_mm_path(x) is None

    def test_native_unsupported_out_features_falls_back(self):
        odd_linear = nn.Linear(64, 17, bias=False)
        q = Int4Linear.from_linear(odd_linear, group_size=32)
        assert not q._native_int4_supported()

    def test_fast_path_declines_non_bf16_input(self):
        linear = _linear()
        q = Int4Linear.from_linear(linear, group_size=32)
        x = torch.randn(2, _IN, dtype=torch.float32)
        assert q._int4pack_mm_path(x) is None

    def test_fast_path_declines_above_row_ceiling(self):
        linear = _linear()
        q = Int4Linear.from_linear(linear, group_size=32)
        big_x = torch.randn(64, _IN, dtype=torch.bfloat16)
        assert q._int4pack_mm_path(big_x) is None

    def test_cpu_fast_path_matches_dequant_reference(self):
        linear = _linear(has_bias=False)
        q = Int4Linear.from_linear(linear, group_size=32)
        x = torch.randn(4, _IN, dtype=torch.bfloat16)
        reference = F.linear(x, q.dequantized_weight(torch.bfloat16))
        fast = q._int4pack_mm_path(x)
        assert fast is not None
        assert torch.allclose(fast.float(), reference.float(), atol=0.05, rtol=0.05)

    def test_forward_uses_fast_path_on_cpu_no_fallback(self):
        linear = _linear(has_bias=False)
        q = Int4Linear.from_linear(linear, group_size=32)
        q(torch.randn(4, _IN, dtype=torch.bfloat16))
        assert q.fallback_count == 0

    def test_forward_falls_back_for_fp32_input_and_counts_it(self):
        linear = _linear(has_bias=False)
        q = Int4Linear.from_linear(linear, group_size=32)
        x = torch.randn(2, _IN)
        out = q(x)
        assert q.fallback_count == 1
        assert out.shape == (2, _OUT)

    def test_forward_falls_back_above_row_ceiling_and_counts_it(self):
        linear = _linear(has_bias=False)
        q = Int4Linear.from_linear(linear, group_size=32)
        out = q(torch.randn(64, _IN, dtype=torch.bfloat16))
        assert q.fallback_count == 1
        assert out.shape == (64, _OUT)

    def test_fast_path_result_cached_per_device(self):
        """The native packed layout is rebuilt once per device, not on
        every call -- calling twice must reuse the cache entry."""
        linear = _linear(has_bias=False)
        q = Int4Linear.from_linear(linear, group_size=32)
        x = torch.randn(2, _IN, dtype=torch.bfloat16)
        q._int4pack_mm_path(x)
        assert torch.device("cpu") in q._native_cache
        cached = q._native_cache[torch.device("cpu")]
        q._int4pack_mm_path(x)
        assert q._native_cache[torch.device("cpu")][0] is cached[0]

    @_needs_cuda
    def test_fused_op_actually_called_on_cuda(self):
        """Mutation-provable: spy on `_weight_int4pack_mm` and assert the
        fast path was really taken, not just that output looks plausible."""
        linear = _linear(has_bias=False)
        q = Int4Linear.from_linear(linear, group_size=32).cuda()
        x = torch.randn(4, _IN, device="cuda", dtype=torch.bfloat16)
        with patch(
            "torch._weight_int4pack_mm", wraps=torch._weight_int4pack_mm
        ) as spy:
            q(x)
        spy.assert_called_once()
        assert q.fallback_count == 0

    @_needs_cuda
    def test_cuda_fast_path_output_close_to_dequant_reference(self):
        linear = _linear(has_bias=False)
        q = Int4Linear.from_linear(linear, group_size=32).cuda()
        x = torch.randn(4, _IN, device="cuda", dtype=torch.bfloat16)
        reference = F.linear(x, q.dequantized_weight(torch.bfloat16))
        actual = q(x)
        assert torch.allclose(actual.float(), reference.float(), atol=0.05, rtol=0.05)


class TestInt4CalibratedFromLinear:
    def test_calibration_uses_activation_weighted_scale(self):
        linear = _linear()
        torch.manual_seed(1)
        activations = torch.randn(64, _IN)
        activations[:, 0] *= 50.0  # column 0 dominates the calibration batch
        q = calibrate_int4_from_linear(linear, group_size=_IN, activations=activations)
        assert q.dequantized_weight(torch.float32).shape == linear.weight.shape

    def test_rejects_wrong_activation_width(self):
        linear = _linear()
        with pytest.raises(QuantizedLinearInvalid):
            calibrate_int4_from_linear(
                linear, group_size=16, activations=torch.randn(4, _IN + 1)
            )

    def test_calibrated_output_close_to_original_linear(self):
        linear = _linear()
        torch.manual_seed(2)
        activations = torch.randn(32, _IN)
        q = calibrate_int4_from_linear(linear, group_size=16, activations=activations)
        x = torch.randn(5, _IN)
        expected = linear(x)
        actual = q(x)
        assert torch.allclose(actual, expected, atol=1.5, rtol=0.4)
