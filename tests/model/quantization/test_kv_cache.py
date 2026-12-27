"""`Float8KVCache`: HF `Cache`-compatible, incremental decode close to a
plain bf16 `DynamicCache`."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers.cache_utils import Cache, DynamicCache  # noqa: E402

from unflatten.model.quantization import kv_cache as kv_cache_module  # noqa: E402
from unflatten.model.quantization.kv_cache import (  # noqa: E402
    Float8KVCache,
    Float8KVCacheChunked,
    dequantize_fp8,
    quantize_fp8,
)

_BATCH, _HEADS, _HEAD_DIM = 1, 2, 4


def _kv(seq_len: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    key = torch.randn(_BATCH, _HEADS, seq_len, _HEAD_DIM)
    value = torch.randn(_BATCH, _HEADS, seq_len, _HEAD_DIM)
    return key, value


class TestQuantizeDequantizeFp8:
    def test_roundtrip_within_e4m3_bound(self):
        x = torch.randn(4, 8) * 3.0
        q, scale = quantize_fp8(x)
        recon = dequantize_fp8(q, scale, torch.float32)
        rel_error = (recon - x).abs() / x.abs().clamp(min=1e-3)
        assert rel_error.mean().item() < 0.2

    def test_zero_tensor_does_not_divide_by_zero(self):
        x = torch.zeros(3, 3)
        q, scale = quantize_fp8(x)
        recon = dequantize_fp8(q, scale, torch.float32)
        assert torch.allclose(recon, x)


class TestFloat8KVCache:
    def test_is_a_cache_instance(self):
        assert isinstance(Float8KVCache(), Cache)

    def test_update_grows_seq_length(self):
        cache = Float8KVCache()
        key, value = _kv(3, seed=0)
        cache.update(key, value, layer_idx=0)
        assert cache.get_seq_length(0) == 3
        key2, value2 = _kv(2, seed=1)
        cache.update(key2, value2, layer_idx=0)
        assert cache.get_seq_length(0) == 5

    def test_incremental_decode_matches_bf16_cache_within_tolerance(self):
        """Feed the SAME growing key/value sequence through a real
        `DynamicCache` (full precision) and a `Float8KVCache`, one token at
        a time, and check the two caches' final reconstructed keys/values
        agree within the FP8 format's tolerance -- the "FP8 KV cache
        incremental decode ~ bf16 cache" requirement."""
        bf16_cache = DynamicCache()
        fp8_cache = Float8KVCache()
        full_key = torch.randn(_BATCH, _HEADS, 6, _HEAD_DIM)
        full_value = torch.randn(_BATCH, _HEADS, 6, _HEAD_DIM)
        for step in range(6):
            step_key = full_key[:, :, step : step + 1, :]
            step_value = full_value[:, :, step : step + 1, :]
            bf16_result = bf16_cache.update(step_key, step_value, layer_idx=0)
            fp8_result = fp8_cache.update(step_key, step_value, layer_idx=0)
        bf16_key, bf16_value = bf16_result
        fp8_key, fp8_value = fp8_result
        assert bf16_key.shape == fp8_key.shape == (_BATCH, _HEADS, 6, _HEAD_DIM)
        rel_key_error = (fp8_key - bf16_key).abs() / bf16_key.abs().clamp(min=1e-3)
        rel_value_error = (fp8_value - bf16_value).abs() / bf16_value.abs().clamp(min=1e-3)
        assert rel_key_error.mean().item() < 0.2
        assert rel_value_error.mean().item() < 0.2

    def test_crop_removes_trailing_positions(self):
        cache = Float8KVCache()
        key, value = _kv(5, seed=2)
        key_out, value_out = cache.update(key, value, layer_idx=0)
        cache.crop(-2)
        assert cache.get_seq_length(0) == 3
        recon_key = dequantize_fp8(*cache._fp8_keys[0], torch.float32)
        assert torch.allclose(recon_key, key_out[..., :3, :], atol=1.0, rtol=0.5)

    def test_reorder_cache_reindexes_batch_dimension(self):
        cache = Float8KVCache()
        key = torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)
        value = key.clone()
        cache.update(key, value, layer_idx=0)
        cache.reorder_cache(torch.tensor([1, 0]))
        recon_key = dequantize_fp8(*cache._fp8_keys[0], torch.float32)
        assert torch.allclose(recon_key[0], key[1], atol=1.0, rtol=0.5)

    def test_multiple_layers_are_independent(self):
        cache = Float8KVCache()
        key0, value0 = _kv(2, seed=3)
        key1, value1 = _kv(4, seed=4)
        cache.update(key0, value0, layer_idx=0)
        cache.update(key1, value1, layer_idx=1)
        assert cache.get_seq_length(0) == 2
        assert cache.get_seq_length(1) == 4

    def test_get_seq_length_is_zero_before_any_update(self):
        assert Float8KVCache().get_seq_length(0) == 0

    def test_pinned_output_unchanged_by_chunked_variant(self):
        """Default class byte-identical (owner requirement): a pinned
        sequence of update/crop calls against `Float8KVCache` must keep
        producing exactly this reconstructed tensor -- the deployed fp8
        service depends on this class never changing behaviour, even after
        `Float8KVCacheChunked` is added alongside it."""
        cache = Float8KVCache()
        key, value = _kv(4, seed=42)
        cache.update(key, value, layer_idx=0)
        key2, value2 = _kv(3, seed=43)
        cache.update(key2, value2, layer_idx=0)
        cache.crop(-1)
        recon_key = dequantize_fp8(*cache._fp8_keys[0], torch.float32)
        expected = torch.tensor(
            [1.9551265239715576, 1.5039434432983398, 0.9023661017417908, -2.1055209636688232]
        )
        assert torch.allclose(recon_key[0, 0, 0, :], expected, atol=1e-6)


class TestFloat8KVCacheChunked:
    def test_is_a_float8_kv_cache_subclass(self):
        assert isinstance(Float8KVCacheChunked(), Float8KVCache)

    def test_dequantized_contents_match_bf16_cache_with_crops_and_a_spike(self):
        """Multi-round stub decode against a real `DynamicCache`
        (full precision) and a `Float8KVCacheChunked`: several growth
        chunks, a mid-sequence magnitude spike, and TWO crops (one right
        after the spike -- the case that broke the unmerged
        `Float8KVCacheIncremental` attempt, whose single running scale
        never shrinks back down once a spike raises it). Final
        reconstructed keys/values must agree within FP8 tolerance."""
        bf16_cache = DynamicCache()
        chunked = Float8KVCacheChunked()
        torch.manual_seed(7)
        chunks = [torch.randn(_BATCH, _HEADS, n, _HEAD_DIM) for n in (2, 3, 1, 4)]
        spike = torch.randn(_BATCH, _HEADS, 2, _HEAD_DIM) * 50.0
        chunks.insert(2, spike)  # mid-sequence magnitude spike
        value_chunks = [torch.randn_like(c) for c in chunks]
        for i, (key_chunk, value_chunk) in enumerate(zip(chunks, value_chunks)):
            bf16_cache.update(key_chunk, value_chunk, layer_idx=0)
            chunked.update(key_chunk, value_chunk, layer_idx=0)
            if i == 2:  # crop right after the spike chunk was appended
                bf16_cache.crop(-1)
                chunked.crop(-1)
        bf16_cache.crop(-1)
        chunked.crop(-1)
        bf16_key = bf16_cache.layers[0].keys
        bf16_value = bf16_cache.layers[0].values
        chunked_key = chunked._dequantize_all(chunked._key_chunks[0])
        chunked_value = chunked._dequantize_all(chunked._value_chunks[0])
        assert chunked.get_seq_length(0) == bf16_cache.get_seq_length(0)
        assert torch.allclose(chunked_key, bf16_key, atol=1.0, rtol=0.2)
        assert torch.allclose(chunked_value, bf16_value, atol=1.0, rtol=0.2)

    def test_crop_then_update_equals_fresh_construction_on_cropped_prefix(self):
        torch.manual_seed(21)
        prefix = torch.randn(_BATCH, _HEADS, 5, _HEAD_DIM)
        prefix_value = torch.randn_like(prefix)
        tail_len = 2
        cropped_prefix_key = prefix[..., :-tail_len, :]
        cropped_prefix_value = prefix_value[..., :-tail_len, :]
        new_chunk = torch.randn(_BATCH, _HEADS, 2, _HEAD_DIM)
        new_chunk_value = torch.randn_like(new_chunk)

        cropped = Float8KVCacheChunked()
        cropped.update(prefix, prefix_value, layer_idx=0)
        cropped.crop(-tail_len)
        cropped_key, cropped_value = cropped.update(new_chunk, new_chunk_value, layer_idx=0)

        fresh = Float8KVCacheChunked()
        fresh.update(cropped_prefix_key, cropped_prefix_value, layer_idx=0)
        fresh_key, fresh_value = fresh.update(new_chunk, new_chunk_value, layer_idx=0)

        assert cropped.get_seq_length(0) == fresh.get_seq_length(0)
        assert torch.allclose(cropped_key, fresh_key, atol=0.2, rtol=0.2)
        assert torch.allclose(cropped_value, fresh_value, atol=0.2, rtol=0.2)

    def test_get_seq_length_and_crop_match_crop_kv_cache_helper(self):
        """`candidate_model._crop_kv_cache` special-cases anything with a
        `.crop` method and calls `cache.crop(-n_tokens)` -- exercise THAT
        entry point, not the class directly, so this cache's contract with
        the real KV-rollback caller is what is actually pinned."""
        from unflatten.model.candidate_model import _crop_kv_cache

        cache = Float8KVCacheChunked()
        key, value = _kv(6, seed=61)
        cache.update(key, value, layer_idx=0)
        assert cache.get_seq_length(0) == 6
        result = _crop_kv_cache(cache, 2)
        assert result is cache
        assert cache.get_seq_length(0) == 4

    def test_crop_absolute_length_truncates_like_the_base_class(self):
        cache = Float8KVCacheChunked()
        key, value = _kv(5, seed=71)
        cache.update(key, value, layer_idx=0)
        cache.crop(3)
        assert cache.get_seq_length(0) == 3
        cache.crop(-1)
        assert cache.get_seq_length(0) == 2

    def test_update_quantizes_only_the_new_chunk_regardless_of_cache_length(self):
        """The whole point: `quantize_fp8` must only ever be called on
        tensors sized by the NEW tokens (plus at most one existing open
        chunk it merges into), never on anything close to the total cache
        length -- count elements quantized per call as the cache grows to
        several multiples of the chunk size."""
        cache = Float8KVCacheChunked()
        counts: list[int] = []
        original_quantize = kv_cache_module.quantize_fp8

        def counting_quantize(x):
            counts.append(x.numel())
            return original_quantize(x)

        kv_cache_module.quantize_fp8 = counting_quantize
        try:
            torch.manual_seed(3)
            step = torch.randn(_BATCH, _HEADS, 4, _HEAD_DIM)
            for _ in range(400):  # far more steps than one chunk (_CHUNK_TOKENS) holds
                cache.update(step, step.clone(), layer_idx=0)
        finally:
            kv_cache_module.quantize_fp8 = original_quantize
        max_new_chunk_elements = _BATCH * _HEADS * kv_cache_module._CHUNK_TOKENS * _HEAD_DIM
        assert cache.get_seq_length(0) == 1600
        assert all(c <= max_new_chunk_elements for c in counts)
        # the LAST call's cost must not have grown with the now much larger
        # cache -- it stays bounded by one chunk, not `get_seq_length(0)`.
        assert counts[-1] <= max_new_chunk_elements

    def test_crop_quantizes_at_most_one_chunk_regardless_of_cache_length(self):
        cache = Float8KVCacheChunked()
        torch.manual_seed(5)
        for _ in range(400):
            step = torch.randn(_BATCH, _HEADS, 4, _HEAD_DIM)
            cache.update(step, step.clone(), layer_idx=0)
        total_len = cache.get_seq_length(0)
        counts: list[int] = []
        original_quantize = kv_cache_module.quantize_fp8

        def counting_quantize(x):
            counts.append(x.numel())
            return original_quantize(x)

        kv_cache_module.quantize_fp8 = counting_quantize
        try:
            cache.crop(-3)  # straddles the last, partially-filled chunk
        finally:
            kv_cache_module.quantize_fp8 = original_quantize
        max_chunk_elements = _BATCH * _HEADS * kv_cache_module._CHUNK_TOKENS * _HEAD_DIM
        assert cache.get_seq_length(0) == total_len - 3
        assert all(c <= max_chunk_elements for c in counts)

    def test_multiple_layers_are_independent(self):
        cache = Float8KVCacheChunked()
        key0, value0 = _kv(2, seed=3)
        key1, value1 = _kv(4, seed=4)
        cache.update(key0, value0, layer_idx=0)
        cache.update(key1, value1, layer_idx=1)
        assert cache.get_seq_length(0) == 2
        assert cache.get_seq_length(1) == 4

    def test_reorder_cache_reindexes_batch_dimension(self):
        cache = Float8KVCacheChunked()
        key = torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)
        value = key.clone()
        cache.update(key, value, layer_idx=0)
        cache.reorder_cache(torch.tensor([1, 0]))
        recon_key = cache._dequantize_all(cache._key_chunks[0])
        assert torch.allclose(recon_key[0], key[1], atol=1.0, rtol=0.5)
