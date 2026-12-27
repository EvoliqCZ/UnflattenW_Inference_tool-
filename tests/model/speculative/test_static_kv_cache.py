"""`StaticKVCache`: preallocated, fixed-capacity KV cache -- numerically
identical to `DynamicCache` (fp32 exact, no quantization involved) with
O(1) `crop`/`update` and no `torch.cat`."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers.cache_utils import Cache, DynamicCache  # noqa: E402

from unflatten.model.speculative.static_kv_cache import (  # noqa: E402
    StaticKVCache,
    StaticKVCacheCapacityExceeded,
)

_BATCH, _HEADS, _HEAD_DIM = 1, 2, 4


def _kv(seq_len: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    key = torch.randn(_BATCH, _HEADS, seq_len, _HEAD_DIM)
    value = torch.randn(_BATCH, _HEADS, seq_len, _HEAD_DIM)
    return key, value


class TestStaticKVCache:
    def test_is_a_cache_instance(self):
        assert isinstance(StaticKVCache(capacity=8), Cache)

    def test_rejects_nonpositive_capacity(self):
        with pytest.raises(ValueError):
            StaticKVCache(capacity=0)

    def test_get_seq_length_is_zero_before_any_update(self):
        assert StaticKVCache(capacity=8).get_seq_length(0) == 0

    def test_update_grows_seq_length_and_returns_exact_values(self):
        cache = StaticKVCache(capacity=8)
        key, value = _kv(3, seed=0)
        out_key, out_value = cache.update(key, value, layer_idx=0)
        assert cache.get_seq_length(0) == 3
        assert torch.equal(out_key, key)
        assert torch.equal(out_value, value)
        key2, value2 = _kv(2, seed=1)
        out_key2, out_value2 = cache.update(key2, value2, layer_idx=0)
        assert cache.get_seq_length(0) == 5
        assert torch.equal(out_key2, torch.cat([key, key2], dim=-2))
        assert torch.equal(out_value2, torch.cat([value, value2], dim=-2))

    def test_update_writes_in_place_without_cat(self, monkeypatch):
        """The whole point: no `torch.cat` call, ever, growing an existing
        layer's cache."""
        cache = StaticKVCache(capacity=8)
        key, value = _kv(3, seed=0)
        cache.update(key, value, layer_idx=0)

        def _forbidden_cat(*_args, **_kwargs):
            raise AssertionError("StaticKVCache.update must never call torch.cat")

        monkeypatch.setattr(torch, "cat", _forbidden_cat)
        key2, value2 = _kv(2, seed=1)
        cache.update(key2, value2, layer_idx=0)

    def test_update_returns_a_view_into_the_preallocated_buffer(self):
        cache = StaticKVCache(capacity=8)
        key, value = _kv(3, seed=0)
        out_key, _out_value = cache.update(key, value, layer_idx=0)
        assert out_key.data_ptr() == cache._keys[0].data_ptr()

    def test_capacity_exceeded_raises_specific_error(self):
        cache = StaticKVCache(capacity=4)
        key, value = _kv(3, seed=0)
        cache.update(key, value, layer_idx=0)
        key2, value2 = _kv(2, seed=1)
        with pytest.raises(StaticKVCacheCapacityExceeded):
            cache.update(key2, value2, layer_idx=0)

    def test_crop_removes_trailing_positions_without_touching_data(self):
        cache = StaticKVCache(capacity=8)
        key, value = _kv(5, seed=2)
        key_out, _value_out = cache.update(key, value, layer_idx=0)
        cache.crop(-2)
        assert cache.get_seq_length(0) == 3
        # Data past the new length is untouched (still in the buffer) --
        # crop only moved the pointer.
        assert torch.equal(cache._keys[0][:, :, :3, :], key_out[..., :3, :])
        assert torch.equal(cache._keys[0][:, :, 3:5, :], key[..., 3:5, :])

    def test_crop_to_absolute_length_with_nonnegative_argument(self):
        cache = StaticKVCache(capacity=8)
        key, value = _kv(5, seed=2)
        cache.update(key, value, layer_idx=0)
        cache.crop(2)
        assert cache.get_seq_length(0) == 2

    def test_crop_floors_at_zero(self):
        cache = StaticKVCache(capacity=8)
        key, value = _kv(3, seed=0)
        cache.update(key, value, layer_idx=0)
        cache.crop(-10)
        assert cache.get_seq_length(0) == 0

    def test_reorder_cache_reindexes_batch_dimension(self):
        cache = StaticKVCache(capacity=4)
        key = torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)
        value = key.clone()
        cache.update(key, value, layer_idx=0)
        cache.reorder_cache(torch.tensor([1, 0]))
        assert torch.equal(cache._keys[0][:, :, :2, :], key[[1, 0]])

    def test_multiple_layers_are_independent(self):
        cache = StaticKVCache(capacity=8)
        key0, value0 = _kv(2, seed=3)
        key1, value1 = _kv(4, seed=4)
        cache.update(key0, value0, layer_idx=0)
        cache.update(key1, value1, layer_idx=1)
        assert cache.get_seq_length(0) == 2
        assert cache.get_seq_length(1) == 4

    def test_matches_dynamic_cache_exactly_over_multi_round_decode_with_crops(self):
        """Numerically identical to `DynamicCache` (fp32, exact -- no
        quantization is involved here, unlike `Float8KVCache`) over a
        prefix, several one-token appends, a speculative-style multi-token
        verify append, and a rollback crop."""
        bf16_cache = DynamicCache()
        static_cache = StaticKVCache(capacity=32)

        def _step(seq_len: int, seed: int) -> None:
            key, value = _kv(seq_len, seed)
            expected = bf16_cache.update(key, value, layer_idx=0)
            actual = static_cache.update(key, value, layer_idx=0)
            assert torch.equal(actual[0], expected[0])
            assert torch.equal(actual[1], expected[1])
            assert static_cache.get_seq_length(0) == bf16_cache.get_seq_length(0)

        _step(6, seed=10)  # prefix
        _step(1, seed=11)  # encode_step
        _step(1, seed=12)  # encode_step
        _step(4, seed=13)  # encode_steps verify block, k=4

        bf16_cache.crop(-2)
        static_cache.crop(-2)
        assert static_cache.get_seq_length(0) == bf16_cache.get_seq_length(0) == 10

        _step(1, seed=14)  # continue after rollback
