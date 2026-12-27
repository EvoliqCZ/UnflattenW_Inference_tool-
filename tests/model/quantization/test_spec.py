"""`QuantizationSpec`: closed fields, `is_bf16` sentinel, hash identity."""

from __future__ import annotations

import pytest

from unflatten.model.quantization.spec import (
    QuantizationSpec,
    QuantizationSpecInvalid,
    bf16_spec,
)


def test_default_spec_is_bf16():
    spec = QuantizationSpec()
    assert spec.is_bf16
    assert spec == bf16_spec()


def test_bf16_spec_hash_is_stable():
    assert bf16_spec().spec_hash == bf16_spec().spec_hash
    assert bf16_spec().spec_hash.startswith("sha256:")


@pytest.mark.parametrize(
    ("decoder_precision", "vision_precision", "kv_cache_dtype"),
    [("int8", "bf16", "fp8"), ("fp8", "bf16", "bf16"), ("int4", "fp8", "fp8")],
)
def test_non_bf16_spec_is_not_bf16(decoder_precision, vision_precision, kv_cache_dtype):
    spec = QuantizationSpec(
        decoder_precision=decoder_precision,
        vision_precision=vision_precision,
        kv_cache_dtype=kv_cache_dtype,
    )
    assert not spec.is_bf16


def test_different_specs_hash_differently():
    a = QuantizationSpec(decoder_precision="int8")
    b = QuantizationSpec(decoder_precision="fp8")
    assert a.spec_hash != b.spec_hash


def test_same_fields_hash_identically():
    a = QuantizationSpec(decoder_precision="int4", group_size=64)
    b = QuantizationSpec(decoder_precision="int4", group_size=64)
    assert a.spec_hash == b.spec_hash


def test_group_size_affects_hash():
    a = QuantizationSpec(decoder_precision="int4", group_size=64)
    b = QuantizationSpec(decoder_precision="int4", group_size=128)
    assert a.spec_hash != b.spec_hash


@pytest.mark.parametrize("field_name", ["decoder_precision", "vision_precision"])
def test_rejects_unknown_weight_precision(field_name):
    with pytest.raises(QuantizationSpecInvalid):
        QuantizationSpec(**{field_name: "fp4"})


def test_rejects_unknown_kv_cache_dtype():
    with pytest.raises(QuantizationSpecInvalid):
        QuantizationSpec(kv_cache_dtype="int8")


def test_rejects_non_positive_group_size():
    with pytest.raises(QuantizationSpecInvalid):
        QuantizationSpec(group_size=0)
