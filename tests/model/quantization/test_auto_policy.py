"""For any card, not only the RTX 4070: `--precision auto` resolution from measured VRAM
facts, general across GPUs, not keyed on one card name."""

from __future__ import annotations

import pytest

from unflatten.model.quantization.auto_policy import (
    QuantizationAutoResolutionRefused,
    load_auto_policy,
    resolve_auto_quantization,
)

_MIB = 1024 * 1024


@pytest.fixture
def policy():
    return load_auto_policy()


def test_default_policy_loads_and_has_three_tiers(policy):
    assert [t["decoder_precision"] for t in policy["tiers"]] == [
        "bf16",
        "int8_or_fp8",
        "int4",
    ]


def test_12gib_sm89_resolves_to_int8_fp8_kv_matching_the_real_4070(policy):
    """RTX 4070 SUPER class card: 12 GiB, SM 8.9 (Ada) -- bf16 must not fit
    (matches the real measured OOM), int8/fp8 with fp8 KV must."""
    spec = resolve_auto_quantization(
        free_vram_bytes=12 * 1024 * _MIB,
        compute_capability=(8, 9),
        policy=policy,
    )
    assert spec.decoder_precision == "fp8"
    assert spec.kv_cache_dtype == "fp8"


def test_8gib_sm86_resolves_to_int4_bf16_kv(policy):
    """Ampere (SM 8.6, no fp8 support) with only 8 GiB: int4 is the only
    tier that fits once the non-fp8-KV overhead is applied."""
    spec = resolve_auto_quantization(
        free_vram_bytes=8 * 1024 * _MIB,
        compute_capability=(8, 6),
        policy=policy,
    )
    assert spec.decoder_precision == "int4"
    assert spec.kv_cache_dtype == "bf16"


def test_24gib_sm86_resolves_to_bf16(policy):
    """Plenty of VRAM, older card: bf16 fits its own margin-inflated
    requirement even without fp8 support, so no quality is given up."""
    spec = resolve_auto_quantization(
        free_vram_bytes=24 * 1024 * _MIB,
        compute_capability=(8, 6),
        policy=policy,
    )
    assert spec.decoder_precision == "bf16"
    assert spec.kv_cache_dtype == "bf16"


def test_80gib_sm90_resolves_to_bf16(policy):
    """Hopper-class datacenter card: bf16 fits trivially."""
    spec = resolve_auto_quantization(
        free_vram_bytes=80 * 1024 * _MIB,
        compute_capability=(9, 0),
        policy=policy,
    )
    assert spec.decoder_precision == "bf16"
    assert spec.kv_cache_dtype == "bf16"


def test_4gib_refuses_rather_than_guess(policy):
    with pytest.raises(QuantizationAutoResolutionRefused, match="no precision tier fits"):
        resolve_auto_quantization(
            free_vram_bytes=4 * 1024 * _MIB,
            compute_capability=(8, 9),
            policy=policy,
        )


def test_total_vram_bytes_is_accepted_but_does_not_affect_gating(policy):
    """Only free VRAM gates the decision -- a card with a lot of total VRAM
    already held by something else must not be treated as having room."""
    spec_without_total = resolve_auto_quantization(
        free_vram_bytes=12 * 1024 * _MIB,
        compute_capability=(8, 9),
        policy=policy,
    )
    spec_with_total = resolve_auto_quantization(
        free_vram_bytes=12 * 1024 * _MIB,
        compute_capability=(8, 9),
        total_vram_bytes=80 * 1024 * _MIB,
        policy=policy,
    )
    assert spec_without_total == spec_with_total


def test_extra_reserve_mib_pushes_a_borderline_card_to_the_next_tier(policy):
    """8000 MiB free: the fp8 tier needs 6817.9 * 1.15 = 7840.6 MiB and fits;
    with the service's 648 MiB static KV reserve (8488.6 MiB) it does not,
    and int4 (5189.5 * 1.15 + 648 = 6615.9 MiB) is chosen instead."""
    free = 8000 * _MIB
    assert (
        resolve_auto_quantization(
            free_vram_bytes=free, compute_capability=(8, 9), policy=policy
        ).decoder_precision
        == "fp8"
    )
    assert (
        resolve_auto_quantization(
            free_vram_bytes=free,
            compute_capability=(8, 9),
            policy=policy,
            extra_reserve_mib=648.0,
        ).decoder_precision
        == "int4"
    )
