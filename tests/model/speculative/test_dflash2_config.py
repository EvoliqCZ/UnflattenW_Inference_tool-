"""`DflashConfig(variant="dflash2")`: validation, hash surface, and the pinned hashes of the
older variants (DEC-047: they must stay byte-identical; literals measured on df555708)."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from unflatten.model.speculative.dflash import (  # noqa: E402
    DflashConfig,
    dflash_config_payload,
    drafter_target_compatibility_hash,
)

PINNED = {  # measured on df555708, same arguments as below
    "block_diffusion": "sha256:2880e814b1e535d72cd32e347aeccfa7601c7901b274bc10e6db7e1da1eb1a6d",
    "dspark": "sha256:e60255c86976f713ed6b8c7fd92698889c542405b5ad844b5e67f84ef07843cf",
    "dspark_v2": "sha256:d2f7ebd9941a4863d1f0179cb2d22148c8db7805c90eb637271a9b7af025b0c2",
}
CONFIGS = {
    "block_diffusion": dict(hidden_dim=8, d_model=8, vocab_size=16),
    "dspark": dict(
        hidden_dim=8, d_model=8, vocab_size=16, block_size=8, variant="dspark",
        dspark_hidden_taps=(9, 18, 27, 35), markov_head=True, dspark_prefix_window=64,
    ),
    "dspark_v2": dict(
        hidden_dim=8, d_model=8, vocab_size=16, block_size=4, variant="dspark_v2",
        dspark_hidden_taps=(0, 1, 2), markov_head=True, dspark_seed_first_token=True,
        dspark_prefix_window=5, dspark_v2_n_layers=2, dspark_v2_n_heads=2,
        dspark_v2_n_kv_heads=1, dspark_v2_head_dim=4, dspark_v2_ffn_intermediate=6,
        dspark_v2_markov_rank=4,
    ),
}


def _hash(config: DflashConfig) -> str:
    return drafter_target_compatibility_hash(
        target_checkpoint_hash="ckpt", tokenizer_identity="tok",
        structural_vocabulary_hash="vocab", config=config,
    )


def _d2(**overrides) -> DflashConfig:
    defaults = dict(
        hidden_dim=8, d_model=8, vocab_size=16, block_size=4, variant="dflash2",
        dspark_hidden_taps=(0, 1, 2), dspark_prefix_window=5, dspark_v2_n_layers=2,
        dspark_v2_n_heads=2, dspark_v2_n_kv_heads=1, dspark_v2_head_dim=4,
        dspark_v2_ffn_intermediate=6, dflash2_conv_kernel_size=2, dflash2_conv_group_size=2,
        dflash2_selector_rank=4, dflash2_selector_top_k=3, dflash2_factorizer_hidden_width=6,
    )
    defaults.update(overrides)
    return DflashConfig(**defaults)


@pytest.mark.parametrize("variant", sorted(PINNED))
def test_drafter_target_compatibility_hash_existing_variant_pinned_literal(variant: str) -> None:
    assert _hash(DflashConfig(**CONFIGS[variant])) == PINNED[variant]


@pytest.mark.parametrize("variant", sorted(PINNED))
def test_dflash_config_payload_existing_variant_has_no_dflash2_keys(variant: str) -> None:
    payload = dflash_config_payload(DflashConfig(**CONFIGS[variant]))
    assert not [k for k in payload if k.startswith("dflash2_")]


@pytest.mark.parametrize(
    "field,value",
    [
        ("dflash2_conv_kernel_size", 3),
        ("dflash2_conv_group_size", 4),
        ("dflash2_selector_rank", 2),
        ("dflash2_selector_top_k", 4),
        ("dflash2_factorizer_hidden_width", 5),
        ("dspark_v2_n_layers", 1),
    ],
)
def test_drafter_target_compatibility_hash_dflash2_field_changed_hash_changes(
    field: str, value: int
) -> None:
    assert _hash(_d2()) != _hash(_d2(**{field: value}))


def test_drafter_target_compatibility_hash_dflash2_differs_from_dspark_v2() -> None:
    assert _hash(_d2()) not in PINNED.values()


def test_dflash_config_dflash2_valid_config_accepted() -> None:
    assert _d2().variant == "dflash2"


def test_dflash_config_dflash2_conv_group_not_dividing_d_model_refused() -> None:
    with pytest.raises(ValueError, match="dflash2_conv_group_size"):
        _d2(dflash2_conv_group_size=3)


def test_dflash_config_dflash2_conv_kernel_larger_than_block_refused() -> None:
    with pytest.raises(ValueError, match="dflash2_conv_kernel_size"):
        _d2(dflash2_conv_kernel_size=5)


def test_dflash_config_dflash2_conv_kernel_zero_refused() -> None:
    with pytest.raises(ValueError, match="dflash2_conv_kernel_size"):
        _d2(dflash2_conv_kernel_size=0)


def test_dflash_config_dflash2_top_k_above_vocab_refused() -> None:
    with pytest.raises(ValueError, match="dflash2_selector_top_k"):
        _d2(dflash2_selector_top_k=17)


def test_dflash_config_dflash2_top_k_zero_refused() -> None:
    with pytest.raises(ValueError, match="dflash2_selector_top_k"):
        _d2(dflash2_selector_top_k=0)


def test_dflash_config_dflash2_selector_rank_zero_refused() -> None:
    with pytest.raises(ValueError, match="dflash2_selector_rank"):
        _d2(dflash2_selector_rank=0)


@pytest.mark.parametrize(
    "flag", ["dspark_tap_norm", "dspark_context_last", "markov_head", "dspark_seed_first_token"]
)
def test_dflash_config_dflash2_unused_dspark_flag_refused(flag: str) -> None:
    # seed_first_token needs markov_head to get past the shared check; set it so ours decides.
    extra = {"markov_head": True} if flag == "dspark_seed_first_token" else {}
    with pytest.raises(ValueError, match=f"does not use {flag}"):
        _d2(**{flag: True}, **extra)


def test_dflash_config_dflash2_factorizer_width_zero_refused() -> None:
    with pytest.raises(ValueError, match="dflash2_factorizer_hidden_width"):
        _d2(dflash2_factorizer_hidden_width=0)


def test_dflash_config_dflash2_without_prefix_window_refused() -> None:
    with pytest.raises(ValueError, match="dspark_prefix_window"):
        _d2(dspark_prefix_window=None)


def test_dflash_config_dflash2_without_taps_refused() -> None:
    with pytest.raises(ValueError, match="tap"):
        _d2(dspark_hidden_taps=())


def test_dflash_config_dflash2_final_tap_alone_accepted() -> None:
    assert _d2(dspark_hidden_taps=(), dspark_final_tap=True).n_tap_inputs == 1


def test_dflash_config_dflash2_block_size_one_refused() -> None:
    with pytest.raises(ValueError, match="block_size"):
        _d2(block_size=1, dflash2_conv_kernel_size=1)


def test_dflash_config_dflash2_heads_times_head_dim_not_d_model_refused() -> None:
    with pytest.raises(ValueError, match="dspark_v2_n_heads"):
        _d2(dspark_v2_n_heads=3, dspark_v2_head_dim=4)


def test_dflash_config_dflash2_heads_not_multiple_of_kv_heads_refused() -> None:
    with pytest.raises(ValueError, match="dspark_v2_n_kv_heads"):
        _d2(dspark_v2_n_heads=2, dspark_v2_n_kv_heads=3)


def test_dflash_config_existing_variant_ignores_dflash2_fields() -> None:
    # The new fields are read only for variant "dflash2"; an old variant carrying odd values
    # is neither refused nor hashed differently.
    odd = DflashConfig(**CONFIGS["dspark_v2"], dflash2_conv_group_size=3, dflash2_selector_top_k=99)
    assert _hash(odd) == PINNED["dspark_v2"]
