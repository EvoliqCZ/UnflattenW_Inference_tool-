"""Contract tests for `unflatten.model.typed_property_heads`.

Promoted with the module out of `diagnostics/typed_property_head/` (design
`spec-promotable-typed-head-module-design.md` §2.2/§2.4). The proofs move
WITH the functions they prove: a promoted `masked_mean` whose
zero-gradient proof stayed behind in `tests/diagnostics/` would be an
unproved function on the promotion path.

`StringPropertyHead` is deliberately absent: no string pointer is in the
slice, so building it now would be untested speculative code.
"""

from __future__ import annotations

import copy

import pytest
import torch

from unflatten.model.typed_property_heads import (
    BooleanPropertyHead,
    CardinalityHead,
    EnumPropertyHead,
    IntegerBinsPrediction,
    IntegerHeadConfig,
    IntegerPropertyHead,
    IntegerTargetOutOfRangeError,
    PaletteHead,
    SlotHead,
    TypedPropertyHead,
    ZeroHeavyBinEdgesError,
    masked_mean,
    scale_for_pointer,
)

D_MODEL = 8


def _anchor(batch: int = 4) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(batch, D_MODEL)


# --------------------------------------------------------------- boolean --


def test_boolean_head_forward_returns_one_logit_per_example():
    head = BooleanPropertyHead(d_model=D_MODEL)
    logits = head(_anchor(4))
    assert logits.shape == (4,)


def test_boolean_head_loss_known_mask_returns_finite_scalar():
    head = BooleanPropertyHead(d_model=D_MODEL)
    logits = head(_anchor(4))
    target = torch.tensor([1.0, 0.0, 1.0, 0.0])
    known_mask = torch.tensor([True, True, False, True])
    loss = head.loss(logits, target, known_mask)
    assert loss.shape == ()
    assert torch.isfinite(loss)


# ------------------------------------------------------------------ enum --


def test_enum_head_forward_returns_num_classes_logits():
    head = EnumPropertyHead(d_model=D_MODEL, num_classes=5)
    logits = head(_anchor(4))
    assert logits.shape == (4, 5)


def test_enum_head_loss_known_mask_returns_finite_scalar():
    head = EnumPropertyHead(d_model=D_MODEL, num_classes=5)
    logits = head(_anchor(4))
    target = torch.tensor([0, 4, 2, 1])
    known_mask = torch.tensor([True, True, True, False])
    loss = head.loss(logits, target, known_mask)
    assert loss.shape == ()
    assert torch.isfinite(loss)


# --------------------------------------------------------------- integer --


def test_predict_value_bins_plus_residual_returns_torch_long():
    """RFC004 §25.3: the model never emits a floating-point value."""
    config = IntegerHeadConfig(strategy="bins_plus_residual", bin_edges=(0, 100, 500))
    head = IntegerPropertyHead(d_model=D_MODEL, config=config)
    values = head.predict_value(head(_anchor(4)))
    assert values.dtype == torch.long


def test_predict_value_direct_regression_returns_torch_long():
    config = IntegerHeadConfig(strategy="direct_regression")
    head = IntegerPropertyHead(d_model=D_MODEL, config=config)
    values = head.predict_value(head(_anchor(4)))
    assert values.dtype == torch.long


def test_integer_head_loss_bins_plus_residual_returns_finite_scalar():
    config = IntegerHeadConfig(strategy="bins_plus_residual", bin_edges=(0, 100, 500))
    head = IntegerPropertyHead(d_model=D_MODEL, config=config)
    prediction = head(_anchor(4))
    target = torch.tensor([0, 50, 120, 600])
    known_mask = torch.tensor([True, True, True, False])
    loss = head.loss(prediction, target, known_mask)
    assert loss.shape == ()
    assert torch.isfinite(loss)


def test_integer_head_loss_direct_regression_returns_finite_scalar():
    config = IntegerHeadConfig(strategy="direct_regression")
    head = IntegerPropertyHead(d_model=D_MODEL, config=config)
    prediction = head(_anchor(4))
    target = torch.tensor([0, 50, 120, 600])
    known_mask = torch.tensor([True, True, True, False])
    loss = head.loss(prediction, target, known_mask)
    assert loss.shape == ()
    assert torch.isfinite(loss)


def test_integer_head_config_both_codecs_are_selectable_and_construct_a_head():
    """Neither numeric codec is pre-chosen: `bins_plus_residual` and
    `direct_regression` are BOTH reachable through `IntegerHeadConfig`,
    because choosing one here would silently settle an open RFC005 S3
    ablation."""
    binned = IntegerPropertyHead(
        d_model=D_MODEL,
        config=IntegerHeadConfig(strategy="bins_plus_residual", bin_edges=(0, 10)),
    )
    regressed = IntegerPropertyHead(
        d_model=D_MODEL, config=IntegerHeadConfig(strategy="direct_regression")
    )
    assert isinstance(binned(_anchor(2)), IntegerBinsPrediction)
    assert isinstance(regressed(_anchor(2)), torch.Tensor)


def test_integer_head_nan_residual_is_a_divergence_signal_not_a_covered_value():
    """R5 (mirrored from the diagnostic copy): the bounding proof holds for
    FINITE `raw_residual` only. `tanh(nan) == nan`, so a NaN residual makes
    the reconstruction NaN and `predict_value`'s integer cast out of
    contract (INT64_MIN on x86 in practice). NaN is a model-divergence
    signal the production path never reaches, so the contract names finite
    inputs rather than asserting a NaN bound that does not hold."""
    config = IntegerHeadConfig(strategy="bins_plus_residual", bin_edges=(1, 2, 4))
    head = IntegerPropertyHead(d_model=D_MODEL, config=config)
    bin_logits = torch.full((1, 3), -1e9)
    bin_logits[0, 0] = 1e9
    prediction = IntegerBinsPrediction(
        bin_logits=bin_logits, residual=torch.tensor([float("nan")])
    )
    value = head.predict_value(prediction).item()
    assert not 1 <= value < 2


def test_integer_head_config_direct_regression_with_bin_edges_raises():
    with pytest.raises(ValueError):
        IntegerHeadConfig(strategy="direct_regression", bin_edges=(0, 100))


def test_integer_head_config_bins_plus_residual_without_bin_edges_raises():
    with pytest.raises(ValueError):
        IntegerHeadConfig(strategy="bins_plus_residual", bin_edges=None)


def test_integer_head_config_unsorted_bin_edges_raises():
    with pytest.raises(ValueError):
        IntegerHeadConfig(strategy="bins_plus_residual", bin_edges=(100, 0, 500))


def test_integer_head_config_single_bin_edge_raises():
    """The last bin is open-ended above, so its width is DEFINED as the
    previous bin's width -- a single-entry `bin_edges` has no previous bin
    to borrow a width from, so it is refused rather than given an invented
    magic-number width."""
    with pytest.raises(ValueError):
        IntegerHeadConfig(strategy="bins_plus_residual", bin_edges=(0,))


def test_integer_head_config_unknown_strategy_raises():
    with pytest.raises(ValueError):
        IntegerHeadConfig(strategy="magic")  # type: ignore[arg-type]


@pytest.mark.parametrize("raw_residual", [0, 1, -1, 1e6, -1e6, 1e30, -1e30])
@pytest.mark.parametrize(
    "bin_edges",
    [
        (0, 100, 500),
        # width-1 bins, odd lower edge (the tie bug's exact repro: bin [1, 2)).
        (1, 2, 4),
        # width-1 bin as the ONLY bin, even lower edge -- also exercises the
        # open-ended last bin borrowing a width-1 bin's width.
        (0, 1),
        # three consecutive width-1 bins (odd and even edges) plus an
        # open-ended last bin that borrows width 1.
        (3, 4, 5, 6),
        # width-1 first bin (even edge) followed by a wide open-ended bin.
        (0, 1, 100),
    ],
)
def test_predict_value_adversarial_residual_stays_inside_the_argmax_bin(
    raw_residual, bin_edges
):
    """The tie fix, carried with the code it fixes: for an adversarial raw
    residual the reconstructed value must stay inside the argmax bin's
    `[edge_i, edge_{i+1})` (or, for the open-ended last bin,
    `[edge_last, edge_last + previous_bin_width)`). Width-1 bins are the
    load-bearing case -- centering on the continuous span put the value on
    an exact round-half-to-even tie and `torch.round` sent it one bin over
    on every input."""
    config = IntegerHeadConfig(strategy="bins_plus_residual", bin_edges=bin_edges)
    head = IntegerPropertyHead(d_model=D_MODEL, config=config)

    for bin_id in range(len(bin_edges)):
        bin_logits = torch.full((1, len(bin_edges)), -1e9)
        bin_logits[0, bin_id] = 1e9  # force this bin to be the argmax
        residual = torch.tensor([raw_residual])
        prediction = IntegerBinsPrediction(bin_logits=bin_logits, residual=residual)

        value = head.predict_value(prediction).item()

        lower = bin_edges[bin_id]
        if bin_id + 1 < len(bin_edges):
            upper = bin_edges[bin_id + 1]
        else:
            upper = bin_edges[bin_id] + (bin_edges[bin_id] - bin_edges[bin_id - 1])
        assert lower <= value < upper, (
            f"bin {bin_id}: reconstructed value {value} left "
            f"[{lower}, {upper}) for raw_residual={raw_residual}, "
            f"bin_edges={bin_edges}"
        )


def test_integer_head_loss_target_below_first_edge_raises():
    """A target below the first bin edge is a configuration error
    (`bin_edges` are caller-supplied) -- it must raise, never clamp
    silently into bin 0, which would merge it with the legitimate bin-0
    class."""
    config = IntegerHeadConfig(strategy="bins_plus_residual", bin_edges=(0, 100, 500))
    head = IntegerPropertyHead(d_model=D_MODEL, config=config)
    prediction = head(_anchor(4))
    target = torch.tensor([-5, 50, 120, 600])
    known_mask = torch.tensor([True, True, True, False])

    with pytest.raises(IntegerTargetOutOfRangeError):
        head.loss(prediction, target, known_mask)


# -------------------------------------------------- zero-heavy structural --


def test_integer_head_config_zero_heavy_wide_zero_bin_raises():
    # 60% of values exactly 0, above a 50% "zero-heavy" threshold. `[0, 500)`
    # as one bin swallows 0 into a wide nonzero range -- the "0 as a code for
    # unknown" shape the structural check forbids.
    with pytest.raises(ZeroHeavyBinEdgesError):
        IntegerHeadConfig(
            strategy="bins_plus_residual",
            bin_edges=(0, 500),
            zero_fraction=0.6,
            zero_heavy_threshold=0.5,
            max_zero_bin_width=50,
        )


def test_integer_head_config_zero_heavy_zero_absent_from_edges_raises():
    with pytest.raises(ZeroHeavyBinEdgesError):
        IntegerHeadConfig(
            strategy="bins_plus_residual",
            bin_edges=(1, 10, 500),
            zero_fraction=0.6,
            zero_heavy_threshold=0.5,
            max_zero_bin_width=50,
        )


def test_integer_head_config_zero_heavy_zero_as_last_edge_raises():
    """0 as the last edge opens an unbounded bin, which is unconditionally
    "a large nonzero range"."""
    with pytest.raises(ZeroHeavyBinEdgesError):
        IntegerHeadConfig(
            strategy="bins_plus_residual",
            bin_edges=(-10, 0),
            zero_fraction=0.6,
            zero_heavy_threshold=0.5,
            max_zero_bin_width=50,
        )


def test_integer_head_config_zero_heavy_without_max_width_raises():
    with pytest.raises(ValueError):
        IntegerHeadConfig(
            strategy="bins_plus_residual",
            bin_edges=(0, 10, 500),
            zero_fraction=0.6,
            zero_heavy_threshold=0.5,
        )


def test_integer_head_config_zero_heavy_narrow_zero_bin_is_accepted():
    config = IntegerHeadConfig(
        strategy="bins_plus_residual",
        bin_edges=(0, 10, 500),
        zero_fraction=0.6,
        zero_heavy_threshold=0.5,
        max_zero_bin_width=50,
    )
    assert config.bin_edges == (0, 10, 500)


def test_integer_head_config_not_zero_heavy_skips_the_structural_check():
    # 10% zero is below the 50% threshold, so a wide [0, 500) bin is fine.
    config = IntegerHeadConfig(
        strategy="bins_plus_residual",
        bin_edges=(0, 500),
        zero_fraction=0.1,
        zero_heavy_threshold=0.5,
        max_zero_bin_width=50,
    )
    assert config.bin_edges == (0, 500)


# --------------------------------------------- explicit_zero_bin (R1) -----


def test_integer_head_config_explicit_zero_bin_off_by_default_matches_bin_edges():
    """Default `explicit_zero_bin=False` -- `effective_bin_edges()` is the
    identity, so every pre-R1 config is untouched."""
    config = IntegerHeadConfig(strategy="bins_plus_residual", bin_edges=(0, 100, 500))
    assert config.explicit_zero_bin is False
    assert config.effective_bin_edges() == config.bin_edges == (0, 100, 500)


def test_integer_head_config_explicit_zero_bin_prepends_a_singleton_zero_bin():
    config = IntegerHeadConfig(
        strategy="bins_plus_residual", bin_edges=(10, 100, 500), explicit_zero_bin=True
    )
    assert config.effective_bin_edges() == (0, 1, 10, 100, 500)


def test_integer_head_config_explicit_zero_bin_rejects_zero_in_bin_edges():
    with pytest.raises(ValueError, match="must not itself contain 0"):
        IntegerHeadConfig(
            strategy="bins_plus_residual", bin_edges=(0, 100, 500), explicit_zero_bin=True
        )


def test_integer_head_config_explicit_zero_bin_rejects_a_negative_first_edge():
    with pytest.raises(ValueError, match="start >= 1"):
        IntegerHeadConfig(
            strategy="bins_plus_residual", bin_edges=(-5, 100), explicit_zero_bin=True
        )


def test_integer_head_config_explicit_zero_bin_direct_regression_raises():
    with pytest.raises(ValueError, match="only applies to bins_plus_residual"):
        IntegerHeadConfig(strategy="direct_regression", explicit_zero_bin=True)


def test_integer_head_config_explicit_zero_bin_single_nonzero_edge_is_legal():
    """Off, a single-entry `bin_edges` has no previous bin to borrow a
    width from and is refused (`test_integer_head_config_single_bin_edge_
    raises`); on, the prepended `(0, 1)` pair supplies that previous bin,
    so a single nonzero edge becomes legal."""
    config = IntegerHeadConfig(
        strategy="bins_plus_residual", bin_edges=(10,), explicit_zero_bin=True
    )
    assert config.effective_bin_edges() == (0, 1, 10)


def test_integer_property_head_explicit_zero_bin_off_has_identical_bin_count():
    off = IntegerPropertyHead(
        d_model=D_MODEL,
        config=IntegerHeadConfig(strategy="bins_plus_residual", bin_edges=(10, 100, 500)),
    )
    assert off.bin_logits_head.out_features == 3


def test_integer_property_head_explicit_zero_bin_on_adds_two_bins():
    on = IntegerPropertyHead(
        d_model=D_MODEL,
        config=IntegerHeadConfig(
            strategy="bins_plus_residual", bin_edges=(10, 100, 500), explicit_zero_bin=True
        ),
    )
    assert on.bin_logits_head.out_features == 5


def test_integer_head_explicit_zero_bin_off_encoding_and_loss_are_unchanged():
    """The off path is byte-identical: the same config minus the new field
    (which defaults to False anyway) produces the same loss value."""
    torch.manual_seed(0)
    config_without_field = IntegerHeadConfig(
        strategy="bins_plus_residual", bin_edges=(0, 100, 500)
    )
    config_with_default = IntegerHeadConfig(
        strategy="bins_plus_residual", bin_edges=(0, 100, 500), explicit_zero_bin=False
    )
    target = torch.tensor([0, 50, 120, 600])
    known_mask = torch.tensor([True, True, True, True])
    torch.manual_seed(1)
    head_a = IntegerPropertyHead(d_model=D_MODEL, config=config_without_field)
    torch.manual_seed(1)
    head_b = IntegerPropertyHead(d_model=D_MODEL, config=config_with_default)
    anchor = _anchor(4)
    loss_a = head_a.loss(head_a(anchor), target, known_mask)
    loss_b = head_b.loss(head_b(anchor), target, known_mask)
    assert torch.equal(loss_a, loss_b)


def test_integer_head_explicit_zero_bin_on_a_zero_target_decodes_back_to_zero():
    config = IntegerHeadConfig(
        strategy="bins_plus_residual", bin_edges=(10, 100, 500), explicit_zero_bin=True
    )
    head = IntegerPropertyHead(d_model=D_MODEL, config=config)
    bin_logits = torch.full((1, 5), -1e9)
    bin_logits[0, 0] = 1e9  # force the zero bin (edges[0] == 0)
    prediction = IntegerBinsPrediction(bin_logits=bin_logits, residual=torch.zeros(1))
    value = head.predict_value(prediction)
    assert value.dtype == torch.long
    assert value.item() == 0


def test_integer_head_explicit_zero_bin_on_loss_maps_zero_target_to_zero_bin():
    config = IntegerHeadConfig(
        strategy="bins_plus_residual", bin_edges=(10, 100, 500), explicit_zero_bin=True
    )
    head = IntegerPropertyHead(d_model=D_MODEL, config=config)
    bin_id = head._bin_id_of(torch.tensor([0]))
    assert bin_id.item() == 0  # the dedicated (0, 1) bin, index 0


# ----------------------------------------------------------- masked_mean --


def test_masked_mean_all_unknown_batch_returns_zero_not_nan():
    result = masked_mean(
        torch.tensor([5.0, 3.0, 9.0]), torch.tensor([False, False, False])
    )
    assert torch.isfinite(result)
    assert result.item() == 0.0


def test_masked_mean_masked_terms_are_excluded_from_the_mean():
    result = masked_mean(
        torch.tensor([2.0, 2.0, 1000.0]), torch.tensor([True, True, False])
    )
    assert result.item() == 2.0


def test_masked_mean_adversarial_target_mutation_leaves_the_gradient_identical():
    """The zero-gradient proof, moved here with the function it proves.

    Adversarial by construction: the masked targets are flipped to the
    class FARTHEST from the head's own current prediction, so a softened
    reduction (a plain unmasked `.mean()`, or a denominator over the whole
    batch) changes both the loss and every parameter gradient. A neutral
    mutation would leave that soften-and-still-pass hole open.
    """
    torch.manual_seed(0)
    d_model, n, k = 8, 6, 3  # first k examples known, the rest masked
    head = BooleanPropertyHead(d_model=d_model)
    initial_state = copy.deepcopy(head.state_dict())

    anchors = torch.randn(n, d_model)
    known_mask = torch.tensor([True] * k + [False] * (n - k))
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])

    logits = head(anchors)
    loss = head.loss(logits, targets, known_mask)
    loss.backward()
    g_masked = [p.grad.clone() for p in head.parameters()]

    with torch.no_grad():
        predictions = torch.sigmoid(head(anchors))
    mutated_targets = targets.clone()
    for i in range(k, n):
        mutated_targets[i] = 0.0 if predictions[i].item() >= 0.5 else 1.0
    assert not torch.equal(mutated_targets, targets), (
        "the mutation must actually change a masked target, or the proof is vacuous"
    )

    head.load_state_dict(initial_state)
    head.zero_grad()
    loss2 = head.loss(head(anchors), mutated_targets, known_mask)
    loss2.backward()
    g_mutated = [p.grad.clone() for p in head.parameters()]

    assert loss.item() == loss2.item()
    for before, after in zip(g_masked, g_mutated):
        assert torch.equal(before, after)


# ------------------------------------------------------------- promotion --


def test_typed_property_head_subclasses_are_the_three_slice_families():
    assert issubclass(BooleanPropertyHead, TypedPropertyHead)
    assert issubclass(EnumPropertyHead, TypedPropertyHead)
    assert issubclass(IntegerPropertyHead, TypedPropertyHead)


def test_typed_property_heads_module_mints_no_registry_dependency():
    """The module must never call `head_registry_hash()` nor import
    `PROPERTY_HEAD_REGISTRY_HASH`: binding a non-null head registry hash
    re-materializes the exact-text cache, and this milestone ships heads,
    not a registry claim."""
    from pathlib import Path

    import unflatten.model.typed_property_heads as module

    text = Path(module.__file__).read_text(encoding="utf-8")
    assert "head_registry_hash" not in text
    assert "PROPERTY_HEAD_REGISTRY_HASH" not in text
    assert "domain_hash" not in text


# --------------------------------------------------------- DEC-032 scale --


def test_scale_for_pointer_mpt_suffix_is_10000():
    assert scale_for_pointer("/page/width_mpt") == 10_000


def test_scale_for_pointer_ppm_suffix_is_1000000():
    assert scale_for_pointer("/layout/spacing/line/multiplier_ppm") == 1_000_000


def test_scale_for_pointer_count_is_1():
    assert scale_for_pointer("/columns/count") == 1


def test_integer_head_config_scale_must_be_at_least_1():
    with pytest.raises(ValueError):
        IntegerHeadConfig(strategy="direct_regression", scale=0)


def test_integer_head_config_bins_plus_residual_refuses_scale_other_than_1():
    with pytest.raises(ValueError):
        IntegerHeadConfig(
            strategy="bins_plus_residual", bin_edges=(0, 100), scale=10_000
        )


def test_integer_head_loss_direct_regression_scaled_target_is_near_zero():
    """Target 612 000 (a page width) with a prediction already in the
    scaled unit (61.2, i.e. 612 000 / 10 000) must land near-zero loss --
    the loss divides the raw target by `config.scale` before SmoothL1."""
    config = IntegerHeadConfig(strategy="direct_regression", scale=10_000)
    head = IntegerPropertyHead(d_model=D_MODEL, config=config)
    prediction = torch.tensor([61.2])
    target = torch.tensor([612_000])
    known_mask = torch.tensor([True])
    loss = head.loss(prediction, target, known_mask)
    assert loss.item() < 1e-4


def test_integer_head_predict_value_scaled_reconstructs_raw_units():
    config = IntegerHeadConfig(strategy="direct_regression", scale=10_000)
    head = IntegerPropertyHead(d_model=D_MODEL, config=config)
    prediction = torch.tensor([61.2])
    value = head.predict_value(prediction)
    assert value.dtype == torch.long
    assert value.item() == 612_000


def _train_direct_regression(config: IntegerHeadConfig, *, steps: int, lr: float) -> float:
    """A handful of optimizer steps on ONE fixed example, target 612 000
    (a real page-width magnitude) -- the literal reproduction of DEC-032's
    "SmoothL1 gives gradient at most +/-1, AdamW barely moves the raw
    prediction" claim, with (`scale=1`) and without (`scale=10_000`) the
    fix applied to the SAME optimizer budget."""
    torch.manual_seed(0)
    anchor = torch.randn(1, D_MODEL)
    target = torch.tensor([612_000])
    known_mask = torch.tensor([True])
    head = IntegerPropertyHead(d_model=D_MODEL, config=config)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = head.loss(head(anchor), target, known_mask)
        loss.backward()
        optimizer.step()
    return head.predict_value(head(anchor)).item()


def test_scale_makes_an_mpt_sized_target_learnable_in_a_few_steps():
    """Shows the scale, not the optimizer or the data, is what makes the
    target learnable: same steps/lr/seed, only `scale` differs."""
    scaled_value = _train_direct_regression(
        IntegerHeadConfig(strategy="direct_regression", scale=10_000), steps=100, lr=1.0
    )
    unscaled_value = _train_direct_regression(
        IntegerHeadConfig(strategy="direct_regression", scale=1), steps=100, lr=1.0
    )
    scaled_rel_error = abs(scaled_value - 612_000) / 612_000
    unscaled_rel_error = abs(unscaled_value - 612_000) / 612_000
    assert scaled_rel_error < 0.05
    assert unscaled_rel_error >= 0.05


def test_scale_for_pointer_indexed_mpt_is_10000():
    """The registry names repeated unit fields with a wildcard or an index
    (`/columns/widths_mpt/*`); the unit is the suffix before it (DEC-032).
    Measured 2026-09-21: the wildcard fell back to scale 1, so the column
    width head regressed raw millipoints (~11 000 loss on ~1 % of S3 steps)."""
    assert scale_for_pointer("/columns/widths_mpt/*") == 10_000
    assert scale_for_pointer("/columns/widths_mpt/3") == 10_000
    assert scale_for_pointer("/tab_stops/*/position_mpt") == 10_000


def test_every_registered_unit_head_learns_in_scaled_units():
    """Over the real registry: no `_mpt`/`_ppm` integer head is built with
    scale 1 (DEC-032), whatever form its registry pointer takes."""
    from unflatten.model import candidate_model as cm
    from unflatten.model.typed_property_heads import IntegerPropertyHead

    config = IntegerHeadConfig(strategy="direct_regression")
    heads = [
        "expert_adapter.dense", "typed_heads.table", "typed_heads.row_cell",
        "typed_heads.anchor", "typed_heads.inline_image", "table_plan",
    ]
    unscaled = [
        (head_id, name)
        for head_id in heads
        for name, head in cm._build_typed_head_group(head_id, 8, config).named_children()
        if isinstance(head, IntegerPropertyHead)
        and ("_mpt" in name or "_ppm" in name)
        and head.config.scale == 1
    ]
    assert unscaled == []


# ------------------------------------------------------- CardinalityHead --
# design `spec-typed-heads-missing-families` §4.2/§10.1 T2: the `/layout/
# tabs` element-count head is classification over `0..k_max`, never a
# regression -- an off-by-one changes structure (a missing or invented tab
# stop), so `EnumPropertyHead` (masked CE, argmax) is reused verbatim under
# a name that documents what the class index MEANS (the count itself, not
# an arbitrary enum position).


def test_cardinality_head_forward_returns_k_max_plus_one_logits():
    head = CardinalityHead(d_model=D_MODEL, k_max=5)
    logits = head(_anchor())
    assert logits.shape == (4, 6)


def test_cardinality_head_is_an_enum_property_head():
    """`CardinalityHead` reuses `EnumPropertyHead`'s masked-CE `loss()` and
    `nn.Linear` verbatim -- it is a naming/behaviour specialization, not a
    parallel implementation of the same family."""
    assert issubclass(CardinalityHead, EnumPropertyHead)
    assert issubclass(CardinalityHead, TypedPropertyHead)


def test_cardinality_head_predict_count_is_argmax():
    head = CardinalityHead(d_model=D_MODEL, k_max=3)
    with torch.no_grad():
        head.linear.weight.zero_()
        head.linear.bias.copy_(torch.tensor([-1.0, -1.0, 5.0, -1.0]))
    counts = head.predict_count(head(_anchor(batch=2)))
    assert torch.equal(counts, torch.tensor([2, 2]))


def test_cardinality_head_loss_known_mask_returns_finite_scalar():
    head = CardinalityHead(d_model=D_MODEL, k_max=5)
    target = torch.tensor([0, 2, 5, 1])
    known = torch.tensor([True, True, True, True])
    loss = head.loss(head(_anchor()), target, known)
    assert torch.isfinite(loss)


def test_cardinality_head_loss_masked_target_mutation_leaves_gradient_identical():
    """The same `masked_mean` adversarial proof, applied to the cardinality
    family: a count that is not supervised must never move the gradient,
    however it is mutated -- this is what makes `zero_count.v0` safe to
    encode as a real tensor row with `supervise=False` rather than dropping
    the record."""
    head = CardinalityHead(d_model=D_MODEL, k_max=5)
    anchor = _anchor()
    known = torch.tensor([True, False, True, True])

    def grad_for(masked_value: int) -> torch.Tensor:
        head.zero_grad(set_to_none=True)
        target = torch.tensor([0, masked_value, 5, 1])
        loss = head.loss(head(anchor), target, known)
        loss.backward()
        return head.linear.weight.grad.clone()

    g0 = grad_for(0)
    g5 = grad_for(5)
    assert torch.equal(g0, g5)


# ------------------------------------------------------------- SlotHead --
# design `spec-typed-heads-missing-families` §4.3/§10.1 T3: K independent
# instances of ONE value-domain family, one per element position of a
# bounded repeated container. `slots` MUST be named exactly that -- it is
# the naming convention `s4_train.replaced_keys`/`declared_new_keys` read
# off `model.state_dict()` key strings alone (design §7 rev 3, §10.1 T8).


def _enum_slot_head(k_slots: int = 3, num_classes: int = 5) -> SlotHead:
    return SlotHead(
        inner_factory=lambda: EnumPropertyHead(d_model=D_MODEL, num_classes=num_classes),
        k_slots=k_slots,
    )


def _integer_slot_head(k_slots: int = 3) -> SlotHead:
    config = IntegerHeadConfig(strategy="direct_regression", scale=1)
    return SlotHead(
        inner_factory=lambda: IntegerPropertyHead(d_model=D_MODEL, config=config),
        k_slots=k_slots,
    )


def test_slot_head_child_list_is_named_slots_and_has_k_entries():
    """R14a's whole warm-start mechanism depends on this attribute name
    and count -- `s4_train.replaced_keys` finds it purely from
    `state_dict()` key strings."""
    head = _enum_slot_head(k_slots=4)
    assert isinstance(head.slots, torch.nn.ModuleList)
    assert len(head.slots) == 4
    for slot in head.slots:
        assert isinstance(slot, EnumPropertyHead)


def test_slot_head_forward_returns_one_payload_per_slot_in_order():
    head = _enum_slot_head(k_slots=3, num_classes=5)
    anchor = _anchor(batch=2)
    predictions = head(anchor)
    assert len(predictions) == 3
    for i, slot in enumerate(head.slots):
        assert torch.equal(predictions[i], slot(anchor))


def test_slot_head_state_dict_keys_match_the_single_instance_leaf_suffix():
    """The naming convention T8 already wrote tests against
    (`test_s4_train.py`'s `_star_group_module`): each slot's own leaf
    suffix (`linear.weight` for enum) repeats under `slots.<i>.`, matching
    what a pre-`SlotHead` single instance would carry under the SAME
    pointer attribute name."""
    head = _enum_slot_head(k_slots=2)
    keys = set(head.state_dict())
    assert keys == {
        "slots.0.linear.weight", "slots.0.linear.bias",
        "slots.1.linear.weight", "slots.1.linear.bias",
    }


def test_slot_head_loss_r7_slot_over_count_target_mutation_does_not_move_gradient():
    """R7: a slot `i >= count` (here: `supervise[:, 2] = False`) must
    receive NO gradient at all -- excluded from `SlotHead.loss`'s sum
    entirely (stronger than a zero-valued contribution), so mutating its
    target can never move it. Slot 0, which IS supervised, must still get
    a real (non-None) gradient in the same backward pass -- proving the
    exclusion is targeted, not a global `no_grad`."""
    head = _integer_slot_head(k_slots=3)
    anchor = _anchor(batch=4)
    supervise = torch.tensor(
        [[True, True, False]] * 4
    )  # slot 2 is never supervised on this batch

    def grad_for(slot2_value: int) -> tuple[torch.Tensor | None, torch.Tensor]:
        head.zero_grad(set_to_none=True)
        target = torch.tensor([[1, 2, slot2_value]] * 4)
        loss = head.loss(head(anchor), target, supervise)
        loss.backward()
        slot2_grad = head.slots[2].regression_head.weight.grad
        slot0_grad = head.slots[0].regression_head.weight.grad.clone()
        return (slot2_grad.clone() if slot2_grad is not None else None), slot0_grad

    g2_0, g0_0 = grad_for(0)
    g2_999, g0_999 = grad_for(999)
    assert g2_0 is None and g2_999 is None
    assert torch.equal(g0_0, g0_999)
    assert torch.count_nonzero(g0_0) > 0


def test_slot_head_loss_averages_only_over_slots_with_supervision():
    """Design §4.4: the key casts ONE vote -- divide by the count of
    CONTRIBUTING slots, not by `k_slots`, so a slot nobody supervised this
    batch does not dilute the mean toward zero."""
    head = _integer_slot_head(k_slots=3)
    anchor = _anchor(batch=2)
    target = torch.tensor([[10, 0, 0], [10, 0, 0]])
    supervise_one_slot = torch.tensor([[True, False, False], [True, False, False]])

    loss_one_slot = head.loss(head(anchor), target, supervise_one_slot)
    expected = head.slots[0].loss(
        head(anchor)[0], target[:, 0], supervise_one_slot[:, 0]
    )
    assert torch.allclose(loss_one_slot, expected)


def test_slot_head_loss_refuses_an_all_unsupervised_batch():
    """The caller (`s4_typed_loss.typed_losses`) must never invoke a
    key's `loss()` with zero supervised examples -- this is the same
    contract `s4_total_loss` already relies on generically (`results[key]
    = None` short-circuit); `SlotHead` enforces it structurally instead of
    silently returning a `0.0` that would read as a real measurement."""
    head = _integer_slot_head(k_slots=2)
    anchor = _anchor(batch=2)
    target = torch.zeros(2, 2, dtype=torch.long)
    supervise = torch.zeros(2, 2, dtype=torch.bool)
    with pytest.raises(ValueError, match="no supervised slot"):
        head.loss(head(anchor), target, supervise)


# ------------------------------------------------------------ PaletteHead --
# design `spec-typed-heads-missing-families` §5.1/§10.1 T4: one closed-
# palette classification head, shared across all 21 colour pointers --
# `nullable` decides whether the domain carries a trailing `null` class
# (R9: one FEWER class for the 17 non-nullable pointers, never a masked-out
# one).


def test_palette_head_non_nullable_has_palette_size_plus_one_classes():
    head = PaletteHead(d_model=D_MODEL, palette_size=10, nullable=False)
    logits = head(_anchor())
    assert logits.shape == (4, 11)


def test_palette_head_nullable_has_palette_size_plus_two_classes():
    head = PaletteHead(d_model=D_MODEL, palette_size=10, nullable=True)
    logits = head(_anchor())
    assert logits.shape == (4, 12)


def test_palette_head_is_an_enum_property_head():
    assert issubclass(PaletteHead, EnumPropertyHead)
    assert issubclass(PaletteHead, TypedPropertyHead)


def test_palette_head_loss_and_argmax_behave_like_enum_property_head():
    torch.manual_seed(0)
    head = PaletteHead(d_model=D_MODEL, palette_size=3, nullable=False)
    target = torch.tensor([0, 1, 2, 3])
    known = torch.tensor([True, True, True, True])
    loss = head.loss(head(_anchor()), target, known)
    assert torch.isfinite(loss)
